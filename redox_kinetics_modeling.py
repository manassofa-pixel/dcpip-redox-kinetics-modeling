"""
Kinetic Modeling & Mechanistic Analysis of 2,6-Dichlorophenol Indophenol (DCPIP)
Electron Transfer Reactions in Aqueous Medium.

Author: Shabayan Manasseh Timothy
Skills: NumPy, SciPy (ODE integration & nonlinear least-squares optimization), SymPy (symbolic rate law derivation)
"""

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit


def symbolic_mechanism_derivation():
    """
    Uses SymPy to derive the theoretical pseudo-first-order rate law for an
    inner-sphere / outer-sphere electron transfer pathway involving an
    equilibrium precursor complex followed by a rate-determining electron transfer step.
    """
    k1, k_1, k2, K_eq = sp.symbols("k1 k_-1 k2 K_eq", positive=True)
    D, Ox, H = sp.symbols("[DCPIP] [Ox] [H+]", positive=True)
    Ka = sp.symbols("Ka", positive=True)

    # Protonation pre-equilibrium: DCPIP + H+ <-> HDCPIP+ (Ka = [DCPIP][H+]/[HDCPIP+])
    # Rapid precursor complex formation: HDCPIP+ + Ox <-> [Complex] (K_eq)
    # Rate-determining step: [Complex] -> Products (rate constant k2)
    rate_expr = (k2 * K_eq * D * Ox * H) / (Ka + H * (1 + K_eq * Ox))
    k_obs_expr = sp.simplify(rate_expr / D)

    print("=== Symbolic Derivation (SymPy) ===")
    print(f"Differential Rate Law: -d[DCPIP]/dt = {rate_expr}")
    print(f"Pseudo-First-Order Rate Constant (k_obs): {k_obs_expr}\n")
    return k_obs_expr


def simulate_coupled_ode(t_span, y0, k1, k_1, k2):
    """
    Numerically integrates the coupled stiff/non-stiff ODE system for:
        A (DCPIP) + B (Oxidant) <--> C (Intermediate Complex)  [k1, k_1]
        C --> P (Oxidized Product)                             [k2]
    using SciPy's solve_ivp (Radau/RK45).
    """
    def ode_rhs(t, y):
        A, B, C, P = y
        dA_dt = -k1 * A * B + k_1 * C
        dB_dt = -k1 * A * B + k_1 * C
        dC_dt = k1 * A * B - (k_1 + k2) * C
        dP_dt = k2 * C
        return [dA_dt, dB_dt, dC_dt, dP_dt]

    t_eval = np.linspace(t_span[0], t_span[1], 200)
    sol = solve_ivp(ode_rhs, t_span, y0, method="LSODA", t_eval=t_eval, rtol=1e-8, atol=1e-10)
    return sol


def pseudo_first_order_decay(t, A0, A_inf, k_obs):
    """Spectrophotometric absorbance decay model: A(t) = A_inf + (A0 - A_inf) * exp(-k_obs * t)."""
    return A_inf + (A0 - A_inf) * np.exp(-k_obs * t)


def fit_spectrophotometric_kinetics(seed=42):
    """
    Generates synthetic UV-Vis spectrophotometric absorbance data (at lambda_max = 600 nm)
    with realistic Gaussian instrumental noise and fits k_obs via nonlinear least squares.
    """
    rng = np.random.default_rng(seed)
    t_data = np.linspace(0, 120, 40)  # seconds
    true_params = (1.250, 0.045, 0.0385)  # A0, A_inf, k_obs (s^-1)

    absorbance_clean = pseudo_first_order_decay(t_data, *true_params)
    noise = rng.normal(0.0, 0.008, size=t_data.shape)
    absorbance_measured = absorbance_clean + noise

    popt, pcov = curve_fit(
        pseudo_first_order_decay,
        t_data,
        absorbance_measured,
        p0=[1.2, 0.05, 0.03],
        bounds=([0.0, 0.0, 0.0], [3.0, 1.0, 1.0]),
    )
    perr = np.sqrt(np.diag(pcov))

    residuals = absorbance_measured - pseudo_first_order_decay(t_data, *popt)
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((absorbance_measured - np.mean(absorbance_measured)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot)

    print("=== Nonlinear Least-Squares Kinetic Fit (SciPy curve_fit) ===")
    print(f"Fitted A0    = {popt[0]:.4f} +/- {perr[0]:.4f} AU (True: {true_params[0]:.4f})")
    print(f"Fitted A_inf = {popt[1]:.4f} +/- {perr[1]:.4f} AU (True: {true_params[1]:.4f})")
    print(f"Fitted k_obs = {popt[2]:.5f} +/- {perr[2]:.5f} s^-1 (True: {true_params[2]:.5f})")
    print(f"Goodness of Fit (R^2) = {r_squared:.6f}\n")
    return t_data, absorbance_measured, popt


def eyring_activation_parameters(temperatures_K, rate_constants):
    """
    Computes Enthalpy of Activation (dH#) and Entropy of Activation (dS#)
    from temperature-dependent rate constants using the linearized Eyring-Polanyi equation:
        ln(k / T) = -dH# / (R * T) + ln(k_B / h) + dS# / R
    """
    R = 8.314462618        # J mol^-1 K^-1
    k_B = 1.380649e-23     # J K^-1
    h = 6.62607015e-34     # J s

    x = 1.0 / temperatures_K
    y = np.log(rate_constants / temperatures_K)

    slope, intercept = np.polyfit(x, y, 1)
    dH_dagger = -slope * R / 1000.0  # kJ/mol
    dS_dagger = (intercept - np.log(k_B / h)) * R  # J mol^-1 K^-1
    dG_298 = dH_dagger - 298.15 * (dS_dagger / 1000.0)  # kJ/mol at 298.15 K

    print("=== Eyring-Polanyi Transition State Analysis (NumPy) ===")
    print(f"Enthalpy of Activation (dH#)      = {dH_dagger:.2f} kJ/mol")
    print(f"Entropy of Activation (dS#)       = {dS_dagger:.2f} J/(mol*K)")
    print(f"Gibbs Free Energy (dG# at 298 K)  = {dG_298:.2f} kJ/mol\n")
    return dH_dagger, dS_dagger, dG_298


if __name__ == "__main__":
    symbolic_mechanism_derivation()

    # Run coupled ODE simulation
    sol = simulate_coupled_ode(
        t_span=(0, 100),
        y0=[1.0e-4, 2.0e-3, 0.0, 0.0],  # [DCPIP]0, [Ox]0, [Complex]0, [Product]0 in M
        k1=45.0,
        k_1=0.15,
        k2=0.08,
    )
    mass_balance_err = np.max(np.abs((sol.y[0] + sol.y[2] + sol.y[3]) - 1.0e-4))
    print("=== Coupled ODE Conservation Check (SciPy solve_ivp) ===")
    print(f"Final [DCPIP] = {sol.y[0, -1]:.3e} M | Final [Product] = {sol.y[3, -1]:.3e} M")
    print(f"Max Mass-Balance Conservation Error = {mass_balance_err:.3e} M\n")

    # Fit UV-Vis decay curve
    fit_spectrophotometric_kinetics()

    # Eyring analysis across 293 K - 313 K
    temps = np.array([293.15, 298.15, 303.15, 308.15, 313.15])
    k2_vals = np.array([0.0241, 0.0385, 0.0598, 0.0912, 0.1380])
    eyring_activation_parameters(temps, k2_vals)
