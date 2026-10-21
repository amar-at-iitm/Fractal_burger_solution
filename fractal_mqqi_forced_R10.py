from __future__ import annotations

import os
import numpy as np
import wandb

from alpha_fractal_function import _alpha_fractalize_engine
from fractal_burger_solver import (
    build_fractal_first_derivative,
    build_fractal_second_derivative,
    pointwise_fractal,
)
from fractal_sweep_config_forced_R10 import sweep_config

# Authenticate with Weights & Biases (uses WANDB_API_KEY environment variable or cached login)
wandb_key = os.environ.get("WANDB_API_KEY")
if wandb_key:
    wandb.login(key=wandb_key)
else:
    try:
        wandb.login()
    except Exception as exc:
        print(f"wandb login notice: {exc}")

# ============================================================================
# Parameters: Spatially Forced Viscous Burgers' Equation (Dipolar Forcing sin2)
#     u_t + u * u_x = (1 / R) * u_xx + f^beta(x),    x in (0, 1),  t in (0, T]
#     u(0, t) = u(1, t) = 0,   u(x, 0) = sin(pi * x)
#
# Fractal External Force f^beta(x):
#     f(x) = 0.5 * sin(2 * pi * x)
#     g(x) = 0.5 * x * (1 - x) * (1 - 2 * x)
#     beta = [0.38, -0.38, 0.38, -0.38]  (D_beta = 1.3020, Hurst H = 0.6980 ≈ 0.70,
#     modeling shallow pool-riffle flow over self-affine rough river-bed topography)
# ============================================================================
a = 0.0
b = 1.0
R = 10.0          # Reynolds number
m = 100           # Number of spatial subdivisions (x_0, x_1, ..., x_m)
h = (b - a) / m   # Mesh size h = 0.01
c = 0.0072        # Multiquadric shape parameter lambda
tau = 0.001       # Time step size
T = 1.0           # Final simulation time

FORCING_AMPLITUDE = 0.50
BETA_VECTOR = [0.38, -0.38, 0.38, -0.38]
N_ITER_BETA = 8

n = int(round((b - a) / h))
if not np.isclose(a + n * h, b):
    raise ValueError("h must divide b-a exactly.")
Nt = int(round(T / tau))

# Spatial grid nodes: x_j = a + j * h,  j = 0, 1, ..., m
x = np.linspace(a, b, n + 1)


# Initial condition: u(x, 0) = sin(pi * x)
def initial_condition(x_coords: np.ndarray) -> np.ndarray:
    u = np.sin(np.pi * np.asarray(x_coords, dtype=float))
    if u.ndim > 0 and len(u) > 0:
        u[np.isclose(x_coords, a) | np.isclose(x_coords, b)] = 0.0
    return u


# Dipolar beta-fractal forcing: f(x) = 0.5 * sin(2 * pi * x), g(x) = 0.5 * x * (1 - x) * (1 - 2 * x)
def build_fractal_forcing_sin2(
    x_coords: np.ndarray,
    amplitude: float = FORCING_AMPLITUDE,
    beta_vec: list[float] = BETA_VECTOR,
    n_iter_beta: int = N_ITER_BETA,
) -> tuple[np.ndarray, dict]:
    f_germ = lambda z: amplitude * np.sin(2.0 * np.pi * np.asarray(z, dtype=float))
    g_base = lambda z: (
        amplitude
        * np.asarray(z, dtype=float)
        * (1.0 - np.asarray(z, dtype=float))
        * (1.0 - 2.0 * np.asarray(z, dtype=float))
    )
    f_beta_dict = _alpha_fractalize_engine(
        func=f_germ,
        base_func=g_base,
        a=a,
        b=b,
        n_sub=len(beta_vec),
        in_alpha=beta_vec,
        n_iter=n_iter_beta,
        derivative_order=0,
        dict=True,
    )
    f_vals = np.interp(x_coords, f_beta_dict["partition"], f_beta_dict["values"])
    f_vals = np.asarray(f_vals, dtype=float)
    if f_vals.ndim > 0:
        f_vals[np.isclose(x_coords, a) | np.isclose(x_coords, b)] = 0.0
    return f_vals, f_beta_dict


# Exact Cole-Hopf Sturm-Liouville Fourier Series Solution
def forced_cole_hopf_series_solution(
    x_eval: np.ndarray,
    t_eval: float,
    reynolds: float,
    u0_func,
    f_beta_dict: dict,
    n_modes: int = 240,
    n_quad: int = 32769,
) -> np.ndarray:
    x_arr = np.asarray(x_eval, dtype=float)
    if t_eval <= 0.0:
        return initial_condition(x_arr)

    eta = np.linspace(a, b, n_quad)
    deta = (b - a) / (n_quad - 1)
    weights = np.ones(n_quad, dtype=float)
    weights[0] = 0.5
    weights[-1] = 0.5
    w_deta = weights * deta

    u0_eta = u0_func(eta)
    U0 = np.zeros(n_quad, dtype=float)
    U0[1:] = np.cumsum(0.5 * (u0_eta[:-1] + u0_eta[1:]) * deta)

    f_eta = np.interp(eta, f_beta_dict["partition"], f_beta_dict["values"])
    F_pot = np.zeros(n_quad, dtype=float)
    F_pot[1:] = np.cumsum(0.5 * (f_eta[:-1] + f_eta[1:]) * deta)

    q_pot = 0.5 * reynolds * F_pot
    q_pot_centered = q_pot - np.mean(q_pot)

    k_idx = np.arange(n_modes + 1, dtype=float)
    E = np.cos(np.pi * k_idx[:, None] * eta[None, :])
    E[1:, :] *= np.sqrt(2.0)

    log_psi0 = -0.5 * reynolds * U0
    log_psi0 -= np.max(log_psi0)
    psi0 = np.exp(log_psi0)
    psi0_hat = E @ (psi0 * w_deta)

    weighted_E = E * (q_pot_centered * w_deta)[None, :]
    V_mat = E @ weighted_E.T
    V_mat = 0.5 * (V_mat + V_mat.T)
    H_mat = np.diag((k_idx**2) * (np.pi**2) / reynolds) + V_mat

    lam, Q = np.linalg.eigh(H_mat)
    c_modal = Q.T @ psi0_hat
    decay = np.exp(-(lam - lam[0]) * t_eval)
    psi_t_hat = Q @ (c_modal * decay)

    a0_t = 2.0 * psi_t_hat[0]
    ak_t = np.sqrt(2.0) * psi_t_hat[1:]
    k_pos = np.arange(1, n_modes + 1, dtype=float)

    sin_kx = np.sin(np.pi * k_pos[:, None] * x_arr[None, :])
    cos_kx = np.cos(np.pi * k_pos[:, None] * x_arr[None, :])

    num = np.sum((k_pos * ak_t)[:, None] * sin_kx, axis=0)
    den = 0.5 * a0_t + np.sum(ak_t[:, None] * cos_kx, axis=0)

    u_exact = (2.0 * np.pi / reynolds) * (num / den)
    u_exact[np.isclose(x_arr, a) | np.isclose(x_arr, b)] = 0.0
    return u_exact


u0 = initial_condition(x)
f_force, f_beta_dict = build_fractal_forcing_sin2(x)
u_exact = forced_cole_hopf_series_solution(x, T, R, initial_condition, f_beta_dict)


# ============================================================================
# Step 1: Precompute Multiquadric Basis Function Derivative Tables
# ============================================================================
def build_basis_first_derivatives(
    x_nodes: np.ndarray,
    shape_c: float = c,
    fractal_d: dict | None = None,
) -> np.ndarray:
    m_len = len(x_nodes) - 1
    dphi = np.zeros((m_len + 1, m_len + 1), dtype=float)
    diff_mat = x_nodes[:, None] - x_nodes[:m_len][None, :]

    if fractal_d is None:
        dphi[:, :m_len] = diff_mat / np.sqrt(diff_mat**2 + shape_c**2)
    else:
        dphi[:, :m_len] = pointwise_fractal(diff_mat, fractal_d)

    dphi[:, m_len] = dphi[:, 0] - 2.0
    return dphi


def build_basis_second_derivatives(
    x_nodes: np.ndarray,
    shape_c: float = c,
    fractal_dd: dict | None = None,
) -> np.ndarray:
    m_len = len(x_nodes) - 1
    d2phi = np.zeros((m_len + 1, m_len + 1), dtype=float)
    diff_mat = x_nodes[:, None] - x_nodes[:m_len][None, :]

    if fractal_dd is None:
        d2phi[:, :m_len] = (shape_c**2) / (np.sqrt(diff_mat**2 + shape_c**2) ** 3)
    else:
        d2phi[:, :m_len] = pointwise_fractal(diff_mat, fractal_dd)

    d2phi[:, m_len] = d2phi[:, 0]
    return d2phi


# ============================================================================
# Step 2: Direct Matrix-Free Time-Stepping Solver for Forced Burgers' Equation
# ============================================================================
def solve_chen_wu_forced_direct(
    u_init: np.ndarray,
    f_source: np.ndarray,
    dphi: np.ndarray,
    d2phi: np.ndarray,
    h_step: float,
    time_step: float,
    reynolds: float,
    num_steps: int,
) -> np.ndarray:
    m_len = len(u_init) - 1
    u = u_init.copy()

    diff_dphi = 0.5 * (dphi[:, :m_len] - dphi[:, 1 : m_len + 1]) / h_step
    diff_d2phi = 0.5 * (d2phi[:, :m_len] - d2phi[:, 1 : m_len + 1]) / h_step
    idx_int = np.arange(1, m_len)
    f_int = f_source[1:m_len]

    for _ in range(num_steps):
        delta_u = u[1:] - u[:-1]
        ux = diff_dphi @ delta_u
        uxx = diff_d2phi @ delta_u

        sgn_u = np.sign(u[1:m_len]).astype(int)
        k_switch = idx_int - sgn_u
        prod_ux = ux[1:m_len] * ux[k_switch]
        g_int = np.maximum(0.0, 1.0 + np.minimum(0.0, np.sign(prod_ux)))

        u[1:m_len] = (
            u[1:m_len]
            - time_step * u[1:m_len] * ux[1:m_len] * g_int
            + (time_step / reynolds) * uxx[1:m_len]
            + time_step * f_int
        )

        u[0] = 0.0
        u[m_len] = 0.0

        if np.isnan(u[1:m_len]).any() or np.isinf(u[1:m_len]).any():
            break

    return u


# Precompute Classical MQQI baseline (alpha = 0) for direct error-gain comparison
dphi_classical = build_basis_first_derivatives(x, c)
d2phi_classical = build_basis_second_derivatives(x, c)
u_classical = solve_chen_wu_forced_direct(u0, f_force, dphi_classical, d2phi_classical, h, tau, R, Nt)
classical_abs_err = np.abs(u_classical - u_exact)
CLASSICAL_LINF_ERROR = float(np.max(classical_abs_err))
CLASSICAL_RMS_ERROR = float(np.sqrt(np.mean(classical_abs_err**2)))

best_Linf_error = float("inf")
best_RMS_error = float("inf")


# ============================================================================
# Step 3: Fractal Optimization Objective for WandB Grid Sweeps
# ============================================================================
def fractal_optimization():
    global best_Linf_error, best_RMS_error

    wandb.init(settings=wandb.Settings(init_timeout=3000))
    config = wandb.config
    f_alpha1 = config.f_alpha1
    f_alpha2 = config.f_alpha2
    f_alpha3 = config.f_alpha3

    run_name = f"forced_sin2_R10_alpha1-{f_alpha1}_alpha2-{f_alpha2}_alpha3-{f_alpha3}"
    wandb.run.name = run_name

    # Symmetric 6-subinterval scaling vector on difference domain [-1, 1] (M = 3 alphas)
    f_alpha = [f_alpha1, f_alpha2, f_alpha3, f_alpha3, f_alpha2, f_alpha1]
    n_subintervals = len(f_alpha)
    n_iter = 8

    fractal_d = build_fractal_first_derivative(
        c=c,
        f_alpha=f_alpha,
        n_iter=n_iter,
        a_domain=-1.0,
        b_domain=1.0,
        n_sub=n_subintervals,
        base_type="H5",
    )
    fractal_dd = build_fractal_second_derivative(
        c=c,
        f_alpha=f_alpha,
        n_iter=n_iter,
        a_domain=-1.0,
        b_domain=1.0,
        n_sub=n_subintervals,
        base_type="H5",
    )

    dphi_table = build_basis_first_derivatives(x, shape_c=c, fractal_d=fractal_d)
    d2phi_table = build_basis_second_derivatives(x, shape_c=c, fractal_dd=fractal_dd)

    f_u_num = solve_chen_wu_forced_direct(
        u_init=u0,
        f_source=f_force,
        dphi=dphi_table,
        d2phi=d2phi_table,
        h_step=h,
        time_step=tau,
        reynolds=R,
        num_steps=Nt,
    )

    if np.isnan(f_u_num).any() or np.isinf(f_u_num).any():
        Linf_error = float("inf")
        RMS_error = float("inf")
        Linf_gain_pct = float("nan")
        RMS_gain_pct = float("nan")
    else:
        f_abs_err = np.abs(f_u_num - u_exact)
        Linf_error = float(np.max(f_abs_err))
        RMS_error = float(np.sqrt(np.mean(f_abs_err**2)))
        Linf_gain_pct = (1.0 - Linf_error / CLASSICAL_LINF_ERROR) * 100.0
        RMS_gain_pct = (1.0 - RMS_error / CLASSICAL_RMS_ERROR) * 100.0

    if Linf_error < best_Linf_error:
        best_Linf_error = Linf_error
        best_RMS_error = RMS_error
        print(f" New best Linf error: {best_Linf_error:.6e} ({Linf_gain_pct:+.2f}% vs Classical)")
        print(f" Corresponding RMS:   {best_RMS_error:.6e} ({RMS_gain_pct:+.2f}% vs Classical)")

        os.makedirs("results", exist_ok=True)
        file_name = f"results/best_results_fractal_mqqi_forced_sin2_T_{T}_R10.txt"
        with open(file_name, "w") as f_out:
            f_out.write(f"Fractal MQQI Forced Burgers (sin2: f=0.5*sin(2*pi*x)) at T={T} and R={R}\n")
            f_out.write(f"Classical MQQI Linf error: {CLASSICAL_LINF_ERROR:.6e}\n")
            f_out.write(f"Classical MQQI RMS error:  {CLASSICAL_RMS_ERROR:.6e}\n")
            f_out.write(f"Best Linf error: {best_Linf_error:.6e} ({Linf_gain_pct:+.2f}%)\n")
            f_out.write(f"Corresponding RMS error: {best_RMS_error:.6e} ({RMS_gain_pct:+.2f}%)\n")
            f_out.write(f"Parameters: alpha1={f_alpha1}, alpha2={f_alpha2}, alpha3={f_alpha3}\n")
            f_out.write(f"Full f_alpha vector: {f_alpha}\n")

    wandb.log({
        "alpha1": f_alpha1,
        "alpha2": f_alpha2,
        "alpha3": f_alpha3,
        "RMS_error": RMS_error,
        "Linf_error": Linf_error,
        "Linf_gain_pct": Linf_gain_pct,
        "RMS_gain_pct": RMS_gain_pct,
    })

    wandb.finish()


# ============================================================================
# Main Entry Point (Default WandB Grid Sweep)
# ============================================================================
if __name__ == "__main__":
    assert sweep_config["method"] == "grid", "Sweep configuration must use grid search only."
    project_name = os.environ.get("WANDB_PROJECT", "fractal_mqqi_forced_sin2_R10_optimization")
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    wandb.agent(sweep_id, function=fractal_optimization)
    print("Direct loop forced sin2 grid sweep complete")
