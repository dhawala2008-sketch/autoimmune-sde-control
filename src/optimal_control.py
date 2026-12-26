import os
import numpy as np
import matplotlib.pyplot as plt
from model import autoimmune_ode
from sde import euler_maruyama


def adjoint_rhs(E, R, lam_E, lam_R, u, params, w1):
    """Right-hand side of the costate equations (dlam_E/dt, dlam_R/dt)."""
    r_E, K_E, beta, d_E = params["r_E"], params["K_E"], params["beta"], params["d_E"]
    alpha, K_R, d_R = params["alpha"], params["K_R"], params["d_R"]

    dfE_dE = (2 * r_E * K_E**2 * E) / (K_E**2 + E**2) ** 2 - beta * R - d_E - u
    dfR_dE = (alpha * K_R) / (K_R + E) ** 2

    dlam_E = -2 * w1 * E - lam_E * dfE_dE - lam_R * dfR_dE
    dlam_R = lam_E * beta * E + lam_R * d_R
    return dlam_E, dlam_R


def forward_backward_sweep(y0, T, dt, params, w1=1.0, w2=2.0, u_max=1.5, max_iter=150, tol=1e-4):
    """
    Solves the deterministic optimal control problem using the
    Forward-Backward Sweep Method (Pontryagin's Maximum Principle).
    """
    n_steps = int(T / dt)
    t = np.linspace(0, T, n_steps + 1)
    u = np.zeros(n_steps + 1)

    E = np.zeros(n_steps + 1)
    R = np.zeros(n_steps + 1)
    lam_E = np.zeros(n_steps + 1)
    lam_R = np.zeros(n_steps + 1)

    for it in range(max_iter):
        u_old = u.copy()

        # 1. Forward sweep: solve state (E, R) using RK2/midpoint-like Euler step
        E[0], R[0] = y0
        for i in range(n_steps):
            dE, dR = autoimmune_ode(t[i], [E[i], R[i]], params, u_func=lambda _t, val=u[i]: val)
            E[i + 1] = max(E[i] + dE * dt, 0.0)
            R[i + 1] = max(R[i] + dR * dt, 0.0)

        # 2. Backward sweep: solve adjoint (lam_E, lam_R) from T down to 0
        lam_E[-1] = 0.0
        lam_R[-1] = 0.0
        for i in range(n_steps - 1, -1, -1):
            dlE, dlR = adjoint_rhs(E[i + 1], R[i + 1], lam_E[i + 1], lam_R[i + 1], u[i + 1], params, w1)
            lam_E[i] = lam_E[i + 1] - dlE * dt
            lam_R[i] = lam_R[i + 1] - dlR * dt

        # 3. Update control u*(t) with convex relaxation for smooth convergence
        u_new = np.clip((lam_E * E) / (2 * w2), 0.0, u_max)
        u = 0.5 * u_old + 0.5 * u_new

        if np.max(np.abs(u - u_old)) < tol:
            print(f"Converged in {it + 1} iterations.")
            break

    return t, E, R, u


def evaluate_policy_sde(y0, T, dt, params, u_func, sigma, sigma_add, w1, w2, n_trials=500, E_flare=1.0):
    """Evaluates a control policy over n_trials noisy SDE runs."""
    costs = np.zeros(n_trials)
    exposures = np.zeros(n_trials)
    flares = 0

    for k in range(n_trials):
        t, y = euler_maruyama(
            y0, (0, T), dt, params,
            sigma_E=sigma, sigma_R=sigma, sigma_add=sigma_add, u_func=u_func
        )
        u_vals = np.array([u_func(ti) for ti in t])
        costs[k] = np.trapezoid(w1 * y[0] ** 2 + w2 * u_vals**2, t)
        exposures[k] = np.trapezoid(u_vals, t)
        if np.any(y[0] > E_flare):
            flares += 1

    return {
        "mean_cost": np.mean(costs),
        "std_cost": np.std(costs),
        "mean_exposure": np.mean(exposures),
        "flare_prob": flares / n_trials,
    }


if __name__ == "__main__":
    params = {
        "r_E": 2.5,
        "K_E": 1.0,
        "beta": 0.4,
        "d_E": 0.5,
        "s_R": 0.2,
        "alpha": 0.5,
        "K_R": 1.0,
        "d_R": 0.5,
    }

    # Start in a flare-prone state so optimal dosing clearly pulls E down into remission
    y0 = [1.5, 0.4]
    T = 40.0
    dt = 0.05
    w1, w2 = 1.0, 2.0
    u_max = 1.5

    # 1. Solve deterministic optimal control u*(t)
    t_grid, E_opt, R_opt, u_opt = forward_backward_sweep(
        y0, T, dt, params, w1=w1, w2=w2, u_max=u_max
    )

    # Interpolator for optimal control function u*(t)
    u_opt_func = lambda t: float(np.interp(t, t_grid, u_opt))
    u_zero_func = lambda t: 0.0
    c_const = 0.25  # constant low-dose maintenance
    u_const_func = lambda t: c_const

    # 2. Compare all 3 strategies on 500 noisy SDE simulations
    n_trials = 500
    sigma, sigma_add = 0.25, 0.03
    print(f"\nComparing strategies over {n_trials} noisy SDE simulations...")

    strategies = {
        "No treatment (u=0)": u_zero_func,
        f"Constant low-dose (u={c_const})": u_const_func,
        "Optimal control u*(t)": u_opt_func,
    }

    results = {}
    for name, fn in strategies.items():
        res = evaluate_policy_sde(
            y0, T, dt=0.1, params=params, u_func=fn,
            sigma=sigma, sigma_add=sigma_add, w1=w1, w2=w2,
            n_trials=n_trials, E_flare=1.0
        )
        results[name] = res
        print(
            f"  {name:28s} | Mean J = {res['mean_cost']:6.2f} ± {res['std_cost']:5.2f} "
            f"| Drug Exposure = {res['mean_exposure']:5.2f} | Flare % = {100*res['flare_prob']:5.1f}%"
        )

    # 3. Plot optimal trajectory, dosing profile, and cost comparison
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    ax1.plot(t_grid, E_opt, color="crimson", lw=2, label="E(t) with u*(t)")
    ax1.axhline(1.0, color="gray", linestyle="--", label="Flare threshold")
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Effector T-cells (E)")
    ax1.set_title("Optimal Deterministic Trajectory")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_grid, u_opt, color="navy", lw=2, label="Optimal u*(t)")
    ax2.axhline(c_const, color="darkorange", linestyle="--", label=f"Constant u={c_const}")
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Drug Dose u(t)")
    ax2.set_title("Optimal Pulsed Dosing Profile")
    ax2.set_ylim(-0.05, u_max + 0.1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    names = ["No\nTreatment", "Constant\nLow-Dose", "Optimal\nControl u*(t)"]
    mean_costs = [results[k]["mean_cost"] for k in strategies]
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
    bars = ax3.bar(names, mean_costs, color=colors, edgecolor="black", alpha=0.85)
    ax3.set_ylabel("Mean Cost Functional J(u)")
    ax3.set_title(f"Strategy Comparison ({n_trials} SDE Runs)")
    ax3.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, mean_costs):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", fontweight="bold")

    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/optimal_control_comparison.png", dpi=150)
    plt.show()
