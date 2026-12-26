import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from model import autoimmune_ode, simulate_system


def compute_nullclines(E_vals, params):
    """
    Analytical nullclines for u(t) = 0:
      dE/dt = 0 -> E = 0 OR R = (1/beta) * [r_E * E / (K_E^2 + E^2) - d_E]
      dR/dt = 0 -> R = (1/d_R)  * [s_R + alpha * E / (K_R + E)]
    """
    r_E, K_E, beta, d_E = params["r_E"], params["K_E"], params["beta"], params["d_E"]
    s_R, alpha, K_R, d_R = params["s_R"], params["alpha"], params["K_R"], params["d_R"]

    R_from_E = (1.0 / beta) * ((r_E * E_vals) / (K_E**2 + E_vals**2) - d_E)
    R_from_R = (1.0 / d_R) * (s_R + alpha * E_vals / (K_R + E_vals))
    return R_from_E, R_from_R


def compute_basin_grid(E_grid, R_grid, params, t_end=60, threshold=1.0):
    """
    Simulates a grid of initial conditions to classify Remission (0) vs Flare (1).
    """
    basin = np.zeros(E_grid.shape)
    rows, cols = E_grid.shape

    for i in range(rows):
        for j in range(cols):
            sol = simulate_system([E_grid[i, j], R_grid[i, j]], (0, t_end), params, num_points=20)
            final_E = sol.y[0, -1]
            basin[i, j] = 1 if final_E > threshold else 0

    return basin


def plot_phase_plane(params):
    E_min, E_max = 0.0, 3.2
    R_min, R_max = 0.0, 1.5

    fig, ax = plt.subplots(figsize=(9, 6))

    # 1. Basin of attraction (shaded background)
    E_b = np.linspace(E_min, E_max, 35)
    R_b = np.linspace(R_min, R_max, 35)
    Eb_grid, Rb_grid = np.meshgrid(E_b, R_b)
    basin = compute_basin_grid(Eb_grid, Rb_grid, params)

    cmap = ListedColormap(["#d4edda", "#f8d7da"])  # Light green = Remission, Light red = Flare
    ax.contourf(Eb_grid, Rb_grid, basin, levels=[-0.5, 0.5, 1.5], cmap=cmap, alpha=0.65)

    # 2. Vector field (normalized arrows so direction is clear everywhere)
    E_q = np.linspace(E_min, E_max, 18)
    R_q = np.linspace(R_min, R_max, 18)
    Eq, Rq = np.meshgrid(E_q, R_q)
    dE, dR = np.zeros_like(Eq), np.zeros_like(Rq)

    for i in range(Eq.shape[0]):
        for j in range(Eq.shape[1]):
            dE[i, j], dR[i, j] = autoimmune_ode(0, [Eq[i, j], Rq[i, j]], params)

    mag = np.hypot(dE, dR)
    mag[mag == 0] = 1.0
    ax.quiver(Eq, Rq, dE / mag, dR / mag, color="gray", alpha=0.55, pivot="mid", width=0.003)

    # 3. Nullclines
    E_vals = np.linspace(0.001, E_max, 500)
    R_E_null, R_R_null = compute_nullclines(E_vals, params)

    # dE/dt = 0 has two branches: E = 0 and the curve R_E_null
    ax.axvline(0, color="navy", lw=2, linestyle="--", label="dE/dt = 0 (E nullcline)")
    ax.plot(E_vals, R_E_null, color="navy", lw=2, linestyle="--")
    ax.plot(E_vals, R_R_null, color="crimson", lw=2, label="dR/dt = 0 (R nullcline)")

    # 4. Sample trajectories
    initial_conditions = [
        [0.15, 0.2], [0.2, 0.8],  # Inside Remission basin (green)
        [0.3, 0.2], [0.5, 1.2], [1.2, 0.8],
        [1.5, 0.2], [2.8, 0.3], [2.5, 1.3],
    ]
    for y0 in initial_conditions:
        sol = simulate_system(y0, (0, 50), params, num_points=400)
        ax.plot(sol.y[0], sol.y[1], color="black", lw=1.4, alpha=0.85)
        ax.plot(y0[0], y0[1], "ko", markersize=4)  # starting point

    # Formatting
    ax.set_xlim(E_min, E_max)
    ax.set_ylim(R_min, R_max)
    ax.set_xlabel("Effector T-cells (E)")
    ax.set_ylabel("Regulatory T-cells (R)")
    ax.set_title("Phase Plane: Remission (Green) vs. Flare (Red) Basins")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)

    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/phase_plane.png", dpi=150)
    plt.show()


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
    plot_phase_plane(params)
