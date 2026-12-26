import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from phase_plane import compute_nullclines, compute_basin_grid


def plot_beta_sensitivity(base_params):
    E_min, E_max = 0.0, 2.0
    R_min, R_max = 0.0, 1.5

    beta_base = base_params["beta"]
    cases = [
        ("Defective Treg (-20% β)", beta_base * 0.8),
        ("Baseline Treg (β = 0.40)", beta_base),
        ("Enhanced Treg (+20% β)", beta_base * 1.2),
    ]

    E_b = np.linspace(E_min, E_max, 30)
    R_b = np.linspace(R_min, R_max, 30)
    Eb_grid, Rb_grid = np.meshgrid(E_b, R_b)
    E_vals = np.linspace(0.001, E_max, 400)

    cmap = ListedColormap(["#d4edda", "#f8d7da"])  # Green = Remission, Red = Flare
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)

    for ax, (title, beta_val) in zip(axes, cases):
        p = dict(base_params, beta=beta_val)
        basin = compute_basin_grid(Eb_grid, Rb_grid, p, t_end=60, threshold=1.0)
        remission_pct = 100.0 * np.mean(basin == 0)

        ax.contourf(Eb_grid, Rb_grid, basin, levels=[-0.5, 0.5, 1.5], cmap=cmap, alpha=0.7)

        R_E_null, R_R_null = compute_nullclines(E_vals, p)
        ax.axvline(0, color="navy", lw=1.8, linestyle="--")
        ax.plot(E_vals, R_E_null, color="navy", lw=1.8, linestyle="--", label="dE/dt = 0")
        ax.plot(E_vals, R_R_null, color="crimson", lw=1.8, label="dR/dt = 0")

        ax.set_xlim(E_min, E_max)
        ax.set_ylim(R_min, R_max)
        ax.set_xlabel("Effector T-cells (E)")
        ax.set_title(f"{title}\nβ = {beta_val:.2f} | Remission Area: {remission_pct:.1f}%")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Regulatory T-cells (R)")
    axes[0].legend(loc="upper right")

    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/sensitivity_beta.png", dpi=150)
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
    plot_beta_sensitivity(params)
