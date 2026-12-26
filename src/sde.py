import os
import numpy as np
import matplotlib.pyplot as plt
from model import autoimmune_ode


def euler_maruyama(y0, t_span, dt, params, sigma_E, sigma_R, sigma_add=0.04, u_func=None, seed=None):
    """
    Euler-Maruyama solver for the 2D Itô SDE:
        dE = f_E(E, R) dt + (sigma_E * E + sigma_add) * dW1
        dR = f_R(E, R) dt + (sigma_R * R + sigma_add) * dW2
    """
    if seed is not None:
        np.random.seed(seed)

    t0, t1 = t_span
    n_steps = int((t1 - t0) / dt)
    t = np.linspace(t0, t1, n_steps + 1)
    y = np.zeros((2, n_steps + 1))
    y[:, 0] = y0

    sqrt_dt = np.sqrt(dt)
    for i in range(n_steps):
        dE_drift, dR_drift = autoimmune_ode(t[i], y[:, i], params, u_func=u_func)
        dW1 = sqrt_dt * np.random.randn()
        dW2 = sqrt_dt * np.random.randn()

        # Multiplicative noise + tiny additive floor (prevents permanent trapping at E=0)
        E_next = y[0, i] + dE_drift * dt + (sigma_E * y[0, i] + sigma_add) * dW1
        R_next = y[1, i] + dR_drift * dt + (sigma_R * y[1, i] + sigma_add) * dW2
        y[0, i + 1] = max(E_next, 0.0)
        y[1, i + 1] = max(R_next, 0.0)

    return t, y


def run_monte_carlo(y0, t_span, dt, params, sigma, n_trials=1000, E_flare=1.0, sigma_add=0.04):
    """
    Runs n_trials trajectories starting in Remission (y0) and returns:
      - prob_flare: fraction of trials that cross E > E_flare within t_span
      - mfpt: Mean First-Passage Time (among trials that actually flared, else np.nan)
    """
    flared = 0
    passage_times = []

    for _ in range(n_trials):
        t, y = euler_maruyama(
            y0, t_span, dt, params,
            sigma_E=sigma, sigma_R=sigma, sigma_add=sigma_add
        )
        cross_idx = np.where(y[0] > E_flare)[0]
        if len(cross_idx) > 0:
            flared += 1
            passage_times.append(t[cross_idx[0]])

    prob_flare = flared / n_trials
    mfpt = np.mean(passage_times) if passage_times else np.nan
    return prob_flare, mfpt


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

    # Start in Remission, closer to the saddle point
    y0_remission = [0.22, 0.4]
    t_span = (0, 365)
    dt = 0.2
    E_flare = 1.0
    n_trials = 1000
    sigma_add = 0.04

    # Wider sweep of noise intensity sigma
    sigmas = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    probs = []
    mfpts = []

    print(f"Running {n_trials} Monte Carlo trials per sigma (365 days, E_flare={E_flare})...")
    for s in sigmas:
        p, m = run_monte_carlo(
            y0_remission, t_span, dt, params,
            sigma=s, n_trials=n_trials, E_flare=E_flare, sigma_add=sigma_add
        )
        probs.append(p)
        mfpts.append(m)
        print(f"  sigma={s:.2f} -> P(flare)={p:.3f}, MFPT={m:.1f} days")

    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(sigmas, probs, "o-", color="crimson", lw=2)
    ax1.set_xlabel("Noise Intensity (σ)")
    ax1.set_ylabel("Probability of Flare (365 days)")
    ax1.set_title("Flare Probability vs. Noise Intensity")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)

    ax2.plot(sigmas, mfpts, "s-", color="navy", lw=2)
    ax2.set_xlabel("Noise Intensity (σ)")
    ax2.set_ylabel("Mean First-Passage Time (days)")
    ax2.set_title("MFPT to Flare (E > 1.0)")
    ax2.grid(True, alpha=0.3)

    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/sde_flare_analysis.png", dpi=150)
    plt.show()
