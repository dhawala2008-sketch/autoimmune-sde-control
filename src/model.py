import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def autoimmune_ode(t, y, params, u_func=None):
    """
    2D ODE system for Effector T-cells (E) and Regulatory T-cells (R):
        dE/dt = (r_E * E^2) / (K_E^2 + E^2) - beta * E * R - d_E * E - u(t) * E
        dR/dt = s_R + alpha * (E / (K_R + E)) - d_R * R
    """
    E, R = y

    # Unpack parameters
    r_E = params["r_E"]      # Auto-activation rate of E
    K_E = params["K_E"]      # Half-saturation for E auto-activation
    beta = params["beta"]    # Treg suppression rate
    d_E = params["d_E"]      # Natural death rate of E
    
    s_R = params["s_R"]      # Basal production of R
    alpha = params["alpha"]  # IL-2 feedback rate
    K_R = params["K_R"]      # Half-saturation for IL-2 feedback
    d_R = params["d_R"]      # Natural death rate of R

    # Drug control u(t): defaults to 0 if no function is provided
    u = u_func(t) if u_func is not None else 0.0

    # Differential equations
    dE_dt = (r_E * E**2) / (K_E**2 + E**2) - beta * E * R - d_E * E - u * E
    dR_dt = s_R + alpha * (E / (K_R + E)) - d_R * R

    return [dE_dt, dR_dt]


def simulate_system(y0, t_span, params, u_func=None, num_points=1000):
    """
    Simulates the 2D ODE system using scipy.integrate.solve_ivp.
    """
    t_eval = np.linspace(t_span[0], t_span[1], num_points)

    sol = solve_ivp(
        fun=lambda t, y: autoimmune_ode(t, y, params, u_func=u_func),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
    )
    return sol


if __name__ == "__main__":
    # Example parameters (ready to be tuned in Step 3 for clear bistability)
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

    t_span = (0, 50)

    # Test two initial conditions with u(t) = 0 (no drug)
    y0_low = [0.2, 0.4]   # Likely goes to Remission (low E)
    y0_high = [2.5, 0.4]  # Likely goes to Flare (high E)

    sol_low = simulate_system(y0_low, t_span, params, u_func=None)
    sol_high = simulate_system(y0_high, t_span, params, u_func=None)

    print(f"Low init  -> Final E={sol_low.y[0, -1]:.3f}, R={sol_low.y[1, -1]:.3f}")
    print(f"High init -> Final E={sol_high.y[0, -1]:.3f}, R={sol_high.y[1, -1]:.3f}")

    # Quick sanity-check plot
    plt.figure(figsize=(8, 4))
    plt.plot(sol_low.t, sol_low.y[0], label="E(t) - Low initial (Remission?)")
    plt.plot(sol_high.t, sol_high.y[0], label="E(t) - High initial (Flare?)")
    plt.xlabel("Time (t)")
    plt.ylabel("Effector T-cells (E)")
    plt.title("Autoimmune ODE Simulation (u(t) = 0)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_dir = Path(__file__).resolve().parent.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "bistability_demo.png", dpi=150)
    plt.show()
