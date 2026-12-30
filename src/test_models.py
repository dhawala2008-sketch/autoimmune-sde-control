import os
import sys
import numpy as np

# Allow importing from src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import simulate_system
from sde import euler_maruyama

BASE_PARAMS = {
    "r_E": 2.5,
    "K_E": 1.0,
    "beta": 0.4,
    "d_E": 0.5,
    "s_R": 0.2,
    "alpha": 0.5,
    "K_R": 1.0,
    "d_R": 0.5,
}


def test_ode_non_negative():
    """ODE populations should never become meaningfully negative."""
    for y0 in ([0.1, 0.2], [1.5, 0.4], [2.5, 1.0]):
        sol = simulate_system(y0, (0, 50), BASE_PARAMS, num_points=200)
        assert np.all(sol.y >= -1e-6), f"Negative value found for y0={y0}: min={sol.y.min()}"


def test_sde_non_negative():
    """SDE trajectories must remain non-negative even under high noise."""
    _, y = euler_maruyama(
        [0.2, 0.4], (0, 50), dt=0.1, params=BASE_PARAMS,
        sigma_E=0.8, sigma_R=0.8, sigma_add=0.05, seed=42
    )
    assert np.all(y >= 0.0)


def test_euler_maruyama_converges_to_ode_zero_noise():
    """When sigma = 0, Euler-Maruyama should closely match the deterministic ODE."""
    y0 = [0.8, 0.5]
    T = 20.0
    dt = 0.01

    t_em, y_em = euler_maruyama(
        y0, (0, T), dt=dt, params=BASE_PARAMS,
        sigma_E=0.0, sigma_R=0.0, sigma_add=0.0, seed=0
    )
    sol = simulate_system(y0, (0, T), BASE_PARAMS, num_points=len(t_em))

    max_err_E = np.max(np.abs(y_em[0] - sol.y[0]))
    max_err_R = np.max(np.abs(y_em[1] - sol.y[1]))
    assert max_err_E < 0.02
    assert max_err_R < 0.02


def test_drug_control_reduces_effector_cells():
    """Constant immunosuppressive treatment u > 0 should lower final E vs. u = 0."""
    y0 = [1.5, 0.4]
    sol_no_drug = simulate_system(y0, (0, 30), BASE_PARAMS, u_func=lambda t: 0.0)
    sol_drug = simulate_system(y0, (0, 30), BASE_PARAMS, u_func=lambda t: 0.5)
    assert sol_drug.y[0, -1] < sol_no_drug.y[0, -1]


def test_bistability():
    """Same parameters, different starting E: remission vs. flare."""
    low = simulate_system([0.1, 0.4], (0, 200), BASE_PARAMS)
    high = simulate_system([1.5, 0.4], (0, 200), BASE_PARAMS)
    assert low.y[0, -1] < 0.01   # remission
    assert high.y[0, -1] > 1.5   # flare


if __name__ == "__main__":
    tests = [
        test_bistability,
        test_ode_non_negative,
        test_sde_non_negative,
        test_euler_maruyama_converges_to_ode_zero_noise,
        test_drug_control_reduces_effector_cells,
    ]
    for fn in tests:
        fn()
        print(f"PASSED: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
