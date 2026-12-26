# Autoimmune SDE Control

Computational modeling of autoimmune disease dynamics using stochastic differential equations (SDEs) and optimal control theory.

## Project Overview

This project investigates the tug-of-war between **Effector T-cells ($E$)**—which drive autoimmune attacks—and **Regulatory T-cells ($R$)**—which suppress inflammation. Using a tractable 2D bistable dynamical system, the project progresses from deterministic phase-plane analysis to stochastic flare modeling (Itô SDEs) and optimal pulsed drug dosing via Pontryagin’s Maximum Principle.

## Repository Structure

- `src/` — Source code and mathematical models
  - `model.py` — 2D deterministic ODE system (`scipy.integrate.solve_ivp`)
  - `phase_plane.py` — Nullclines, vector field, sample trajectories, and basins of attraction
  - `sde.py` — From-scratch Euler–Maruyama Itô SDE solver and Monte Carlo flare analysis
  - `optimal_control.py` — Forward-Backward Sweep Method and stochastic strategy comparison
- `notebooks/` — Data analysis and experiments
- `figures/` — Generated plots and visualizations
  - `bistability_demo.png` — Time-series demonstration of Remission vs. Flare equilibria ($u(t) = 0$)
  - `phase_plane.png` — Phase portrait with nullclines, vector field, trajectories, and shaded basins
  - `sde_flare_analysis.png` — Flare probability and Mean First-Passage Time (MFPT) vs. noise intensity ($\sigma$)
  - `optimal_control_comparison.png` — Optimal dosing profile and 500-run SDE cost comparison

## Methodology

### 1. Deterministic 2D ODE Model
The core system models Effector T-cells ($E$) and Regulatory T-cells ($R$):

$$\frac{dE}{dt} = \frac{r_E E^2}{K_E^2 + E^2} - \beta E R - d_E E - u(t)E$$

$$\frac{dR}{dt} = s_R + \alpha \frac{E}{K_R + E} - d_R R$$

The Hill-type auto-activation term creates **bistability** between a healthy low-$E$ equilibrium (**Remission**) and a high-$E$ equilibrium (**Autoimmune Flare**), separated by a saddle point (tipping point).

### 2. Phase Plane & Basin Analysis
With $u(t) = 0$, analytical nullclines ($dE/dt = 0$ and $dR/dt = 0$), a normalized quiver vector field, and trajectories from multiple initial conditions are plotted over a grid to map the basins of attraction for Remission vs. Flare.

### 3. Stochastic Extension (Itô SDE)
To capture random infections, stress, and cytokine fluctuations, the ODE is converted into an Itô SDE:

$$dE = f_E(E, R)\,dt + \left(\sigma_E E + \sigma_{\text{add}}\right) dW_t^{(1)}$$

$$dR = f_R(E, R)\,dt + \left(\sigma_R R + \sigma_{\text{add}}\right) dW_t^{(2)}$$

This is integrated using a custom **Euler–Maruyama** solver in NumPy (`dW = np.sqrt(dt) * np.random.randn()`) with non-negativity clamping. A tiny additive noise floor ($\sigma_{\text{add}}$) prevents trajectories from getting permanently trapped at $E = 0$.

### 4. Optimal Drug Dosing Control (Pontryagin’s Maximum Principle)
To balance inflammation damage against drug toxicity/cost over $[0, T]$, we minimize:

$$J(u) = \int_0^T \left( w_1 E(t)^2 + w_2 u(t)^2 \right) dt, \quad 0 \le u(t) \le u_{\max}$$

**Hamiltonian:**
$$
\begin{aligned}
H &= w_1 E^2 + w_2 u^2 \\
  &\quad + \lambda_E \left( \frac{r_E E^2}{K_E^2 + E^2} - \beta E R - d_E E - u E \right) \\
  &\quad + \lambda_R \left( s_R + \alpha \frac{E}{K_R + E} - d_R R \right)
\end{aligned}
$$

**Adjoint (Costate) Equations** ($\lambda_E(T) = 0, \; \lambda_R(T) = 0$):
$$
\begin{aligned}
\frac{d\lambda_E}{dt} &= -2 w_1 E - \lambda_E \left( \frac{2 r_E K_E^2 E}{(K_E^2 + E^2)^2} - \beta R - d_E - u \right) \\
                      &\quad - \lambda_R \left( \frac{\alpha K_R}{(K_R + E)^2} \right) \\
\frac{d\lambda_R}{dt} &= \lambda_E \beta E + \lambda_R d_R
\end{aligned}
$$

$$\frac{d\lambda_R}{dt} = \lambda_E \beta E + \lambda_R d_R$$

**Optimal Control Update:**
$$u^*(t) = \text{clip}\!\left(\frac{\lambda_E(t) E(t)}{2 w_2}, \; 0, \; u_{\max}\right)$$

The deterministic optimal policy $u^*(t)$ is computed via the **Forward-Backward Sweep Method** and benchmarked against **No Treatment ($u = 0$)** and **Constant Low-Dose Maintenance ($u = c$)** across 500 noisy SDE simulations.

## Results (Progress So Far)

- **Bistability Confirmed (`figures/bistability_demo.png`):** Under $u(t) = 0$, low initial $E$ decays to Remission ($E \approx 0, R \approx 0.4$) while high initial $E$ converges to a persistent Flare ($E \approx 2.25, R \approx 1.1$).
- **Phase Plane Mapped (`figures/phase_plane.png`):** Clearly separates the green Remission basin and red Flare basin with a saddle point near $(E, R) \approx (0.35, 0.65)$.
- **Stochastic Flares (`figures/sde_flare_analysis.png`):** 1,000-trial Monte Carlo sweeps over 365 days quantify both the probability of flare and the Mean First-Passage Time (MFPT) to $E > 1.0$ as functions of noise intensity $\sigma$.
- **Optimal Control (`figures/optimal_control_comparison.png`):** Implements the Forward-Backward Sweep Method and evaluates mean cost $J(u)$, total drug exposure, and flare rate across 500 noisy SDE runs *(add your final printed summary numbers here once run)*.

## Requirements

- Python 3.8+
- `numpy`
- `scipy`
- `matplotlib`

Install dependencies with:
```bash
pip install numpy scipy matplotlib
