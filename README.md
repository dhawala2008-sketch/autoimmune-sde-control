# Autoimmune SDE Control

**Optimal Control of Stochastic Flare Dynamics in Autoimmune Disease**

![Optimal Control Comparison](figures/optimal_control_comparison.png)

## TL;DR

This project models the balance between immune-attacking Effector T-cells ($T_{\text{eff}}$) and immune-calming Regulatory T-cells ($T_{\text{reg}}$). Because the system is **bistable** (it tends to lock into either a healthy state or a chronic inflammation state), we represent it using 2D **Itô stochastic differential equations**—math that tracks how both cell types change over time while accounting for biological randomness.

To find the best treatment, we use **Pontryagin’s Maximum Principle** (an optimization method for finding the best control over time) solved via the Forward-Backward Sweep Method. This gives us an optimal **pulsed dosing schedule**, $u^*(t)$, that delivers the drug in strategic bursts rather than all at once, balancing tissue inflammation against drug side effects. Across 500 randomized (Monte Carlo) simulations, this pulsed strategy outperforms both doing nothing and giving a constant low dose—cutting the overall penalty cost $J$ by **79.2%** (compared to no treatment) while using **30.3%** less total drug than constant dosing.

---

## Biological Motivation

Autoimmune diseases such as Systemic Lupus Erythematosus (SLE), Multiple Sclerosis (MS), and Rheumatoid Arthritis (RA) are driven by a breakdown in immune tolerance—specifically, an imbalance between **Effector T-cells** ($E$), which attack host tissue, and **Regulatory T-cells** ($R$), which actively suppress that response.

Clinically, patients often experience alternating periods of **remission** and sudden **flares**. In dynamical systems terms, this reflects **bistability**: a healthy low $E$ equilibrium and a self-sustaining high $E$ equilibrium separated by a tipping point (saddle point). Random biological perturbations—such as viral infections, stress, or cytokine noise—can stochastically kick a patient’s immune state across this separatrix into a flare, even without any deterministic change in baseline health.

---

## Mathematical Formulation

### 1. Deterministic 2D ODE Model
We model the normalized populations of Effector T-cells ($E$) and Regulatory T-cells ($R$) under immunosuppressive control $u(t)$:

$$
\frac{dE}{dt} = \frac{r_E E^2}{K_E^2 + E^2} - \beta E R - d_E E - u(t)E
$$

$$
\frac{dR}{dt} = s_R + \alpha \frac{E}{K_R + E} - d_R R
$$

The Hill-type auto-activation term drives positive feedback in $E$, creating bistability between Remission and Flare.

### 2. Stochastic Extension (Itô SDE)
To capture random environmental and immune fluctuations, the deterministic drift is coupled with multiplicative noise and a small additive floor ($\sigma_{\text{add}}$) that prevents permanent trapping at $E = 0$:

```math
dE = f_E(E, R)\,dt + \left(\sigma_E E + \sigma_{\text{add}}\right) dW_t^{(1)}
```

```math
dR = f_R(E, R)\,dt + \left(\sigma_R R + \sigma_{\text{add}}\right) dW_t^{(2)}
```

Integrated from scratch in NumPy using the **Euler–Maruyama** scheme with non-negativity clamping.

### 3. Optimal Drug Dosing Control (Pontryagin’s Maximum Principle)
Over treatment horizon $[0, T]$, we minimize a quadratic cost functional balancing tissue damage ($E^2$) against drug toxicity/cost ($u^2$):

```math
J(u) = \int_0^T \left( w_1 E(t)^2 + w_2 u(t)^2 \right) dt, \quad 0 \le u(t) \le u_{\max}
```

**Hamiltonian:**

```math
\begin{aligned}
H &= w_1 E^2 + w_2 u^2 \\
  &\quad + \lambda_E \left( \frac{r_E E^2}{K_E^2 + E^2} - \beta E R - d_E E - u E \right) \\
  &\quad + \lambda_R \left( s_R + \alpha \frac{E}{K_R + E} - d_R R \right)
\end{aligned}
```

**Adjoint (Costate) Equations** with transversality conditions $\lambda_E(T) = 0$ and $\lambda_R(T) = 0$:

```math
\begin{aligned}
\frac{d\lambda_E}{dt} &= -2 w_1 E - \lambda_E \left( \frac{2 r_E K_E^2 E}{(K_E^2 + E^2)^2} - \beta R - d_E - u \right) - \lambda_R \left( \frac{\alpha K_R}{(K_R + E)^2} \right) \\
\frac{d\lambda_R}{dt} &= \lambda_E \beta E + \lambda_R d_R
\end{aligned}
```

**Optimality Condition** ($\partial H / \partial u = 0$):

```math
u^*(t) = \text{clip}\!\left(\frac{\lambda_E(t) E(t)}{2 w_2}, \; 0, \; u_{\max}\right)
```

Solved numerically via the **Forward-Backward Sweep Method** with convex control relaxation.

---

## Key Quantitative Findings

> **Headline Result:** Optimal pulsed control $u^*(t)$ reduces mean total cost $J$ by **79.2%** compared to no treatment (and **39.8%** vs. constant low-dose maintenance) while lowering total drug exposure by **30.3%** relative to constant dosing across 500 noisy SDE simulations. <em>(Note: Flare incidence is 100.0% under all policies because simulations begin in an active flare state E_0 = 1.5 > 1.0, triggering the threshold at t = 0.)</em>

| Strategy | Mean Cost $J(u)$ | Total Drug Exposure | Flare Rate (%) |
| :--- | :---: | :---: | :---: |
| No Treatment ($u = 0$) | 204.07 ± 37.23 | 0.00 | 100.0% |
| Constant Low-Dose ($u = 0.25$) | 70.39 ± 35.28 | 10.00 | 100.0% |
| **Optimal Control** ($`u^*(t)`$) | **42.40 ± 55.41** | **6.97** | **100.0%** |

- **Bistability & Basins (`figures/phase_plane.png`):** Separates the Remission and Flare basins of attraction with a saddle point near $(E, R) \approx (0.35, 0.65)$.
- **Stochastic Escape (`figures/sde_flare_analysis.png`):** 1,000-trial Monte Carlo sweeps over 365 days quantify flare probability and Mean First-Passage Time (MFPT) to $E > 1.0$ across noise intensities $\sigma$.
- **Treg Sensitivity (`figures/sensitivity_beta.png`):** Varying Treg suppression $\beta$ by ±20% directly expands or shrinks the Remission basin, illustrating how defective $T_{\text{reg}}$ function predisposes patients to relapse.

---

## Limitations

To remain scientifically honest, this 2D framework intentionally abstracts away several key aspects of real immunology and pharmacology:

- **Spatial structure:** Assumes a well-mixed compartment, omitting lymph node trafficking, tissue-specific microenvironments, and immune cell migration.
- **Cellular & cytokine complexity:** Collapses dozens of interacting immune subsets (e.g., B-cells, Th17, macrophages) and cytokine signaling cascades (IL-2, IL-6, TNF-α, IFN-γ) into two effective populations.
- **PK/PD dynamics:** Treats drug dosing $u(t)$ as instantaneous suppression, ignoring pharmacokinetic absorption/clearance half-lives, pharmacodynamic receptor binding delays, and cumulative toxicity thresholds.
- **Open-loop control:** The optimal profile $u^*(t)$ is computed on the deterministic ODE; a real-world clinical controller would use **closed-loop feedback** (e.g., Stochastic MPC / HJB equation) responding to observed biomarkers in real time.

---

## Verification & Repository Structure

- `src/model.py` — 2D deterministic ODE system (`scipy.integrate.solve_ivp`)
- `src/phase_plane.py` — Nullclines, vector field, trajectories, and basins of attraction
- `src/sde.py` — From-scratch Euler–Maruyama Itô SDE solver & Monte Carlo analysis
- `src/optimal_control.py` — Forward-Backward Sweep Method & 500-run SDE benchmark
- `src/sensitivity.py` — ±20% Treg suppression ($\beta$) basin sensitivity analysis
- `src/test_models.py` — `pytest` suite verifying non-negativity (ODE & SDE), Euler–Maruyama convergence to the ODE at $\sigma = 0$, and drug efficacy
- `figures/` — All generated publication-style figures

## How to Run

```bash
pip install numpy scipy matplotlib
