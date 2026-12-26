# Non-Perturbative Dynamics of a Phase-Incoherent Gravitational Condensate

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Manuscript:** [Paper4_Nonlinear_Wind_Condensate.pdf](paper/Paper4_Nonlinear_Wind_Condensate.pdf) (7 pages, *Physical Review D* format)

---

## Overview

This repository contains the complete, self-contained numerical codebase, verified JSON data tables, vector/hybrid PDF figures, LaTeX manuscript, and automated verification suite for **Paper IV**, bridging smooth continuum gravitational field equations and discrete non-perturbative Schr\"odinger--Poisson spectral solvers across three regimes:

1. **Four-Stage 1D SSFM Continuum-Convergence Audit (`experiments/01_ssfm_continuum_convergence_audit.py`):**
   - Verifies mass conservation (`8.84e-13`), exact $\mathcal{O}(\Delta t^2)$ energy scaling (`4.000×` per step halving for both static and moving work–energy invariants), Nyquist aliasing (`1.67e-22`), box independence (`3.61e-7 kpc` shift from `4` to `8 Mpc`), and fine-grid convergence (`GCI_fine = 0.0043%`, `xi_max = 86.82 kpc` with `0.0074 kpc` drift).
   - Evaluates the full post-passage sloshing envelope (`t in [100, 150] Myr`), tightening the 1D envelope bound to `xi <= 30–40 kpc`.
2. **Live 2D Self-Gravitating Cluster Mergers & Mass-Ratio Dichotomy (`experiments/02_2d_self_gravitating_bullet_merger.py`, `experiments/03_2d_el_gordo_baby_bullet_dichotomy.py`):**
   - Couples 2D Strang-split evolution to exact 3D-projected midplane Newtonian gravity (`Phi_hat(k) = -(2*pi*G/k)*exp(-k*z_0)*Sigma_hat(k)`) with imaginary-time relaxed ground-state solitons and a `256² → 512²` convergence check.
   - Live self-gravity cuts the Bullet Cluster bound in half to **`xi <= 48–50 kpc`**.
   - Discovers a falsifiable **Mass-Ratio Dichotomy**: equal-mass mergers (Baby Bullet `1:1`, El Gordo `1.5:1` at first apocenter) remain locked to their BCGs (`1–5.4 kpc`) with a tiny `-2 kpc` trailing lag, whereas extreme-ratio high-velocity mergers (Bullet `10:1`) exhibit a **positive leading slingshot (`dx_lead = +4.1 to +62.8 kpc`, opposite in sign to SIDM drag)** plus `2–4` tidally nucleated quantum vortex–antivortex pairs.
3. **Expanding-Universe (FLRW) Non-Linear Collapse (`experiments/04_flrw_nonlinear_collapse_and_cores.py`):**
   - Evolves the exact comoving FLRW Schr\"odinger--Poisson equations from $z = 50$ to $z = 0$ in a $2\text{ Mpc}$ cosmic box (`256²`, `dM/M <= 3.0e-13`).
   - Raising $\xi$ from `0.05` to the Planck CMB ceiling `0.20 kpc` widens collapsed halo cores by **`2.29×`** (`11.2 → 25.6 kpc`, $r_c \propto \xi^{0.60}$) and suppresses small-scale subhalo peaks ($\delta > 20$) by **`72%`** (`65 → 18`), while leaving linear CMB/BAO modes ($k < 0.2\;h\,\mathrm{Mpc}^{-1}$) undisturbed.

## Quick Start

```bash
# Run the full 10-test automated verification suite
./scripts/run.sh --test

# Regenerate all 3 PDF figures from verified results/
./scripts/run.sh --figures

# Recompile the 7-page PRD PDF manuscript locally
./scripts/run.sh --paper

# Re-run all 4 experiments end-to-end
./scripts/run.sh --all
```

## License

MIT License — see [LICENSE](LICENSE).
