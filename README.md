# Non-Perturbative Dynamics of a Phase-Incoherent Gravitational Condensate

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Manuscript:** [Paper4_Nonlinear_Wind_Condensate.pdf](paper/Paper4_Nonlinear_Wind_Condensate.pdf) (7 pages, *Physical Review D* format)

---

## Overview

This repository contains the complete, self-contained numerical codebase, verified JSON data tables, vector/hybrid PDF figures, LaTeX manuscript, and automated verification suite for **Paper IV**, bridging smooth continuum gravitational field equations and discrete non-perturbative Schr\"odinger--Poisson spectral solvers across three regimes:

1. **Four-Stage 1D SSFM Continuum-Convergence Audit (`experiments/01_ssfm_continuum_convergence_audit.py`):**
   - Verifies mass conservation (`8.84e-13`), exact $\mathcal{O}(\Delta t^2)$ energy scaling (`4.000×` per step halving for both static and moving work–energy invariants), Nyquist aliasing (`1.67e-22`), box independence (`3.61e-7 kpc` shift from `4` to `8 Mpc`), and fine-grid convergence (`GCI_fine = 0.0043%`, `xi_max = 86.82 kpc` with `0.0074 kpc` drift).
   - Evaluates the full post-passage sloshing envelope (`t in [100, 150] Myr`), tightening the 1D envelope bound to `xi <= 30–40 kpc`.
2. **Live 2D Planar Self-Gravitating Cluster Mergers & Mass-Ratio Dichotomy (`experiments/02_2d_self_gravitating_bullet_merger.py`, `experiments/03_2d_el_gordo_baby_bullet_dichotomy.py`):**
   - Couples 2D planar Strang-split evolution to exact 3D-projected midplane Newtonian gravity (`Phi_hat(k) = -(2*pi*G/k)*exp(-k*z_0)*Sigma_hat(k)`) with imaginary-time relaxed ground-state solitons and a `256² → 512²` convergence check.
   - Live self-gravity cuts the independent Bullet Cluster upper bound in half to **`xi <= 48–50 kpc`**.
   - Discovers a **Mass-Ratio Dichotomy** at macroscopic `xi in [40, 80] kpc`: equal-mass mergers (Baby Bullet `1:1`, El Gordo `1.5:1` at first apocenter) remain locked to their BCGs (`1–5.4 kpc`) with a tiny `-2 kpc` trailing lag, whereas extreme-ratio high-velocity mergers (Bullet `10:1`) exhibit a **positive leading slingshot (`dx_lead = +4.1 to +62.8 kpc`, opposite in sign to SIDM drag)** plus `2–4` tidally nucleated quantum vortex–antivortex pairs. *(Explicitly flagged: both Planck CMB `xi <= 0.21–0.30 kpc` and Lyman-α exclude these macroscopic merger offsets for `f_cond = 1`.)*
3. **2D Planar Expanding-Universe (FLRW) Non-Linear Collapse (`experiments/04_flrw_nonlinear_collapse_and_cores.py`):**
   - Evolves the exact 2D planar comoving FLRW Schr\"odinger--Poisson equations from $z = 50$ to $z = 0$ in a $2\text{ Mpc}$ cosmic box (`256²`, `dM/M <= 3.0e-13`).
   - Raising $\xi$ from `0.05` to the Planck CMB-only benchmark `0.20 kpc` ($m_{\rm eff} = 2.89\times 10^{-23}\;\mathrm{eV}$) widens collapsed halo cores by **`2.29×`** (`11.2 → 25.6 kpc`, $r_c \propto \xi^{0.60}$) and suppresses small-scale subhalo peaks ($\delta > 20$) by **`72%`** (`65 → 18`).
   - **Lyman-$\alpha$ Scope Disclosure:** Because published Lyman-$\alpha$ forest bounds ($m_{\rm eff} > 2\times 10^{-20}\;\mathrm{eV} \iff \xi < 2.9\times 10^{-4}\;\mathrm{kpc}$, Rogers & Peiris 2021; Iršič et al. 2017) exclude the entire `0.05–80 kpc` wave window for $100\%$ dark matter ($f_{\rm cond} = 1$), the FLRW core phenomenology applies physically only to a **subdominant** ultralight fraction ($f_{\rm cond} \lesssim 0.15\text{--}0.20$), while a $100\%$ *Wind* dark-matter sector must occupy the heavy collisionless multi-stream Wigner–Vlasov regime ($m_\chi \gg 10^{-19}\;\mathrm{eV}$).

## Quick Start

```bash
# Run the full 11-test automated verification suite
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
