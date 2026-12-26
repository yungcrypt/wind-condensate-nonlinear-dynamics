# What Happens When Two Galaxy Clusters Made of a Quantum-Like Gravitational Condensate Collide?

In our latest preprint (*Non-Perturbative Dynamics of a Phase-Incoherent Gravitational Condensate*), we stopped relying on 1D toy approximations and ran **full 2D live self-gravitating Schr\"odinger--Poisson mergers** plus an **expanding-universe cosmic-web simulation ($z = 50 \to 0$)**.

Three genuinely unexpected predictions popped straight out of the math:

### 1. First, We Tried to Break Our Own Bullet Cluster Simulation
Skeptical referees always ask: *"Is your Bullet Cluster bound real physics, or just a pixel-size artifact?"*
So we ran a brutal 4-stage continuum-convergence audit:
- `8×` sharper grid (`31 kpc` down to `3.9 kpc`)
- `64×` smaller time steps (`4.000×` exact $\mathcal{O}(\Delta t^2)$ energy scaling)
- `2×` larger periodic box (`4 Mpc` to `8 Mpc` -> shift of `0.00000036 kpc`!)
- Grid Convergence Index: **`0.0043%`**, bound drift: **`0.0074 kpc`**

Verdict: **100% continuum physics, zero grid artifact.**

### 2. A Smoking-Gun JWST Sign Flip: The Mass-Ratio Dichotomy
When we turned on **live 2D self-gravity** across three iconic dissociative cluster mergers — **Baby Bullet (`1:1`)**, **El Gordo (`1.5:1`)**, and the **Bullet Cluster (`10:1`)** — something striking happened:
- In **equal-mass (`1:1`)** collisions, both condensate halos stay tightly locked to their galaxies (`3.6–5.4 kpc`, tiny `-2 kpc` trailing pull) with zero vortices.
- In **extreme-ratio (`10:1`)** high-speed collisions like the Bullet Cluster, live self-gravity halves the allowed healing length (`xi <= 48–50 kpc`), nucleates **`2–4` quantized vortex–antivortex pairs** in the tidal halo, and causes the condensate lensing peak to **LEAD ahead of the galaxies (`+4 to +63 kpc`)**!

Why does that matter? Because collisional **self-interacting dark matter (SIDM)** creates drag and **LAGS behind** the galaxies (`dx < 0`). A wave-like gravitational condensate predicts the **exact opposite sign (`dx > 0`)** in extreme-ratio bullets — a clean, falsifiable test for JWST weak-lensing maps.

### 3. The Cosmic Web at $z = 0$: Cored Solitons & 72% Fewer Subhalos
Finally, we evolved an expanding FLRW cosmic box from $z = 50$ to $z = 0$ at our **Planck CMB-locked scale (`xi = 0.20 kpc`)**. Without adding a single new parameter, the exact same equation:
- Widens collapsed dwarf-scale halo cores by **`2.29×`** (`11.2 → 25.6 kpc`, replacing sharp cusps with flat solitons), and
- Eliminates **`72%`** of small-scale subhalos (`65 → 18` peaks),
while leaving the CMB and BAO completely untouched.

Full 7-page PRD-formatted preprint + 100% reproducible open-source test suite linked below.
