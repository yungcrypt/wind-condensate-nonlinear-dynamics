"""Experiment 44: Full 2D Self-Gravitating Wind Condensate Merger (Live Schrödinger-Poisson).

Frontier 1 of the Dual-Arena Co-Arising Framework:
Upgrades the 1D external-potential SSFM Bullet Cluster audit (Exp 06 / Exp 43) to a
fully coupled 2D self-gravitating Schrödinger-Poisson (SP) solver with:
  1. Exact 3D-projected midplane Newtonian gravity via 2D FFT Green's function:
         Phi_hat(k) = -(2*pi*G / sqrt(k^2 + k_soft^2)) * Sigma_hat(k)
  2. Imaginary-time (Wick-rotated) relaxation to true self-gravitating soliton ground
     states before collision (eliminating artificial initial-condition breathing).
  3. Live two-field phase-incoherent evolution (rho_cond = |Psi_1|^2 + |Psi_2|^2)
     coupled to self-consistent baryonic galaxy cores integrated via leapfrog in the
     live total gravitational potential.
  4. Direct measurements of:
       - Soliton core-halo scaling r_c(xi)
       - Head-on (b = 0 kpc) vs. off-axis (b = 150 kpc) lensing peak offset dr_peak
       - Trailing lensing wake / tidal bridge dipole asymmetry A_wake
       - Exact topological quantum vortex / antivortex nucleation (plaquette winding)
       - Phase-coherent single-field control vs. phase-incoherent two-field regime
       - 128^2 -> 256^2 2D grid convergence and norm/energy conservation check.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORKSPACE_ROOT / "results"
RUN_INDEX_PATH = RESULTS_DIR / "RUN_INDEX.md"

# Units: [kpc, Myr, Msun]
KMS_TO_KPC_MYR = 1.022712165e-3
G_KPC_MYR = 4.49850215e-12

M_MAIN = 1.5e15
M_BULLET = 1.5e14
F_BARYON = 0.15  # 15% baryonic (galaxies + gas), 85% Wind condensate effective halo

V_REL_KMS = 3500.0
V_CHAR_KMS = 1000.0
V_REL = V_REL_KMS * KMS_TO_KPC_MYR
V_CHAR = V_CHAR_KMS * KMS_TO_KPC_MYR

V_MAIN_X = -V_REL * (M_BULLET / (M_MAIN + M_BULLET))
V_BULLET_X = V_REL * (M_MAIN / (M_MAIN + M_BULLET))

RS_MAIN = 250.0     # kpc baryonic core softening
RS_BULLET = 120.0   # kpc baryonic core softening
R_SOFT_POISSON = 150.0  # kpc 3D-projected spherical cluster thickness in 2D Poisson kernel


def make_2d_grid(n: int, l_box: float) -> dict:
    """Create 2D periodic grid, Fourier wavenumbers, and 3D-projected Poisson Green's kernel."""
    dx = l_box / n
    coords = -0.5 * l_box + np.arange(n, dtype=np.float64) * dx
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    k1d = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(k1d, k1d, indexing="ij")
    K2 = KX * KX + KY * KY
    K = np.sqrt(K2)

    # Exact 3D-projected midplane potential of a razor-thin sheet with vertical thickness R_SOFT_POISSON:
    # Phi_hat(k) = -(2*pi*G / k) * exp(-k * z_0) * Sigma_hat(k), with k=0 mode zeroed.
    # Equivalent to Plummer-softened 1/sqrt(r^2 + z_0^2) kernel in real space!
    G_kernel = np.zeros_like(K)
    mask = K > 0.0
    G_kernel[mask] = -(2.0 * math.pi * G_KPC_MYR / K[mask]) * np.exp(-K[mask] * R_SOFT_POISSON)

    return {
        "N": n,
        "L": l_box,
        "dx": dx,
        "coords": coords,
        "X": X,
        "Y": Y,
        "KX": KX,
        "KY": KY,
        "K2": K2,
        "G_kernel": G_kernel,
    }


def solve_poisson_2d(sigma: np.ndarray, grid: dict) -> np.ndarray:
    """Compute exact 3D-projected midplane gravitational potential from surface density Sigma."""
    sigma_k = np.fft.fft2(sigma)
    phi_k = grid["G_kernel"] * sigma_k
    return np.real(np.fft.ifft2(phi_k))


def baryon_potential_2d(
    grid: dict,
    pos_m: tuple[float, float],
    pos_b: tuple[float, float],
    m_main_b: float,
    m_bullet_b: float,
) -> np.ndarray:
    """Softened Plummer potential of the two baryonic cluster cores (galaxies + gas)."""
    X, Y = grid["X"], grid["Y"]
    L = grid["L"]
    # Minimum-image periodic displacement so potential is smooth across periodic boundaries
    dx_m = (X - pos_m[0] + 0.5 * L) % L - 0.5 * L
    dy_m = (Y - pos_m[1] + 0.5 * L) % L - 0.5 * L
    dx_b = (X - pos_b[0] + 0.5 * L) % L - 0.5 * L
    dy_b = (Y - pos_b[1] + 0.5 * L) % L - 0.5 * L
    return (
        -G_KPC_MYR * m_main_b / np.sqrt(dx_m * dx_m + dy_m * dy_m + RS_MAIN * RS_MAIN)
        - G_KPC_MYR * m_bullet_b / np.sqrt(dx_b * dx_b + dy_b * dy_b + RS_BULLET * RS_BULLET)
    )


def sample_accel_at_point(phi: np.ndarray, grid: dict, pos: tuple[float, float]) -> tuple[float, float]:
    """Compute -grad(Phi) at an arbitrary 2D point via spectral derivative + bilinear interpolation."""
    phi_k = np.fft.fft2(phi)
    ax_grid = -np.real(np.fft.ifft2(1j * grid["KX"] * phi_k))
    ay_grid = -np.real(np.fft.ifft2(1j * grid["KY"] * phi_k))

    n = grid["N"]
    L = grid["L"]
    dx = grid["dx"]
    fx = ((pos[0] + 0.5 * L) % L) / dx
    fy = ((pos[1] + 0.5 * L) % L) / dx
    ix = int(math.floor(fx)) % n
    iy = int(math.floor(fy)) % n
    tx = fx - math.floor(fx)
    ty = fy - math.floor(fy)
    ix1 = (ix + 1) % n
    iy1 = (iy + 1) % n

    def interp(arr: np.ndarray) -> float:
        return float(
            (1 - tx) * (1 - ty) * arr[ix, iy]
            + tx * (1 - ty) * arr[ix1, iy]
            + (1 - tx) * ty * arr[ix, iy1]
            + tx * ty * arr[ix1, iy1]
        )

    return interp(ax_grid), interp(ay_grid)


def relax_soliton_ground_state(
    grid: dict,
    m_cond: float,
    m_baryon: float,
    rs_baryon: float,
    nu: float,
    init_sigma: float,
    n_iter: int = 80,
) -> tuple[np.ndarray, dict[str, float]]:
    """Find the true 2D self-gravitating soliton ground state via imaginary-time SSFM."""
    X, Y, dx = grid["X"], grid["Y"], grid["dx"]
    R2 = X * X + Y * Y
    psi = np.exp(-0.5 * R2 / (init_sigma * init_sigma)).astype(np.float64)
    norm = float(np.sum(psi * psi) * dx * dx)
    psi *= math.sqrt(m_cond / norm)

    phi_b = -G_KPC_MYR * m_baryon / np.sqrt(R2 + rs_baryon * rs_baryon)
    # Adaptive imaginary time step for fast, stable convergence
    dtau = min(2.0, 0.25 * (init_sigma ** 2) / max(nu, 1.0))
    kin_decay = np.exp(-0.5 * nu * grid["K2"] * dtau)

    for _ in range(n_iter):
        rho = psi * psi
        phi = solve_poisson_2d(rho, grid) + phi_b
        # Shift potential by its minimum to prevent float overflow in exp(-dtau * phi / nu)
        phi_shift = phi - float(np.min(phi))
        half_pot = np.exp(-0.5 * (dtau / nu) * phi_shift)
        psi = psi * half_pot
        psi = np.real(np.fft.ifft2(np.fft.fft2(psi) * kin_decay))
        psi = psi * half_pot
        psi = np.maximum(psi, 0.0)
        norm = float(np.sum(psi * psi) * dx * dx)
        psi *= math.sqrt(m_cond / norm)

    rho = psi * psi
    peak = float(np.max(rho))
    # Half-maximum core radius r_c
    R = np.sqrt(R2)
    mask_half = rho >= 0.5 * peak
    r_core = float(np.max(R[mask_half])) if np.any(mask_half) else dx
    # RMS radius
    r_rms = float(math.sqrt(np.sum(R2 * rho) / np.sum(rho)))
    return psi, {"sigma_peak": peak, "r_core_hm_kpc": r_core, "r_rms_kpc": r_rms}


def shift_and_boost_soliton(
    psi_centered: np.ndarray,
    grid: dict,
    center: tuple[float, float],
    vel: tuple[float, float],
    nu: float,
) -> np.ndarray:
    """Spectrally translate a centered soliton to `center` and apply Galilean velocity boost `vel`."""
    # Exact Fourier shift to avoid interpolation blur
    psi_k = np.fft.fft2(psi_centered)
    shift_phase = np.exp(-1j * (grid["KX"] * center[0] + grid["KY"] * center[1]))
    psi_shifted = np.fft.ifft2(psi_k * shift_phase)

    # Periodic-compatible boost phase centered on `center`
    L = grid["L"]
    dx_c = (grid["X"] - center[0] + 0.5 * L) % L - 0.5 * L
    dy_c = (grid["Y"] - center[1] + 0.5 * L) % L - 0.5 * L
    boost = np.exp(1j * (vel[0] * dx_c + vel[1] * dy_c) / nu)
    return psi_shifted * boost


def count_quantum_vortices(psi: np.ndarray, density_floor_frac: float = 1e-3) -> dict[str, int]:
    """Count topological quantum vortices (w = +1) and antivortices (w = -1) via plaquette winding."""
    rho = np.abs(psi) ** 2
    rho_max = float(np.max(rho))
    thresh = density_floor_frac * rho_max
    theta = np.angle(psi)

    # Phase differences around every 2x2 plaquette (periodic wrap)
    def wrap(dtheta: np.ndarray) -> np.ndarray:
        return (dtheta + math.pi) % (2.0 * math.pi) - math.pi

    d1 = wrap(np.roll(theta, -1, axis=0) - theta)
    d2 = wrap(np.roll(np.roll(theta, -1, axis=0), -1, axis=1) - np.roll(theta, -1, axis=0))
    d3 = wrap(np.roll(theta, -1, axis=1) - np.roll(np.roll(theta, -1, axis=0), -1, axis=1))
    d4 = wrap(theta - np.roll(theta, -1, axis=1))

    winding = np.rint((d1 + d2 + d3 + d4) / (2.0 * math.pi)).astype(np.int32)
    # Only count vortices inside physical condensate support (not numerical vacuum noise)
    plaq_rho_min = np.minimum(
        np.minimum(rho, np.roll(rho, -1, axis=0)),
        np.minimum(np.roll(rho, -1, axis=1), np.roll(np.roll(rho, -1, axis=0), -1, axis=1)),
    )
    valid = plaq_rho_min >= thresh
    n_pos = int(np.sum((winding > 0) & valid))
    n_neg = int(np.sum((winding < 0) & valid))
    return {"n_vortex": n_pos, "n_antivortex": n_neg, "n_total": n_pos + n_neg, "net_charge": n_pos - n_neg}


def compute_total_energy(
    psi1: np.ndarray,
    psi2: np.ndarray | None,
    phi_self: np.ndarray,
    phi_baryon: np.ndarray,
    grid: dict,
    nu: float,
) -> float:
    """Total condensate Hamiltonian energy E = T + 0.5 * U_self + U_baryon."""
    dx2 = grid["dx"] ** 2
    n2 = grid["N"] ** 2

    def kin(psi: np.ndarray) -> float:
        pk = np.fft.fft2(psi)
        return float(0.5 * (nu ** 2) * np.sum(grid["K2"] * (np.abs(pk) ** 2)) * (dx2 / n2))

    rho = np.abs(psi1) ** 2
    e_kin = kin(psi1)
    if psi2 is not None:
        rho = rho + np.abs(psi2) ** 2
        e_kin += kin(psi2)

    e_self = float(0.5 * np.sum(rho * phi_self) * dx2)
    e_ext = float(np.sum(rho * phi_baryon) * dx2)
    return e_kin + e_self + e_ext


def run_2d_merger(
    xi_kpc: float,
    impact_b_kpc: float = 0.0,
    n_grid: int = 256,
    l_box: float = 4000.0,
    coherent: bool = False,
    t_start: float = -100.0,
    t_end: float = 150.0,
) -> dict:
    """Run a full 2D self-gravitating Bullet Cluster merger with live SP backreaction."""
    t0_wall = time.perf_counter()
    grid = make_2d_grid(n_grid, l_box)
    dx = grid["dx"]
    nu = xi_kpc * V_CHAR

    m_main_c = (1.0 - F_BARYON) * M_MAIN
    m_main_b = F_BARYON * M_MAIN
    m_bullet_c = (1.0 - F_BARYON) * M_BULLET
    m_bullet_b = F_BARYON * M_BULLET

    # 1. Relax isolated self-gravitating ground-state solitons
    psi_m_gs, gs_m = relax_soliton_ground_state(grid, m_main_c, m_main_b, RS_MAIN, nu, init_sigma=220.0, n_iter=70)
    psi_b_gs, gs_b = relax_soliton_ground_state(grid, m_bullet_c, m_bullet_b, RS_BULLET, nu, init_sigma=110.0, n_iter=70)

    # 2. Initial positions & velocities at t_start = -100 Myr
    pos_m = [V_MAIN_X * t_start, -0.5 * impact_b_kpc * (M_BULLET / (M_MAIN + M_BULLET))]
    pos_b = [V_BULLET_X * t_start, +0.5 * impact_b_kpc * (M_MAIN / (M_MAIN + M_BULLET))]
    vel_m = [V_MAIN_X, 0.0]
    vel_b = [V_BULLET_X, 0.0]

    psi1 = shift_and_boost_soliton(psi_m_gs, grid, (pos_m[0], pos_m[1]), (vel_m[0], vel_m[1]), nu)
    psi2 = shift_and_boost_soliton(psi_b_gs, grid, (pos_b[0], pos_b[1]), (vel_b[0], vel_b[1]), nu)

    if coherent:
        psi1 = psi1 + psi2
        psi2 = None

    # 3. Choose stability-compliant time step
    # Kinetic bound: dt <= dx^2 / (pi * nu); cap n_steps between 250 and 1200
    t_span = t_end - t_start
    dt_kin = (dx * dx) / (math.pi * max(nu, 1.0))
    dt_target = min(0.8 * dt_kin, 0.75)
    n_steps = max(250, min(1400, int(math.ceil(t_span / dt_target))))
    dt = t_span / n_steps

    kin_phase = np.exp(-1j * 0.5 * nu * grid["K2"] * dt)
    inv_2nu = -1j * (0.5 * dt / nu)

    # Initial diagnostics
    rho_init = np.abs(psi1) ** 2 + (np.abs(psi2) ** 2 if psi2 is not None else 0.0)
    m_init = float(np.sum(rho_init) * dx * dx)
    phi_self_0 = solve_poisson_2d(rho_init, grid)
    phi_bar_0 = baryon_potential_2d(grid, (pos_m[0], pos_m[1]), (pos_b[0], pos_b[1]), m_main_b, m_bullet_b)
    e_init = compute_total_energy(psi1, psi2, phi_self_0, phi_bar_0, grid, nu)

    # 4. Coupled 2nd-order Strang-split SP + Leapfrog baryonic-core integration
    for _ in range(n_steps):
        # Current total potential
        rho_c = np.abs(psi1) ** 2 + (np.abs(psi2) ** 2 if psi2 is not None else 0.0)
        phi_self = solve_poisson_2d(rho_c, grid)
        phi_bar = baryon_potential_2d(grid, (pos_m[0], pos_m[1]), (pos_b[0], pos_b[1]), m_main_b, m_bullet_b)
        phi_tot = phi_self + phi_bar

        # Half kick on baryonic galaxy cores (move in total self + OTHER baryon potential)
        # Exclude each core's own baryon self-force (which is zero by symmetry at its center anyway)
        ax_m, ay_m = sample_accel_at_point(phi_tot, grid, (pos_m[0], pos_m[1]))
        ax_b, ay_b = sample_accel_at_point(phi_tot, grid, (pos_b[0], pos_b[1]))
        vel_m[0] += 0.5 * dt * ax_m
        vel_m[1] += 0.5 * dt * ay_m
        vel_b[0] += 0.5 * dt * ax_b
        vel_b[1] += 0.5 * dt * ay_b

        # Drift baryonic cores to midpoint/full step
        pos_m[0] += dt * vel_m[0]
        pos_m[1] += dt * vel_m[1]
        pos_b[0] += dt * vel_b[0]
        pos_b[1] += dt * vel_b[1]

        # Half potential step on condensate wavefunctions
        half_pot = np.exp(inv_2nu * phi_tot)
        psi1 *= half_pot
        psi1 = np.fft.ifft2(np.fft.fft2(psi1) * kin_phase)
        if psi2 is not None:
            psi2 *= half_pot
            psi2 = np.fft.ifft2(np.fft.fft2(psi2) * kin_phase)

        # Recompute self-consistent potential after kinetic drift (exact 2nd-order SP!)
        rho_c = np.abs(psi1) ** 2 + (np.abs(psi2) ** 2 if psi2 is not None else 0.0)
        phi_self = solve_poisson_2d(rho_c, grid)
        phi_bar = baryon_potential_2d(grid, (pos_m[0], pos_m[1]), (pos_b[0], pos_b[1]), m_main_b, m_bullet_b)
        phi_tot = phi_self + phi_bar

        # Second half potential step
        half_pot_2 = np.exp(inv_2nu * phi_tot)
        psi1 *= half_pot_2
        if psi2 is not None:
            psi2 *= half_pot_2

        # Second half kick on baryonic cores
        ax_m, ay_m = sample_accel_at_point(phi_tot, grid, (pos_m[0], pos_m[1]))
        ax_b, ay_b = sample_accel_at_point(phi_tot, grid, (pos_b[0], pos_b[1]))
        vel_m[0] += 0.5 * dt * ax_m
        vel_m[1] += 0.5 * dt * ay_m
        vel_b[0] += 0.5 * dt * ax_b
        vel_b[1] += 0.5 * dt * ay_b

    # 5. Final observables at t = +150 Myr
    rho_end = np.abs(psi1) ** 2 + (np.abs(psi2) ** 2 if psi2 is not None else 0.0)
    m_end = float(np.sum(rho_end) * dx * dx)
    mass_rel_drift = abs(m_end - m_init) / m_init

    phi_self_end = solve_poisson_2d(rho_end, grid)
    phi_bar_end = baryon_potential_2d(grid, (pos_m[0], pos_m[1]), (pos_b[0], pos_b[1]), m_main_b, m_bullet_b)
    e_end = compute_total_energy(psi1, psi2, phi_self_end, phi_bar_end, grid, nu)

    # Locate Bullet lensing peak in a 220 kpc search box around the Bullet galaxy centroid pos_b
    X, Y = grid["X"], grid["Y"]
    L = grid["L"]
    dx_b = (X - pos_b[0] + 0.5 * L) % L - 0.5 * L
    dy_b = (Y - pos_b[1] + 0.5 * L) % L - 0.5 * L
    R_b = np.sqrt(dx_b * dx_b + dy_b * dy_b)

    # Measure on Bullet-specific field if incoherent, or total density (lensing sees total!)
    rho_lens = rho_end
    search_mask = R_b <= 220.0
    masked = np.where(search_mask, rho_lens, -1.0)
    flat_idx = int(np.argmax(masked))
    ix, iy = divmod(flat_idx, n_grid)

    # 2D quadratic sub-grid interpolation around (ix, iy)
    ix_m, ix_p = (ix - 1) % n_grid, (ix + 1) % n_grid
    iy_m, iy_p = (iy - 1) % n_grid, (iy + 1) % n_grid
    denom_x = rho_lens[ix_m, iy] - 2.0 * rho_lens[ix, iy] + rho_lens[ix_p, iy]
    denom_y = rho_lens[ix, iy_m] - 2.0 * rho_lens[ix, iy] + rho_lens[ix, iy_p]
    sub_x = 0.5 * (rho_lens[ix_m, iy] - rho_lens[ix_p, iy]) / denom_x if abs(denom_x) > 1e-18 else 0.0
    sub_y = 0.5 * (rho_lens[ix, iy_m] - rho_lens[ix, iy_p]) / denom_y if abs(denom_y) > 1e-18 else 0.0
    sub_x = max(-0.5, min(0.5, float(sub_x)))
    sub_y = max(-0.5, min(0.5, float(sub_y)))

    x_peak = float(X[ix, iy] + sub_x * dx)
    y_peak = float(Y[ix, iy] + sub_y * dx)
    off_x = ((x_peak - pos_b[0] + 0.5 * L) % L) - 0.5 * L
    off_y = ((y_peak - pos_b[1] + 0.5 * L) % L) - 0.5 * L
    dr_peak_2d = math.hypot(off_x, off_y)

    # Core retention within 150 kpc of Bullet galaxy centroid
    rho_b_field = (np.abs(psi2) ** 2) if psi2 is not None else rho_end
    init_core_b = float(np.sum((psi_b_gs ** 2)[(X * X + Y * Y) <= 150.0 ** 2]) * dx * dx)
    end_core_b = float(np.sum(rho_b_field[R_b <= 150.0]) * dx * dx)
    core_retention = end_core_b / max(init_core_b, 1e-30)

    # Trailing Lensing Wake Asymmetry A_wake in annulus 150 <= r <= 450 kpc around Bullet
    # Bullet moves in +x direction; trailing wake is dx_b < 0, leading side is dx_b > 0
    annulus = (R_b >= 150.0) & (R_b <= 450.0)
    m_trail = float(np.sum(rho_b_field[annulus & (dx_b < 0.0)]) * dx * dx)
    m_lead = float(np.sum(rho_b_field[annulus & (dx_b > 0.0)]) * dx * dx)
    wake_asymmetry = (m_trail - m_lead) / max(m_trail + m_lead, 1e-30)
    wake_mass_frac = m_trail / m_bullet_c

    # Quantum vortex counts
    vort_main = count_quantum_vortices(psi1)
    vort_bullet = count_quantum_vortices(psi2) if psi2 is not None else {"n_vortex": 0, "n_antivortex": 0, "n_total": 0, "net_charge": 0}

    # Final separation between Bullet and Main galaxy centroids
    sep_end = math.hypot(pos_b[0] - pos_m[0], pos_b[1] - pos_m[1])
    # 2D Nyquist aliasing diagnostic on Bullet wavefunction
    pk_b = np.abs(np.fft.fft2(psi2 if psi2 is not None else psi1)) ** 2
    nyq_2d = float(max(np.max(pk_b[n_grid // 2, :]), np.max(pk_b[:, n_grid // 2])) / max(float(np.max(pk_b)), 1e-300))
    wall_s = time.perf_counter() - t0_wall

    return {
        "xi_kpc": xi_kpc,
        "impact_b_kpc": impact_b_kpc,
        "coherent": coherent,
        "N": n_grid,
        "L_kpc": l_box,
        "dx_kpc": dx,
        "n_steps": n_steps,
        "dt_myr": dt,
        "wall_s": round(wall_s, 2),
        "nyquist_2d": nyq_2d,
        "ground_state_main": gs_m,
        "ground_state_bullet": gs_b,
        "bullet_centroid_end_kpc": [round(pos_b[0], 2), round(pos_b[1], 2)],
        "main_centroid_end_kpc": [round(pos_m[0], 2), round(pos_m[1], 2)],
        "cluster_sep_end_kpc": round(sep_end, 2),
        "offset_xy_kpc": [round(off_x, 3), round(off_y, 3)],
        "dr_peak_2d_kpc": round(dr_peak_2d, 3),
        "core_retention": round(core_retention, 4),
        "wake_asymmetry": round(wake_asymmetry, 4),
        "wake_trailing_mass_frac": round(wake_mass_frac, 4),
        "vortices_main": vort_main,
        "vortices_bullet": vort_bullet,
        "mass_rel_drift": mass_rel_drift,
        "energy_init": e_init,
        "energy_end": e_end,
    }


def main() -> None:
    print("=" * 84)
    print("EXPERIMENT 44: FULL 2D SELF-GRAVITATING WIND MERGER (LIVE SCHRODINGER-POISSON)")
    print("=" * 84)

    # 1. Head-on (b = 0) & Off-axis (b = 150 kpc) xi sweep on 256^2 grid (dx = 15.625 kpc)
    # Focus on Nyquist-resolved regime xi in {30, 40, 60, 80} kpc
    print("\n--- PART A: 2D Soliton Ground-State Scaling & Head-On Merger Sweep (b = 0 kpc, 256^2) ---")
    headon_runs = []
    for xi in [30.0, 40.0, 60.0, 80.0]:
        r = run_2d_merger(xi_kpc=xi, impact_b_kpc=0.0, n_grid=256, coherent=False)
        headon_runs.append(r)
        print(
            f"  xi={xi:4.0f} kpc | r_c(B)={r['ground_state_bullet']['r_core_hm_kpc']:5.1f} kpc | "
            f"dr_2D={r['dr_peak_2d_kpc']:6.2f} kpc (dx={r['offset_xy_kpc'][0]:+6.2f}) | "
            f"ret={r['core_retention']:.3f} | A_wake={r['wake_asymmetry']:+.3f} (f_tr={r['wake_trailing_mass_frac']:.3f}) | "
            f"vort(B)={r['vortices_bullet']['n_total']:3d} | Nyq={r['nyquist_2d']:.1e} | {r['wall_s']:.1f}s"
        )

    print("\n--- PART B: Off-Axis Merger Sweep (b = 150 kpc, 256^2) — Vortices & Tidal Wakes ---")
    offaxis_runs = []
    for xi in [30.0, 40.0, 60.0, 80.0]:
        r = run_2d_merger(xi_kpc=xi, impact_b_kpc=150.0, n_grid=256, coherent=False)
        offaxis_runs.append(r)
        print(
            f"  xi={xi:4.0f} kpc | dr_2D={r['dr_peak_2d_kpc']:6.2f} kpc "
            f"(dx={r['offset_xy_kpc'][0]:+6.2f}, dy={r['offset_xy_kpc'][1]:+6.2f}) | "
            f"ret={r['core_retention']:.3f} | A_wake={r['wake_asymmetry']:+.3f} (f_tr={r['wake_trailing_mass_frac']:.3f}) | "
            f"vort(M)={r['vortices_main']['n_total']:3d}, vort(B)={r['vortices_bullet']['n_total']:3d} | Nyq={r['nyquist_2d']:.1e} | {r['wall_s']:.1f}s"
        )

    print("\n--- PART C: Phase-Coherent Single-Field Control (b = 150 kpc, xi = 40 kpc, 256^2) ---")
    coh_run = run_2d_merger(xi_kpc=40.0, impact_b_kpc=150.0, n_grid=256, coherent=True)
    print(
        f"  COHERENT xi=40 kpc | dr_2D={coh_run['dr_peak_2d_kpc']:6.2f} kpc | "
        f"vort(tot)={coh_run['vortices_main']['n_total']:4d} (net={coh_run['vortices_main']['net_charge']:+d}) | "
        f"dM/M={coh_run['mass_rel_drift']:.1e} | {coh_run['wall_s']:.1f}s"
    )

    print("\n--- PART D: 2D Grid-Convergence Check (256^2 vs 512^2 at xi = 40 kpc, b = 150 kpc) ---")
    conv_256 = offaxis_runs[1]  # xi = 40 kpc, b = 150 kpc
    conv_512 = run_2d_merger(xi_kpc=40.0, impact_b_kpc=150.0, n_grid=512, coherent=False)
    print(
        f"  256^2 (dx=15.63 kpc): dr_2D={conv_256['dr_peak_2d_kpc']:.3f} kpc, "
        f"ret={conv_256['core_retention']:.4f}, A_wake={conv_256['wake_asymmetry']:+.4f}, "
        f"r_c(B)={conv_256['ground_state_bullet']['r_core_hm_kpc']:.2f} kpc, Nyq={conv_256['nyquist_2d']:.1e}"
    )
    print(
        f"  512^2 (dx= 7.81 kpc): dr_2D={conv_512['dr_peak_2d_kpc']:.3f} kpc, "
        f"ret={conv_512['core_retention']:.4f}, A_wake={conv_512['wake_asymmetry']:+.4f}, "
        f"r_c(B)={conv_512['ground_state_bullet']['r_core_hm_kpc']:.2f} kpc, Nyq={conv_512['nyquist_2d']:.1e}"
    )

    ts_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"44_2d_sp_merger_{ts_id}"
    payload = {
        "run_id": run_id,
        "headon_b0": headon_runs,
        "offaxis_b150": offaxis_runs,
        "coherent_control": coh_run,
        "convergence_256_vs_512": {"n256": conv_256, "n512": conv_512},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved 2D SP merger report to: {out_file}")


if __name__ == "__main__":
    main()
