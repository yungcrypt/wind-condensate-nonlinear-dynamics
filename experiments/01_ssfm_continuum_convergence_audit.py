"""Experiment 43: SSFM Merger Continuum-Convergence Audit (Priority Test 1, v5.4).

Verifies whether the Bullet Cluster healing-length bound (xi <= 80 kpc) from
the phase-incoherent Wind condensate SSFM solver (Exp 06) is a genuine continuum
property (dx -> 0, dt -> 0, L -> inf) rather than a grid-discretization or
periodic-box artifact.

Implements the 4-stage convergence sweep and Pass/Fail Ledger:
  Stage 1: Spatial Grid-Refinement Ladder (L = 4 Mpc, xi = 80 kpc, N in {128, 256, 512, 1024})
           with dt scaled as dx^2 obeying Strang-splitting stability bounds.
  Stage 2: Temporal Splitting Check (dx = 7.8125 kpc, xi = 80 kpc, dt0, dt0/2, dt0/4)
           checking O(dt^2) energy drift (both static autonomous & time-dependent work-energy)
           and O(dt^2) wavefunction convergence.
  Stage 3: Box-Size Independence (dx = 7.8125 kpc, xi = 80 kpc, L = 4 Mpc vs L = 8 Mpc).
  Stage 4: xi-Bound Drift Test (xi in {40, 60, 80, 100, 120} kpc + fine crossing scan
           at dx = 7.8125 kpc and dx = 3.90625 kpc).

Uses NumPy FFT (double precision) for exact radix-2 Strang-split Fourier evolution.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORKSPACE_ROOT / "results"
RUN_INDEX_PATH = RESULTS_DIR / "RUN_INDEX.md"

# Physical constants in [kpc, Myr, Msun] — identical to 06_bullet_cluster_ssfm.py
KMS_TO_KPC_MYR = 1.022712165e-3
G_KPC_MYR = 4.49850215e-12

M_MAIN = 1.5e15
M_BULLET = 1.5e14
V_REL_KMS = 3500.0
V_CHAR_KMS = 1000.0

V_REL = V_REL_KMS * KMS_TO_KPC_MYR
V_CHAR = V_CHAR_KMS * KMS_TO_KPC_MYR

V_MAIN = -V_REL * (M_BULLET / (M_MAIN + M_BULLET))
V_BULLET = V_REL * (M_MAIN / (M_MAIN + M_BULLET))

RS_MAIN = 250.0     # kpc
RS_BULLET = 120.0   # kpc
SIG_MAIN = 220.0    # kpc
SIG_BULLET = 110.0  # kpc

T_START = -100.0    # Myr
T_END = 150.0       # Myr
T_SPAN = T_END - T_START  # 250.0 Myr


def make_grid(n_grid: int, l_box: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Uniform periodic grid on [-L/2, L/2) and angular FFT wavenumbers."""
    dx = l_box / n_grid
    xs = -0.5 * l_box + np.arange(n_grid, dtype=np.float64) * dx
    ks = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=dx)
    return xs, ks, dx


def potential_comoving(
    xs: np.ndarray,
    t: float,
    v_frame: float = V_BULLET,
    subtract_bullet_accel: bool = True,
) -> np.ndarray:
    """Softened 1D Plummer potential Phi(x, t) in Bullet free-fall comoving frame."""
    x_m = (V_MAIN - v_frame) * t
    x_b = (V_BULLET - v_frame) * t
    gm_m = G_KPC_MYR * M_MAIN
    gm_b = G_KPC_MYR * M_BULLET
    rs_m2 = RS_MAIN * RS_MAIN
    rs_b2 = RS_BULLET * RS_BULLET

    phi = (
        -gm_m / np.sqrt((xs - x_m) ** 2 + rs_m2)
        - gm_b / np.sqrt((xs - x_b) ** 2 + rs_b2)
    )
    if subtract_bullet_accel:
        dx_bm = x_b - x_m
        dphi_m_at_b = gm_m * dx_bm / ((dx_bm * dx_bm + rs_m2) ** 1.5)
        phi = phi - dphi_m_at_b * (xs - x_b)
    return phi


def dpotential_dt_comoving(
    xs: np.ndarray,
    t: float,
    v_frame: float = V_BULLET,
    subtract_bullet_accel: bool = True,
) -> np.ndarray:
    """Exact analytic time derivative dPhi/dt for work-energy conservation audit."""
    v_m_rel = V_MAIN - v_frame
    v_b_rel = V_BULLET - v_frame
    x_m = v_m_rel * t
    x_b = v_b_rel * t
    gm_m = G_KPC_MYR * M_MAIN
    gm_b = G_KPC_MYR * M_BULLET
    rs_m2 = RS_MAIN * RS_MAIN
    rs_b2 = RS_BULLET * RS_BULLET

    # d/dt [-gm / sqrt((x - x_c)^2 + rs^2)] = -gm * (x - x_c) * v_c / ((x - x_c)^2 + rs^2)^(3/2)
    dphi = (
        -gm_m * (xs - x_m) * v_m_rel / (((xs - x_m) ** 2 + rs_m2) ** 1.5)
        - gm_b * (xs - x_b) * v_b_rel / (((xs - x_b) ** 2 + rs_b2) ** 1.5)
    )
    if subtract_bullet_accel:
        dx_bm = x_b - x_m
        dv_bm = v_b_rel - v_m_rel
        r2 = dx_bm * dx_bm + rs_m2
        # d/dt [gm_m * dx_bm / r2^(3/2)]
        ddphi_m_at_b_dt = gm_m * dv_bm * (rs_m2 - 2.0 * dx_bm * dx_bm) / (r2 ** 2.5)
        dphi_m_at_b = gm_m * dx_bm / (r2 ** 1.5)
        dphi = dphi - ddphi_m_at_b_dt * (xs - x_b) + dphi_m_at_b * v_b_rel
    return dphi


def make_wavepacket(
    xs: np.ndarray,
    dx: float,
    x0: float = 0.0,
    sigma: float = SIG_BULLET,
    v0: float = 0.0,
    nu: float = 80.0 * V_CHAR,
    mass_weight: float = 1.0,
) -> np.ndarray:
    """Normalized Gaussian wavepacket int |Psi|^2 dx = mass_weight."""
    raw = np.exp(-0.5 * ((xs - x0) / sigma) ** 2) * np.exp(1j * (v0 * (xs - x0)) / nu)
    norm = float(np.sum(np.abs(raw) ** 2) * dx)
    return raw * math.sqrt(mass_weight / norm)


def compute_energy(
    psi: np.ndarray,
    ks: np.ndarray,
    dx: float,
    nu: float,
    phi: np.ndarray,
) -> float:
    """Expectation value <Psi | -(nu^2/2) d^2/dx^2 + Phi | Psi>."""
    psi_k = np.fft.fft(psi)
    # Parseval: sum |psi|^2 dx = (dx / N) sum |psi_k|^2
    n = len(psi)
    e_kin = float(0.5 * (nu ** 2) * np.sum((ks ** 2) * (np.abs(psi_k) ** 2)) * (dx / n))
    e_pot = float(np.sum(phi * (np.abs(psi) ** 2)) * dx)
    return e_kin + e_pot


def stability_limits(dx: float, xi: float, l_box: float) -> dict[str, float]:
    """Compute mandatory Nyquist and Strang-splitting stability bounds."""
    nu = xi * V_CHAR
    dx_nyq_limit = (math.pi / 4.0) * xi * (V_CHAR / V_REL)
    # Max |Phi| occurs near t=0 across the box
    xs_tmp, _, _ = make_grid(512, l_box)
    max_phi = float(np.max(np.abs(potential_comoving(xs_tmp, 0.0))))
    dt_kin = (dx * dx) / (math.pi * nu)
    dt_pot = nu / (10.0 * max_phi)
    dt_max = min(dt_kin, dt_pot)
    return {
        "nu_kin": nu,
        "dx_nyq_limit_kpc": dx_nyq_limit,
        "max_abs_phi": max_phi,
        "dt_kin_limit_myr": dt_kin,
        "dt_pot_limit_myr": dt_pot,
        "dt_max_myr": dt_max,
    }


def evolve_ssfm(
    psi0: np.ndarray,
    xs: np.ndarray,
    ks: np.ndarray,
    dx: float,
    nu: float,
    t_start: float,
    t_end: float,
    n_steps: int,
    static_t: float | None = None,
    track_work: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """2nd-order Strang-split Fourier integrator with exact norm/work diagnostics."""
    dt = (t_end - t_start) / n_steps
    psi = psi0.astype(np.complex128, copy=True)
    kin_phase = np.exp(-1j * 0.5 * nu * (ks ** 2) * dt)
    inv_2nu = -1j * (0.5 * dt / nu)

    phi_0 = potential_comoving(xs, static_t if static_t is not None else t_start)
    e_start = compute_energy(psi, ks, dx, nu, phi_0)
    m_start = float(np.sum(np.abs(psi) ** 2) * dx)

    work_ext = 0.0
    max_nyq_ratio = 0.0
    t = t_start

    if static_t is not None:
        phi_static = potential_comoving(xs, static_t)
        half_pot_static = np.exp(inv_2nu * phi_static)
        for _ in range(n_steps):
            psi *= half_pot_static
            psi_k = np.fft.fft(psi)
            psi_k *= kin_phase
            psi = np.fft.ifft(psi_k)
            psi *= half_pot_static
            t += dt
        phi_end = phi_static
    else:
        for _ in range(n_steps):
            t_mid = t + 0.5 * dt
            phi_mid = potential_comoving(xs, t_mid)
            half_pot = np.exp(inv_2nu * phi_mid)
            psi *= half_pot
            psi_k = np.fft.fft(psi)
            if track_work:
                # Midpoint density via half kinetic step for O(dt^2) work integral
                psi_half_k = psi_k * np.exp(-1j * 0.25 * nu * (ks ** 2) * dt)
                psi_mid = np.fft.ifft(psi_half_k)
                dphi_mid = dpotential_dt_comoving(xs, t_mid)
                work_ext += float(np.sum(dphi_mid * (np.abs(psi_mid) ** 2)) * dx) * dt
            psi_k *= kin_phase
            psi = np.fft.ifft(psi_k)
            psi *= half_pot
            t += dt
        phi_end = potential_comoving(xs, t_end)

    m_end = float(np.sum(np.abs(psi) ** 2) * dx)
    e_end = compute_energy(psi, ks, dx, nu, phi_end)

    psi_k_end = np.fft.fft(psi)
    pk = np.abs(psi_k_end) ** 2
    n = len(psi)
    nyq_ratio = float(pk[n // 2] / max(float(np.max(pk)), 1e-300))
    max_nyq_ratio = max(max_nyq_ratio, nyq_ratio)

    rho = np.abs(psi) ** 2
    boundary_ratio = float(max(rho[0], rho[-1]) / max(float(np.max(rho)), 1e-300))

    diag = {
        "dt_myr": dt,
        "n_steps": n_steps,
        "mass_rel_drift": abs(m_end - m_start) / m_start,
        "energy_start": e_start,
        "energy_end": e_end,
        "work_ext": work_ext,
        "energy_balance_rel_drift": abs((e_end - e_start - work_ext) / max(abs(e_start), 1e-30)),
        "nyquist_ratio": max_nyq_ratio,
        "boundary_density_ratio": boundary_ratio,
    }
    return psi, diag


def measure_bullet_observables(
    xs: np.ndarray,
    dx: float,
    psi: np.ndarray,
    init_peak: float,
    init_core_mass: float,
) -> dict[str, float]:
    """Extract subcluster peak offset, peak convergence Sigma_peak, and core retention."""
    rho = np.abs(psi) ** 2
    win_mask = np.abs(xs) <= 200.0
    win_idx = np.where(win_mask)[0]
    peak_idx = int(win_idx[np.argmax(rho[win_idx])])

    # 3-point parabolic sub-grid interpolation (matches Exp 06)
    if 0 < peak_idx < len(xs) - 1:
        y_m, y_0, y_p = float(rho[peak_idx - 1]), float(rho[peak_idx]), float(rho[peak_idx + 1])
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-18 else 0.0
        x_peak_parab = float(xs[peak_idx] + delta * dx)
        sigma_peak_parab = float(y_0 - 0.25 * (y_m - y_p) * delta)
    else:
        x_peak_parab = float(xs[peak_idx])
        sigma_peak_parab = float(rho[peak_idx])

    # High-precision Fourier/trigonometric interpolation around the peak (16x local upsampling)
    # Gives continuous grid-independent peak location & amplitude on periodic domain
    n = len(xs)
    x_fine = np.linspace(x_peak_parab - 2.0 * dx, x_peak_parab + 2.0 * dx, 401)
    # Exact DFT trigonometric polynomial evaluation of psi(x_fine)
    psi_k = np.fft.fft(psi) / n
    l_box = n * dx
    ks = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    # Phase relative to xs[0] = -L/2
    x_shift = x_fine - xs[0]
    psi_fine = np.exp(1j * np.outer(x_shift, ks)) @ psi_k
    rho_fine = np.abs(psi_fine) ** 2
    idx_f = int(np.argmax(rho_fine))
    x_peak_exact = float(x_fine[idx_f])
    sigma_peak_exact = float(rho_fine[idx_f])

    core_mass = float(np.sum(rho[np.abs(xs) <= 150.0]) * dx)
    retention = core_mass / init_core_mass

    return {
        "dr_peak_parab_kpc": abs(x_peak_parab),
        "x_peak_parab_kpc": x_peak_parab,
        "sigma_peak_parab": sigma_peak_parab,
        "dr_peak_exact_kpc": abs(x_peak_exact),
        "x_peak_exact_kpc": x_peak_exact,
        "sigma_peak_exact": sigma_peak_exact,
        "rel_peak_amp": sigma_peak_exact / init_peak,
        "core_retention": retention,
    }


def richardson_gci(q_coarse: float, q_med: float, q_fine: float, r: float = 2.0) -> dict[str, float]:
    """Compute observed convergence order p, Richardson extrapolated Q_inf, and GCI_fine."""
    diff_cm = q_coarse - q_med
    diff_mf = q_med - q_fine
    if abs(diff_mf) < 1e-15 or abs(diff_cm) < 1e-15:
        return {
            "observed_order_p": float("inf"),
            "q_richardson": q_fine,
            "gci_fine_pct": 0.0,
            "monotone": True,
        }
    ratio = abs(diff_cm) / abs(diff_mf)
    monotone = (diff_cm * diff_mf) > 0.0
    p_obs = math.log(ratio) / math.log(r)
    denom = (r ** max(p_obs, 0.1)) - 1.0
    gci_fine = 1.25 * abs(diff_mf / max(abs(q_fine), 1e-15)) / denom
    q_ext = q_fine + (q_fine - q_med) / ((r ** p_obs) - 1.0) if p_obs > 0.1 else q_fine
    return {
        "observed_order_p": p_obs,
        "q_richardson": q_ext,
        "gci_fine_pct": 100.0 * gci_fine,
        "monotone": monotone,
    }


def run_single_case(
    n_grid: int,
    l_box: float,
    xi: float,
    n_steps: int,
    track_work: bool = False,
) -> dict:
    """Run one complete Bullet free-fall SSFM evolution and collect all metrics."""
    xs, ks, dx = make_grid(n_grid, l_box)
    nu = xi * V_CHAR
    psi0 = make_wavepacket(xs, dx, x0=0.0, sigma=SIG_BULLET, v0=0.0, nu=nu, mass_weight=1.0)
    rho0 = np.abs(psi0) ** 2
    init_peak = float(np.max(rho0))
    init_core_mass = float(np.sum(rho0[np.abs(xs) <= 150.0]) * dx)

    psi_end, diag = evolve_ssfm(psi0, xs, ks, dx, nu, T_START, T_END, n_steps, track_work=track_work)
    obs = measure_bullet_observables(xs, dx, psi_end, init_peak, init_core_mass)
    stab = stability_limits(dx, xi, l_box)

    return {
        "N": n_grid,
        "L_kpc": l_box,
        "dx_kpc": dx,
        "xi_kpc": xi,
        "stability": stab,
        "diagnostics": diag,
        "observables": obs,
    }


def extract_xi_max(xi_grid: list[float], offsets: list[float], threshold_kpc: float = 15.0) -> float | None:
    """Linearly interpolate the first crossing where offset exceeds threshold_kpc."""
    for i in range(len(xi_grid) - 1):
        y0, y1 = offsets[i], offsets[i + 1]
        if y0 < threshold_kpc <= y1:
            frac = (threshold_kpc - y0) / (y1 - y0)
            return xi_grid[i] + frac * (xi_grid[i + 1] - xi_grid[i])
    return None


def main() -> None:
    print("=" * 80)
    print("EXPERIMENT 43: SSFM MERGER CONTINUUM-CONVERGENCE AUDIT (PRIORITY TEST 1, v5.4)")
    print("=" * 80)

    # ------------------------------------------------------------------
    # STAGE 1: Spatial Grid-Refinement Ladder (L = 4 Mpc, xi = 80 kpc)
    # Scale dt proportionally to dx^2 while strictly obeying dt <= dt_max
    # At N=1024 (dx=3.90625 kpc): dt_kin = 0.05938 Myr -> choose n_steps = 5120 (dt = 0.048828 Myr)
    # Then exact 4x scaling:
    #   N=128  -> n_steps = 80   (dt = 3.125 Myr <= 3.80 Myr)
    #   N=256  -> n_steps = 320  (dt = 0.78125 Myr <= 0.950 Myr)
    #   N=512  -> n_steps = 1280 (dt = 0.1953125 Myr <= 0.2375 Myr)
    #   N=1024 -> n_steps = 5120 (dt = 0.048828125 Myr <= 0.05938 Myr)
    # ------------------------------------------------------------------
    print("\n--- STAGE 1: Spatial Grid-Refinement Ladder (L = 4 Mpc, xi = 80 kpc) ---")
    ladder_specs = [(128, 80), (256, 320), (512, 1280), (1024, 5120)]
    stage1_runs = []
    for n_grid, n_steps in ladder_specs:
        res = run_single_case(n_grid, 4000.0, 80.0, n_steps, track_work=True)
        stage1_runs.append(res)
        d = res["diagnostics"]
        o = res["observables"]
        print(
            f"  N={n_grid:4d} | dx={res['dx_kpc']:6.3f} kpc | dt={d['dt_myr']:.5f} Myr | "
            f"dr_parab={o['dr_peak_parab_kpc']:.5f} kpc | dr_exact={o['dr_peak_exact_kpc']:.5f} kpc | "
            f"Sigma_peak={o['sigma_peak_exact']:.7f} | "
            f"dM/M={d['mass_rel_drift']:.2e} | dE/E={d['energy_balance_rel_drift']:.2e} | "
            f"Nyq={d['nyquist_ratio']:.2e}"
        )

    # Richardson extrapolation on (256, 512, 1024) and (128, 256, 512)
    r_dr_parab_fine = richardson_gci(
        stage1_runs[1]["observables"]["dr_peak_parab_kpc"],
        stage1_runs[2]["observables"]["dr_peak_parab_kpc"],
        stage1_runs[3]["observables"]["dr_peak_parab_kpc"],
    )
    r_dr_exact_fine = richardson_gci(
        stage1_runs[1]["observables"]["dr_peak_exact_kpc"],
        stage1_runs[2]["observables"]["dr_peak_exact_kpc"],
        stage1_runs[3]["observables"]["dr_peak_exact_kpc"],
    )
    r_sigma_fine = richardson_gci(
        stage1_runs[1]["observables"]["sigma_peak_exact"],
        stage1_runs[2]["observables"]["sigma_peak_exact"],
        stage1_runs[3]["observables"]["sigma_peak_exact"],
    )
    print(f"  Richardson (256->512->1024) dr_parab : p = {r_dr_parab_fine['observed_order_p']:.3f}, GCI_fine = {r_dr_parab_fine['gci_fine_pct']:.4f}%")
    print(f"  Richardson (256->512->1024) dr_exact : p = {r_dr_exact_fine['observed_order_p']:.3f}, GCI_fine = {r_dr_exact_fine['gci_fine_pct']:.4f}%")
    print(f"  Richardson (256->512->1024) Sigma_pk : p = {r_sigma_fine['observed_order_p']:.3f}, GCI_fine = {r_sigma_fine['gci_fine_pct']:.4f}%")

    # ------------------------------------------------------------------
    # STAGE 2: Temporal Splitting Check (dx = 7.8125 kpc, xi = 80 kpc)
    # Test dt0, dt0/2, dt0/4 (plus dt0/8 reference) for BOTH:
    #   (a) Static autonomous potential Phi(x, t=0): exact dE/dt = 0
    #   (b) Full time-dependent merger Phi(x, t): work-energy & L2 psi error
    # ------------------------------------------------------------------
    print("\n--- STAGE 2: Temporal Splitting Check (N = 512, dx = 7.8125 kpc, xi = 80 kpc) ---")
    xs512, ks512, dx512 = make_grid(512, 4000.0)
    nu80 = 80.0 * V_CHAR
    psi0_512 = make_wavepacket(xs512, dx512, x0=0.0, sigma=SIG_BULLET, v0=0.0, nu=nu80, mass_weight=1.0)
    # dt0 = 0.1953125 Myr (n_steps=1280) <= dt_max = 0.2375 Myr
    step_counts = [1280, 2560, 5120, 10240]
    static_e_drifts = []
    td_work_drifts = []
    td_psis = []
    stage2_rows = []
    for n_st in step_counts:
        _, diag_stat = evolve_ssfm(psi0_512, xs512, ks512, dx512, nu80, T_START, T_END, n_st, static_t=0.0)
        psi_td, diag_td = evolve_ssfm(psi0_512, xs512, ks512, dx512, nu80, T_START, T_END, n_st, track_work=True)
        static_e_drifts.append(diag_stat["energy_balance_rel_drift"])
        td_work_drifts.append(diag_td["energy_balance_rel_drift"])
        td_psis.append(psi_td)
        stage2_rows.append({
            "n_steps": n_st,
            "dt_myr": diag_td["dt_myr"],
            "static_energy_rel_drift": diag_stat["energy_balance_rel_drift"],
            "td_work_energy_rel_drift": diag_td["energy_balance_rel_drift"],
            "mass_rel_drift": diag_td["mass_rel_drift"],
        })

    # Compute L2 wavefunction error vs finest dt0/8 reference
    psi_ref = td_psis[-1]
    l2_errs = []
    for idx in range(3):
        err = float(math.sqrt(np.sum(np.abs(td_psis[idx] - psi_ref) ** 2) * dx512))
        l2_errs.append(err)
        stage2_rows[idx]["psi_l2_err_vs_ref"] = err
    stage2_rows[3]["psi_l2_err_vs_ref"] = 0.0

    for idx, row in enumerate(stage2_rows[:3]):
        print(
            f"  dt={row['dt_myr']:.6f} Myr (n={row['n_steps']:5d}) | "
            f"static dE/E={row['static_energy_rel_drift']:.3e} | "
            f"TD work-E={row['td_work_energy_rel_drift']:.3e} | "
            f"L2(psi)={row['psi_l2_err_vs_ref']:.3e}"
        )

    ratio_static_1 = static_e_drifts[0] / max(static_e_drifts[1], 1e-30)
    ratio_static_2 = static_e_drifts[1] / max(static_e_drifts[2], 1e-30)
    ratio_td_1 = td_work_drifts[0] / max(td_work_drifts[1], 1e-30)
    ratio_td_2 = td_work_drifts[1] / max(td_work_drifts[2], 1e-30)
    ratio_l2_1 = l2_errs[0] / max(l2_errs[1], 1e-30)
    ratio_l2_2 = l2_errs[1] / max(l2_errs[2], 1e-30)
    print(f"  Static dE/E halving ratios   : {ratio_static_1:.3f}x, {ratio_static_2:.3f}x (expected 4.000x)")
    print(f"  TD work-E halving ratios     : {ratio_td_1:.3f}x, {ratio_td_2:.3f}x (expected 4.000x)")
    print(f"  TD L2(psi) halving ratios    : {ratio_l2_1:.3f}x, {ratio_l2_2:.3f}x (expected ~4.0x)")

    # ------------------------------------------------------------------
    # STAGE 3: Box-Size Independence (dx = 7.8125 kpc, xi = 80 kpc)
    # L = 4 Mpc (N = 512) vs L = 8 Mpc (N = 1024) at identical dx and dt
    # ------------------------------------------------------------------
    print("\n--- STAGE 3: Box-Size Independence (dx = 7.8125 kpc, xi = 80 kpc) ---")
    box4 = stage1_runs[2]  # N=512, L=4000, n_steps=1280
    box8 = run_single_case(1024, 8000.0, 80.0, 1280, track_work=False)
    box_shift_exact = abs(box8["observables"]["dr_peak_exact_kpc"] - box4["observables"]["dr_peak_exact_kpc"])
    box_shift_parab = abs(box8["observables"]["dr_peak_parab_kpc"] - box4["observables"]["dr_peak_parab_kpc"])
    box_sigma_rel = abs(box8["observables"]["sigma_peak_exact"] - box4["observables"]["sigma_peak_exact"]) / box4["observables"]["sigma_peak_exact"]
    print(
        f"  L=4 Mpc (N=512)  : dr_exact={box4['observables']['dr_peak_exact_kpc']:.5f} kpc, "
        f"Sigma_peak={box4['observables']['sigma_peak_exact']:.7f}, bdry={box4['diagnostics']['boundary_density_ratio']:.2e}"
    )
    print(
        f"  L=8 Mpc (N=1024) : dr_exact={box8['observables']['dr_peak_exact_kpc']:.5f} kpc, "
        f"Sigma_peak={box8['observables']['sigma_peak_exact']:.7f}, bdry={box8['diagnostics']['boundary_density_ratio']:.2e}"
    )
    print(f"  Shift |dr(8Mpc) - dr(4Mpc)| = {box_shift_exact:.5f} kpc (parab: {box_shift_parab:.5f} kpc), rel Sigma shift = {100*box_sigma_rel:.4f}%")

    # ------------------------------------------------------------------
    # STAGE 4: xi-Bound Drift Test
    # Sweep xi in {40, 60, 80, 100, 120} kpc + fine crossing scan up to 160 kpc
    # at dx = 7.8125 kpc (N = 512) and dx = 3.90625 kpc (N = 1024)
    # ------------------------------------------------------------------
    print("\n--- STAGE 4: xi-Bound Drift Test (dx = 7.81 kpc vs dx = 3.91 kpc) ---")
    xi_canonical = [40.0, 60.0, 80.0, 100.0, 120.0]
    xi_fine_scan = [40.0, 60.0, 80.0, 90.0, 100.0, 105.0, 110.0, 115.0, 120.0, 130.0, 140.0, 150.0]

    sweep_512 = []
    sweep_1024 = []
    for xi in xi_fine_scan:
        # Ensure strict stability bound for every xi on both grids
        stab512 = stability_limits(4000.0 / 512, xi, 4000.0)
        n_st_512 = max(1280, int(math.ceil(T_SPAN / (0.8 * stab512["dt_max_myr"]))))
        stab1024 = stability_limits(4000.0 / 1024, xi, 4000.0)
        n_st_1024 = max(5120, int(math.ceil(T_SPAN / (0.8 * stab1024["dt_max_myr"]))))

        r512 = run_single_case(512, 4000.0, xi, n_st_512, track_work=False)
        r1024 = run_single_case(1024, 4000.0, xi, n_st_1024, track_work=False)
        sweep_512.append(r512)
        sweep_1024.append(r1024)
        tag = "*" if xi in xi_canonical else " "
        print(
            f" {tag} xi={xi:5.1f} kpc | "
            f"dx=7.81: dr={r512['observables']['dr_peak_exact_kpc']:6.3f} kpc (ret={r512['observables']['core_retention']:.3f}) | "
            f"dx=3.91: dr={r1024['observables']['dr_peak_exact_kpc']:6.3f} kpc (ret={r1024['observables']['core_retention']:.3f}) | "
            f"diff={abs(r512['observables']['dr_peak_exact_kpc'] - r1024['observables']['dr_peak_exact_kpc']):.5f} kpc"
        )

    offsets_512 = [r["observables"]["dr_peak_exact_kpc"] for r in sweep_512]
    offsets_1024 = [r["observables"]["dr_peak_exact_kpc"] for r in sweep_1024]
    xi_max_512 = extract_xi_max(xi_fine_scan, offsets_512, 15.0)
    xi_max_1024 = extract_xi_max(xi_fine_scan, offsets_1024, 15.0)
    xi_drift = abs(xi_max_512 - xi_max_1024) if (xi_max_512 is not None and xi_max_1024 is not None) else None
    print(f"  Extracted 15-kpc crossing: xi_max(7.81 kpc) = {xi_max_512:.3f} kpc, xi_max(3.91 kpc) = {xi_max_1024:.3f} kpc, drift = {xi_drift:.5f} kpc")

    # ------------------------------------------------------------------
    # PASS / FAIL LEDGER EVALUATION
    # ------------------------------------------------------------------
    max_mass_drift = max(r["diagnostics"]["mass_rel_drift"] for r in stage1_runs)
    finest_energy_drift = stage2_rows[2]["static_energy_rel_drift"]
    finest_td_energy_drift = stage2_rows[2]["td_work_energy_rel_drift"]
    finest_nyq = stage1_runs[-1]["diagnostics"]["nyquist_ratio"]
    obs_p_dr = r_dr_exact_fine["observed_order_p"]
    obs_p_sigma = r_sigma_fine["observed_order_p"]
    gci_dr = r_dr_exact_fine["gci_fine_pct"]
    gci_sigma = r_sigma_fine["gci_fine_pct"]

    ledger = {
        "mass_norm_conservation": {
            "value": max_mass_drift,
            "threshold": "< 1e-10",
            "pass": bool(max_mass_drift < 1e-10),
        },
        "total_energy_drift_static": {
            "value": finest_energy_drift,
            "halving_ratios": [ratio_static_1, ratio_static_2],
            "threshold": "< 1e-4 and ~4x drop per dt/2",
            "pass": bool(finest_energy_drift < 1e-4 and ratio_static_2 > 3.5),
        },
        "total_energy_drift_td_work": {
            "value": finest_td_energy_drift,
            "halving_ratios": [ratio_td_1, ratio_td_2],
            "threshold": "< 1e-4 and ~4x drop per dt/2",
            "pass": bool(finest_td_energy_drift < 1e-4 and ratio_td_2 > 3.5),
        },
        "nyquist_aliasing": {
            "value": finest_nyq,
            "threshold": "< 1e-6",
            "pass": bool(finest_nyq < 1e-6),
        },
        "observed_order_p": {
            "p_dr_exact": obs_p_dr,
            "p_sigma_exact": obs_p_sigma,
            "threshold": ">= 1.8",
            "pass": bool(obs_p_dr >= 1.8 and obs_p_sigma >= 1.8),
        },
        "fine_grid_gci_pct": {
            "gci_dr_pct": gci_dr,
            "gci_sigma_pct": gci_sigma,
            "threshold": "< 2.0%",
            "pass": bool(gci_dr < 2.0 and gci_sigma < 2.0),
        },
        "box_size_independence_kpc": {
            "value": box_shift_exact,
            "threshold": "< 1.0 kpc",
            "pass": bool(box_shift_exact < 1.0),
        },
        "xi_bound_stability": {
            "xi_max_7p8_kpc": xi_max_512,
            "xi_max_3p9_kpc": xi_max_1024,
            "drift_kpc": xi_drift,
            "threshold": "drift < 3.0 kpc",
            "pass_drift": bool(xi_drift is not None and xi_drift < 3.0),
            "xi_max_le_80_kpc": bool(xi_max_1024 is not None and xi_max_1024 <= 80.0),
        },
    }

    print("\n" + "=" * 80)
    print("PASS / FAIL LEDGER SUMMARY")
    print("=" * 80)
    for k, v in ledger.items():
        print(f"  {k:28s}: {v}")

    ts_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"43_ssfm_convergence_{ts_id}"
    payload = {
        "run_id": run_id,
        "stage1_spatial_ladder": stage1_runs,
        "stage1_richardson": {
            "dr_parab_256_512_1024": r_dr_parab_fine,
            "dr_exact_256_512_1024": r_dr_exact_fine,
            "sigma_exact_256_512_1024": r_sigma_fine,
        },
        "stage2_temporal_splitting": stage2_rows,
        "stage3_box_independence": {
            "L4_Mpc": box4,
            "L8_Mpc": box8,
            "dr_shift_exact_kpc": box_shift_exact,
            "dr_shift_parab_kpc": box_shift_parab,
            "sigma_rel_shift": box_sigma_rel,
        },
        "stage4_xi_bound_sweep": {
            "xi_grid_kpc": xi_fine_scan,
            "dx_7p81_kpc": sweep_512,
            "dx_3p91_kpc": sweep_1024,
            "xi_max_7p81_kpc": xi_max_512,
            "xi_max_3p91_kpc": xi_max_1024,
            "xi_drift_kpc": xi_drift,
        },
        "ledger": ledger,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full audit report to: {out_file}")


if __name__ == "__main__":
    main()
