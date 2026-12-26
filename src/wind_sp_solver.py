"""Core physics library for Paper IV: Non-Perturbative Dynamics of a Phase-Incoherent
Gravitational Condensate (1D/2D/FLRW Strang-Split Schrödinger-Poisson Utilities).
"""

from __future__ import annotations

import math
import numpy as np

# Astrophysical unit conversions: [kpc, Myr, Msun]
KMS_TO_KPC_MYR = 1.022712165e-3
G_KPC_MYR = 4.49850215e-12
V_CHAR_KMS = 1000.0
V_CHAR = V_CHAR_KMS * KMS_TO_KPC_MYR  # 1.022712165 kpc/Myr

# Flat LCDM cosmological background parameters (Planck 2018)
H0_KMS_MPC = 67.4
H0_MYR = (H0_KMS_MPC / 1000.0) * KMS_TO_KPC_MYR
OMEGA_M = 0.315
OMEGA_L = 0.685
HBAR_OVER_M_AT_1E22EV = 0.05917  # kpc^2 / Myr


def co_arising_response(x: float, r0: float, x0: float, polarity: int) -> float:
    """Locked Co-Arising Scaling Law R(x) = R0 * [1 + (x/x0)^2]^s with s in {+1, -1}."""
    if polarity not in (+1, -1):
        raise ValueError(f"polarity must be +1 or -1, got {polarity}")
    if x < 0.0 or x0 <= 0.0:
        raise ValueError("x must be >= 0 and x0 must be > 0")
    factor = 1.0 + (x / x0) ** 2
    return r0 * factor if polarity == +1 else r0 / factor


def ssfm_stability_bounds(dx_kpc: float, xi_kpc: float, v_rel_kms: float, max_abs_phi: float) -> dict[str, float]:
    """Mandatory Nyquist spatial limit and Strang-splitting temporal stability bounds."""
    nu = xi_kpc * V_CHAR
    dx_nyq_max = (math.pi / 4.0) * xi_kpc * (V_CHAR_KMS / v_rel_kms)
    dt_kin = (dx_kpc * dx_kpc) / (math.pi * nu)
    dt_pot = nu / (10.0 * max(max_abs_phi, 1e-30))
    return {
        "nu_kin_kpc2_myr": nu,
        "dx_nyq_limit_kpc": dx_nyq_max,
        "dt_kin_limit_myr": dt_kin,
        "dt_pot_limit_myr": dt_pot,
        "dt_max_myr": min(dt_kin, dt_pot),
    }


def richardson_gci(q_coarse: float, q_med: float, q_fine: float, r: float = 2.0) -> dict[str, float]:
    """Compute observed order p, Richardson extrapolated Q_inf, and Grid Convergence Index GCI_fine."""
    d_cm = abs(q_coarse - q_med)
    d_mf = abs(q_med - q_fine)
    if d_mf < 1e-15 or d_cm < 1e-15:
        return {"p_obs": float("inf"), "q_extrap": q_fine, "gci_fine_pct": 0.0}
    p_obs = math.log(d_cm / d_mf) / math.log(r)
    denom = (r ** max(p_obs, 0.1)) - 1.0
    gci_pct = 100.0 * 1.25 * (d_mf / max(abs(q_fine), 1e-15)) / denom
    q_ext = q_fine + (q_fine - q_med) / ((r ** p_obs) - 1.0) if p_obs > 0.1 else q_fine
    return {"p_obs": p_obs, "q_extrap": q_ext, "gci_fine_pct": gci_pct}


def flrw_jeans_scale_z0(xi_kpc: float) -> dict[str, float]:
    """Analytical z = 0 comoving quantum Jeans wavenumber k_J [Mpc^-1] and equivalent boson mass [eV]."""
    nu = xi_kpc * V_CHAR
    k_j_kpc = ((6.0 * OMEGA_M * (H0_MYR ** 2)) / (nu ** 2)) ** 0.25
    k_j_mpc = k_j_kpc * 1000.0
    lam_j_kpc = 2.0 * math.pi / k_j_kpc
    m_eff_ev = 1e-22 * (HBAR_OVER_M_AT_1E22EV / nu)
    return {
        "nu_kin_kpc2_myr": nu,
        "k_jeans_z0_mpc_inv": k_j_mpc,
        "lambda_jeans_z0_kpc": lam_j_kpc,
        "m_eff_ev": m_eff_ev,
    }


def count_plaquette_vortices(psi: np.ndarray, density_floor_frac: float = 1e-3) -> dict[str, int]:
    """Exact discrete 2x2 plaquette phase-winding counter for quantized vortices (w = +/- 1)."""
    rho = np.abs(psi) ** 2
    thresh = density_floor_frac * float(np.max(rho))
    theta = np.angle(psi)

    def wrap(d: np.ndarray) -> np.ndarray:
        return (d + math.pi) % (2.0 * math.pi) - math.pi

    d1 = wrap(np.roll(theta, -1, axis=0) - theta)
    d2 = wrap(np.roll(np.roll(theta, -1, axis=0), -1, axis=1) - np.roll(theta, -1, axis=0))
    d3 = wrap(np.roll(theta, -1, axis=1) - np.roll(np.roll(theta, -1, axis=0), -1, axis=1))
    d4 = wrap(theta - np.roll(theta, -1, axis=1))
    w = np.rint((d1 + d2 + d3 + d4) / (2.0 * math.pi)).astype(np.int32)

    plaq_min = np.minimum(
        np.minimum(rho, np.roll(rho, -1, axis=0)),
        np.minimum(np.roll(rho, -1, axis=1), np.roll(np.roll(rho, -1, axis=0), -1, axis=1)),
    )
    valid = plaq_min >= thresh
    n_pos = int(np.sum((w > 0) & valid))
    n_neg = int(np.sum((w < 0) & valid))
    return {"n_vortex": n_pos, "n_antivortex": n_neg, "n_total": n_pos + n_neg, "net_charge": n_pos - n_neg}
