"""Experiment 46: Expanding-Universe (FLRW) Non-Linear Schrödinger-Poisson Collapse (z = 50 -> 0)
& Dwarf-Galaxy Soliton Core Audit (Frontier 2, Dual-Arena Co-Arising Framework).

Evolves the exact comoving FLRW Schrödinger-Poisson system in a 2D periodic cosmic box
(L = 2.0 Mpc = 2000 kpc, 256^2 grid, dx = 7.8125 kpc) from z = 50 (a = 1/51) to z = 0 (a = 1):
    i * nu * dPsi/dt = -(nu^2 / (2 * a^2)) * laplacian(Psi) + Phi * Psi
    laplacian(Phi)   = (3/2) * Omega_m * H_0^2 * (|Psi|^2 - 1) / a
with nu = xi * v_char (v_char = 1000 km/s), Omega_m = 0.315, Omega_Lambda = 0.685, h = 0.674.

Tests four healing lengths on the EXACT same Zel'dovich Gaussian random field seed:
  - xi = 0.02 kpc (CDM-like reference)
  - xi = 0.05 kpc
  - xi = 0.10 kpc
  - xi = 0.20 kpc (Paper I Planck CMB-locked ceiling)

Measures:
  1. Non-linear matter power spectrum P_NL(k) and half-mode suppression scale k_1/2(xi)
  2. Collapsed halo radial density profiles & central soliton core radii r_c(xi) (core-cusp test)
  3. Subhalo / overdensity peak count above delta > 20 (missing-satellites suppression)
  4. Renders a side-by-side 2D Cosmic Web PNG (CDM-like vs. CMB-locked Wind condensate).
"""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORKSPACE_ROOT / "results"
FIGURES_DIR = WORKSPACE_ROOT / "figures"

# Cosmological constants in [kpc, Myr]
KMS_TO_KPC_MYR = 1.022712165e-3
V_CHAR = 1000.0 * KMS_TO_KPC_MYR  # 1.022712 kpc/Myr

H0_KMS_MPC = 67.4
# H0 in Myr^-1: (67.4 km/s / 1000 kpc) * KMS_TO_KPC_MYR = 6.89308e-5 Myr^-1
H0_MYR = (H0_KMS_MPC / 1000.0) * KMS_TO_KPC_MYR
OMEGA_M = 0.315
OMEGA_L = 0.685
POISSON_COEFF = 1.5 * OMEGA_M * (H0_MYR ** 2)  # (3/2) Omega_m H0^2 [Myr^-2]

# Equivalent ultralight boson mass conversion: hbar / m = 0.05917 kpc^2/Myr at m = 1e-22 eV
HBAR_OVER_M_AT_1E22EV = 0.05917  # kpc^2 / Myr


def hubble_myr(a: float) -> float:
    return H0_MYR * math.sqrt(OMEGA_M / (a ** 3) + OMEGA_L)


def growth_rate_f(a: float) -> float:
    om_a = (OMEGA_M / (a ** 3)) / (OMEGA_M / (a ** 3) + OMEGA_L)
    return om_a ** 0.55


def linear_growth_factor(a: float) -> float:
    """Normalized flat-LCDM linear growth factor D(a) with D(1) = 1."""
    # Accurate Carroll-Press-Turner approximation
    def d_raw(aa: float) -> float:
        om = (OMEGA_M / (aa ** 3)) / (OMEGA_M / (aa ** 3) + OMEGA_L)
        ol = OMEGA_L / (OMEGA_M / (aa ** 3) + OMEGA_L)
        return 2.5 * aa * om / (om ** (4.0 / 7.0) - ol + (1.0 + 0.5 * om) * (1.0 + ol / 70.0))

    return d_raw(a) / d_raw(1.0)


def bbks_transfer(k_mpc: np.ndarray) -> np.ndarray:
    """BBKS (1986) CDM transfer function T(k) for k in Mpc^-1."""
    gamma = OMEGA_M * (H0_KMS_MPC / 100.0)  # ~0.212
    q = k_mpc / (gamma * (H0_KMS_MPC / 100.0) + 1e-30)
    # Standard BBKS q = k [h/Mpc] / Gamma, with k[h/Mpc] = k_mpc / h
    h = H0_KMS_MPC / 100.0
    q = (k_mpc / h) / max(gamma, 1e-6)
    t = np.ones_like(q)
    m = q > 1e-12
    qm = q[m]
    t[m] = (
        np.log(1.0 + 2.34 * qm) / (2.34 * qm)
        * (1.0 + 3.89 * qm + (16.1 * qm) ** 2 + (5.46 * qm) ** 3 + (6.71 * qm) ** 4) ** (-0.25)
    )
    return t


def make_initial_fields(n: int, l_box_kpc: float, z_init: float = 50.0, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate fixed-seed Gaussian initial overdensity delta_i and velocity potential varphi_i at z_init."""
    rng = np.random.default_rng(seed)
    dx = l_box_kpc / n
    k1d = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)  # kpc^-1
    KX, KY = np.meshgrid(k1d, k1d, indexing="ij")
    K2 = KX * KX + KY * KY
    K = np.sqrt(K2)
    K_mpc = K * 1000.0  # Mpc^-1

    # White noise in real space -> Fourier modes with exact Hermitian symmetry
    white = rng.standard_normal((n, n))
    white_k = np.fft.fft2(white)

    # 2D slice of 3D matter power spectrum P_2D(k) ~ k * P_3D(k) ~ k * k^0.965 * T(k)^2
    # Apply mild UV Gaussian taper at k_nyq/2 so initial conditions are clean on the grid
    k_nyq = math.pi / dx
    pk_shape = (K_mpc ** 1.965) * (bbks_transfer(K_mpc) ** 2) * np.exp(-((K / (0.45 * k_nyq)) ** 4))
    pk_shape[0, 0] = 0.0

    delta_raw = np.real(np.fft.ifft2(white_k * np.sqrt(pk_shape)))
    delta_raw -= float(np.mean(delta_raw))
    # Normalize linear RMS at z = 0 on this 2 Mpc box to sigma_box(z=0) ~ 2.4 (realistic 2 Mpc non-linear collapse!)
    a_init = 1.0 / (1.0 + z_init)
    d_ratio = linear_growth_factor(a_init)  # ~0.0252 at z=50
    sigma_z0_target = 2.4
    delta_init = delta_raw * (sigma_z0_target * d_ratio / float(np.std(delta_raw)))

    # Velocity potential: laplacian(varphi) = delta_init => varphi_k = -delta_k / K^2
    delta_k = np.fft.fft2(delta_init)
    inv_k2 = np.zeros_like(K2)
    mask = K2 > 0.0
    inv_k2[mask] = -1.0 / K2[mask]
    varphi_init = np.real(np.fft.ifft2(delta_k * inv_k2))
    return delta_init, varphi_init, K2, K


def compute_radial_power_spectrum(delta: np.ndarray, K: np.ndarray, dx: float, n_bins: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthally averaged 2D matter power spectrum P(k) [kpc^2] vs k [Mpc^-1]."""
    n = delta.shape[0]
    dk = np.fft.fft2(delta)
    # Normalized 2D power spectrum: P(k) = (L^2 / N^4) |delta_k|^2 = (dx^2 / N^2) |delta_k|^2
    p2d = (dx * dx / (n * n)) * (np.abs(dk) ** 2)
    k_mpc = K * 1000.0
    k_min = 2.0 * math.pi / (n * dx) * 1000.0
    k_max = 0.5 * (math.pi / dx) * 1000.0
    edges = np.geomspace(k_min, k_max, n_bins + 1)
    k_centers = []
    p_means = []
    for i in range(n_bins):
        m = (k_mpc >= edges[i]) & (k_mpc < edges[i + 1])
        if np.any(m):
            k_centers.append(float(np.mean(k_mpc[m])))
            p_means.append(float(np.mean(p2d[m])))
    return np.array(k_centers), np.array(p_means)


def measure_top_halo_cores(rho: np.ndarray, dx: float, n_top: int = 3) -> dict:
    """Find top non-overlapping collapsed halos and measure peak overdensity & half-max core radius."""
    n = rho.shape[0]
    L = n * dx
    coords = np.arange(n, dtype=np.float64) * dx
    X, Y = np.meshgrid(coords, coords, indexing="ij")

    work = rho.copy()
    halos = []
    for _ in range(n_top):
        idx = int(np.argmax(work))
        ix, iy = divmod(idx, n)
        peak_val = float(work[ix, iy])
        if peak_val < 5.0:
            break
        dx_g = (X - ix * dx + 0.5 * L) % L - 0.5 * L
        dy_g = (Y - iy * dx + 0.5 * L) % L - 0.5 * L
        R = np.sqrt(dx_g * dx_g + dy_g * dy_g)

        # Azimuthally averaged radial profile in bins of dx out to 150 kpc
        r_bins = np.arange(0.0, 160.0, dx)
        prof = []
        for rb in r_bins:
            m = (R >= rb) & (R < rb + dx)
            prof.append(float(np.mean(rho[m])) if np.any(m) else 0.0)
        # Half-max core radius via linear interpolation on radial profile
        half_target = 0.5 * prof[0]
        r_core = dx
        for j in range(len(prof) - 1):
            if prof[j] >= half_target > prof[j + 1]:
                frac = (prof[j] - half_target) / max(prof[j] - prof[j + 1], 1e-30)
                r_core = (j + 0.5 + frac) * dx
                break
        halos.append({
            "peak_overdensity": round(peak_val, 2),
            "r_core_hm_kpc": round(r_core, 2),
            "profile_0_to_80kpc": [round(v, 2) for v in prof[:11]],
        })
        # Mask out 200 kpc around this halo to find next independent halo
        work[R < 200.0] = 0.0

    # Count distinct local maxima with rho > 20 (subhalo abundance proxy)
    is_max = np.ones((n, n), dtype=bool)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            if ox == 0 and oy == 0:
                continue
            is_max &= rho >= np.roll(np.roll(rho, ox, axis=0), oy, axis=1)
    n_peaks_gt20 = int(np.sum(is_max & (rho > 20.0)))
    n_peaks_gt50 = int(np.sum(is_max & (rho > 50.0)))
    return {
        "top_halos": halos,
        "mean_core_radius_kpc": round(float(np.mean([h["r_core_hm_kpc"] for h in halos])), 2) if halos else 0.0,
        "max_overdensity": round(float(np.max(rho)), 2),
        "n_peaks_gt20": n_peaks_gt20,
        "n_peaks_gt50": n_peaks_gt50,
    }


def run_flrw_collapse(
    xi_kpc: float,
    delta_init: np.ndarray,
    varphi_init: np.ndarray,
    K2: np.ndarray,
    K: np.ndarray,
    dx: float,
    z_init: float = 50.0,
    n_steps: int = 900,
) -> tuple[np.ndarray, dict]:
    """Evolve 2D comoving FLRW Schrödinger-Poisson from z = z_init to z = 0."""
    t0_wall = time.perf_counter()
    nu = xi_kpc * V_CHAR
    a_init = 1.0 / (1.0 + z_init)

    # Exact Zel'dovich initial wavefunction: v_pec = -a * H * f * grad(varphi)
    # In comoving SP, v_comov = nu * grad(theta) / a^2 = -H * f * grad(varphi) => theta = -(a^2 * H * f / nu) * varphi
    phase_coeff = -(a_init * a_init * hubble_myr(a_init) * growth_rate_f(a_init)) / nu
    psi = np.sqrt(np.maximum(1.0 + delta_init, 1e-6)) * np.exp(1j * phase_coeff * varphi_init)
    # Normalize exact mean density = 1
    psi /= math.sqrt(float(np.mean(np.abs(psi) ** 2)))

    inv_k2 = np.zeros_like(K2)
    mask = K2 > 0.0
    inv_k2[mask] = -1.0 / K2[mask]

    # Uniform steps in ln(a) from ln(a_init) to 0 -> gives fine time resolution at early z
    a_edges = np.geomspace(a_init, 1.0, n_steps + 1)
    # Also ensure stability bound dt <= dx^2 * a^2 / (pi * nu) by sub-stepping if needed
    total_substeps = 0

    for i in range(n_steps):
        a0, a1 = float(a_edges[i]), float(a_edges[i + 1])
        a_mid = math.sqrt(a0 * a1)
        dt_step = (a1 - a0) / (a_mid * hubble_myr(a_mid))

        # Kinetic stability limit in comoving frame: dt_max = (dx^2 * a_mid^2) / (pi * nu)
        dt_kin_max = (dx * dx * a_mid * a_mid) / (math.pi * nu)
        n_sub = max(1, min(16, int(math.ceil(dt_step / max(0.8 * dt_kin_max, 1e-9)))))
        dt = dt_step / n_sub
        total_substeps += n_sub

        kin_phase = np.exp(-1j * 0.5 * (nu / (a_mid * a_mid)) * K2 * dt)
        pot_scale = POISSON_COEFF / a_mid
        inv_2nu = -1j * (0.5 * dt / nu)

        for _ in range(n_sub):
            rho = np.abs(psi) ** 2
            phi = np.real(np.fft.ifft2(pot_scale * inv_k2 * np.fft.fft2(rho - 1.0)))
            hp1 = np.exp(inv_2nu * phi)
            psi = np.fft.ifft2(np.fft.fft2(psi * hp1) * kin_phase)
            rho = np.abs(psi) ** 2
            phi = np.real(np.fft.ifft2(pot_scale * inv_k2 * np.fft.fft2(rho - 1.0)))
            psi *= np.exp(inv_2nu * phi)

    rho_end = np.abs(psi) ** 2
    mean_rho = float(np.mean(rho_end))
    delta_end = rho_end - 1.0
    k_bins, p_nl = compute_radial_power_spectrum(delta_end, K, dx)
    halo_stats = measure_top_halo_cores(rho_end, dx, n_top=3)

    # Analytical comoving Jeans scale at z = 0
    k_j_z0_mpc = ((6.0 * OMEGA_M * (H0_MYR ** 2)) / (nu ** 2)) ** 0.25 * 1000.0
    m_eff_ev = 1e-22 * (HBAR_OVER_M_AT_1E22EV / nu)

    # Filtered variance sigma(R) at R = 50, 100, 200 kpc (Gaussian top-hat proxy)
    dk = np.fft.fft2(delta_end)
    sigmas = {}
    for r_kpc in (50.0, 100.0, 200.0):
        w_k = np.exp(-0.5 * K2 * (r_kpc ** 2))
        d_filt = np.real(np.fft.ifft2(dk * w_k))
        sigmas[f"sigma_{int(r_kpc)}kpc"] = round(float(np.std(d_filt)), 4)

    return rho_end, {
        "xi_kpc": xi_kpc,
        "nu_kin_kpc2_myr": round(nu, 5),
        "m_eff_ev": float(f"{m_eff_ev:.3e}"),
        "k_jeans_z0_mpc_inv": round(k_j_z0_mpc, 2),
        "lambda_jeans_z0_kpc": round(2000.0 * math.pi / k_j_z0_mpc, 1),
        "total_substeps": total_substeps,
        "mass_rel_drift": abs(mean_rho - 1.0),
        "wall_s": round(time.perf_counter() - t0_wall, 2),
        "rms_delta_z0": round(float(np.std(delta_end)), 3),
        "filtered_sigmas": sigmas,
        "halo_stats": halo_stats,
        "k_mpc": [round(float(x), 2) for x in k_bins],
        "p_nl_kpc2": [float(f"{x:.4e}") for x in p_nl],
    }


def write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_side_by_side_cosmic_web(path: Path, rho_left: np.ndarray, rho_right: np.ndarray) -> None:
    """Render 256x520 side-by-side log10(rho) comparison: CDM-like (left) vs Wind xi=0.20 kpc (right)."""
    stops = np.array([
        [0.00, 4, 6, 18],
        [0.25, 32, 18, 96],
        [0.50, 128, 36, 124],
        [0.72, 224, 96, 48],
        [0.90, 252, 204, 84],
        [1.00, 255, 255, 238],
    ])

    def to_rgb(rho: np.ndarray) -> np.ndarray:
        # Map log10(rho) from -1.0 (voids) to +2.0 (collapsed cores, delta ~ 100)
        t = (np.log10(np.maximum(rho, 0.1)) + 1.0) / 3.0
        t = np.clip(t, 0.0, 1.0).T[::-1, :]
        out = np.zeros((rho.shape[0], rho.shape[1], 3), dtype=np.uint8)
        for c in range(3):
            out[:, :, c] = np.interp(t, stops[:, 0], stops[:, c + 1]).astype(np.uint8)
        return out

    left = to_rgb(rho_left)
    right = to_rgb(rho_right)
    divider = np.full((left.shape[0], 8, 3), 240, dtype=np.uint8)
    combined = np.concatenate([left, divider, right], axis=1)
    write_png_rgb(path, combined)


def main() -> None:
    print("=" * 88)
    print("EXPERIMENT 46: FLRW NON-LINEAR SCHRODINGER-POISSON COLLAPSE (z = 50 -> 0)")
    print("Box: L = 2.0 Mpc (256^2, dx = 7.8125 kpc), Flat LCDM Background, Fixed Cosmic Seed")
    print("=" * 88)

    n_grid = 256
    l_box = 2000.0
    dx = l_box / n_grid
    delta_i, varphi_i, K2, K = make_initial_fields(n_grid, l_box, z_init=50.0, seed=42)
    print(f"Initial z=50 field: std(delta_i) = {np.std(delta_i):.4f}, max(delta_i) = {np.max(delta_i):.4f}\n")

    xi_list = [0.02, 0.05, 0.10, 0.20]
    runs = []
    rhos = {}
    for xi in xi_list:
        rho_end, res = run_flrw_collapse(xi, delta_i, varphi_i, K2, K, dx, z_init=50.0, n_steps=600)
        runs.append(res)
        rhos[xi] = rho_end
        hs = res["halo_stats"]
        fs = res["filtered_sigmas"]
        print(
            f"  xi={xi:4.2f} kpc (m_eff={res['m_eff_ev']:.1e} eV, k_J={res['k_jeans_z0_mpc_inv']:4.1f}/Mpc) | "
            f"max_rho={hs['max_overdensity']:6.1f} | r_core={hs['mean_core_radius_kpc']:5.1f} kpc | "
            f"peaks(>20)={hs['n_peaks_gt20']:3d} | sig50={fs['sigma_50kpc']:.3f} | "
            f"dM/M={res['mass_rel_drift']:.1e} | {res['wall_s']:.1f}s"
        )

    # Compute P_NL(k) / P_NL(k; xi=0.02 CDM-ref) and half-mode scale k_1/2
    k_arr = np.array(runs[0]["k_mpc"])
    p_ref = np.array(runs[0]["p_nl_kpc2"])
    print("\n--- NON-LINEAR POWER SPECTRUM SUPPRESSION P_NL(k; xi) / P_NL(k; 0.02 kpc) ---")
    suppression_summary = {}
    for res in runs[1:]:
        p_cur = np.array(res["p_nl_kpc2"])
        ratio = p_cur / np.maximum(p_ref, 1e-30)
        # Find half-mode k_1/2 where ratio drops below 0.50
        k_half = None
        for j in range(len(k_arr) - 1):
            if ratio[j] >= 0.50 > ratio[j + 1]:
                frac = (ratio[j] - 0.50) / max(ratio[j] - ratio[j + 1], 1e-30)
                k_half = float(k_arr[j] + frac * (k_arr[j + 1] - k_arr[j]))
                break
        suppression_summary[str(res["xi_kpc"])] = {
            "k_half_mpc_inv": round(k_half, 2) if k_half is not None else None,
            "ratio_at_10Mpc": round(float(np.interp(10.0, k_arr, ratio)), 3),
            "ratio_at_30Mpc": round(float(np.interp(30.0, k_arr, ratio)), 3),
            "ratio_at_60Mpc": round(float(np.interp(60.0, k_arr, ratio)), 3),
        }
        print(
            f"  xi={res['xi_kpc']:4.2f} kpc | k_1/2 = {str(round(k_half, 1)) if k_half else '>100':>5s} Mpc^-1 | "
            f"P/P_CDM at k=10: {suppression_summary[str(res['xi_kpc'])]['ratio_at_10Mpc']:.3f}, "
            f"k=30: {suppression_summary[str(res['xi_kpc'])]['ratio_at_30Mpc']:.3f}, "
            f"k=60: {suppression_summary[str(res['xi_kpc'])]['ratio_at_60Mpc']:.3f}"
        )

    png_path = FIGURES_DIR / "exp46_flrw_cosmic_web_cdm_vs_wind.png"
    render_side_by_side_cosmic_web(png_path, rhos[0.02], rhos[0.20])
    print(f"\nSaved side-by-side cosmic web PNG: {png_path}")

    ts_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"46_flrw_sp_collapse_{ts_id}"
    payload = {
        "run_id": run_id,
        "box_kpc": l_box,
        "N": n_grid,
        "z_init": 50.0,
        "runs": runs,
        "suppression_vs_0p02": suppression_summary,
        "cosmic_web_png": str(png_path),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {out_file}")


if __name__ == "__main__":
    main()
