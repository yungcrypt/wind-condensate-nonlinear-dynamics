"""Experiment 45: High-Resolution 2D Self-Gravitating El Gordo & Baby Bullet SP Mergers
+ Signed Leading-Offset Universality Audit + 512^2 Lensing & Vortex Map.

Pushes Frontier 1 (Full 2D Live Schrödinger-Poisson Backreaction) across:
  1. El Gordo (ACT-CL J0102-4915, 1.5:1 mass ratio, v_rel = 2600 km/s, b = 200 kpc,
     t = -150 -> +300 Myr, JWST PEARLS observed offset 5-9 kpc):
     - Sweeps xi in {25, 40, 60} kpc on 256^2 + 512^2 high-resolution run at xi = 25 kpc.
     - Tracks signed leading/lagging offsets (dx, dy) for BOTH NW and SE clusters
       along the full trajectory t = -150 -> +300 Myr.
     - Measures inter-cluster tidal bridge surface density contrast and quantized
       vortex/antivortex nucleation in BOTH halos.
  2. Baby Bullet (MACS J0025.4-1222, 1:1 equal-mass merger, v_rel = 2000 km/s,
     b = 150 kpc, t = -150 -> +250 Myr, obs < 20 kpc):
     - Tests whether the positive leading-offset slingshot (dx > 0, opposite to SIDM drag)
       is universal across 10:1 (Bullet), 1.5:1 (El Gordo), and 1:1 (Baby Bullet).
  3. Renders a pure-Python 512x512 RGB PNG lensing convergence + BCG + vortex map.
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

KMS_TO_KPC_MYR = 1.022712165e-3
G_KPC_MYR = 4.49850215e-12
F_BARYON = 0.15
V_CHAR = 1000.0 * KMS_TO_KPC_MYR


def make_2d_grid(n: int, l_box: float, r_soft_poisson: float) -> dict:
    dx = l_box / n
    coords = -0.5 * l_box + np.arange(n, dtype=np.float64) * dx
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    k1d = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(k1d, k1d, indexing="ij")
    K2 = KX * KX + KY * KY
    K = np.sqrt(K2)
    G_kernel = np.zeros_like(K)
    mask = K > 0.0
    G_kernel[mask] = -(2.0 * math.pi * G_KPC_MYR / K[mask]) * np.exp(-K[mask] * r_soft_poisson)
    return {
        "N": n, "L": l_box, "dx": dx, "coords": coords,
        "X": X, "Y": Y, "KX": KX, "KY": KY, "K2": K2, "G_kernel": G_kernel,
    }


def solve_poisson_2d(sigma: np.ndarray, grid: dict) -> np.ndarray:
    return np.real(np.fft.ifft2(grid["G_kernel"] * np.fft.fft2(sigma)))


def baryon_potential_2d(
    grid: dict,
    pos1: tuple[float, float],
    pos2: tuple[float, float],
    m1_b: float,
    m2_b: float,
    rs1: float,
    rs2: float,
) -> np.ndarray:
    X, Y, L = grid["X"], grid["Y"], grid["L"]
    dx1 = (X - pos1[0] + 0.5 * L) % L - 0.5 * L
    dy1 = (Y - pos1[1] + 0.5 * L) % L - 0.5 * L
    dx2 = (X - pos2[0] + 0.5 * L) % L - 0.5 * L
    dy2 = (Y - pos2[1] + 0.5 * L) % L - 0.5 * L
    return (
        -G_KPC_MYR * m1_b / np.sqrt(dx1 * dx1 + dy1 * dy1 + rs1 * rs1)
        - G_KPC_MYR * m2_b / np.sqrt(dx2 * dx2 + dy2 * dy2 + rs2 * rs2)
    )


def sample_accel_at_point(phi: np.ndarray, grid: dict, pos: tuple[float, float]) -> tuple[float, float]:
    phi_k = np.fft.fft2(phi)
    ax_grid = -np.real(np.fft.ifft2(1j * grid["KX"] * phi_k))
    ay_grid = -np.real(np.fft.ifft2(1j * grid["KY"] * phi_k))
    n, L, dx = grid["N"], grid["L"], grid["dx"]
    fx = ((pos[0] + 0.5 * L) % L) / dx
    fy = ((pos[1] + 0.5 * L) % L) / dx
    ix, iy = int(math.floor(fx)) % n, int(math.floor(fy)) % n
    tx, ty = fx - math.floor(fx), fy - math.floor(fy)
    ix1, iy1 = (ix + 1) % n, (iy + 1) % n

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
    n_iter: int = 75,
) -> tuple[np.ndarray, dict[str, float]]:
    X, Y, dx = grid["X"], grid["Y"], grid["dx"]
    R2 = X * X + Y * Y
    psi = np.exp(-0.5 * R2 / (init_sigma * init_sigma)).astype(np.float64)
    psi *= math.sqrt(m_cond / float(np.sum(psi * psi) * dx * dx))

    phi_b = -G_KPC_MYR * m_baryon / np.sqrt(R2 + rs_baryon * rs_baryon)
    dtau = min(2.0, 0.25 * (init_sigma ** 2) / max(nu, 1.0))
    kin_decay = np.exp(-0.5 * nu * grid["K2"] * dtau)

    for _ in range(n_iter):
        rho = psi * psi
        phi = solve_poisson_2d(rho, grid) + phi_b
        phi_shift = phi - float(np.min(phi))
        half_pot = np.exp(-0.5 * (dtau / nu) * phi_shift)
        psi = psi * half_pot
        psi = np.real(np.fft.ifft2(np.fft.fft2(psi) * kin_decay))
        psi = psi * half_pot
        psi = np.maximum(psi, 0.0)
        psi *= math.sqrt(m_cond / float(np.sum(psi * psi) * dx * dx))

    rho = psi * psi
    peak = float(np.max(rho))
    R = np.sqrt(R2)
    mask_half = rho >= 0.5 * peak
    r_core = float(np.max(R[mask_half])) if np.any(mask_half) else dx
    return psi, {"sigma_peak": peak, "r_core_hm_kpc": round(r_core, 2)}


def shift_and_boost(
    psi_centered: np.ndarray,
    grid: dict,
    center: tuple[float, float],
    vel: tuple[float, float],
    nu: float,
) -> np.ndarray:
    psi_k = np.fft.fft2(psi_centered)
    psi_shifted = np.fft.ifft2(psi_k * np.exp(-1j * (grid["KX"] * center[0] + grid["KY"] * center[1])))
    L = grid["L"]
    dx_c = (grid["X"] - center[0] + 0.5 * L) % L - 0.5 * L
    dy_c = (grid["Y"] - center[1] + 0.5 * L) % L - 0.5 * L
    return psi_shifted * np.exp(1j * (vel[0] * dx_c + vel[1] * dy_c) / nu)


def locate_peak_near(rho: np.ndarray, grid: dict, center: tuple[float, float], radius: float = 220.0) -> tuple[float, float, float, float]:
    """Return (x_peak, y_peak, off_x, off_y) around center using 2D quadratic sub-grid interpolation."""
    X, Y, L, dx, n = grid["X"], grid["Y"], grid["L"], grid["dx"], grid["N"]
    dxg = (X - center[0] + 0.5 * L) % L - 0.5 * L
    dyg = (Y - center[1] + 0.5 * L) % L - 0.5 * L
    R = np.sqrt(dxg * dxg + dyg * dyg)
    masked = np.where(R <= radius, rho, -1.0)
    ix, iy = divmod(int(np.argmax(masked)), n)
    ix_m, ix_p = (ix - 1) % n, (ix + 1) % n
    iy_m, iy_p = (iy - 1) % n, (iy + 1) % n
    denom_x = rho[ix_m, iy] - 2.0 * rho[ix, iy] + rho[ix_p, iy]
    denom_y = rho[ix, iy_m] - 2.0 * rho[ix, iy] + rho[ix, iy_p]
    sx = 0.5 * (rho[ix_m, iy] - rho[ix_p, iy]) / denom_x if abs(denom_x) > 1e-18 else 0.0
    sy = 0.5 * (rho[ix, iy_m] - rho[ix, iy_p]) / denom_y if abs(denom_y) > 1e-18 else 0.0
    sx = max(-0.5, min(0.5, float(sx)))
    sy = max(-0.5, min(0.5, float(sy)))
    xp = float(X[ix, iy] + sx * dx)
    yp = float(Y[ix, iy] + sy * dx)
    off_x = ((xp - center[0] + 0.5 * L) % L) - 0.5 * L
    off_y = ((yp - center[1] + 0.5 * L) % L) - 0.5 * L
    return xp, yp, off_x, off_y


def find_vortices(psi: np.ndarray, grid: dict, density_floor_frac: float = 1e-3) -> dict:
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
    pos_idx = np.argwhere((w > 0) & valid)
    neg_idx = np.argwhere((w < 0) & valid)
    return {
        "n_vortex": int(len(pos_idx)),
        "n_antivortex": int(len(neg_idx)),
        "n_total": int(len(pos_idx) + len(neg_idx)),
        "net_charge": int(len(pos_idx) - len(neg_idx)),
        "pos_coords": [(int(i), int(j)) for i, j in pos_idx],
        "neg_coords": [(int(i), int(j)) for i, j in neg_idx],
    }


def write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Pure-Python 24-bit RGB PNG writer (zero external dependencies)."""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_lensing_vortex_png(
    path: Path,
    rho_tot: np.ndarray,
    grid: dict,
    pos1: tuple[float, float],
    pos2: tuple[float, float],
    peak1: tuple[float, float],
    peak2: tuple[float, float],
    vort1: dict,
    vort2: dict,
) -> None:
    """Render a 512x512 log-lensing convergence map with BCG, lensing peak, and vortex markers."""
    n = grid["N"]
    L = grid["L"]
    dx = grid["dx"]
    # Log-stretched surface density over 4 decades (transposed so x = horizontal, y = vertical up)
    rho_max = float(np.max(rho_tot))
    log_norm = (np.log10(np.maximum(rho_tot, rho_max * 1e-4)) - math.log10(rho_max * 1e-4)) / 4.0
    log_norm = np.clip(log_norm, 0.0, 1.0)

    # Magma-inspired perceptual colormap (dark navy -> purple -> orange -> bright yellow-white)
    stops = np.array([
        [0.00, 6, 8, 24],
        [0.25, 58, 16, 108],
        [0.50, 162, 42, 104],
        [0.75, 238, 118, 42],
        [0.92, 252, 212, 92],
        [1.00, 255, 252, 235],
    ])
    t = log_norm.T[::-1, :]  # (y_img, x_img) with +y upward
    rgb = np.zeros((n, n, 3), dtype=np.uint8)
    for c in range(3):
        rgb[:, :, c] = np.interp(t, stops[:, 0], stops[:, c + 1]).astype(np.uint8)

    def world_to_px(xw: float, yw: float) -> tuple[int, int]:
        ix = int(round(((xw + 0.5 * L) % L) / dx)) % n
        iy = int(round(((yw + 0.5 * L) % L) / dx)) % n
        return ix, (n - 1 - iy)

    def draw_cross(px: int, py: int, r: int, color: tuple[int, int, int]) -> None:
        for d in range(-r, r + 1):
            for w in (-1, 0, 1):
                if 0 <= py + w < n and 0 <= px + d < n:
                    rgb[py + w, px + d] = color
                if 0 <= py + d < n and 0 <= px + w < n:
                    rgb[py + d, px + w] = color

    def draw_ring(px: int, py: int, r: int, color: tuple[int, int, int]) -> None:
        for dy in range(-r - 1, r + 2):
            for dxp in range(-r - 1, r + 2):
                dist = math.hypot(dxp, dy)
                if abs(dist - r) <= 0.9:
                    yy, xx = py + dy, px + dxp
                    if 0 <= yy < n and 0 <= xx < n:
                        rgb[yy, xx] = color

    # Draw quantized vortices (green = +1, red = -1)
    for vdict in (vort1, vort2):
        for ix, iy in vdict["pos_coords"]:
            draw_ring(ix, n - 1 - iy, 4, (60, 255, 110))
        for ix, iy in vdict["neg_coords"]:
            draw_ring(ix, n - 1 - iy, 4, (255, 65, 65))

    # Draw BCG galaxy centroids (white cross) and lensing peaks (cyan ring)
    for p_bcg, p_lens in ((pos1, peak1), (pos2, peak2)):
        bx, by = world_to_px(*p_bcg)
        lx, ly = world_to_px(*p_lens)
        draw_cross(bx, by, 7, (255, 255, 255))
        draw_ring(lx, ly, 9, (0, 240, 255))

    write_png_rgb(path, rgb)


def run_cluster_merger(
    cfg: dict,
    xi_kpc: float,
    n_grid: int = 256,
    l_box: float = 4000.0,
    track_history: bool = False,
    save_png_path: Path | None = None,
) -> dict:
    t0_wall = time.perf_counter()
    m1, m2 = cfg["m1"], cfg["m2"]
    rs1, rs2 = cfg["rs1"], cfg["rs2"]
    r_soft = cfg["r_soft_poisson"]
    v_rel = cfg["v_rel_kms"] * KMS_TO_KPC_MYR
    b_kpc = cfg["b_kpc"]
    t_start, t_end = cfg["t_start"], cfg["t_end"]

    grid = make_2d_grid(n_grid, l_box, r_soft)
    dx = grid["dx"]
    nu = xi_kpc * V_CHAR

    v1_x = -v_rel * (m2 / (m1 + m2))
    v2_x = +v_rel * (m1 / (m1 + m2))
    m1_c, m1_b = (1.0 - F_BARYON) * m1, F_BARYON * m1
    m2_c, m2_b = (1.0 - F_BARYON) * m2, F_BARYON * m2

    psi1_gs, gs1 = relax_soliton_ground_state(grid, m1_c, m1_b, rs1, nu, init_sigma=rs1)
    psi2_gs, gs2 = relax_soliton_ground_state(grid, m2_c, m2_b, rs2, nu, init_sigma=rs2)

    pos1 = [v1_x * t_start, -b_kpc * (m2 / (m1 + m2))]
    pos2 = [v2_x * t_start, +b_kpc * (m1 / (m1 + m2))]
    vel1 = [v1_x, 0.0]
    vel2 = [v2_x, 0.0]

    psi1 = shift_and_boost(psi1_gs, grid, (pos1[0], pos1[1]), (vel1[0], vel1[1]), nu)
    psi2 = shift_and_boost(psi2_gs, grid, (pos2[0], pos2[1]), (vel2[0], vel2[1]), nu)

    t_span = t_end - t_start
    dt_kin = (dx * dx) / (math.pi * max(nu, 1.0))
    n_steps = max(300, min(1400, int(math.ceil(t_span / min(0.8 * dt_kin, 0.9)))))
    dt = t_span / n_steps
    kin_phase = np.exp(-1j * 0.5 * nu * grid["K2"] * dt)
    inv_2nu = -1j * (0.5 * dt / nu)

    m_init = float(np.sum(np.abs(psi1) ** 2 + np.abs(psi2) ** 2) * dx * dx)
    history = []
    sample_every = max(1, n_steps // 15)

    t = t_start
    for step in range(n_steps):
        rho_c = np.abs(psi1) ** 2 + np.abs(psi2) ** 2
        phi_tot = solve_poisson_2d(rho_c, grid) + baryon_potential_2d(grid, (pos1[0], pos1[1]), (pos2[0], pos2[1]), m1_b, m2_b, rs1, rs2)

        ax1, ay1 = sample_accel_at_point(phi_tot, grid, (pos1[0], pos1[1]))
        ax2, ay2 = sample_accel_at_point(phi_tot, grid, (pos2[0], pos2[1]))
        vel1[0] += 0.5 * dt * ax1
        vel1[1] += 0.5 * dt * ay1
        vel2[0] += 0.5 * dt * ax2
        vel2[1] += 0.5 * dt * ay2
        pos1[0] += dt * vel1[0]
        pos1[1] += dt * vel1[1]
        pos2[0] += dt * vel2[0]
        pos2[1] += dt * vel2[1]

        hp1 = np.exp(inv_2nu * phi_tot)
        psi1 = np.fft.ifft2(np.fft.fft2(psi1 * hp1) * kin_phase)
        psi2 = np.fft.ifft2(np.fft.fft2(psi2 * hp1) * kin_phase)

        rho_c = np.abs(psi1) ** 2 + np.abs(psi2) ** 2
        phi_tot = solve_poisson_2d(rho_c, grid) + baryon_potential_2d(grid, (pos1[0], pos1[1]), (pos2[0], pos2[1]), m1_b, m2_b, rs1, rs2)
        hp2 = np.exp(inv_2nu * phi_tot)
        psi1 *= hp2
        psi2 *= hp2

        ax1, ay1 = sample_accel_at_point(phi_tot, grid, (pos1[0], pos1[1]))
        ax2, ay2 = sample_accel_at_point(phi_tot, grid, (pos2[0], pos2[1]))
        vel1[0] += 0.5 * dt * ax1
        vel1[1] += 0.5 * dt * ay1
        vel2[0] += 0.5 * dt * ax2
        vel2[1] += 0.5 * dt * ay2
        t += dt

        if track_history and (step % sample_every == 0 or step == n_steps - 1):
            _, _, ox2, oy2 = locate_peak_near(rho_c, grid, (pos2[0], pos2[1]))
            _, _, ox1, oy1 = locate_peak_near(rho_c, grid, (pos1[0], pos1[1]))
            # Cluster 2 moves in +x (leading = +ox2); Cluster 1 moves in -x (leading = -ox1)
            history.append({
                "t_myr": round(t, 1),
                "c2_lead_x_kpc": round(ox2, 2),
                "c2_dr_kpc": round(math.hypot(ox2, oy2), 2),
                "c1_lead_x_kpc": round(-ox1, 2),
                "c1_dr_kpc": round(math.hypot(ox1, oy1), 2),
            })

    rho_end = np.abs(psi1) ** 2 + np.abs(psi2) ** 2
    m_end = float(np.sum(rho_end) * dx * dx)
    pk2 = np.abs(np.fft.fft2(psi2)) ** 2
    nyq = float(max(np.max(pk2[n_grid // 2, :]), np.max(pk2[:, n_grid // 2])) / max(float(np.max(pk2)), 1e-300))

    p1x, p1y, ox1, oy1 = locate_peak_near(rho_end, grid, (pos1[0], pos1[1]))
    p2x, p2y, ox2, oy2 = locate_peak_near(rho_end, grid, (pos2[0], pos2[1]))

    # Inter-cluster tidal bridge surface density at midpoint vs. outer perpendicular control
    mid_x = 0.5 * (pos1[0] + pos2[0])
    mid_y = 0.5 * (pos1[1] + pos2[1])
    X, Y, L = grid["X"], grid["Y"], grid["L"]
    r_mid = np.sqrt(((X - mid_x + 0.5 * L) % L - 0.5 * L) ** 2 + ((Y - mid_y + 0.5 * L) % L - 0.5 * L) ** 2)
    r_ctrl = np.sqrt(((X - mid_x + 0.5 * L) % L - 0.5 * L) ** 2 + ((Y - (mid_y + 800.0) + 0.5 * L) % L - 0.5 * L) ** 2)
    sigma_bridge = float(np.mean(rho_end[r_mid <= 150.0]))
    sigma_ctrl = float(np.mean(rho_end[r_ctrl <= 150.0]))
    bridge_contrast = sigma_bridge / max(sigma_ctrl, 1e-30)
    bridge_peak_frac = sigma_bridge / float(np.max(rho_end))

    vort1 = find_vortices(psi1, grid)
    vort2 = find_vortices(psi2, grid)

    if save_png_path is not None:
        render_lensing_vortex_png(save_png_path, rho_end, grid, (pos1[0], pos1[1]), (pos2[0], pos2[1]), (p1x, p1y), (p2x, p2y), vort1, vort2)

    return {
        "cluster": cfg["name"],
        "mass_ratio": round(m1 / m2, 2),
        "xi_kpc": xi_kpc,
        "N": n_grid,
        "dx_kpc": dx,
        "nyquist_2d": nyq,
        "mass_rel_drift": abs(m_end - m_init) / m_init,
        "wall_s": round(time.perf_counter() - t0_wall, 2),
        "c1_r_core_kpc": gs1["r_core_hm_kpc"],
        "c2_r_core_kpc": gs2["r_core_hm_kpc"],
        # Signed leading offset along each cluster's own velocity vector (>0 = leads galaxies, <0 = lags)
        "c1_lead_x_kpc": round(-ox1, 2),
        "c1_dr_2d_kpc": round(math.hypot(ox1, oy1), 2),
        "c2_lead_x_kpc": round(+ox2, 2),
        "c2_dr_2d_kpc": round(math.hypot(ox2, oy2), 2),
        "bridge_peak_frac": round(bridge_peak_frac, 4),
        "bridge_contrast_vs_bg": round(bridge_contrast, 2),
        "vortices_c1": {k: v for k, v in vort1.items() if not k.endswith("_coords")},
        "vortices_c2": {k: v for k, v in vort2.items() if not k.endswith("_coords")},
        "history": history,
    }


def main() -> None:
    print("=" * 88)
    print("EXPERIMENT 45: EL GORDO (1.5:1) & BABY BULLET (1:1) 2D SELF-GRAVITATING SP MERGERS")
    print("=" * 88)

    el_gordo = {
        "name": "El Gordo (ACT-CL J0102-4915)",
        "m1": 1.30e15, "m2": 8.50e14, "rs1": 240.0, "rs2": 200.0,
        "r_soft_poisson": 180.0, "v_rel_kms": 2600.0, "b_kpc": 200.0,
        "t_start": -150.0, "t_end": 300.0,
    }
    baby_bullet = {
        "name": "Baby Bullet (MACS J0025.4-1222)",
        "m1": 2.50e14, "m2": 2.50e14, "rs1": 160.0, "rs2": 160.0,
        "r_soft_poisson": 150.0, "v_rel_kms": 2000.0, "b_kpc": 150.0,
        "t_start": -150.0, "t_end": 250.0,
    }

    print("\n--- PART A: El Gordo (1.5:1, v=2600 km/s, b=200 kpc, t=+300 Myr) on 256^2 ---")
    eg_runs = []
    for xi in [25.0, 40.0, 60.0]:
        r = run_cluster_merger(el_gordo, xi_kpc=xi, n_grid=256)
        eg_runs.append(r)
        print(
            f"  xi={xi:4.0f} kpc | NW lead={r['c1_lead_x_kpc']:+6.2f} (dr={r['c1_dr_2d_kpc']:5.2f}) | "
            f"SE lead={r['c2_lead_x_kpc']:+6.2f} (dr={r['c2_dr_2d_kpc']:5.2f}) kpc | "
            f"bridge={r['bridge_contrast_vs_bg']:5.1f}x | vort(NW,SE)=({r['vortices_c1']['n_total']:2d},{r['vortices_c2']['n_total']:2d}) | "
            f"Nyq={r['nyquist_2d']:.1e} | {r['wall_s']:.1f}s"
        )

    print("\n--- PART B: High-Res 512^2 El Gordo (xi=25 kpc) + Slingshot History + Lensing Map ---")
    png_path = FIGURES_DIR / "exp45_el_gordo_2d_sp_lensing_vortices.png"
    eg_512 = run_cluster_merger(el_gordo, xi_kpc=25.0, n_grid=512, track_history=True, save_png_path=png_path)
    print(
        f"  512^2 xi=25 kpc | NW lead={eg_512['c1_lead_x_kpc']:+6.2f} (dr={eg_512['c1_dr_2d_kpc']:5.2f}) | "
        f"SE lead={eg_512['c2_lead_x_kpc']:+6.2f} (dr={eg_512['c2_dr_2d_kpc']:5.2f}) kpc | "
        f"bridge={eg_512['bridge_contrast_vs_bg']:5.1f}x | vort(NW,SE)=({eg_512['vortices_c1']['n_total']:2d},{eg_512['vortices_c2']['n_total']:2d}) | "
        f"Nyq={eg_512['nyquist_2d']:.1e} | {eg_512['wall_s']:.1f}s"
    )
    print("  Slingshot trajectory (SE & NW signed leading offset vs time):")
    for h in eg_512["history"]:
        print(f"    t={h['t_myr']:+6.1f} Myr | NW_lead={h['c1_lead_x_kpc']:+6.2f} kpc | SE_lead={h['c2_lead_x_kpc']:+6.2f} kpc")

    print("\n--- PART C: Baby Bullet (1:1, v=2000 km/s, b=150 kpc, t=+250 Myr) on 256^2 ---")
    bb_runs = []
    for xi in [25.0, 40.0, 60.0]:
        r = run_cluster_merger(baby_bullet, xi_kpc=xi, n_grid=256)
        bb_runs.append(r)
        print(
            f"  xi={xi:4.0f} kpc | C1 lead={r['c1_lead_x_kpc']:+6.2f} (dr={r['c1_dr_2d_kpc']:5.2f}) | "
            f"C2 lead={r['c2_lead_x_kpc']:+6.2f} (dr={r['c2_dr_2d_kpc']:5.2f}) kpc | "
            f"bridge={r['bridge_contrast_vs_bg']:5.1f}x | vort=({r['vortices_c1']['n_total']:2d},{r['vortices_c2']['n_total']:2d}) | "
            f"Nyq={r['nyquist_2d']:.1e} | {r['wall_s']:.1f}s"
        )

    ts_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"45_2d_sp_el_gordo_{ts_id}"
    payload = {
        "run_id": run_id,
        "el_gordo_256": eg_runs,
        "el_gordo_512": eg_512,
        "baby_bullet_256": bb_runs,
        "lensing_map_png": str(png_path),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved report: {out_file}")
    print(f"Saved 512x512 lensing & vortex PNG: {png_path}")


if __name__ == "__main__":
    main()
