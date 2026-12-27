"""Pure-Python PDF 1.4 vector figure generator for Paper IV.

Reads verified JSON outputs from results/ and embeds the FLRW cosmic web PNG
raster directly as a native PDF /Image XObject (zero external dependencies).
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []
        self.images: list[tuple[str, int, int, bytes]] = []

    def color_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def color_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def linewidth(self, lw: float) -> None:
        self.ops.append(f"{lw:.2f} w")

    def dash(self, pattern: str = "") -> None:
        self.ops.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.ops.append(" ".join(cmd))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def diamond(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx:.2f} {cy + r:.2f} m {cx + r:.2f} {cy:.2f} l {cx:.2f} {cy - r:.2f} l {cx - r:.2f} {cy:.2f} l h {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", angle_deg: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * (0.54 if bold else 0.50)
        if align == "center":
            x -= 0.5 * est_w if angle_deg == 0.0 else 0.0
        elif align == "right":
            x -= est_w if angle_deg == 0.0 else 0.0
        if angle_deg == 0.0:
            self.ops.append(f"BT {font} {size:.1f} Tf {x:.2f} {y:.2f} Td ({esc(s)}) Tj ET")
        else:
            rad = math.radians(angle_deg)
            c, sn = math.cos(rad), math.sin(rad)
            # Center along rotated axis if requested
            if align == "center":
                x -= 0.5 * est_w * c
                y -= 0.5 * est_w * sn
            self.ops.append(
                f"BT {font} {size:.1f} Tf {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} {x:.2f} {y:.2f} Tm ({esc(s)}) Tj ET"
            )

    def embed_rgb_image(self, x: float, y: float, w: float, h: float, img_w: int, img_h: int, rgb_bytes: bytes) -> None:
        name = f"Im{len(self.images) + 1}"
        self.images.append((name, img_w, img_h, rgb_bytes))
        self.ops.append(f"q {w:.2f} 0 0 {h:.2f} {x:.2f} {y:.2f} cm /{name} Do Q")

    def save(self, path: Path) -> None:
        stream = "\n".join(self.ops).encode("latin-1")
        objs: list[bytes] = []

        # Obj 1: Catalog, Obj 2: Pages, Obj 3: Page, Obj 4: F1 Helvetica, Obj 5: F2 Helvetica-Bold, Obj 6: Content
        img_res = " ".join(f"/{name} {7 + idx} 0 R" for idx, (name, _, _, _) in enumerate(self.images))
        xobj_dict = f" /XObject << {img_res} >>" if self.images else ""

        objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >>{xobj_dict} >> /Contents 6 0 R >>".encode("latin-1")
        )
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream")

        for _, iw, ih, raw_rgb in self.images:
            comp = zlib.compress(raw_rgb, 6)
            hdr = (
                f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(comp)} >>\nstream\n"
            ).encode("latin-1")
            objs.append(hdr + comp + b"\nendstream")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objs, 1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(out)


def read_png_rgb(path: Path) -> tuple[int, int, bytes]:
    """Minimal pure-Python reader for uncompressed/zlib RGB PNGs produced by our scripts."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h = struct.unpack(">II", chunk[:8])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    row_bytes = w * 3
    rgb = bytearray()
    for y in range(h):
        start = y * (row_bytes + 1) + 1  # skip filter byte (0)
        rgb.extend(raw[start:start + row_bytes])
    return w, h, bytes(rgb)


def build_fig1() -> None:
    d1 = json.loads((RESULTS / "01_ssfm_continuum_convergence.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1)
    c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): Log-log temporal energy drift (4x per dt/2)
    px, py, pw, ph = 46, 36, 198, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(px, py, pw, ph, fill=False, stroke=True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) Strang-Split Energy Convergence", size=8.5, bold=True, align="center")
    c.text(px + pw / 2, 10, "Time step dt [Myr]", size=8.0, align="center")
    c.text(13, py + ph / 2, "Rel. Energy Drift |dE / E0|", size=8.0, align="center", angle_deg=90)

    xmin, xmax = math.log10(0.035), math.log10(0.28)
    ymin, ymax = -9.5, -6.0

    def map_a(dt: float, err: float) -> tuple[float, float]:
        ux = (math.log10(dt) - xmin) / (xmax - xmin)
        uy = (math.log10(err) - ymin) / (ymax - ymin)
        return px + ux * pw, py + uy * ph

    # Grid & ticks
    for tick in [0.05, 0.10, 0.20]:
        tx, _ = map_a(tick, 1e-8)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, f"{tick:.2f}", size=7.0, align="center")
    for p10 in [-9, -8, -7, -6]:
        _, ty = map_a(0.1, 10 ** p10)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 6, ty - 2.5, f"1e{p10}", size=6.8, align="right")

    rows = d1["stage2_temporal_splitting"][:3]
    pts_td = [map_a(r["dt_myr"], r["td_work_energy_rel_drift"]) for r in rows]
    pts_st = [map_a(r["dt_myr"], r["static_energy_rel_drift"]) for r in rows]

    # Reference O(dt^2) slope line
    c.color_stroke(0.55, 0.55, 0.55); c.linewidth(0.9); c.dash("3 2")
    p_ref1 = map_a(0.045, 1.4e-7 * (0.045 / 0.195) ** 2 * 3.5)
    p_ref2 = map_a(0.22, 1.4e-7 * (0.22 / 0.195) ** 2 * 3.5)
    c.line(p_ref1[0], p_ref1[1], p_ref2[0], p_ref2[1])
    c.dash("")
    c.color_fill(0.4, 0.4, 0.4); c.text(p_ref2[0] - 4, p_ref2[1] - 11, "O(dt^2) [4.000x]", size=6.8, align="right")

    c.color_stroke(0.09, 0.30, 0.62); c.color_fill(0.09, 0.30, 0.62); c.linewidth(1.4)
    c.polyline(pts_td)
    for x, y in pts_td:
        c.circle(x, y, 2.8, fill=True, stroke=False)

    c.color_stroke(0.82, 0.32, 0.08); c.color_fill(0.82, 0.32, 0.08); c.linewidth(1.4)
    c.polyline(pts_st)
    for x, y in pts_st:
        c.diamond(x, y, 3.2, fill=True, stroke=False)

    # Legend in Panel (a)
    c.color_fill(0.09, 0.30, 0.62); c.circle(px + 10, py + ph - 12, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 16, py + ph - 14.5, "Moving Phi(x,t) work-E", size=6.8)
    c.color_fill(0.82, 0.32, 0.08); c.diamond(px + 10, py + ph - 23, 2.8, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 16, py + ph - 25.5, "Static Phi(x) energy", size=6.8)
    c.color_fill(0.15, 0.45, 0.20); c.text(px + 6, py + 12, "GCI_fine = 0.0043%, dM/M = 8.8e-13", size=6.4, bold=True)

    # Panel (b): Stage 4 xi-bound drift (dx=7.81 vs dx=3.91 kpc)
    qx, qy, qw, qh = 298, 36, 206, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(qx, qy, qw, qh, fill=False, stroke=True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Continuum xi-Bound & Sloshing", size=8.5, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Healing length xi [kpc]", size=8.0, align="center")
    c.text(266, qy + qh / 2, "Bullet Peak Offset dr [kpc]", size=8.0, align="center", angle_deg=90)

    def map_b(xi: float, dr: float) -> tuple[float, float]:
        ux = (xi - 35.0) / (155.0 - 35.0)
        uy = min(dr, 92.0) / 92.0
        return qx + ux * qw, qy + uy * qh

    for xv in [40, 60, 80, 100, 120, 140]:
        tx, _ = map_b(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, qy, tx, qy + qh)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, qy, tx, qy - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, qy - 11, str(xv), size=7.0, align="center")
    for yv in [0, 15, 30, 50, 70, 90]:
        _, ty = map_b(40, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, str(yv), size=6.8, align="right")

    # 15 kpc Bullet falsification threshold
    _, y15 = map_b(40, 15.0)
    c.color_stroke(0.78, 0.12, 0.15); c.linewidth(1.0); c.dash("4 2")
    c.line(qx, y15, qx + qw, y15); c.dash("")
    c.color_fill(0.78, 0.12, 0.15); c.text(qx + qw - 3, y15 + 3, "15 kpc Bullet bound", size=6.5, align="right")

    sw = d1["stage4_xi_bound_sweep"]
    pts_512 = [map_b(r["xi_kpc"], r["observables"]["dr_peak_exact_kpc"]) for r in sw["dx_7p81_kpc"]]
    pts_1024 = [map_b(r["xi_kpc"], r["observables"]["dr_peak_exact_kpc"]) for r in sw["dx_3p91_kpc"]]

    c.color_stroke(0.09, 0.30, 0.62); c.linewidth(1.8); c.polyline(pts_512)
    c.color_stroke(0.92, 0.45, 0.08); c.linewidth(1.2); c.dash("3 2"); c.polyline(pts_1024); c.dash("")
    for x, y in pts_1024:
        c.color_fill(0.92, 0.45, 0.08); c.circle(x, y, 2.1, True, False)

    # Mark xi_max = 86.82 kpc
    xm, ym = map_b(sw["xi_max_3p91_kpc"], 15.0)
    c.color_fill(0.78, 0.12, 0.15); c.diamond(xm, ym, 3.6, True, False)
    c.text(xm - 2, ym + 34, "xi_max = 86.82 kpc", size=6.8, bold=True)
    c.text(xm - 2, ym + 25, "(drift = 0.007 kpc)", size=6.4)

    # Legend in Panel (b)
    c.color_stroke(0.09, 0.30, 0.62); c.linewidth(1.8); c.line(qx + 6, qy + qh - 11, qx + 20, qy + qh - 11)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 24, qy + qh - 13.5, "dx = 7.81 kpc (N=512)", size=6.6)
    c.color_stroke(0.92, 0.45, 0.08); c.linewidth(1.2); c.dash("3 2"); c.line(qx + 6, qy + qh - 21, qx + 20, qy + qh - 21); c.dash("")
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 24, qy + qh - 23.5, "dx = 3.91 kpc (N=1024)", size=6.6)

    c.save(PAPER / "fig1_continuum_convergence_and_sloshing.pdf")


def build_fig2() -> None:
    d2 = json.loads((RESULTS / "02_2d_sp_bullet_merger.json").read_text())
    d3 = json.loads((RESULTS / "03_2d_sp_el_gordo_baby_bullet.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1)
    c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): Signed Leading Offset (Mass-Ratio Dichotomy)
    px, py, pw, ph = 46, 36, 202, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(px, py, pw, ph, fill=False, stroke=True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) 2D SP Mass-Ratio Dichotomy", size=8.5, bold=True, align="center")
    c.text(px + pw / 2, 10, "Healing length xi [kpc]", size=8.0, align="center")
    c.text(13, py + ph / 2, "Signed Offset dx_lead [kpc]", size=8.0, align="center", angle_deg=90)

    def map_a(xi: float, dx_val: float) -> tuple[float, float]:
        ux = (xi - 20.0) / (85.0 - 20.0)
        uy = (dx_val - (-18.0)) / (72.0 - (-18.0))
        return px + ux * pw, py + uy * ph

    # Shaded SIDM lag zone (dx < 0)
    _, y0 = map_a(25, 0.0)
    c.color_fill(0.95, 0.94, 0.97)
    c.rect(px + 0.5, py + 0.5, pw - 1.0, y0 - py - 0.5, fill=True, stroke=False)
    c.color_stroke(0.3, 0.3, 0.3); c.linewidth(0.7); c.line(px, y0, px + pw, y0)
    c.color_fill(0.45, 0.35, 0.55); c.text(px + pw - 4, py + 5, "Lagging (SIDM drag < 0)", size=6.3, align="right")

    for xv in [25, 40, 60, 80]:
        tx, _ = map_a(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, str(xv), size=7.0, align="center")
    for yv in [-15, 0, 15, 30, 45, 60]:
        _, ty = map_a(25, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 5, ty - 2.5, f"{yv:+d}" if yv != 0 else "0", size=6.8, align="right")

    # +15 kpc bound
    _, y15 = map_a(25, 15.0)
    c.color_stroke(0.78, 0.12, 0.15); c.linewidth(0.9); c.dash("4 2")
    c.line(px, y15, px + pw, y15); c.dash("")

    # Bullet 10:1 head-on & off-axis (resolved xi = 40, 60, 80)
    ho = [r for r in d2["headon_b0"] if r["xi_kpc"] >= 40.0]
    oa = [r for r in d2["offaxis_b150"] if r["xi_kpc"] >= 40.0]
    pts_ho = [map_a(r["xi_kpc"], r["offset_xy_kpc"][0]) for r in ho]
    pts_oa = [map_a(r["xi_kpc"], r["offset_xy_kpc"][0]) for r in oa]
    bb = d3["baby_bullet_256"]
    pts_bb = [map_a(r["xi_kpc"], r["c1_lead_x_kpc"]) for r in bb]

    c.color_stroke(0.82, 0.22, 0.10); c.color_fill(0.82, 0.22, 0.10); c.linewidth(1.5)
    c.polyline(pts_oa)
    for x, y in pts_oa:
        c.circle(x, y, 2.8, True, False)

    c.color_stroke(0.90, 0.52, 0.10); c.color_fill(0.90, 0.52, 0.10); c.linewidth(1.2); c.dash("3 2")
    c.polyline(pts_ho); c.dash("")
    for x, y in pts_ho:
        c.diamond(x, y, 2.8, True, False)

    c.color_stroke(0.08, 0.42, 0.65); c.color_fill(0.08, 0.42, 0.65); c.linewidth(1.5)
    c.polyline(pts_bb)
    for x, y in pts_bb:
        c.circle(x, y, 2.8, True, False)

    # El Gordo apocenter marker (xi=25, 512^2)
    ex, ey = map_a(25.0, -0.19)
    c.color_fill(0.10, 0.58, 0.25); c.diamond(ex, ey, 3.3, True, False)

    # Legend Panel (a)
    c.color_fill(0.82, 0.22, 0.10); c.circle(px + 9, py + ph - 11, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 15, py + ph - 13.5, "Bullet 10:1 (b=150 kpc)", size=6.5)
    c.color_fill(0.90, 0.52, 0.10); c.diamond(px + 9, py + ph - 21, 2.6, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 15, py + ph - 23.5, "Bullet 10:1 (head-on)", size=6.5)
    c.color_fill(0.08, 0.42, 0.65); c.circle(px + 9, py + ph - 31, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 15, py + ph - 33.5, "Baby Bullet 1:1", size=6.5)
    c.color_fill(0.10, 0.58, 0.25); c.diamond(px + 9, py + ph - 41, 2.6, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 15, py + ph - 43.5, "El Gordo 1.5:1 (apocenter)", size=6.5)

    # Panel (b): Live 2D Self-Gravity Bound Tightening & Core Stripping
    qx, qy, qw, qh = 298, 36, 204, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(qx, qy, qw, qh, fill=False, stroke=True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Live Self-Gravity Tightening", size=8.5, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Healing length xi [kpc]", size=8.0, align="center")
    c.text(266, qy + qh / 2, "2D Offset dr_2D [kpc]", size=8.0, align="center", angle_deg=90)

    def map_b(xi: float, dr: float) -> tuple[float, float]:
        ux = (xi - 35.0) / (85.0 - 35.0)
        uy = dr / 78.0
        return qx + ux * qw, qy + uy * qh

    def map_ret(xi: float, ret: float) -> tuple[float, float]:
        ux = (xi - 35.0) / (85.0 - 35.0)
        uy = (ret - 0.25) / (0.75 - 0.25)
        return qx + ux * qw, qy + uy * qh

    for xv in [40, 50, 60, 70, 80]:
        tx, _ = map_b(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, qy, tx, qy + qh)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, qy, tx, qy - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, qy - 11, str(xv), size=7.0, align="center")
    for yv in [0, 15, 30, 45, 60, 75]:
        _, ty = map_b(40, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, str(yv), size=6.8, align="right")

    _, y15b = map_b(40, 15.0)
    c.color_stroke(0.78, 0.12, 0.15); c.linewidth(0.9); c.dash("4 2")
    c.line(qx, y15b, qx + qw, y15b); c.dash("")
    c.color_fill(0.78, 0.12, 0.15); c.text(qx + qw - 4, y15b - 9, "15 kpc bound -> xi <= 48-50 kpc", size=6.4, bold=True, align="right")

    pts_dr2d = [map_b(r["xi_kpc"], r["dr_peak_2d_kpc"]) for r in oa]
    pts_ret = [map_ret(r["xi_kpc"], r["core_retention"]) for r in oa]
    # 512^2 convergence point at xi=40
    p512 = map_b(40.0, d2["convergence_256_vs_512"]["n512"]["dr_peak_2d_kpc"])

    c.color_stroke(0.82, 0.22, 0.10); c.color_fill(0.82, 0.22, 0.10); c.linewidth(1.5)
    c.polyline(pts_dr2d)
    for x, y in pts_dr2d:
        c.circle(x, y, 2.8, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.diamond(p512[0], p512[1], 3.3, True, False)

    c.color_stroke(0.12, 0.52, 0.35); c.color_fill(0.12, 0.52, 0.35); c.linewidth(1.3); c.dash("3 2")
    c.polyline(pts_ret); c.dash("")
    for x, y in pts_ret:
        c.circle(x, y, 2.4, True, False)

    c.color_fill(0.82, 0.22, 0.10); c.circle(qx + 9, qy + qh - 11, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 15, qy + qh - 13.5, "2D SP offset dr_2D (256^2)", size=6.5)
    c.color_fill(0.1, 0.1, 0.1); c.diamond(qx + 9, qy + qh - 21, 2.6, True, False)
    c.text(qx + 15, qy + qh - 23.5, "512^2 check (8.69 kpc)", size=6.5)
    c.color_fill(0.12, 0.52, 0.35); c.circle(qx + 9, qy + qh - 31, 2.4, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 15, qy + qh - 33.5, "Core retention (0.57 -> 0.36)", size=6.5)

    c.save(PAPER / "fig2_2d_mass_ratio_dichotomy.pdf")


def build_fig3() -> None:
    d4 = json.loads((RESULTS / "04_flrw_nonlinear_collapse.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1)
    c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): Resolved FLRW Core Widening & Subhalo Suppression (xi = 0.05 -> 0.20 kpc)
    px, py, pw, ph = 42, 36, 182, 150
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(px, py, pw, ph, fill=False, stroke=True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) FLRW Core Widening & Subhalos", size=8.3, bold=True, align="center")
    c.text(px + pw / 2, 10, "Healing length xi [kpc]", size=8.0, align="center")
    c.text(12, py + ph / 2, "Core Radius r_c [kpc]", size=7.8, align="center", angle_deg=90)

    resolved = [r for r in d4["runs"] if r["xi_kpc"] >= 0.05]

    def map_c(xi: float, rc: float) -> tuple[float, float]:
        ux = (xi - 0.03) / (0.22 - 0.03)
        uy = rc / 32.0
        return px + ux * pw, py + uy * ph

    def map_s(xi: float, n_sub: float) -> tuple[float, float]:
        ux = (xi - 0.03) / (0.22 - 0.03)
        uy = n_sub / 80.0
        return px + ux * pw, py + uy * ph

    for xv in [0.05, 0.10, 0.15, 0.20]:
        tx, _ = map_c(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, f"{xv:.2f}", size=6.8, align="center")
    for yv in [0, 8, 16, 24, 32]:
        _, ty = map_c(0.05, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.09, 0.30, 0.62); c.text(px - 5, ty - 2.5, str(yv), size=6.8, align="right")

    # Right axis labels for subhalo count (0..80)
    for sv in [0, 20, 40, 60, 80]:
        _, ty = map_s(0.05, sv)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px + pw, ty, px + pw + 3, ty)
        c.color_fill(0.80, 0.22, 0.12); c.text(px + pw + 5, ty - 2.5, str(sv), size=6.6, align="left")

    pts_rc = [map_c(r["xi_kpc"], r["halo_stats"]["mean_core_radius_kpc"]) for r in resolved]
    pts_sub = [map_s(r["xi_kpc"], r["halo_stats"]["n_peaks_gt20"]) for r in resolved]

    c.color_stroke(0.09, 0.30, 0.62); c.color_fill(0.09, 0.30, 0.62); c.linewidth(1.6)
    c.polyline(pts_rc)
    for x, y in pts_rc:
        c.circle(x, y, 3.0, True, False)

    c.color_stroke(0.80, 0.22, 0.12); c.color_fill(0.80, 0.22, 0.12); c.linewidth(1.5); c.dash("3 2")
    c.polyline(pts_sub); c.dash("")
    for x, y in pts_sub:
        c.diamond(x, y, 3.2, True, False)

    c.color_fill(0.09, 0.30, 0.62); c.text(pts_rc[-1][0] - 4, pts_rc[-1][1] + 6, "25.6 kpc (2.3x)", size=6.5, bold=True, align="right")
    c.color_fill(0.80, 0.22, 0.12); c.text(pts_sub[-1][0] - 4, pts_sub[-1][1] - 10, "18 peaks (-72%)", size=6.5, bold=True, align="right")

    # Legend
    c.color_fill(0.09, 0.30, 0.62); c.circle(px + 8, py + ph - 11, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 14, py + ph - 13.5, "Mean core r_c (left)", size=6.3)
    c.color_fill(0.80, 0.22, 0.12); c.diamond(px + 8, py + ph - 21, 2.6, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 14, py + ph - 23.5, "Subhalos >20 (right)", size=6.3)

    # Panel (b): Embedded 2D FLRW Cosmic Web Comparison (CDM-like vs CMB-locked Wind)
    iw, ih, rgb = read_png_rgb(FIGURES / "flrw_cosmic_web_cdm_vs_wind.png")
    img_w_pt = 256.0
    img_h_pt = img_w_pt * (ih / iw)  # ~126 pt
    ix0 = 254.0
    iy0 = 46.0
    c.embed_rgb_image(ix0, iy0, img_w_pt, img_h_pt, iw, ih, rgb)
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8)
    c.rect(ix0, iy0, img_w_pt, img_h_pt, fill=False, stroke=True)

    c.color_fill(0.1, 0.1, 0.1)
    c.text(ix0 + img_w_pt / 2, py + ph + 8, "(b) 2 Mpc Cosmic Web at z = 0 (Same Seed)", size=8.3, bold=True, align="center")
    c.text(ix0 + img_w_pt * 0.24, iy0 - 11, "xi = 0.02 kpc (CDM-like)", size=7.0, bold=True, align="center")
    c.text(ix0 + img_w_pt * 0.76, iy0 - 11, "xi = 0.20 kpc (CMB-locked Wind)", size=7.0, bold=True, align="center")
    c.text(ix0 + img_w_pt / 2, iy0 - 23, "log10(rho / rho_bar) in [-1, +2]; 256^2 FLRW grid", size=6.5, align="center")

    c.save(PAPER / "fig3_flrw_collapse_cores_and_cosmic_web.pdf")


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    print("Generated all 3 Paper IV vector/hybrid PDF figures in:", PAPER)


if __name__ == "__main__":
    main()
