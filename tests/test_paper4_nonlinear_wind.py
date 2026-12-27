"""Automated verification suite for Paper IV:
Non-Perturbative Dynamics of a Phase-Incoherent Gravitational Condensate.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wind_sp_solver as ws  # noqa: E402

RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


class TestPaper4NonlinearWind(unittest.TestCase):
    def test_01_co_arising_law_polarities(self) -> None:
        self.assertAlmostEqual(ws.co_arising_response(0.0, 1.2e-10, 2.54e-5, +1), 1.2e-10, places=18)
        self.assertAlmostEqual(ws.co_arising_response(2.54e-5, 1.0, 2.54e-5, +1), 2.0, places=12)
        self.assertAlmostEqual(ws.co_arising_response(2.54e-5, 1.0, 2.54e-5, -1), 0.5, places=12)
        with self.assertRaises(ValueError):
            ws.co_arising_response(1.0, 1.0, 1.0, 2)

    def test_02_flrw_jeans_scale_and_meff(self) -> None:
        j = ws.flrw_jeans_scale_z0(0.20)
        self.assertAlmostEqual(j["k_jeans_z0_mpc_inv"], 21.54, delta=0.1)
        self.assertAlmostEqual(j["m_eff_ev"], 2.89e-23, delta=0.05e-23)

    def test_03_plaquette_vortex_counter_exact(self) -> None:
        # Synthetic single w = +1 vortex at center of 64x64 grid (isolated from periodic seam)
        coords = np.linspace(-4.0, 4.0, 64)
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        psi = (X + 1j * Y) * np.exp(-0.5 * (X * X + Y * Y))
        v = ws.count_plaquette_vortices(psi, density_floor_frac=1e-4)
        self.assertEqual(v["n_vortex"], 1)
        self.assertEqual(v["n_antivortex"], 0)
        self.assertEqual(v["net_charge"], 1)

    def test_04_stage1_to_4_continuum_convergence_ledger(self) -> None:
        d = json.loads((RESULTS / "01_ssfm_continuum_convergence.json").read_text())
        L = d["ledger"]
        self.assertTrue(L["mass_norm_conservation"]["pass"])
        self.assertLess(L["mass_norm_conservation"]["value"], 1e-12)
        self.assertTrue(L["total_energy_drift_static"]["pass"])
        self.assertTrue(L["total_energy_drift_td_work"]["pass"])
        self.assertTrue(L["nyquist_aliasing"]["pass"])
        self.assertTrue(L["observed_order_p"]["pass"])
        self.assertTrue(L["fine_grid_gci_pct"]["pass"])
        self.assertLess(L["fine_grid_gci_pct"]["gci_dr_pct"], 0.01)
        self.assertTrue(L["box_size_independence_kpc"]["pass"])
        self.assertLess(L["box_size_independence_kpc"]["value"], 1e-5)
        self.assertTrue(L["xi_bound_stability"]["pass_drift"])
        self.assertLess(L["xi_bound_stability"]["drift_kpc"], 0.02)

    def test_05_2d_bullet_self_gravity_tightening_and_leading_sign(self) -> None:
        d = json.loads((RESULTS / "02_2d_sp_bullet_merger.json").read_text())
        oa = {r["xi_kpc"]: r for r in d["offaxis_b150"]}
        # Resolved regime: xi = 40 passes (< 15 kpc), xi = 60 & 80 fail (> 15 kpc)
        self.assertLess(oa[40.0]["dr_peak_2d_kpc"], 15.0)
        self.assertGreater(oa[60.0]["dr_peak_2d_kpc"], 15.0)
        self.assertGreater(oa[80.0]["dr_peak_2d_kpc"], 50.0)
        # Positive leading offset (dx > 0) across all resolved 10:1 Bullet runs
        for xi in (40.0, 60.0, 80.0):
            self.assertGreater(oa[xi]["offset_xy_kpc"][0], 0.0)
            self.assertLess(oa[xi]["nyquist_2d"], 1e-5)

    def test_06_2d_512_convergence_check(self) -> None:
        d = json.loads((RESULTS / "02_2d_sp_bullet_merger.json").read_text())
        c256 = d["convergence_256_vs_512"]["n256"]
        c512 = d["convergence_256_vs_512"]["n512"]
        self.assertLess(c512["dr_peak_2d_kpc"], 15.0)
        self.assertLess(c512["nyquist_2d"], 1e-25)
        rc_rel = abs(c512["ground_state_bullet"]["r_core_hm_kpc"] - c256["ground_state_bullet"]["r_core_hm_kpc"]) / c512["ground_state_bullet"]["r_core_hm_kpc"]
        self.assertLess(rc_rel, 0.03)

    def test_07_mass_ratio_dichotomy_baby_bullet_vs_bullet(self) -> None:
        d3 = json.loads((RESULTS / "03_2d_sp_el_gordo_baby_bullet.json").read_text())
        for r in d3["baby_bullet_256"]:
            # Equal-mass 1:1 Baby Bullet stays locked (< 10 kpc) with small negative trailing lag
            self.assertLess(r["c1_dr_2d_kpc"], 10.0)
            self.assertLess(r["c1_lead_x_kpc"], 0.0)
            self.assertGreater(r["c1_lead_x_kpc"], -5.0)
            self.assertEqual(r["vortices_c1"]["n_total"], 0)
            self.assertLess(r["nyquist_2d"], 1e-15)

    def test_08_flrw_nonlinear_core_widening_and_subhalo_suppression(self) -> None:
        d4 = json.loads((RESULTS / "04_flrw_nonlinear_collapse.json").read_text())
        by_xi = {r["xi_kpc"]: r for r in d4["runs"]}
        rc_05 = by_xi[0.05]["halo_stats"]["mean_core_radius_kpc"]
        rc_10 = by_xi[0.10]["halo_stats"]["mean_core_radius_kpc"]
        rc_20 = by_xi[0.20]["halo_stats"]["mean_core_radius_kpc"]
        self.assertLess(rc_05, rc_10)
        self.assertLess(rc_10, rc_20)
        self.assertGreater(rc_20 / rc_05, 2.0)

        p_05 = by_xi[0.05]["halo_stats"]["n_peaks_gt20"]
        p_20 = by_xi[0.20]["halo_stats"]["n_peaks_gt20"]
        self.assertLess(p_20 / p_05, 0.35)  # > 65% subhalo suppression
        for r in d4["runs"]:
            self.assertLess(r["mass_rel_drift"], 1e-12)

    def test_09_manuscript_and_figures_exist(self) -> None:
        for fn in (
            "fig1_continuum_convergence_and_sloshing.pdf",
            "fig2_2d_mass_ratio_dichotomy.pdf",
            "fig3_flrw_collapse_cores_and_cosmic_web.pdf",
            "Paper4_Nonlinear_Wind_Condensate.pdf",
        ):
            p = PAPER / fn
            self.assertTrue(p.exists() and p.stat().st_size > 4000, f"Missing or empty: {p}")

    def test_10_manuscript_publication_hygiene(self) -> None:
        tex = (PAPER / "main.tex").read_text(encoding="utf-8")
        for forbidden in ("github.com", ".py", ".csv", ".json", ".md", "yungcrypt"):
            self.assertNotIn(forbidden, tex, f"Forbidden token {forbidden!r} found in paper/main.tex")

    def test_11_lyman_alpha_exclusion_and_hierarchy_check(self) -> None:
        # Rogers & Peiris (2021) m_eff > 2e-20 eV excludes xi >= 2.9e-4 kpc for f_cond = 1
        j_20 = ws.flrw_jeans_scale_z0(0.20)
        xi_lya_kpc = 0.20 * (j_20["m_eff_ev"] / 2.0e-20)
        self.assertLess(xi_lya_kpc, 3.0e-4)
        self.assertGreater(0.20 / xi_lya_kpc, 600.0)
        tex = (PAPER / "main.tex").read_text(encoding="utf-8")
        self.assertIn("Rogers2021", tex)
        self.assertIn("Irsic2017", tex)
        self.assertIn("2D planar", tex)


if __name__ == "__main__":
    unittest.main()
