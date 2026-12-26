"""Unit tests for the HDGOO independent numerical verifier and Lean static auditor."""

from __future__ import annotations

from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_hdgoo_numerics as v  # noqa: E402


class TestHighPrecisionPrimitives(unittest.TestCase):
    def test_decimal_pi_matches_math_pi(self) -> None:
        pi_dec = v.decimal_pi(60)
        self.assertAlmostEqual(float(pi_dec), math.pi, places=15)
        self.assertTrue(str(pi_dec).startswith("3.141592653589793238462643383279"))

    def test_decimal_tan_45_is_one(self) -> None:
        tan45 = v.decimal_tan_deg(Decimal("45"), 60)
        self.assertLess(abs(tan45 - Decimal("1")), Decimal("1e-55"))

    def test_decimal_tan_domain_validation(self) -> None:
        for bad in (Decimal("0"), Decimal("-10"), Decimal("90"), Decimal("120")):
            with self.assertRaises(ValueError):
                v.decimal_tan_deg(bad)


class TestContactGeometry(unittest.TestCase):
    def test_matched_hypervolumes_across_angles(self) -> None:
        for alpha in (Decimal("15"), Decimal("30"), Decimal("45"), Decimal("60"), Decimal("75")):
            with self.subTest(alpha=alpha):
                dims = v.matched_cone_dimensions(Decimal("2.5"), alpha)
                self.assertLess(dims["hypervolume_rel_error"], Decimal("1e-45"))
                self.assertLess(dims["cone_quadrature_rel_error"], Decimal("1e-45"))
                self.assertLess(dims["ball_quadrature_rel_error"], Decimal("1e-10"))

    def test_canonical_benchmark_2807_to_1(self) -> None:
        geom = v.contact_geometry(Decimal("1"), Decimal("0.01"), Decimal("45"))
        q = geom["pressure_ratio_q"]
        # Exact value is 199^(3/2) = 2807.240459953511...
        self.assertLess(abs(q * q - Decimal(199 ** 3)), Decimal("1e-45"))
        self.assertAlmostEqual(float(q), 2807.240459953511, places=8)
        self.assertLess(geom["pressure_ratio_rel_error"], Decimal("1e-45"))
        self.assertLess(geom["slice_identity_abs_error"], Decimal("1e-50"))
        self.assertTrue(geom["cone_strictly_smaller"])
        self.assertTrue(geom["crossover_holds"])
        # Contact radii: a_s = sqrt(0.0199), a_c = 0.01
        self.assertLess(abs(geom["a_s"] ** 2 - Decimal("0.0199")), Decimal("1e-50"))
        self.assertLess(abs(geom["a_c"] - Decimal("0.01")), Decimal("1e-50"))

    def test_crossover_threshold_for_multiple_angles(self) -> None:
        # At k = tan(30 deg) = 1/sqrt(3), 2 / (1 + k^2) = 1.5
        geom_below = v.contact_geometry(Decimal("1"), Decimal("1.49"), Decimal("30"))
        geom_above = v.contact_geometry(Decimal("1"), Decimal("1.51"), Decimal("30"))
        self.assertTrue(geom_below["cone_strictly_smaller"])
        self.assertFalse(geom_above["cone_strictly_smaller"])
        self.assertTrue(geom_below["crossover_holds"])
        self.assertTrue(geom_above["crossover_holds"])
        self.assertLess(
            abs(geom_below["crossover_delta_over_r"] - Decimal("1.5")),
            Decimal("1e-45"),
        )

    def test_scale_invariance_in_radius(self) -> None:
        g1 = v.contact_geometry(Decimal("1"), Decimal("0.01"), Decimal("45"))
        g7 = v.contact_geometry(Decimal("7.5"), Decimal("0.01"), Decimal("45"))
        with localcontext() as ctx:
            ctx.prec = v.WORKING_PRECISION
            self.assertLess(abs(g1["pressure_ratio_q"] - g7["pressure_ratio_q"]), Decimal("1e-45"))
            self.assertLess(abs(g7["a_s"] / Decimal("7.5") - g1["a_s"]), Decimal("1e-45"))
            self.assertLess(abs(g7["a_c"] / Decimal("7.5") - g1["a_c"]), Decimal("1e-45"))

    def test_out_of_range_depth_rejected(self) -> None:
        # For alpha = 45 deg, H/R = (3*pi/2)^(1/4) ~ 1.4733 < 2
        with self.assertRaises(ValueError):
            v.contact_geometry(Decimal("1"), Decimal("1.5"), Decimal("45"))
        with self.assertRaises(ValueError):
            v.contact_geometry(Decimal("1"), Decimal("0"), Decimal("45"))


class TestLinearFieldAndValidity(unittest.TestCase):
    def test_boundary_continuity_pde_and_exterior_degeneracy(self) -> None:
        geom = v.contact_geometry(Decimal("1"), Decimal("0.01"), Decimal("45"))
        field = v.verify_linear_field(
            geom["a_s"],
            geom["a_c"],
            Decimal("1"),
            force=Decimal("3.2"),
            tension=Decimal("1.7"),
            coupling=Decimal("9.81"),
            g4=Decimal("2.5"),
        )
        for side in ("ball", "cone"):
            c = field["continuity"][side]
            self.assertLess(c["f_jump_rel"], Decimal("1e-25"))
            self.assertLess(c["df_jump_rel"], Decimal("1e-25"))
            self.assertLess(c["gr_jump_rel"], Decimal("1e-25"))
        for key, res in field["pde_residuals"].items():
            self.assertLess(res, Decimal("1e-15"), msg=f"PDE residual too large for {key}: {res}")
        self.assertLess(field["exterior_max_rel_diff"], Decimal("1e-45"))
        self.assertLess(field["g_eff_law_max_rel_err"], Decimal("1e-45"))
        self.assertLess(field["central_gradient_ratio_rel_err"], Decimal("1e-45"))
        self.assertLess(field["probe_gradient_ratio_rel_err"], Decimal("1e-45"))
        self.assertLess(
            abs(field["central_gradient_ratio"] - geom["pressure_ratio_q"]),
            Decimal("1e-45"),
        )
        self.assertLess(field["slope_ratio_power_law_rel_err"], Decimal("1e-45"))

    def test_small_slope_divergence_as_depth_shrinks(self) -> None:
        g_coarse = v.contact_geometry(Decimal("1"), Decimal("0.1"), Decimal("45"))
        g_fine = v.contact_geometry(Decimal("1"), Decimal("0.001"), Decimal("45"))
        f_coarse = v.verify_linear_field(g_coarse["a_s"], g_coarse["a_c"], Decimal("1"))
        f_fine = v.verify_linear_field(g_fine["a_s"], g_fine["a_c"], Decimal("1"))
        self.assertGreater(f_fine["slope_amplification_cone"], f_coarse["slope_amplification_cone"])
        self.assertGreater(f_fine["slope_amplification_ball"], f_coarse["slope_amplification_ball"])
        # For cone with k = 1, slope amplification scales exactly as (R/h)^2
        self.assertLess(
            abs(f_fine["slope_amplification_cone"] - Decimal("1e6")),
            Decimal("1e-40"),
        )

    def test_validity_sweep_monotonicity_and_crossover(self) -> None:
        sweep = v.sweep_validity_bounds()
        self.assertTrue(sweep["passed"])
        self.assertGreater(sweep["valid_points"], 30)
        self.assertTrue(sweep["all_crossover_hold"])
        self.assertTrue(sweep["all_monotone_decreasing_with_depth"])
        self.assertTrue(sweep["all_monotone_decreasing_with_angle"])
        self.assertTrue(sweep["all_boundary_continuous"])
        # Ensure out-of-domain combinations (e.g., h/R = 1.2 for steep cone) are skipped cleanly
        self.assertGreater(len(sweep["skipped_out_of_domain"]), 0)


class TestLeanWitnessesAndStaticAudit(unittest.TestCase):
    def test_all_eight_lean_witnesses(self) -> None:
        res = v.verify_lean_witnesses()
        self.assertTrue(res["passed"])
        self.assertEqual(set(res["theorems"].keys()), set(v.EXPECTED_LEAN_THEOREMS))
        self.assertEqual(res["theorems"]["sample_identity"]["benchmark_n99_ratio_sq"], 199 ** 3)

    def test_static_audit_on_real_repo_lean_files(self) -> None:
        audit = v.audit_lean_files(REPO_ROOT)
        self.assertTrue(audit["passed"], msg=f"Lean audit failed: {audit}")
        self.assertIn("HDGOO.lean", audit["files_audited"])
        self.assertIn("HDGOO/Geometry.lean", audit["files_audited"])
        self.assertIn("HDGOO/Pressure.lean", audit["files_audited"])
        self.assertEqual(audit["violations"], [])
        self.assertEqual(audit["missing_theorems"], [])

    def test_static_audit_ignores_comments_and_strings_but_catches_code_tokens(self) -> None:
        clean_sample = '''
        -- sorry admit axiom in line comment
        /- nested /- sorry -/ block comment with axiom -/
        def msg := "no sorry or admit here"
        theorem ok : True := trivial
        '''
        res_clean = v.audit_lean_source_text(clean_sample, "synthetic_clean.lean")
        self.assertEqual(res_clean["violations"], [])
        self.assertEqual(res_clean["theorems"], ["ok"])

        bad_sample = '''
        theorem broken : True := by
          sorry
        axiom extra : False
        '''
        res_bad = v.audit_lean_source_text(bad_sample, "synthetic_bad.lean")
        found_tokens = {item["token"] for item in res_bad["violations"]}
        self.assertEqual(found_tokens, {"sorry", "axiom"})


class TestVerifierCLI(unittest.TestCase):
    def test_cli_json_output_and_exit_code(self) -> None:
        script = SCRIPTS_DIR / "verify_hdgoo_numerics.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["assertions"]["benchmark_ratio_matches_199_3_2"])
        self.assertTrue(payload["lean_static_audit"]["passed"])
        self.assertAlmostEqual(float(payload["geometry"]["pressure_ratio_q"]), 2807.240459953511, places=6)

    def test_cli_invalid_parameters_exit_nonzero(self) -> None:
        script = SCRIPTS_DIR / "verify_hdgoo_numerics.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--alpha-deg", "95", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["passed"])


if __name__ == "__main__":
    unittest.main()
