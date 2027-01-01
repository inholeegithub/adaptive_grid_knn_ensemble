"""Regression tests for the notebook and the paper benchmark entry points."""
import ast
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import scan_7stage_retrain as scan
from benchmark_all_splines import case_rows
from benchmark_case5_splines import BACKENDS, run_once
from benchmark_hybrid_reuse import case_pairs
from benchmark_local_refinement import experiment


class BenchmarkTests(unittest.TestCase):
    def test_notebook_matches_script(self):
        script = Path(scan.__file__)
        notebook = json.loads(script.with_suffix(".ipynb").read_text(encoding="utf-8"))
        cells = [ast.parse("".join(c["source"])) for c in notebook["cells"] if c["cell_type"] == "code"]
        inputs = {node.targets[0].id: node.value for node in cells[0].body if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name)}
        for name in ("JOINT_EARLY_LOCAL", "JOINT_ADAPTIVE_ORDER", "JOINT_CUBIC", "JOINT_REUSE"):
            self.assertEqual(ast.literal_eval(inputs[name]), getattr(scan, name))

        def functions(trees):
            return {node.name: ast.dump(node) for tree in trees for node in tree.body
                    if isinstance(node, ast.FunctionDef)}

        exported = functions([ast.parse(script.read_text(encoding="utf-8"))])
        embedded = functions(cells)
        for name in ("_local_transfer", "_joint_sample", "joint_benchmark_pair", "benchmark_case", "noise_benchmark"):
            with self.subTest(name=name):
                self.assertEqual(embedded[name], exported[name])

    @patch.object(scan, "JOINT_STOPPING", "baseline")
    def test_case5_timing_uses_runtime_policy(self):
        grid = scan.ScanGrid(scan.k20_shape(5, "complex"), (0, 1), (0, 1))
        read, _ = scan.make_reader(grid, 5, "complex", settings=scan.antenna_settings())
        with patch.object(scan, "JOINT_ADAPTIVE_ORDER", True):
            enabled = run_once(grid, read, "hybrid")[0]
            original = run_once(grid, read, "hybrid", original_policy=True)[0]
        self.assertEqual(enabled["history"][-1]["transfer_n"], 16)
        self.assertFalse(original["early_local"] or original["adaptive_order"])
        self.assertEqual((len(original["history"]), original["n_measured"]), (6, 3308))
        self.assertEqual(original["joint_method"], "local scattered cubic")

    @patch.object(scan, "BENCHMARK_MODELS", (2,))
    @patch.object(scan, "JOINT_STOPPING", "baseline")
    def test_spline_and_reuse_trials_keep_the_same_stopping_rule(self):
        trials = list(case_rows(5, "complex", 1))
        self.assertEqual({r["backend"] for r in trials}, set(BACKENDS))
        for r in trials:
            self.assertTrue(r["early_local"] and r["same_route"])
            self.assertFalse(r["adaptive_order"] or r["joint_reuse"])
            self.assertEqual((r["last_stage"], r["measurements"]), (5, 2864))
            self.assertAlmostEqual(r["target_nrmse_pct"], 0.22330233, places=6)
        pairs = list(case_pairs(5, "complex", 2))
        self.assertEqual([r["first"] for r in pairs], ["original", "reuse"])
        for pair in pairs:
            self.assertTrue(pair["early_local"] and pair["same_route"] and pair["same_stop"])
            self.assertFalse(pair["adaptive_order"])
            for label in ("original", "reuse"):
                self.assertEqual((pair[label + "_last_stage"], pair[label + "_measurements"]), (5, 2864))

    @patch.object(scan, "BENCHMARK_MODELS", (2,))
    @patch.object(scan, "JOINT_STOPPING", "baseline")
    def test_order_comparison_preserves_the_default_column(self):
        comparisons, stages, policies = [], [], []
        with contextlib.redirect_stdout(io.StringIO()):
            experiment(1, "real", comparisons, stages, policies, paper=True)
        row, = comparisons
        self.assertEqual((row["original_stage"], row["default_stage"], row["saved_readings"]), (5, 4, 612))
        self.assertTrue(row["default_is_prefix"])
        self.assertEqual({r["policy"]: (r["early_local"], r["adaptive_order"]) for r in policies},
                         {"original": (False, False), "default": (True, False),
                          "order_only": (False, True), "revised": (True, True)})
        self.assertEqual({r["policy"]: r["selection_points"] for r in stages if r["stage"] == 4},
                         {"original": 0, "default": 0, "order_only": 16, "revised": 16})


if __name__ == "__main__":
    unittest.main()
