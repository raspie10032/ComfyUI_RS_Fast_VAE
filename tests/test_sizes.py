"""Keep size restrictions out of dispatch, and distinguish coverage from performance."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from rs_fast_vae.plan import interpret

root = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(root / "tools"), *sys.path]):
    import overall_goal
    import size_goal
    from native_goal import historical_dev38


class Sizes(unittest.TestCase):
    def test_unknown_conv_order_is_not_guessed(self):
        self.assertIsNone(interpret(9999, {}, 96, 96, 1))
        self.assertIsNone(interpret(22, {13: 1}, 96, 96, 1))
        self.assertIsNone(interpret(23, {13: 1, 12: -1, 17: 72}, 384, 384, 1))
        self.assertEqual(interpret(22, {13: 0}, 96, 96, 1), (32, 1))

    def test_grid_and_crop(self):
        try:
            from rs_fast_vae.wan.comfy import _valid_grid
        except ImportError as exc:
            self.skipTest(str(exc))
        for h in (8, 72, 728, 1032, 2016, 2160, 4096):
            for w in (8, 136, 944, 2760, 4096):
                self.assertTrue(_valid_grid(h, w))
                self.assertTrue(_valid_grid(w, h))
        for h, w in [(0, 8), (512, 0), (7, 256), (123, 183), (8192, 8192)]:
            self.assertFalse(_valid_grid(h, w))

    def test_sizes_report(self):
        self.enterContext(historical_dev38())
        rows = size_goal.collect()
        self.assertEqual(
            size_goal.evaluate(rows), json.loads((size_goal.FOLDER / "verdict.json").read_text())
        )
        self.assertTrue(any(r["width"] * r["height"] > 2048**2 for r in rows))
        self.assertTrue(any(r["width"] % 8 and r["direction"] == "encode" for r in rows))
        self.assertTrue(any(r["width"] == 4096 for r in rows))

    def test_overall(self):
        self.enterContext(historical_dev38())
        rows = overall_goal.collect()
        result = overall_goal.evaluate(rows)
        self.assertEqual(result, json.loads((root / "benchmarks/overall.json").read_text()))
        self.assertTrue(all(r["bit_match"] for r in rows))
        self.assertFalse(any(r["passed"] and r["path"] == "native" for r in rows))
        for r in rows:
            r["passed"] = True
        self.assertEqual(overall_goal.evaluate(rows)["universal"], "INCOMPLETE")
        rows[-1]["passed"] = False
        self.assertEqual(overall_goal.evaluate(rows)["universal"], "FAIL")
