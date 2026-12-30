"""Check native-vs-operator scoring, including transparency and fallback."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    import portable_goal as grade
    from native_goal import historical_dev38


class PortableGoal(unittest.TestCase):
    def setUp(self):
        self.root = grade.DATA / "qwen21-0"
        self.ref, self.new = [
            json.loads((self.root / (key + ".json")).read_text())["results"][0]
            for key in ("stock", "single")
        ]
        self.case = json.loads((self.root / "cases.json").read_text())[0]

    def pair(self):
        return grade.compare(self.ref, self.new, self.case, "gpu", local=True)

    def test_alpha_is_required(self):
        self.assertTrue(self.pair()["bit_match"])
        self.ref["output_shape"][-1] = self.new["output_shape"][-1] = 3
        with self.assertRaisesRegex(ValueError, "Decoded shape"):
            self.pair()

    def test_native_only_never_scores(self):
        self.new["node_ms"] = self.ref["node_ms"] / 3
        self.new["total_ms"] = self.new["loader_ms"] + self.new["node_ms"]
        self.assertTrue(self.pair()["passed"])
        for flag in ({"native": 1, "host_io": 1}, {"bypass": 1}, {"oom": 1}):
            self.new["stats"] = flag
            result = self.pair()
            self.assertFalse(result["passed"])
            self.assertFalse(result["optimized"])
            totals = grade.summarize([result])
            self.assertEqual(totals["hits"], 0)
            self.assertAlmostEqual(totals["observed_maximum_x"], 3.0)
            self.assertIsNone(totals["maximum_node_x"])
            self.assertIsNone(totals["minimum_node_x"])
        self.new["stats"] = {"norm_reuse": 1, "checks": 1, "portable": 1}
        with self.assertRaises(ValueError):
            self.pair()

    def test_published_operator_records(self):
        self.enterContext(historical_dev38())
        for rows, name, size in [
            (grade.collect(grade.DATA), "", 30),
            (grade.local_pairs(grade.DATA / "no-kernels"), "no-kernels", 6),
            (grade.local_pairs(grade.DATA / "chunked"), "chunked", 2),
            (grade.qwen_pairs(grade.DATA), "qwen21", 24),
        ]:
            self.assertEqual(len(rows), size)
            saved = json.loads((grade.DATA / name / "verdict.json").read_text())
            self.assertEqual(grade.summarize(rows), saved["measured"])
            self.assertTrue(all(row["bit_match"] for row in rows))
