import importlib.util
import json
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_goal", root / "tools/native_goal.py")
goal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(goal)


class Goal(unittest.TestCase):
    def setUp(self):
        self.enterContext(goal.historical_dev38())
        self.case = goal.plan("encode")[0]
        self.a, self.b = [
            json.loads((goal.BASE / "queue" / name).read_text())["results"][0]
            for name in ["nodes-encode-stock-1.json", "final-encode-single-1.json"]
        ]

    def compare(self):
        return goal.pair(self.a, self.b, self.case)

    def test_no_rounding_no_loader_credit(self):
        for x, expected in ((1.99999, False), (2, True), (2.00001, True)):
            self.a["node_ms"] = self.b["node_ms"] * x
            self.a["total_ms"] = self.a["loader_ms"] + self.a["node_ms"]
            row = self.compare()
            self.assertGreater(row["total_x"], 2)
            self.assertEqual(row["passed"], expected)

    def test_reject_invalid_measurements(self):
        for key, value in (
            ("released", False),
            ("node_ms", float("nan")),
            ("stats", {}),
            ("stats", {"single": 2}),
            ("stats", {"single": 1, "checks": 1}),
            ("input_hash", "0" * 64),
            ("seed", 0),
            ("output_shape", []),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                goal.pair(self.a, dict(self.b, **{key: value}), self.case)

    def test_debug_receipt_requires_exact_hashes(self):
        current = goal.package_hashes()
        old = json.loads((goal.BASE / "queue/final-encode-single-0.json").read_text())["package"]
        self.assertEqual(goal.packaged_hashes(old), current)
        self.assertEqual(goal.packaged_hashes(current), current)
        for key in ("wan/sm89-065.cubin", "wan/sm120-077.cubin", "operators.py"):
            self.assertNotEqual(goal.packaged_hashes({**old, key: "a" * 64}), current)
            self.assertNotEqual(goal.packaged_hashes({**current, key: "b" * 64}), current)

    def test_mismatch_is_failure(self):
        self.b["output_hash"] = "0" * 64
        self.assertFalse(self.compare()["passed"])

    def test_incompatible_runtime_rejected(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            for mode, prefix in (("stock", "nodes"), ("single", "final")):
                name = f"{prefix}-encode-{mode}-0.json"
                data = json.loads((goal.BASE / "queue" / name).read_text())
                data["env"]["torch"] = "different"
                (Path(d) / name).write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Unexpected runtime"):
                goal.collect(Path(d))

    def test_wrong_reference_rejected(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            for mode, prefix in (("stock", "nodes"), ("single", "final")):
                name = f"{prefix}-encode-{mode}-0.json"
                data = json.loads((goal.BASE / "queue" / name).read_text())
                data["implementation"]["nodes"] = "c" * 64
                (Path(d) / name).write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Wrong ComfyUI"):
                goal.collect(Path(d))

    def test_complete_matrix_and_verdict(self):
        rows = goal.collect(goal.BASE / "queue")
        verdict = goal.evaluate(rows)
        self.assertEqual(verdict, json.loads((goal.BASE / "verdict.json").read_text()))
        for r in rows:
            r["passed"] = True
        self.assertEqual(goal.evaluate(rows)["universal"], "INCOMPLETE")
        with self.assertRaises(ValueError):
            goal.evaluate(rows[:-1])
