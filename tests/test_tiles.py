"""Exercise the plan guards, operator schedule and evidence for dev41 offline."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rs_fast_vae import plan

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    import tiles_goal


def native(split, size):
    return 23, {2: 0, 12: split, 13: 1, 14: 2, 15: 0, 17: size, 18: 0, 23: 0}


class TileTests(unittest.TestCase):
    def test_plan_must_match_all_knobs(self):
        for c, d, split, size, parts in (
            (288, 288, 10, 27, 5),
            (288, 288, -1, 58, 5),
            (576, 576, -1, 288, 2),
            (576, 576, 2, 192, 3),
            (576, 288, 2, 192, 3),
            (1152, 576, 2, 384, 3),
        ):
            engine, knobs = native(split, size)
            self.assertEqual(plan.fold_parts(c, d, engine, knobs), parts)
            self.assertIsNone(plan.fold_parts(c, d, 22, knobs))
            for knob in knobs:
                self.assertIsNone(plan.fold_parts(c, d, engine, {**knobs, knob: knobs[knob] + 100}))
            self.assertIsNone(plan.fold_parts(c, d, engine, {**knobs, 25: 1}))

    def test_rejected_output_width_and_unsupported_reduction(self):
        for split, size in ((4, 58), (10, 27), (-1, 58)):
            self.assertIsNone(plan.fold_parts(288, 144, *native(split, size)))
        self.assertIsNone(plan.fold_parts(1152, 1152, *native(2, 384)))
        self.assertIsNone(plan.fold_parts(576, 288, *native(-1, 288)))
        self.assertIsNone(plan.fold_parts(192, 96, 22, {2: 4, 13: 0, 14: 2, 18: 0, 23: 0}))

    def test_query_has_block_local_lifetime_and_requires_equal_layouts(self):
        x = SimpleNamespace(
            ndim=5, shape=(1, 288, 1, 61, 512), device=torch.device("cuda", 0), size=lambda _: 288
        )
        q = MagicMock()
        q.read.side_effect = [
            native(10, 27),
            native(-1, 58),
            native(10, 27),
            native(10, 27),
            OSError(),
        ]
        with patch.object(plan, "convolution_scope") as scope:
            scope.return_value.__enter__.return_value = q
            memo = {}
            self.assertIsNone(plan.same_fold(x, 288, memo))
            self.assertIsNone(plan.same_fold(x, 288, memo))
            self.assertEqual(q.read.call_count, 2)
            self.assertEqual(plan.same_fold(x, 288, {}), 5)
            self.assertIsNone(plan.same_fold(x, 288, {}))

    def test_schedule_bijection_with_partial_edges(self):
        for h, w in (
            (7, 128),
            (61, 512),
            (512, 64),
            (33, 1024),
            (36, 1040),
            (34, 1008),
            (7, 65),
            (113, 3),
        ):
            count = (h * w + 63) // 64
            for d in (288, 576):
                groups = (d + 63) // 64
                order = []
                for pid in range(count * groups):
                    t, ch = divmod(pid, groups)
                    if w % 64 == 0 and w > 64:
                        t = (t % h) * (w // 64) + t // h
                    order.append(t * groups + ch)
                self.assertEqual(sorted(order), list(range(count * groups)))

    def test_physical_changes_and_diagnostics_never_score(self):
        verdict, tables = tiles_goal.results()
        self.assertEqual(verdict, tiles_goal.read("verdict.json"))
        self.assertEqual(len(tables["comparison"]), 24)
        self.assertEqual(verdict["registered"]["hits"], 0)
        self.assertEqual(verdict["verdict"], "FAIL")
        for items in tables.values():
            self.assertTrue(all(r["bit_match"] for r in items))
        self.assertEqual(verdict["diagnostics"]["rotate_3x3"]["matches"], 0)
        self.assertEqual(verdict["diagnostics"]["transpose_3x3"]["matches"], 0)
        rotated = verdict["diagnostics"]["node_rotation"]
        self.assertEqual(rotated["seed"], 41103)
        self.assertGreater(rotated["clockwise_differences"], 0)
        self.assertGreater(rotated["counterclockwise_differences"], 0)
        self.assertTrue(any(row["external_samples"] for row in tables["rectangles"]))
        self.assertEqual(sum(row["external_samples"] == 0 for row in tables["rectangles"]), 4)
        self.assertTrue(any("folded_conv" in r["ops"] for r in tables["comparison"]))
