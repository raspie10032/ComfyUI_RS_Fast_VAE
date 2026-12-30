"""Exercise the old and new measurements against their own binaries."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rs_fast_vae import bias, expand, plan, strips

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    import fusion_goal as fg
    from native_goal import BASE, historical, historical_dev38, package_hashes
    from portable_goal import qwen_pairs, summarize


class FusionTests(unittest.TestCase):
    def test_query_refuses_split_and_checks_tail(self):
        match = (22, {13: 1, 15: 0})
        q = SimpleNamespace(
            orders={},
            read=Mock(side_effect=[match, match, match, (23, {13: 1, 15: 0}), RuntimeError()]),
        )
        self.assertTrue(plan.same_spatial_plan(q, 33, 64, 288))
        self.assertTrue(plan.same_spatial_plan(q, 33, 64, 288))
        self.assertEqual(q.read.call_count, 2)
        self.assertFalse(plan.same_spatial_plan(q, 3, 64, 288))
        self.assertFalse(plan.same_spatial_plan(q, 4, 64, 288))
        self.assertFalse(plan.same_spatial_plan(None, 33, 64, 288))

    def test_bias_scope_closed_on_error(self):
        def fail(x):
            self.assertIs(bias._request.get()[0], fail)
            raise RuntimeError("retry")

        with self.assertRaisesRegex(RuntimeError, "retry"):
            bias.call(fail, torch.zeros(1))
        self.assertIsNone(bias._request.get())

    @torch.inference_mode()
    def test_uneven_halo_and_temporal_crop(self):
        for t, r in ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (2, 8)):
            c, h, w = 4, 13, 7
            ic = 4 * t * c // r
            skip = torch.arange(ic * h * w, dtype=torch.float32).view(1, ic, h, w)
            original = skip.clone()
            source = skip[:, :c].clone()
            seq = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest-exact"), nn.Conv2d(c, c, 3, padding=1)
            )
            nn.init.constant_(seq[1].weight, 0.125)
            nn.init.constant_(seq[1].bias, 0.25)
            sc = SimpleNamespace(out_channels=c, factor_t=t, repeats=r, factor_s=2)
            view = expand._skip_view(skip, c, t, r)
            self.assertIsNotNone(view)
            self.assertEqual(view.untyped_storage().data_ptr(), skip.untyped_storage().data_ptr())
            ref = (
                skip.repeat_interleave(r, 1)
                .view(1, c, t, 2, 2, h, w)[:, :, -1]
                .permute(0, 1, 4, 2, 5, 3)
                .reshape(1, c, 2 * h, 2 * w)
            )
            stats = Counter()
            got = expand._upsample(source, skip, view, sc, seq, 480, stats).squeeze(2)
            self.assertTrue(torch.equal(got, seq(source) + ref))
            self.assertTrue(torch.equal(skip, original))
            self.assertGreater(stats["shuffle_out"], 1)
            self.assertIsNone(strips.pending.get())

    def test_hashes_are_specific_to_each_build(self):
        self.enterContext(historical(39))
        current = package_hashes()
        self.assertEqual(
            current, json.loads((fg.HERE / "qwen21-0/single.json").read_text())["package"]
        )
        with self.assertRaisesRegex(ValueError, "Different accelerator"):
            qwen_pairs(BASE / "portable")
        with historical_dev38():
            self.assertNotEqual(package_hashes(), current)
            with self.assertRaisesRegex(ValueError, "Different accelerator"):
                qwen_pairs(fg.HERE)
        self.assertEqual(current, package_hashes())

    def test_node_records(self):
        rows = fg.collect()
        self.assertEqual(len(rows), 24)
        self.assertEqual(
            summarize(rows), json.loads((fg.HERE / "verdict.json").read_text())["measured"]
        )
        self.assertTrue(all(r["bit_match"] for r in rows))
        with historical(39):
            extra = fg.extra_pairs()
        self.assertEqual(len(extra), 8)
        self.assertTrue(all(r["bit_match"] for r in extra))
