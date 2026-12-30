"""Test the cross-block window without a GPU or a model."""

import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from rs_fast_vae import bands, chain, strips

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    import bands_goal


class BandTests(unittest.TestCase):
    def test_reads_tail_and_different_producer_consumer_lengths(self):
        for h in (9, 34, 121, 230, 4096):
            ref = torch.arange(h).reshape(1, 1, 1, h, 1)
            for step, ask in ((1, 17), (17, 1), (3, 4), (7, 7), (10, 16), (29, 58), (30, 57)):
                events = []

                def produce(a, b, dst, ref=ref, events=events):
                    dst.copy_(ref[:, :, :, a:b])
                    events.append((a, b))

                rows = bands.Window(ref, 1, h, 1, step, ask + 4, produce)
                for a in range(0, h, ask):
                    lo, hi = max(0, a - 2), min(h, a + ask + 2)
                    self.assertTrue(torch.equal(rows.read(lo, hi), ref[:, :, :, lo:hi]))
                self.assertEqual(events, [(i, min(i + step, h)) for i in range(0, h, step)])
                with self.assertRaises(ValueError):
                    rows.read(1, h + 1)

    def test_full_plane_boundaries(self):
        self.assertEqual(bands._reduction(288, 2048**2, 2), 2)
        self.assertEqual(bands._reduction(144, 2048**2, 2), 1)
        self.assertEqual(bands._reduction(288, 2**30 // 288 + 1, 2), 0)
        self.assertEqual(bands._reduction(288, 2**30 // 144 + 1, 2), 0)
        self.assertEqual(bands._reduction(304, 2048**2, 2), 0)
        self.assertEqual(bands._reduction(128, 2**30 // 128, 2), 0)

    def test_chain_uses_valid_halos_only(self):
        def layer():
            m = nn.Module()
            m.shortcut = nn.Identity()
            m.residual = nn.Sequential(
                nn.AvgPool3d((1, 3, 3), 1, (0, 1, 1)), nn.AvgPool3d((1, 3, 3), 1, (0, 1, 1))
            )
            return m

        layers = [layer() for _ in range(3)]
        x = torch.randn(1, 3, 1, 103, 17)
        before = x.clone()
        ref = x
        for m in layers:
            ref = m.residual(ref) + ref
        counts = Counter()
        got = bands.run(x, layers, [3] * 4, 3 * 17 * 7, counts)
        self.assertTrue(torch.equal(ref, got))
        self.assertTrue(torch.equal(x, before))
        self.assertEqual(counts["band_chains"], 1)
        self.assertGreater(counts["band_rows_avoided"], 0)

    def test_cleanup_after_exception(self):
        m = nn.Module()
        m.residual = nn.Sequential(nn.Identity())
        m.shortcut = nn.Identity()
        with (
            patch.object(m.residual[0], "forward", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            bands.run(torch.ones(1, 1, 1, 12, 4), [m], [1, 1], 10, Counter())
        self.assertIsNone(chain.deferred.get())
        self.assertIsNone(strips.pending.get())

    def test_records(self):
        rows, extra, info = bands_goal.compare_runs()
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(extra), 8)
        self.assertTrue(all(r["bit_match"] for r in rows + extra))
        self.assertEqual(info["math_differences"], 0)
        self.assertGreater(info["compact_differences"], 0)
        self.assertTrue(info["retry_verified"])
