"""Exercise band seams, stream selection and implicit boundaries without a GPU."""

import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rs_fast_vae import bands, downsample, operators, strips


class MemoryTests(unittest.TestCase):
    def test_final_filter_over_seams(self):
        outer = ({7}, {})
        token = strips.pending.set(outer)
        self.addCleanup(strips.pending.reset, token)
        filt = nn.Conv3d(3, 2, (1, 3, 3), padding=(0, 1, 1)).double()
        with torch.no_grad():
            filt.weight.copy_(torch.arange(filt.weight.numel()).view_as(filt.weight))
            filt.bias.zero_()
            for height, step in [(119, 1), (125, 3), (128, 13), (2048, 57), (1121, 56)]:
                x = torch.arange(height * 3 * 7, dtype=torch.float64).reshape(1, 3, 1, height, 7)
                count = Counter()
                calls = []

                def produce(a, b, out, x=x, calls=calls):
                    self.assertIs(strips.pending.get(), outer)
                    calls.append((a, b))
                    out.copy_(x[:, :, :, a:b])

                size = max(32, ((2 * step + 17) // 16) * 16)
                got = bands._project_rows(x, filt, height, 7, step, size, produce, count)
                self.assertTrue(torch.equal(got, filt(x)))
                self.assertEqual(
                    calls, [(i, min(i + step, height)) for i in range(0, height, step)]
                )
                self.assertEqual(count["head_tiles"], (height + 2 * step - 1) // (2 * step))
                self.assertIs(strips.pending.get(), outer)

    def test_cleanup_on_interruption(self):
        x = torch.ones(1, 1, 1, 29, 3)
        m = nn.Conv3d(1, 1, (1, 3, 3), padding=(0, 1, 1))
        with (
            patch.object(m, "forward", side_effect=RuntimeError("cancel")),
            self.assertRaisesRegex(RuntimeError, "cancel"),
        ):
            bands._project_rows(x, m, 29, 3, 3, 8, lambda a, b, y: y.zero_(), Counter())
        self.assertIsNone(strips.pending.get())

    def test_stride_two_coordinates(self):
        for h, w in [(6, 4), (32, 48), (112, 54)]:
            x = torch.arange(h * w * 2, dtype=torch.float64).view(1, 2, h, w)
            wgt = torch.arange(36, dtype=x.dtype).reshape(2, 2, 3, 3)
            b = torch.tensor([5.0, -1.0], dtype=x.dtype)
            ref = nn.functional.conv2d(nn.functional.pad(x, (0, 1, 0, 1)), wgt, b, stride=2)
            y = downsample.apply(x, wgt, b)
            self.assertTrue(torch.equal(ref, y))
            self.assertTrue(y.is_contiguous())

    def test_changed_reduction_declines(self):
        q = Mock()
        ok = (45, {2: 0, 5: 3, 14: 2})
        q.read.side_effect = [ok, ok, ok, (45, {2: 0, 5: 4, 14: 2}), RuntimeError()]
        self.assertTrue(downsample.compatible(q, 1024, 1024, 96))
        self.assertFalse(downsample.compatible(q, 1024, 1024, 96))
        self.assertFalse(downsample.compatible(q, 1024, 1024, 96))
        self.assertFalse(downsample.compatible(None, 1024, 1024, 96))

    def test_small_copy_policy(self):
        mm = Mock()
        mm.current_stream.return_value = None
        live = Mock()
        live.element_size.return_value = 2
        x = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0), dtype=torch.bfloat16)
        with (
            patch.object(torch.cuda, "get_allocator_backend", return_value="cudaMallocAsync"),
            patch.object(torch.version, "hip", None),
        ):
            live.numel.return_value = 2**22 - 1
            operators._transfer(mm, x, live, Mock(), True)
            mm.current_stream.assert_not_called()
            live.numel.return_value = 2**22
            operators._transfer(mm, x, live, Mock(), True)
            mm.current_stream.assert_called_once_with(x.device)

    def test_native_records_are_separate_from_repeats(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(tools), *sys.path]):
            import memory_goal
        verdict, rows = memory_goal.results()
        self.assertEqual(verdict, memory_goal.read("verdict.json"))
        self.assertEqual(verdict["registered"]["pairs"], 24)
        self.assertEqual(verdict["registered"]["hits"], 0)
        self.assertEqual(len(rows["vram"]), 9)
        self.assertTrue(all(r["bit_equal"] and r["saved_MiB"] > 0 for r in rows["vram"]))
        self.assertEqual(
            [r["dev42_process_MiB"] for r in rows["vram"] if r["direction"] == "decode"],
            [2836, 2740, 2740],
        )
        self.assertTrue(all(r["bit_equal"] for r in rows["pool"]))
