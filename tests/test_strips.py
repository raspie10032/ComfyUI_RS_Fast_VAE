"""A staging area must never leak a weight into another block or a retry."""

import unittest
import weakref
from collections import Counter
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rs_fast_vae import chain, norm, strips
from rs_fast_vae.torch_utils import same_bits


class StripTests(unittest.TestCase):
    def test_exception_clears_all_contexts(self):
        with self.assertRaisesRegex(RuntimeError, "retry"):
            with strips._block({42}):
                a = torch.zeros(1)
                ref = weakref.ref(a)
                strips.pending.get()[1]["pair"] = (a, a)
                ctx = copy_context()
                del a
                self.assertIsNotNone(ref())
                raise RuntimeError("retry")
        self.assertIsNone(ref())
        self.assertIsNone(strips.pending.get())
        self.assertEqual(ctx.run(strips.pending.get), (set(), {}))

    def test_isolated_stages(self):
        with strips._block({1}):
            outer = strips.pending.get()[1]
            outer["stream"] = 7
            with strips._block({2}):
                self.assertEqual(strips.pending.get(), ({2}, {}))
            self.assertEqual(strips.pending.get(), ({1}, {"stream": 7}))
        with strips._block({1}):
            self.assertEqual(strips.pending.get(), ({1}, {}))
        self.assertIsNone(strips.pending.get())

    @torch.inference_mode()
    def test_overlap_crop_and_cleanup(self):
        def original(layer, x, *a, **kw):
            return layer.residual(x).add_(layer.shortcut(x))

        # Deliberately uneven strips, including an edge smaller than the halo.
        self.enterContext(patch.dict(original.__globals__, STRIP_ELEMS=32, strip_apply=original))
        layer = SimpleNamespace(
            residual=nn.Sequential(
                nn.Conv3d(2, 2, (1, 3, 3), padding=(0, 1, 1), bias=False),
                nn.Conv3d(2, 2, (1, 3, 3), padding=(0, 1, 1), bias=False),
            ),
            shortcut=nn.Identity(),
        )
        for conv in layer.residual:
            nn.init.constant_(conv.weight, 0.125)
        x = torch.arange(2 * 13 * 5).view(1, 2, 1, 13, 5).float()
        before = x.clone()
        stats = Counter()
        fn = strips.residual(original, original, lambda *a, **kw: stats)
        self.assertTrue(same_bits(fn(layer, x), original(layer, x)))
        self.assertTrue(same_bits(x, before))
        self.assertGreater(stats["residual_out"], 1)
        with patch.object(layer.residual, "forward", side_effect=RuntimeError("retry")):
            with self.assertRaisesRegex(RuntimeError, "retry"):
                fn(layer, x)
        self.assertIsNone(strips.pending.get())
        self.assertIsNone(chain.deferred.get())

    def test_reduction_changes_must_fall_back(self):
        with patch.object(torch, "__version__", "2.14.0+cu130"):
            for c in (64, 96, 384, 768, 1008, 1024, 1152, 1280):
                x = torch.empty(1, c, 16, 12, dtype=torch.bfloat16)
                self.assertEqual(norm._plane_tree(x, c, 192), c < 1024)
                self.assertFalse(norm._plane_tree(x, c, 191))
                self.assertFalse(norm._plane_tree(x.flatten()[1:].view(1, -1), c, 192))
        with patch.object(torch, "__version__", "other"):
            self.assertFalse(norm._plane_tree(x, 384, 192))
