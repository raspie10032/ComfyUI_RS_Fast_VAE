"""Model, channel count, image geometry and backend independent rules."""

import os
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from rs_fast_vae import operator_scope
from rs_fast_vae.torch_utils import same_bits


class UnrelatedLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel_first = True
        self.gamma = nn.Parameter(torch.randn(13, 1, 1))
        self.bias = None
        self.scale = 13.0**0.5

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma.to(
            x
        ) + (self.bias.to(x) if self.bias is not None else 0)


class PlainFormula(UnrelatedLayer):
    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma.to(x)


class DifferentEps(UnrelatedLayer):
    def forward(self, x):
        return F.normalize(x, dim=1, eps=1e-4) * self.scale * self.gamma.to(x)


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(sys.modules, {"comfy": None, "cuda.bindings": None, "triton": None})
        )
        self.enterContext(patch.dict(os.environ, RS_FAST_VAE="portable"))
        self.enterContext(torch.inference_mode())

    def test_patterns_without_host(self):
        m = nn.Sequential(
            UnrelatedLayer(), nn.GroupNorm(1, 13), nn.SiLU(), nn.LayerNorm(11), nn.ReLU()
        ).eval()
        for dtype in [torch.float32, torch.bfloat16]:
            x = torch.randn(1, 13, 17, 11, dtype=dtype)
            x[:, :, 0, 0] = -0.0
            before = x.clone()
            m.to(dtype)
            ref = m(x)
            with operator_scope(m) as stats:
                out = m(x)
            self.assertEqual(stats, {"norm_reuse": 1, "activation_reuse": 2})
            self.assertTrue(same_bits(out, ref))
            self.assertTrue(same_bits(before, x))
            self.assertFalse(any("forward" in vars(layer) for layer in m.modules()))

    def test_other_equations_and_observers_left_alone(self):
        m = DifferentEps().eval()
        x = torch.randn(1, 13, 5, 9)
        with operator_scope(m) as stats:
            self.assertTrue(same_bits(m(x), DifferentEps.forward(m, x)))
        self.assertFalse(stats)
        m = nn.Sequential(nn.GroupNorm(1, 13), nn.ReLU()).eval()
        seen = []
        with m[0].register_forward_hook(lambda module, args, output: seen.append(output)):
            with operator_scope(m) as stats:
                m(x)
        self.assertFalse(stats)
        self.assertTrue(same_bits(seen[0], m[0](x)))

    def test_no_extra_addition_on_negative_zero(self):
        m = PlainFormula().eval()
        x = torch.full((1, 13, 5, 9), -0.0)
        m.gamma.fill_(1)
        ref = m(x)
        with operator_scope(m) as stats:
            out = m(x)
        self.assertEqual(stats, {"norm_reuse": 1})
        self.assertTrue(same_bits(ref, out))

    def test_raises_and_restores(self):
        m = UnrelatedLayer().eval()
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with operator_scope(m):
                self.assertIn("forward", vars(m))
                raise RuntimeError("interrupted")
        self.assertNotIn("forward", vars(m))
