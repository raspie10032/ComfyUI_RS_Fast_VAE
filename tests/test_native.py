"""Dispatch regression tests. The Triton launch is stubbed on CPU."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:
    import rs_fast_vae.wan.comfy as adapter
except ImportError:
    adapter = None


@unittest.skipIf(adapter is None, "Triton unavailable")
class Native(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.guard = adapter.NativeWan()
        self.x = torch.zeros(1, dtype=torch.bfloat16)

    def run_node(self):
        return self.guard.run(None, self.x, "encode", lambda x: x)

    def test_unknown_or_off(self):
        self.assertIs(self.run_node(), self.x)
        with (
            patch.dict(os.environ, RS_FAST_VAE="off"),
            patch.object(self.guard, "_eligible", side_effect=AssertionError),
        ):
            self.assertIs(self.run_node(), self.x)
        with (
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.object(self.guard, "_eligible", side_effect=AttributeError),
        ):
            self.assertIs(self.run_node(), self.x)
        self.assertEqual(self.guard.stats["bypass"], 3)

    def test_first_and_repeated_inputs_are_always_recomputed(self):
        import weakref

        for mode in ("auto", "single"):
            self.guard = adapter.NativeWan()
            with (
                patch.dict(os.environ, RS_FAST_VAE=mode),
                patch.object(self.guard, "_eligible", return_value=True),
                patch.object(
                    adapter, "OnePass", return_value=SimpleNamespace(context_id=17)
                ) as launcher,
                patch.object(adapter, "_encode", side_effect=lambda m, x: x + m.w) as kernel,
            ):
                model = SimpleNamespace(w=0)
                for i in range(4):
                    model.w = i
                    result = self.guard.run(
                        model, self.x, "encode", lambda x: self.fail("reference")
                    )
                    self.assertEqual(result.item(), i)
                    ref = weakref.ref(result)
                    del result
                    self.assertIsNone(ref())
                self.assertEqual(launcher.call_count, 4)
                self.assertEqual(kernel.call_count, 4)
                self.assertEqual(self.guard.stats, {"single": 4})
            self.assertEqual(vars(self.guard).keys(), {"stats"})

    def test_strict_stages_full_strips_and_tail(self):
        def transform(x):
            return x * 2.0 - 1.0

        vae = SimpleNamespace(
            process_input=transform,
            _rs_pixel_transform=transform,
            device=torch.device("cpu"),
            vae_dtype=torch.bfloat16,
        )
        pixels = torch.rand(1, 1, 1448, 1440, 3).movedim(-1, 1)
        with torch.inference_mode(), patch.dict(os.environ, RS_FAST_VAE="strict"):
            actual = self.guard.stage_pixels(vae, pixels)
            self.assertIsNotNone(actual)
            self.assertTrue(adapter.same_bits(actual, transform(pixels).bfloat16()))
            vae._rs_pixel_transform = None
            self.assertIsNone(self.guard.stage_pixels(vae, pixels))

    def test_strict_signed_zero(self):
        with (
            patch.dict(os.environ, RS_FAST_VAE="strict"),
            patch.object(self.guard, "_eligible", return_value=True),
            patch.object(adapter, "OnePass", return_value=SimpleNamespace(context_id=17)),
            patch.object(adapter, "_encode", return_value=-self.x) as kernel,
            self.assertLogs(adapter.log, level="ERROR"),
        ):
            for _ in range(2):
                self.assertIs(self.run_node(), self.x)
            self.assertEqual(kernel.call_count, 2)
            self.assertEqual(self.guard.stats, {"mismatch": 2, "checks": 2})

    def test_exception_does_not_poison_next_invocation(self):
        out = self.x.clone()
        with (
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.object(self.guard, "_eligible", return_value=True),
            patch.object(adapter, "OnePass", return_value=SimpleNamespace(context_id=17)),
            patch.object(adapter, "_encode", side_effect=[ValueError("unsupported"), out]),
            self.assertLogs(adapter.log, level="WARNING"),
        ):
            self.assertIs(self.run_node(), self.x)
            self.assertIs(self.run_node(), out)
            self.assertEqual(self.guard.stats, {"errors": 1, "single": 1})
            from rs_fast_vae.wan.aot import _dispatch

            self.assertIsNone(_dispatch.get())

    def test_oom_delegates_to_comfy(self):
        with (
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.object(self.guard, "_eligible", return_value=True),
            patch.object(adapter, "OnePass", return_value=SimpleNamespace(context_id=17)),
            patch.object(adapter, "_encode", side_effect=torch.cuda.OutOfMemoryError),
            self.assertRaises(torch.cuda.OutOfMemoryError),
        ):
            self.run_node()
        self.assertEqual(self.guard.stats, {"oom": 1})

    def test_decode_marker_belongs_only_to_successful_output(self):
        with (
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.object(self.guard, "_eligible", return_value=True),
            patch.object(adapter, "OnePass", return_value=SimpleNamespace(context_id=17)),
            patch.object(adapter, "_decode", return_value=self.x.clone()),
        ):
            y = self.guard.run(None, self.x, "decode", lambda x: self.fail("reference"))
            self.assertTrue(y._rs_fast_vae_single_decode)
            self.assertFalse(hasattr(self.x, "_rs_fast_vae_single_decode"))

    def test_no_data_retained_by_launcher(self):
        from rs_fast_vae.wan.aot import _dispatch, use_kernels

        self.assertIsNone(_dispatch.get())
        with use_kernels("first"):
            with use_kernels("other"):
                self.assertEqual(_dispatch.get(), "other")
            self.assertEqual(_dispatch.get(), "first")
        self.assertIsNone(_dispatch.get())

    def test_odd_coarse_norm_uses_native_reduction(self):
        gamma = torch.ones((96, 1, 1, 1), dtype=torch.bfloat16)

        class Norm(torch.nn.Module):
            def forward(self, x):
                assert x.is_contiguous()
                return torch.nn.functional.normalize(x, dim=1)

        layer = Norm()
        layer.gamma = gamma
        layer.bias = None
        layer.channel_first = True
        for h, w in ((125, 125), (125, 126)):
            x = torch.randn((1, 96, 1, h, w), dtype=torch.bfloat16)
            with patch.object(adapter, "norm_act", side_effect=AssertionError):
                ref = torch.nn.functional.silu(layer(x))
                y = adapter._norm(adapter._last(x), layer)
                self.assertTrue(adapter.same_bits(y, ref))
                self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))
        x = adapter._last(torch.ones(1, 96, 1, 125, 128, dtype=torch.bfloat16))
        with patch.object(adapter, "norm_act", return_value=x) as fast:
            self.assertIs(adapter._norm(x, layer), x)
            fast.assert_called_once()
