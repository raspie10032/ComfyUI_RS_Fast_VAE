"""Video safety and convolution selection without loading any weights."""

import inspect
import sys
import unittest
from functools import wraps
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from rs_fast_vae import compat, plan, video


class MethodGuards(unittest.TestCase):
    def test_source_and_wrapper(self):
        def encode(x):
            return x

        digest = compat._method_digest(inspect.getsource(encode))
        self.assertTrue(compat.method_matches(encode, digest))
        self.assertFalse(compat.method_matches(encode, "invalid"))
        self.assertFalse(compat.method_matches(len, digest))

        @wraps(encode)
        def wrapped(x):
            return x + 1

        self.assertFalse(compat.method_matches(wrapped, digest))
        with patch.object(inspect, "getsource", side_effect=OSError):
            self.assertFalse(compat.method_matches(encode, digest))

    def test_portable_join_checks_selected_method(self):
        for family, task, channels, scale in (
            ("wan21", "encode", 16, 8),
            ("wan22", "encode", 48, 16),
            ("wan22", "decode", 48, 16),
        ):
            with self.subTest(family=family, task=task):
                self.check_join(family, task, channels, scale)

    def check_join(self, family, task, channels, scale):
        class Wan:
            dim = 0  # portable only
            patch_size = 2
            num_res_blocks = 2
            attn_scales = ()
            z_dim = channels
            dim_mult = (1, 2, 4, 4)
            temperal_downsample = (False, True, True)

            def encode(self, x):
                return x

            def decode(self, x):
                return x

        host = SimpleNamespace(WanVAE=Wan, __name__=__name__)
        other = SimpleNamespace(WanVAE=type("Other", (), {}))
        wan = SimpleNamespace(
            vae=host if family == "wan21" else other,
            vae2_2=host if family == "wan22" else other,
        )
        modules = {
            "comfy.ldm.models.autoencoder": SimpleNamespace(AutoencoderKL=object),
            "comfy.ldm.wan": wan,
        }
        v = SimpleNamespace(
            first_stage_model=Wan(),
            latent_dim=3,
            latent_channels=channels,
            not_video=False,
            output_channels=3,
            output_device=torch.device("cpu"),
            disable_offload=False,
            spacial_compression_encode=lambda: scale,
            spacial_compression_decode=lambda: scale,
        )
        val = torch.empty((5, 32, 32, 3) if task == "encode" else (1, channels, 2, 2, 2))
        fn = getattr(Wan, task)
        key = (family, task)
        digest = compat._method_digest(inspect.getsource(fn))
        with patch.dict(sys.modules, modules), patch.dict(video._WAN_METHODS, {key: digest}):
            self.assertEqual(video.select(v, val, task, True).mode, "join")
            with patch.object(Wan, task, lambda self, x: x + 1):
                self.assertIsNone(video.select(v, val, task, True))
            with patch.object(fn, "__module__", "foreign"):
                self.assertIsNone(video.select(v, val, task, True))
            setattr(v.first_stage_model, task, fn)
            self.assertIsNone(video.select(v, val, task, True))


class VideoConvolution(unittest.TestCase):
    def test_batch_and_source_width(self):
        query = Mock(orders={})
        query.read.side_effect = [(22, plan.tile_knobs(0, k, 2)) for k in (0, 1, 0)]
        token = plan._current.set(query)
        self.addCleanup(plan._current.reset, token)
        x = torch.empty(4, 384, 64, 62, device="meta")
        self.assertEqual(plan.order(x[:1], 192, -2, full_width=112), (32, 1))
        query.read.assert_called_once_with(64, 112, 384, 192, -2, batch=1)
        for _ in range(2):
            self.assertEqual(plan.order(x, 192, -2, full_width=112), (64, 1))
        query.read.assert_called_with(64, 112, 384, 192, -2, batch=4)
        self.assertEqual(plan.order(x, 192, -2, full_width=114), (32, 1))
        self.assertEqual(query.read.call_count, 3)

    def test_native_stripe_requires_same_plan(self):
        q = Mock()
        native = (22, plan.tile_knobs(0, 1, 2))
        q.read.side_effect = [native, native, native, (22, plan.tile_knobs(0, 0, 2)), (999, {})]
        args = (q, 1, 256, 448, 244, 96, 96, 2)
        self.assertEqual(plan._video_order(*args), (None, 1))
        self.assertIsNone(plan._video_order(*args))
        self.assertIsNone(plan._video_order(*args))

    def test_engine_45_requires_known_knobs(self):
        q = Mock()
        knobs = {plan.Knob.TILE_SIZE: 1, plan.Knob.KBLOCK: 4, plan.Knob.STAGES: 2}
        q.read.side_effect = [(45, knobs), (45, {**knobs, 99: 1})]
        args = (q, 4, 64, 112, 62, 384, 192, -2)
        self.assertEqual(plan._video_order(*args), (64, 1))
        self.assertIsNone(plan._video_order(*args))


class VideoRuntime(unittest.TestCase):
    def setUp(self):
        try:
            import triton

            from rs_fast_vae.video.jit import run_jit
        except ImportError as exc:
            self.skipTest(str(exc))
        self.triton = triton
        self.run_jit = run_jit
        self.kernel = MagicMock(__name__="test_kernel")

    def test_compiler_failures(self):
        for error in (
            self.triton.CompilationError(None, None, "invalid IR"),
            self.triton.OutOfResources(129, 128, "shared memory"),
            RuntimeError("PassManager::run failed"),
            RuntimeError("Failed to find C compiler"),
            RuntimeError("Triton Error [CUDA]: no kernel image is available"),
        ):
            self.kernel.__getitem__.return_value.side_effect = error
            with self.assertRaises(video.Decline) as ctx:
                self.run_jit(self.kernel, (1,), 0)
            self.assertIs(ctx.exception.__cause__, error)

    def test_device_faults_and_cancellation_propagate(self):
        for error in (
            torch.OutOfMemoryError("memory"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("device-side assert triggered during compilation"),
            RuntimeError("compilation failed: out of memory"),
            RuntimeError("unexpected failure"),
            KeyboardInterrupt(),
        ):
            self.kernel.__getitem__.return_value.side_effect = error
            with self.assertRaises(type(error)) as ctx:
                self.run_jit(self.kernel, (1,), 0)
            self.assertIs(ctx.exception, error)

    def test_history(self):
        with patch.dict(
            sys.modules,
            {
                "comfy": SimpleNamespace(ops=Mock()),
                "comfy.ops": Mock(),
                "comfy.ldm.wan": SimpleNamespace(vae=Mock()),
            },
        ):
            from rs_fast_vae.video import wan21

            ring = wan21.History(2)

            def push(t, first):
                ring.push(torch.empty(1, 96, t, 2, 2), None, None, first)

            with patch.object(wan21, "norm_to"):
                with self.assertRaises(video.Decline):
                    push(1, False)
                push(1, True)
                with self.assertRaises(video.Decline):
                    push(2, False)
                push(1, True)
                for t, first in ((0, False), (5, False), (1, True)):
                    with self.assertRaises(video.Decline):
                        push(t, first)
                push(4, False)
                ring.reset()
                self.assertIsNone(ring.cur)
                with self.assertRaises(video.Decline):
                    push(2, False)


class StreamCopy(unittest.TestCase):
    def test_direct_stripe_widening(self):
        # Feed two time groups with overlapping stripes. No CUDA, pinned memory or model.
        with patch.dict(sys.modules, {"comfy.ldm.wan": SimpleNamespace(vae=Mock())}):
            from rs_fast_vae.video import streaming

        raw = torch.arange(3 * 9 * 8 * 64).reshape(1, 3, 9, 8, 64).to(torch.bfloat16)
        raw[0, 0, 0, 0, 0] = -0.0
        z = torch.empty(1, 16, 3, 1, 8)
        out = torch.empty_like(raw, dtype=torch.float32)
        # Stand in for the output of layer 7. Each element contains the
        # full-width frame's first pixel coordinate and time index.
        coords = torch.arange(16).mul(4).expand(1, 1, 9, 1, 16).clone()
        coords += torch.arange(9).reshape(1, 1, 9, 1, 1) * 64
        m = SimpleNamespace(
            conv2=lambda z: z, decoder=Mock(side_effect=[[coords[:, :, :1]], [coords[:, :, 1:]]])
        )

        def run_up(dec, start, ref, cache, idx, parts):
            chunk = ref[0]
            t, lo = divmod(int(chunk.flatten()[0]), 64)
            parts.append(
                raw[:, :, t : t + chunk.size(2), :, lo : lo + chunk.size(-1) * 4].contiguous()
            )

        wan = SimpleNamespace(
            count_cache_layers=lambda _: 1, Decoder3d=SimpleNamespace(run_up=run_up)
        )
        reset = Mock()
        with (
            patch.object(streaming, "wan", wan),
            patch.object(streaming, "stage", lambda x: x.contiguous()),
            patch.object(torch.cuda, "current_stream", return_value=Mock()),
            patch.object(
                torch, "empty", side_effect=AssertionError("unexpected full clip allocation")
            ),
        ):
            result = streaming.decode_stream(m, z, out, reset, 2)
        self.assertIs(result, out)
        self.assertEqual(reset.call_count, 2)
        self.assertTrue(torch.equal(out.view(torch.int32), raw.float().view(torch.int32)))
