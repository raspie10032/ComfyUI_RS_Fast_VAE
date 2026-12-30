"""CPU coverage with a host, VAE and dimensions unknown to the accelerator."""

import importlib
import os
import sys
import unittest
from collections import Counter
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

import rs_fast_vae as ext
from rs_fast_vae import operators, providers
from rs_fast_vae.torch_utils import encoder_input, same_bits


class UnlistedVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = 1
        self.calls = 0
        self.noisy = False

    def encode(self, x):
        self.calls += 1
        result = x[:, :1].expand(-1, 13, -1, -1) * self.factor
        return result + torch.rand(()) if self.noisy else result

    def decode(self, x):
        self.calls += 1
        return x[:, :3]


class HostVAE:
    latent_dim = 2
    latent_channels = 13
    output_channels = 3
    device = output_device = torch.device("cpu")
    disable_offload = False
    vae_dtype = torch.float32
    vae_output_dtype = staticmethod(lambda: torch.float32)
    memory_used_encode = memory_used_decode = staticmethod(lambda shape, dtype: 1)
    throw_exception_if_invalid = staticmethod(lambda: None)
    vae_encode_crop_pixels = staticmethod(lambda x: x[..., :3])
    process_input = staticmethod(lambda x: x - 0.5)
    process_output = staticmethod(lambda x: x.add_(0.5))
    format_encoded = staticmethod(lambda x: x * 2)

    def __init__(self):
        self.first_stage_model = UnlistedVAE().eval()
        self.patcher = SimpleNamespace(model=self.first_stage_model)
        self.native = 0

    def encode(self, pixel_samples):
        self.native += 1
        self.memory_used_encode(pixel_samples.shape, self.vae_dtype)
        y = self.process_input(self.vae_encode_crop_pixels(pixel_samples).movedim(-1, 1))
        return self.format_encoded(self.first_stage_model.encode(y))

    def decode(self, samples_in, vae_options=None):
        self.native += 1
        self.memory_used_decode(samples_in.shape, self.vae_dtype)
        return self.process_output(self.first_stage_model.decode(samples_in).clone()).movedim(1, -1)


class EncoderLayout(unittest.TestCase):
    def test_one_frame_native_retry_uses_original_strides(self):
        for channels in (3, 4):
            image = torch.rand(1, 17, 25, channels)
            vae = SimpleNamespace(
                latent_dim=3, vae_encode_crop_pixels=lambda x: x[:, :16, :24, :3]
            )
            nchw = image[:, :16, :24, :3].movedim(-1, 1)
            for vae.not_video in (False, True):
                expected = nchw.unsqueeze(2) if vae.not_video else nchw.transpose(0, 1)[None]
                result = encoder_input(vae, image)
                self.assertEqual(result.stride(), expected.stride())
                self.assertEqual(result.data_ptr(), image.data_ptr())
                self.assertTrue(same_bits(result, expected))
            vae.latent_dim = 2
            self.assertEqual(encoder_input(vae, image).stride(), nchw.stride())


class Portable(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.inference_mode())
        self.enterContext(patch.dict(os.environ, RS_FAST_VAE="auto"))
        self.enterContext(patch.object(providers, "_registered", ()))
        self.cls = type("SomeVAE", (HostVAE,), {})
        # An unrelated host version, no Wan, no CUDA bindings, no Triton.
        host = ModuleType("comfy")
        host.sd = SimpleNamespace(VAE=self.cls)
        self.mm = host.model_management = SimpleNamespace(
            load_models_gpu=Mock(),
            raise_non_oom=Mock(),
            soft_empty_cache=Mock(),
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {"comfy": host, "cuda.bindings": None, "triton": None, "comfyui_version": None},
            )
        )
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        portable = importlib.import_module("rs_fast_vae.portable")
        self.enterContext(patch.object(portable, "mm", self.mm))
        with patch.object(portable, "_can_elide_copy", return_value=True):
            self.assertTrue(ext.install())
            self.assertTrue(ext.install())
        self.v = self.cls()
        self.x = torch.rand(1, 19, 43, 3)
        self.z = torch.rand(1, 13, 19, 43)

    def test_missing_device_queries_fall_back_before_compute(self):
        with patch.object(torch, "is_autocast_enabled", side_effect=TypeError):
            self.v.encode(self.x)
        self.assertEqual(self.v.native, 1)
        self.assertEqual(self.v._rs_last_call, {"bypass": 1})
        self.v.device = torch.device("cuda")
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_allocator_backend", None, create=True),
        ):
            self.v.decode(self.z)
        self.assertEqual(self.v.native, 2)
        self.assertEqual(self.v._rs_last_call, {"bypass": 1})
        self.mm.load_models_gpu.assert_not_called()

    def test_decode_estimate_does_not_block_encoder(self):
        self.v.first_stage_model.comfy_decode_estimate_is_reliable = True
        self.v.encode(self.x)
        self.assertEqual(self.v.native, 0)
        self.v.decode(self.z)
        self.assertEqual(self.v.native, 1)
        self.assertEqual(self.v._rs_last_call, {"native": 1, "host_io": 1})
        self.v.first_stage_model.comfy_has_chunked_io = True
        self.v.encode(self.x)
        self.assertEqual(self.v.native, 2)
        self.assertEqual(self.v._rs_last_call, {"native": 1, "host_io": 1})

    def test_host_transform_preserved_when_api_changes(self):
        class OtherHost(HostVAE):
            def encode(self, pixel_samples):
                return super().encode(pixel_samples) + 0.25

        adapter = sys.modules["rs_fast_vae.portable"]
        self.assertFalse(adapter._can_elide_copy(OtherHost.encode, "encode"))
        obj = OtherHost()
        ref = obj.encode(self.x)
        self.assertTrue(adapter.install(OtherHost))
        self.assertTrue(same_bits(ref, obj.encode(self.x)))
        self.assertEqual(obj._rs_last_call, {"native": 1, "host_io": 1})

    def test_no_model_device_or_size_list(self):
        for size in [(19, 43), (61, 13)]:
            x = torch.rand(1, *size, 4)
            for factor in (1, 2):
                self.v.first_stage_model.factor = factor
                base = HostVAE()
                base.first_stage_model.factor = factor
                self.assertTrue(same_bits(self.v.encode(x), base.encode(x)))
                self.assertEqual(self.v._rs_last_call, {"native": 1})
        self.assertEqual(self.v.first_stage_model.calls, 4)
        self.assertEqual(self.v.native, 0)

    def test_decode_does_not_mutate_a_borrowed_view(self):
        before = self.z.clone()
        y = self.v.decode(self.z)
        self.assertTrue(same_bits(y, HostVAE().decode(before)))
        self.assertTrue(same_bits(self.z, before))
        self.assertEqual(self.v._rs_last_call, {"portable": 1, "output_copies_avoided": 1})

    def test_strict_returns_native_and_restores_rng(self):
        os.environ["RS_FAST_VAE"] = "strict"
        with torch.random.fork_rng(devices=[]):
            self.v.first_stage_model.noisy = True
            torch.manual_seed(123)
            native = HostVAE()
            native.first_stage_model.noisy = True
            expected = native.encode(self.x)
            after = torch.get_rng_state()
            torch.manual_seed(123)
            self.assertTrue(same_bits(expected, self.v.encode(self.x)))
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(self.v._rs_last_call, {"native": 1, "checks": 1})

    def test_strict_compares_provider_output_at_node_boundary(self):
        os.environ["RS_FAST_VAE"] = "strict"
        ext.register_provider("fake", lambda *a: lambda vae, x, stats: x)
        with self.assertLogs("rs_fast_vae", "ERROR"):
            out = self.v.encode(self.x)
        self.assertTrue(same_bits(out, HostVAE().encode(self.x)))
        self.assertEqual(self.v._rs_last_call, {"checks": 1, "mismatch": 1})

    def test_provider_can_be_skipped_or_decline(self):
        broken = Mock(side_effect=ImportError("unavailable"))
        ext.register_provider("a", broken)
        ext.register_provider("b", lambda *a: None)
        self.v.encode(self.x)
        self.assertEqual(self.v._rs_last_call, {"native": 1})
        os.environ["RS_FAST_VAE"] = "portable"
        self.v.encode(self.x)
        broken.assert_called_once()
        with self.assertRaises(ValueError):
            ext.register_provider("a", broken)

    def test_no_specialization_for_unsafe_calls(self):
        ext.register_provider("forbidden", lambda *a: self.fail("selector reached"))
        self.v.encode(self.x.expand(2, -1, -1, -1))
        self.v.decode(self.z, vae_options={"custom": True})
        self.v.latent_channels = 4
        self.v.encode(self.x)
        self.v.latent_channels = 13
        self.v.first_stage_model.sample = True
        self.v.encode(self.x)
        self.v.first_stage_model.sample = False
        self.v.patcher.patches = {"key": 1}
        self.v.encode(self.x)
        self.v.patcher.patches = {}
        with self.v.first_stage_model.register_forward_hook(lambda *a: None):
            self.v.encode(self.x)
        self.v.seamless_tiling = (True, False)
        self.v.decode(self.z)
        self.assertEqual(self.v.native, 7)

    def test_op_scope_and_gradients(self):
        a, b = UnlistedVAE(), UnlistedVAE()
        stats = Counter()
        with operators.active(a, stats):
            self.assertIs(operators._stats(a), stats)
            self.assertIsNone(operators._stats(b))
            with operators.active(b, Counter()):
                self.assertIsNone(operators._stats(a))
            self.assertIs(operators._stats(a), stats)
            with torch.enable_grad():
                self.assertIsNone(operators._stats(a))
        self.assertIsNone(operators._stats(a))

    def test_oom_releases_and_retries(self):
        self.mm.load_models_gpu.side_effect = torch.OutOfMemoryError("test")
        with self.assertLogs("rs_fast_vae", "WARNING"):
            self.v.encode(self.x)
        self.assertEqual(self.v.native, 1)
        self.assertEqual(self.v._rs_last_call, {"oom": 1})
        self.mm.soft_empty_cache.assert_called_once()

    def test_signed_zero_and_mean_guard(self):
        model = self.v.first_stage_model
        model.sample = False
        mean = operators._mean(lambda *a: None, UnlistedVAE)
        data = torch.tensor([[0.0, -0.0, 1.0, 2.0]])
        with operators.active(model, Counter()):
            self.assertTrue(same_bits(mean(model, data)[0], data[:, :2]))
            model.sample = True
            self.assertIsNone(mean(model, data))
        self.assertIsNone(mean(model, data))

    def test_rgba_and_rgb_with_opaque_padding(self):
        class FourChannels(UnlistedVAE):
            def encode(self, x):
                return x.repeat(1, 16, 1, 1)

            def decode(self, x):
                return x[:, :4]

        self.v.output_channels = 4
        self.v.latent_channels = 64
        self.v.first_stage_model = FourChannels().eval()
        self.v.patcher.model = self.v.first_stage_model
        self.v.vae_encode_crop_pixels = lambda x: torch.nn.functional.pad(
            x, (0, 4 - x.shape[-1]), value=1.0
        )
        for channels in (3, 4):
            x = torch.rand(1, 19, 43, channels)
            expected = self.v.vae_encode_crop_pixels(x)
            latent = self.v.encode(x)
            self.assertEqual(latent.shape, (1, 64, 19, 43))
            self.v.process_output = lambda x: x.div_(2).add_(0.5)
            self.assertTrue(same_bits(self.v.decode(latent), expected))
            self.assertEqual(self.v._rs_last_call["portable"], 1)
