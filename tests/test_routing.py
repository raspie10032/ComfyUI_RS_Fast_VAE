"""Selection uses metadata only, and never authorizes an unsafe implementation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rs_fast_vae import providers, routing


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.ones(96))

    def forward(self, x):
        return torch.nn.functional.normalize(x) * self.gamma[:, None, None]


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(providers, "_registered", ()))
        self.enterContext(patch.object(providers, "_activations", ()))
        self.host = SimpleNamespace(
            device=torch.device("cuda", 0),
            output_device=torch.device("cpu"),
            output_channels=4,
            latent_channels=16,
            vae_dtype=torch.bfloat16,
            vae_output_dtype=lambda: torch.float32,
            upscale_ratio=(1, 8, 8),
            downscale_ratio=8,
        )
        self.model = torch.nn.Sequential(torch.nn.Identity()).eval()
        self.image = torch.empty((1, 723, 1157, 4), device="meta")
        self.latent = torch.empty((1, 16, 1, 90, 144), device="meta")

    def decide(self, direction="encode", managed=False, portable=False):
        value = self.image if direction == "encode" else self.latent
        layers = tuple(self.model.modules())
        return routing.decide(self.host, value, direction, layers, managed, portable)

    def test_native_and_io_only(self):
        self.assertEqual(self.decide().name, "native")
        self.assertEqual(self.decide("decode").name, "io")
        self.assertEqual(self.decide("decode", managed=True).name, "native")
        self.assertEqual(routing.pixels(self.host, self.latent, "decode"), 720 * 1152)

    def test_copy_cost_follows_the_output_dtype(self):
        area = 140_000
        before = routing._io_us(self.host, area, "decode")
        self.assertGreater(before, 120)
        self.host.vae_output_dtype = lambda: torch.float16
        self.assertEqual(routing._io_us(self.host, area, "decode"), before / 2)
        self.host.output_device = self.host.device
        self.host.vae_dtype = torch.float16
        self.assertEqual(routing._io_us(self.host, area, "encode"), 0)
        self.host.vae_dtype = torch.float32
        self.assertGreater(routing._io_us(self.host, area, "encode"), 0)

    def test_half_output_changes_the_winner(self):
        self.latent = torch.empty(1, 16, 1, 48, 48, device="meta")
        self.assertEqual(self.decide("decode").name, "io")
        self.host.vae_output_dtype = lambda: torch.float16
        self.assertEqual(self.decide("decode").name, "native")

    def test_reserved_names_cannot_shadow_routes(self):
        for name in ("native", "io", "operators"):
            with self.assertRaises(ValueError):
                providers.register(name, lambda *_: None)

    def test_order_independent_and_no_probe(self):
        slow = Mock(side_effect=AssertionError("selector ran a kernel"))
        fast = Mock(side_effect=AssertionError("selector ran a kernel"))
        for name, gain, fn in (("slow", 2, slow), ("fast", 4000, fast), ("tie", 4000, slow)):
            providers.register(name, lambda *_, n=gain, run=fn: providers.Offer(run, n))
        for _ in range(2):
            decision = self.decide()
            self.assertEqual(decision.name, "fast")
            self.assertIs(decision.run, fast)
            providers._registered = tuple(reversed(providers._registered))
        slow.assert_not_called()
        fast.assert_not_called()

    def test_skip_broken_and_unpriced_candidates(self):
        providers.register("bad", Mock(side_effect=ImportError("missing")))
        for i, estimate in enumerate((float("nan"), float("inf"), -5, 0)):
            providers.register(str(i), lambda *_, n=estimate: providers.Offer(Mock(), n))
        self.assertEqual(self.decide().name, "native")
        providers.register("legacy", lambda *_: lambda *args: None)
        self.assertEqual(self.decide().name, "legacy")
        providers.register("new", lambda *_: providers.Offer(Mock(), 0.5))
        self.assertEqual(self.decide().name, "new")
        self.assertEqual(self.decide("decode").name, "io")

    def test_managed_and_portable_do_not_probe_specializations(self):
        selector = Mock(side_effect=AssertionError("unsafe provider reached"))
        providers.register("optional", selector)
        self.assertEqual(self.decide(managed=True).name, "native")
        self.assertEqual(self.decide(portable=True).name, "operators")
        selector.assert_not_called()

    def test_direction_and_device_capability(self):
        self.model.encoder = torch.nn.Sequential(Norm(), torch.nn.SiLU())
        self.model.eval()
        backend = Mock(side_effect=AssertionError("unnecessary work"))
        backend.supports = lambda device, dtype: device.type == "cuda" and dtype == torch.bfloat16
        providers.register_norm_silu("example", backend)
        self.assertEqual(self.decide().name, "operators")
        self.assertEqual(self.decide("decode").name, "io")
        self.host.vae_dtype = torch.float32
        self.assertEqual(self.decide().name, "native")
        backend.assert_not_called()

    def test_activation_elision_requires_a_new_output(self):
        self.model = torch.nn.Sequential(torch.nn.GroupNorm(1, 16), torch.nn.ReLU())
        layers = tuple(self.model.modules())
        def work():
            return routing._work(self.host, layers, "decode", 10**8)

        self.assertGreater(work(), 0)
        self.model[1].inplace = True
        self.assertLessEqual(work(), 0)

    def test_transfer_only_does_not_require_fusion(self):
        class Temporal(torch.nn.Conv3d):
            def forward(self, x):
                return "causal_zero"

        layer = Temporal(512, 512, (3, 3, 3), dtype=torch.bfloat16)
        layer.weight.untyped_storage()._comfy_tensor_mmap_refs = [True]
        self.model = torch.nn.Sequential(layer).eval()
        self.assertEqual(self.decide(managed=True).name, "native")
        # Four distinct eligible layers cover the fixed setup cost.
        for _ in range(3):
            other = Temporal(512, 512, (3, 3, 3), dtype=torch.bfloat16)
            other.weight.untyped_storage()._comfy_tensor_mmap_refs = [True]
            self.model.append(other.eval())
        self.assertEqual(self.decide(managed=True).name, "operators")
        layer._v_signature = "resident"
        self.assertEqual(self.decide(managed=True).name, "native")

    def test_pointwise_reduction_guard(self):
        try:
            from rs_fast_vae.wan.comfy import _full_wave
        except ImportError as exc:
            self.skipTest(str(exc))
        with patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=66),
        ):
            for h, w, valid in ((64, 64, True), (63, 65, False), (32, 32, True)):
                x = torch.empty(1, 32, 1, h, w, device="meta")
                self.assertEqual(_full_wave(x, 32, projection=True), valid)
            for h, w, allow in (
                (64, 64, True), (24, 24, True), (192, 22, False),
                (16, 640, True), (640, 16, False), (35, 32, False),
            ):
                x = torch.empty(1, 192, 1, h, w, device="meta")
                self.assertEqual(_full_wave(x, 384), allow)
            x = torch.empty(1, 96, 1, 64, 80, device="meta")
            self.assertFalse(_full_wave(x, 192))
            for n, valid in ((130, True), (177, False), (512, True), (920, False),
                             (1024, True), (1408, False), (1856, False), (4096, True),
                             (6123, False), (6357, False), (6383, False), (205, False)):
                x = torch.empty(1, 384, 1, n, device="meta")
                self.assertEqual(_full_wave(x, 1152, projection=True), valid)
                self.assertEqual(_full_wave(x, 384, projection=True), valid)
