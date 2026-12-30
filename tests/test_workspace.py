"""Only new workspace decisions and native retry. No GPU or model weights."""

import os
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rs_fast_vae import video, workspace

M = workspace.MIB


class NewPolicy(unittest.TestCase):
    def test_requests(self):
        v = SimpleNamespace(
            device=torch.device("cuda"),
            output_device=torch.device("cpu"),
            vae_dtype=torch.bfloat16,
            disable_offload=False,
            patcher=SimpleNamespace(is_dynamic=lambda: True),
        )
        with (
            patch.dict(os.environ, RS_FAST_VAE_MEMORY=" aUtO "),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "get_allocator_backend", return_value="cudaMallocAsync"),
            patch.object(
                workspace,
                "image",
                side_effect=lambda v, x, enc: workspace.image_budget(enc, 2048, 2048),
            ),
        ):
            x = torch.zeros(1)
            for enc, native, expected in [(False, 7200, 4224), (True, 4800, 4352)]:
                stats = {}
                self.assertEqual(
                    workspace.budget(v, x, enc, native * M, stats, operators=True), expected * M
                )
                self.assertEqual(stats["native_workspace_bytes"], native * M)
                self.assertEqual(workspace.budget(v, x, enc, native * M, {}), native * M)
            plan = video.choose("wan21", "decode", (81, 720, 1280), True)
            self.assertEqual(workspace.budget(v, x, False, 12304 * M, {}, video=plan), 4480 * M)
            self.assertEqual(workspace.budget(v, x, False, 1024 * M, {}, video=plan), 1024 * M)
            unlisted = video.choose("wan21", "decode", (81, 1280, 720), True)
            self.assertEqual(
                workspace.budget(v, x, False, 12304 * M, {}, video=unlisted), 12304 * M
            )
            with patch.dict(os.environ, RS_FAST_VAE_MEMORY=" Native "):
                self.assertEqual(
                    workspace.budget(v, x, False, 12304 * M, {}, video=plan), 12304 * M
                )

    def test_retry(self):
        host = SimpleNamespace(model_management=SimpleNamespace())
        with patch.dict(sys.modules, {"comfy": host}):
            from rs_fast_vae import portable
        requests = []

        def load(patchers, memory_required, **kwargs):
            requests.append(memory_required)

        class V:
            device = torch.device("cpu")
            vae_dtype = torch.float32
            disable_offload = False
            patcher = object()
            first_stage_model = torch.nn.Sequential(torch.nn.Identity()).eval()

            def throw_exception_if_invalid(self):
                pass

            def memory_used_decode(self, shape, dtype):
                return 12304 * M

            def decode(self, samples_in):
                load([self.patcher], self.memory_used_decode(samples_in.shape, self.vae_dtype))
                return samples_in

            def encode(self, pixel_samples):
                return pixel_samples

        v = V()

        def raise_non_oom(exc):
            if not isinstance(exc, torch.OutOfMemoryError):
                raise exc

        mm = SimpleNamespace(
            load_models_gpu=load, soft_empty_cache=lambda: None, raise_non_oom=raise_non_oom
        )
        x = torch.zeros(1, 16, 3, 2, 2)
        with (
            torch.inference_mode(),
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.object(portable, "mm", mm),
            patch.object(portable.operators, "install", return_value=True),
            patch.object(portable, "_can_elide_copy", return_value=True),
            patch.object(portable, "_eligible", return_value=True),
            patch.object(video, "select", return_value=video.Plan("wan21", "stream", 2782)),
            patch.object(workspace, "budget", return_value=4480 * M),
        ):
            portable.install(V)
            for error in (video.Decline, torch.OutOfMemoryError):
                requests.clear()

                @contextmanager
                def fail(*args, error=error):
                    view = video._containers(v.first_stage_model)
                    view.forward = None
                    self.assertTrue(callable(v.first_stage_model.forward))
                    raise error("retry")
                    yield

                with patch.object(video, "private", fail):
                    self.assertIs(v.decode(x), x)
                self.assertEqual(requests, [4480 * M, 12304 * M])
                self.assertEqual(v._rs_selected_route, "native")
