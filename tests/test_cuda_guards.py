"""CUDA lifetime, backend isolation and ABI tests without a CUDA installation."""

import ctypes as ct
import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import rs_fast_vae as ext
from rs_fast_vae import compat, cudnn, norm, plan, video
from rs_fast_vae.wan import aot, attention


class CudaLifetime(unittest.TestCase):
    def setUp(self):
        self.d = Mock()
        self.d.cuCtxGetCurrent.return_value = (0, 38)
        self.d.cuCtxGetId.return_value = (0, 2**34)
        self.d.cuModuleLoadData.side_effect = lambda _: (0, object())
        self.d.cuModuleGetFunction.side_effect = lambda mod, name: (0, object())
        self.d.cuLaunchKernel.return_value = (0,)
        self.enterContext(
            patch.dict(sys.modules, {"cuda.bindings": SimpleNamespace(driver=self.d)})
        )
        self.device = torch.device("cuda", 0)
        self.current = self.enterContext(patch.object(torch.cuda, "current_device", return_value=0))
        self.enterContext(patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)))
        self.enterContext(
            patch.object(torch.cuda, "current_stream", return_value=Mock(cuda_stream=1))
        )
        for cache in (norm._load, norm._pointwise, attention._build, aot._module):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

    def test_same_address_new_lifetime(self):
        kernel = SimpleNamespace(__name__="unit", constexprs=())
        key, _ = aot.layout(kernel, (), {})
        info = dict(file="sm89-attention-00.cubin", name="run", shared=0, threads=32)
        self.enterContext(patch.object(aot, "_manifest", return_value={key: info}))

        def handles():
            runner = aot.OnePass(self.device)
            runner(kernel, (1,), (), {})
            aot_fn = self.d.cuLaunchKernel.call_args.args[0]
            norm._launch(SimpleNamespace(device=self.device), "norm_tail", (1, 1), (1, 1), 0)
            norm_fn = self.d.cuLaunchKernel.call_args.args[0]
            attn_fn = attention._build(runner.context_id, runner.sm)[1]
            return runner, (aot_fn, norm_fn, attn_fn)

        runner, first = handles()
        self.assertEqual(runner.context_id, 2**34)
        self.assertEqual(handles()[1], first)
        self.d.cuCtxGetId.return_value = (0, 2**34 + 1)
        with self.assertRaises(compat.ContextUnavailable):
            runner(kernel, (1,), (), {})
        other, second = handles()
        for old, new in zip(first, second, strict=True):
            self.assertIsNot(old, new)
        self.assertEqual(self.d.cuModuleLoadData.call_count, 6)
        self.current.return_value = 1
        with self.assertRaises(compat.ContextUnavailable):
            other(kernel, (1,), (), {})
        with self.assertRaises(compat.ContextUnavailable):
            aot.OnePass(self.device)
        self.assertEqual(self.d.cuLaunchKernel.call_count, 6)

    def test_id_lookup_never_falls_back_to_address(self):
        for status in ((1, 38), (0, 0)):
            self.d.cuCtxGetCurrent.return_value = status
            with self.assertRaises(compat.ContextUnavailable):
                compat.current_context()
        self.d.cuCtxGetId.assert_not_called()
        self.d.cuCtxGetCurrent.return_value = (0, 38)
        self.d.cuCtxGetId.return_value = (1, 0)
        with self.assertRaises(compat.ContextUnavailable):
            aot.OnePass(self.device)
        del self.d.cuCtxGetId
        with self.assertRaises(compat.ContextUnavailable):
            compat.current_context()
        self.d.cuModuleLoadData.assert_not_called()

    def test_cleanup_does_not_switch_into_another_lifetime(self):
        destroy = Mock()
        plan._destroy(destroy, 42, 38, 97)
        destroy.assert_not_called()
        self.d.cuCtxPushCurrent.assert_not_called()

    def test_failed_attention_lookup_unloads_module(self):
        self.d.cuModuleGetFunction.side_effect = None
        self.d.cuModuleGetFunction.return_value = (1, None)
        with self.assertRaises(RuntimeError):
            attention._build(97, 89)
        self.d.cuModuleUnload.assert_called_once()
        self.assertEqual(attention._build.cache_info().currsize, 0)

    def test_video_unavailable_context_declines_only_that_call(self):
        v = SimpleNamespace(first_stage_model=torch.nn.Identity())
        variant = SimpleNamespace(variant=lambda *a: nullcontext())
        with patch.dict(sys.modules, {"rs_fast_vae.video.wan21": variant}):
            for error, expected in (
                (compat.ContextUnavailable, video.Decline),
                (RuntimeError, RuntimeError),
            ):
                with (
                    self.assertRaises(expected),
                    video.private(v, "decode", video.Plan("wan21", "stream")),
                ):
                    raise error("unavailable")


class OptionalBackends(unittest.TestCase):
    def test_independent_install(self):
        vae = SimpleNamespace(encode=Mock(), decode=Mock())
        fake = SimpleNamespace(VAE=vae)
        adapter = Mock()
        self.enterContext(patch.dict(os.environ, RS_FAST_VAE="auto"))
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "comfy": SimpleNamespace(sd=fake),
                    "cuda.bindings": SimpleNamespace(driver=Mock()),
                },
            )
        )
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=True))
        self.enterContext(patch.object(torch.version, "hip", None))
        self.enterContext(patch.object(ext, "portable", adapter, create=True))
        for broken, label in (
            ("_install_norm", "normalization module"),
            ("_install_wan", "Wan CUDA"),
            ("_install_point", "point projection"),
        ):
            with (
                self.subTest(broken=broken),
                patch.object(ext, "_install_norm") as normal,
                patch.object(ext, "_install_wan") as wan,
                patch.object(ext, "_install_point") as point,
                self.assertLogs("rs_fast_vae", level="WARNING") as logs,
            ):
                getattr(ext, broken).side_effect = ImportError("simulated")
                self.assertTrue(ext.install())
                normal.assert_called_once()
                wan.assert_called_once_with(vae.encode, vae.decode)
                point.assert_called_once()
                self.assertEqual(len(logs.output), 1)
                self.assertIn(label, logs.output[0])

    def test_no_uid_api_preserves_portable_install(self):
        vae = SimpleNamespace(encode=Mock(), decode=Mock())
        with (
            patch.dict(os.environ, RS_FAST_VAE="auto"),
            patch.dict(
                sys.modules,
                {
                    "comfy": SimpleNamespace(sd=SimpleNamespace(VAE=vae)),
                    "cuda.bindings": SimpleNamespace(driver=SimpleNamespace()),
                },
            ),
            patch.object(ext, "portable", create=True) as adapter,
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.version, "hip", None),
            patch.object(ext, "_optional") as optional,
            self.assertLogs("rs_fast_vae", level="INFO") as logs,
        ):
            self.assertTrue(ext.install())
            adapter.install.assert_called_once_with(vae)
            optional.assert_not_called()
            self.assertIn("cuCtxGetId", logs.output[-1])

    def test_one_duplicate_does_not_disable_sibling_ops(self):
        with (
            patch.object(ext, "register_normalizer") as normal,
            patch.object(ext, "register_norm_silu", side_effect=ValueError("duplicate")),
            patch.object(ext, "register_mean2x2") as mean,
            patch.object(ext, "register_residual_store") as store,
            self.assertLogs("rs_fast_vae", level="WARNING") as logs,
        ):
            ext._install_norm()
        self.assertIn("norm_silu", logs.output[0])
        normal.assert_called_once()
        mean.assert_called_once()
        store.assert_called_once()

    def test_cudnn_abi(self):
        lib = Mock()
        cudnn.bind(lib)
        self.assertIs(lib.cudnnGetVersion.restype, ct.c_size_t)
        self.assertEqual(lib.cudnnGetVersion.argtypes, ())
        ptr, enum, count = ct.c_void_p, ct.c_int, ct.c_int64
        self.assertEqual(lib.cudnnCreate.argtypes, (ct.POINTER(ptr),))
        self.assertEqual(lib.cudnnBackendCreateDescriptor.argtypes, (enum, ct.POINTER(ptr)))
        self.assertEqual(lib.cudnnBackendSetAttribute.argtypes, (ptr, enum, enum, count, ptr))
        self.assertEqual(
            lib.cudnnBackendGetAttribute.argtypes, (ptr, enum, enum, count, ct.POINTER(count), ptr)
        )
        for fn in (lib.cudnnDestroy, lib.cudnnBackendDestroyDescriptor, lib.cudnnBackendFinalize):
            self.assertEqual(fn.argtypes, (ptr,))
            self.assertIs(fn.restype, ct.c_int)
