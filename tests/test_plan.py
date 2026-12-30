"""Exercise the per-thread runtime guard without touching a real accelerator."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rs_fast_vae import plan


class ContextGuard(unittest.TestCase):
    def setUp(self):
        self.owner = self.enterContext(
            patch.object(plan, "_Runtime", side_effect=lambda *_: MagicMock())
        )
        self.enterContext(patch.object(plan, "_local", threading.local()))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=True))
        self.enterContext(patch.object(torch.cuda, "current_device", return_value=0))
        self.current = self.enterContext(
            patch.object(plan.compat, "current_context", return_value=(38, 97))
        )
        self.x = SimpleNamespace(
            device=torch.device("cuda", 0), shape=(1, 96, 384, 512), size=lambda _: 96
        )

    def test_context_fences_apply_to_already_seen_shapes(self):
        with plan.convolution_scope(97):
            query = plan._current.get()
            query.orders[(384, 512, 96, 96, 1)] = (32, 1)
            self.assertEqual(plan.order(self.x, 96), (32, 1))
            copy = copy_context()
            with ThreadPoolExecutor(1) as pool:
                self.assertIsNone(pool.submit(copy.run, plan.order, self.x, 96).result())
            self.x.device = torch.device("cuda", 1)
            self.assertIsNone(plan.order(self.x, 96))
            self.x.device = torch.device("cuda", 0)
            self.current.return_value = (38, 98)
            self.assertIsNone(plan.order(self.x, 96))
        self.assertFalse(query.orders)
        self.assertIsNone(query.handle)
        self.assertIsNone(copy.run(plan.order, self.x, 96))
        with self.assertRaises(RuntimeError):
            query.read(384, 512, 96, 96, 1)

    def test_reuse_runtime_only(self):
        for _ in range(2):
            with plan.convolution_scope(97):
                query = plan._current.get()
                self.assertFalse(query.orders)
                query.orders["sentinel"] = True
        self.assertEqual(self.owner.call_count, 1)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(lambda: plan.Query().close()).result()
        self.assertEqual(self.owner.call_count, 2)
        self.current.return_value = (38, 98)
        plan.Query().close()
        self.assertEqual(self.owner.call_count, 3)

    def test_missing_context_preserves_native_route(self):
        for invalid in (38, 96, 98):
            with plan.convolution_scope(invalid):
                self.assertIsNone(plan.order(self.x, 96))
        self.current.side_effect = RuntimeError("context unavailable")
        with plan.convolution_scope(97):
            self.assertIsNone(plan.order(self.x, 96))
        self.owner.assert_not_called()
