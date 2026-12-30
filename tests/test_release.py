"""Check release metadata and keep measured source identities distinct."""

import hashlib
import sys
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import rs_fast_vae

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_version_and_archive(self):
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(meta["project"]["version"], rs_fast_vae.__version__)
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            import native_goal as score
        live = score.package_hashes()
        with score.historical(42):
            measured = score.package_hashes()
        self.assertEqual(score.package_hashes(), live)
        self.assertEqual(
            set(live) - set(measured),
            {"workspace.py"} | {k for k in live if k.startswith("video/")},
        )
        self.assertEqual(
            {k for k in measured if live[k] != measured[k]}, {"__init__.py", "portable.py"}
        )
        self.assertEqual(
            measured["__init__.py"],
            "63eccc8e1050c35db393f654480977045feead6258b9d16fc3590c9ada3a5081",
        )
        actual = hashlib.sha256((ROOT / "rs_fast_vae/__init__.py").read_bytes()).hexdigest()
        self.assertEqual(live["__init__.py"], actual)
