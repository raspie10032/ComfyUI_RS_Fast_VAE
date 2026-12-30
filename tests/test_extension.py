"""Checks independent of the GPU and ComfyUI installation."""

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rs_fast_vae as extension

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "rs_fast_vae" / "wan"


class ExtensionTests(unittest.TestCase):
    def test_mode_is_independent_of_legacy_extension(self):
        with patch.dict(os.environ, {"RS_CODEC_BOOST": "off"}, clear=True):
            self.assertEqual(extension.mode(), "auto")

    def test_disable_precedes_torch_import(self):
        for flag in ("off", "0", "unrecognized"):
            with (
                patch.dict(os.environ, {"RS_FAST_VAE": flag}),
                patch.dict(sys.modules, {"torch": None}),
                self.assertLogs("rs_fast_vae", "INFO") as logs,
            ):
                self.assertFalse(extension.install())
                self.assertIn("disabled by environment", logs.output[0])

    def test_wrong_version_leaves_comfy_untouched(self):
        with (
            patch.dict(os.environ, {"RS_FAST_VAE": "auto"}),
            patch.dict(
                sys.modules,
                {
                    "comfyui_version": SimpleNamespace(__version__="0.0.0"),
                    "torch": SimpleNamespace(__version__="2.14.0+cu130"),
                },
            ),
            self.assertLogs("rs_fast_vae", "WARNING") as logs,
        ):
            self.assertFalse(extension.install())
            self.assertIn("inactive", logs.output[0])

    def test_all_compiled_kernels_have_a_source_and_manifest_entry(self):
        expected = set()
        for sm, flags in ((89, ["00"]), (120, ["00", "10", "01"])):
            index = json.loads((KERNELS / f"sm{sm}.json").read_text())
            for config, metadata in index.items():
                name, *_ = json.loads(config)
                self.assertEqual(name, metadata["name"])
                self.assertTrue(metadata["file"].startswith(f"sm{sm}-"))
                expected.add(metadata["file"])
            expected.update(f"sm{sm}-attention-{bits}.cubin" for bits in flags)
        self.assertEqual({p.name for p in KERNELS.glob("*.cubin")}, expected)
        self.assertEqual(len(expected), 158)
        self.assertTrue((KERNELS / "attention.cu").is_file())
        for name in expected:
            raw = (KERNELS / name).read_bytes()
            self.assertTrue(raw.startswith(b"\x7fELF"))
            self.assertNotIn(b"/run/media/", raw)
            self.assertNotIn(b"/home/", raw)
            self.assertNotIn(b"/Users/", raw)

    def test_archive_hashes(self):
        manifest = json.loads(
            (ROOT / "benchmarks" / "queue" / "final-encode-single-0.json").read_text()
        )["package"]
        receipt = json.loads((ROOT / "benchmarks" / "debug-paths.json").read_text())
        self.assertEqual(len(receipt), 4)
        for key, item in receipt.items():
            self.assertEqual(manifest[key], item["measured"])
            self.assertNotEqual(item["measured"], item["packaged"])
        current = json.loads((ROOT / "benchmarks/fusion39/qwen21-0/single.json").read_text())[
            "package"
        ]
        tiles = json.loads((ROOT / "benchmarks/tiles41/qwen21-0/single.json").read_text())[
            "package"
        ]
        for f in KERNELS.glob("*.cubin"):
            key = "wan/" + f.name
            actual = hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(actual, tiles[key], key)
            if key in {f"wan/sm120-{i:03d}.cubin" for i in range(79, 86)}:
                continue
            self.assertEqual(actual, current[key], key)
            if key in ("wan/sm89-067.cubin", "wan/sm120-078.cubin"):
                continue
            expected = receipt[key]["packaged"] if key in receipt else manifest[key]
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), expected, key)
