"""Compare the installation archive to the tagged runtime before publication."""

import argparse
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify(tag, archive, prefix=""):
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    if tag != "refs/tags/v" + meta["project"]["version"]:
        raise ValueError("Run this workflow on the tag matching pyproject.toml")
    if (meta["project"]["name"], meta["tool"]["comfy"]["PublisherId"]) != (
        "comfyui-rs-fast-vae",
        "raspie10032",
    ):
        raise ValueError("Unexpected package or publisher")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    expected = {
        "LICENSE",
        "README.md",
        "README.ko.md",
        "CHANGELOG.md",
        "THIRD_PARTY_NOTICES.md",
        "__init__.py",
        "pyproject.toml",
        "tools/README.md",
        "tools/clean_debug.py",
    }
    expected.update(
        f
        for f in tracked
        if f.startswith("rs_fast_vae/") or (f.startswith("tools/build_") and f.endswith(".py"))
    )
    count = sum(f.endswith(".cubin") for f in expected)
    bundled = {"refs/tags/v0.1.1", "refs/tags/v0.2.0", "refs/tags/v0.2.1"}
    if not count or (tag in bundled and count != 160):
        raise ValueError("Missing CUDA binaries")
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(prefix + f for f in expected):
            raise ValueError("Missing, duplicate or unexpected files in archive")
        for f in expected:
            if z.read(prefix + f) != (ROOT / f).read_bytes():
                raise ValueError(f"Package content mismatch in {f}")
    print(f"Verified {len(expected)} files, including {count} CUDA binaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "node.zip")
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    verify(args.tag, args.archive, args.prefix)
