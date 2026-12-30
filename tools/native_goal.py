"""Offline verdict for the fresh-VAE protocol. Use raw times for every comparison."""

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks"
SIZES = (
    (768, 768),
    (768, 1000),
    (1000, 1000),
    (1000, 1008),
    (1016, 1016),
    (1024, 992),
    (1024, 1024),
    (1152, 896),
    (1440, 1440),
    (1760, 1760),
    (2040, 2040),
    (2048, 2048),
)
MODELS = ["Anima/qwen_image_vae.safetensors", "wan_2.1_vae.safetensors"]
GPUS = ["NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA GeForce RTX 5060 Ti"]
SCOPE = "ComfyUI.get_output_data+cleanup"


def plan(group):
    order = [(2040, 2040), (1024, 1024), (2048, 2048)]
    order += [s for s in SIZES if s not in order]
    reverse = group == "decode"
    if reverse:
        order = [(1024, 1024), (768, 768), (2048, 2048), (1000, 1008)]
    elif group == "edge":
        order = [(1024, 1024), (1000, 1008), (768, 768), (1152, 896), (1024, 992)]
    return [
        (
            m,
            op,
            h,
            w,
            (8881 if reverse else 1771) + w * 10000 + h + 100000000 * (i + 2 * int(op == "decode")),
        )
        for i, m in enumerate(MODELS[:1] if reverse else MODELS)
        for h, w in order
        for op in (["decode", "encode"] if reverse else ["encode", "decode"])
    ]


def require(condition, why):
    if not condition:
        raise ValueError(why)


def is_digest(value):
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def pair(a, b, case):
    m, op, h, w, seed = case
    expected = [1, 16, 1, h // 8, w // 8] if op == "encode" else [1, h, w, 3]
    for r in (a, b):
        require(
            tuple(r[k] for k in ("model", "direction", "h", "w", "seed")) == case, "Unpaired input"
        )
        require(
            r["released"] is True and r["output_shape"] == expected, "Lifecycle or output shape"
        )
        require(
            r["dtype"] == "torch.bfloat16" and r["output_dtype"] == "torch.float32",
            "Unexpected dtype",
        )
        require(all(is_digest(r[k]) for k in ("input_hash", "output_hash")), "Missing digest")
        for k in ("total_ms", "loader_ms", "node_ms", "peak_mib"):
            require(
                type(r[k]) in (float, int) and math.isfinite(r[k]) and r[k] > 0,
                "Invalid measurement",
            )
        require(
            abs(r["total_ms"] - r["loader_ms"] - r["node_ms"]) < 0.00001, "Invalid timing boundary"
        )
    require(a["stats"] == {} and b["stats"] == {"single": 1}, "Fallback, verification or replay")
    require(a["input_hash"] == b["input_hash"], "Different inputs")
    equal = a["output_hash"] == b["output_hash"]
    return dict(
        model=m,
        direction=op,
        height=h,
        width=w,
        seed=seed,
        selected_route=b.get("selected_route"),
        bit_match=equal,
        stock_node_ms=a["node_ms"],
        boost_node_ms=b["node_ms"],
        node_x=a["node_ms"] / b["node_ms"],
        passed=equal and a["node_ms"] >= 2 * b["node_ms"],
        stock_loader_ms=a["loader_ms"],
        boost_loader_ms=b["loader_ms"],
        stock_total_ms=a["total_ms"],
        boost_total_ms=b["total_ms"],
        total_x=a["total_ms"] / b["total_ms"],
        stock_peak_mib=a["peak_mib"],
        boost_peak_mib=b["peak_mib"],
        saved_pct=100 * (1 - b["peak_mib"] / a["peak_mib"]),
    )


_history = ContextVar("historical_benchmark", default=False)


@contextmanager
def historical(version):
    """Reconstruct only the selected historical source tree when validating archives."""
    require(version in (38, 39, 40, 41, 42, "retry40"), "Unknown archive")
    token = _history.set(version)
    try:
        yield
    finally:
        _history.reset(token)


def historical_dev38():
    return historical(38)


def package_hashes():
    src = ROOT / "rs_fast_vae"
    package = {
        str(f.relative_to(src)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in src.rglob("*")
        if f.suffix in {".py", ".cu", ".cubin", ".json"}
    }
    package["../__init__.py"] = hashlib.sha256((ROOT / "__init__.py").read_bytes()).hexdigest()
    version = _history.get()
    if version:
        # The local development branch changed image kernels after v0.1.1.
        # Rebuild the release sources only when scoring frozen measurements.
        delta = (BASE / "v011-source-delta.zip").read_bytes()
        require(
            hashlib.sha256(delta).hexdigest()
            == "bf6ad6425d1c10c3ab896e5ca68b3b9a762ce492fadb6e4f6cef33a849468e67",
            "Changed v0.1.1 source delta",
        )
        with zipfile.ZipFile(io.BytesIO(delta)) as z:
            for key in z.namelist():
                package[key] = hashlib.sha256(z.read(key)).hexdigest()
            init = z.read("__init__.py")
        # Only the version literal differs from the measured entry point.
        require(
            package["__init__.py"]
            == "f2c0e9a0ad2264143090e652f5743218edf2552a664641193aac850d410beef8",
            "Release entry point changed",
        )
        original = init.replace(b'__version__ = "0.1.1"', b'__version__ = "0.2.0"', 1)
        package["__init__.py"] = hashlib.sha256(original).hexdigest()
        # Historical results cover the frozen image adapter only.
        source = (BASE / "memory42" / "portable-011.py.txt").read_bytes()
        package["portable.py"] = hashlib.sha256(source).hexdigest()
        package = {
            k: v
            for k, v in package.items()
            if not k.startswith("video/") and k not in {"workspace.py", "compat.py", "cudnn.py"}
        }
        # Require the exact release file before restoring its measured counterpart.
        require(
            package["portable.py"]
            == "8cd323a645176c359226ce6a6ebd016470e03cee2d73cda975150875a9c0731d",
            "Release preflight changed",
        )
        start = source.index(b"    # Decline the call before binding")
        end = source.index(b'    if direction == "encode":', start)
        package["portable.py"] = hashlib.sha256(source[:start] + source[end:]).hexdigest()
    target = 40 if version == "retry40" else version
    for i in range(41, target - 1, -1) if version else ():
        # Apply successive source and kernel deltas, without reading recorded digests.
        with zipfile.ZipFile(BASE / f"dev{i}-delta.zip") as z:
            for key in json.loads(z.read("added.json")):
                del package[key]
            for key in z.namelist():
                if key != "added.json":
                    package[key] = hashlib.sha256(z.read(key)).hexdigest()
    if version == 40:
        measured = (BASE / "bands40" / "measured-bands.py.txt").read_bytes()
        package["bands.py"] = hashlib.sha256(measured).hexdigest()
    return package


def packaged_hashes(recorded):
    """Resolve the pinned line-table redactions in the local development archive.

    Retain the original SHA-256 in every measurement. Only the four specific
    pre- and post-redaction digests can differ. Rebuilt or changed binaries
    still require their own measurements.
    """
    receipt = (BASE / "debug-paths.json").read_bytes()
    require(
        hashlib.sha256(receipt).hexdigest()
        == "30b030d2e46c3e96dd172569eca50d71d1be338d3ecacb7eb1e2c198393e04bc",
        "Changed debug path receipt",
    )
    result = recorded.copy()
    for key, hashes in json.loads(receipt).items():
        if result.get(key) == hashes["measured"]:
            result[key] = hashes["packaged"]
    return result


def collect(directory):
    records = []
    package = package_hashes()
    pinned = json.loads(Path(__file__).with_name("native_reference.json").read_text())
    common = {}
    for gpu, device in enumerate(GPUS):
        for group in ("encode", "decode", "edge"):
            paths = [
                ("edge" if group == "edge" else f"{prefix}-{group}") + f"-{mode}-{gpu}.json"
                for prefix, mode in (("nodes", "stock"), ("final", "single"))
            ]
            ref, new = [json.loads((directory / name).read_text()) for name in paths]
            env = ref["env"]
            require(
                ref["mode"] == "stock" and new["mode"] == "single" and env == new["env"],
                "Mode or environment",
            )
            require(
                env["gpu"] == device
                and env["scope"] == SCOPE
                and env["batch"] == 1
                and env["comfy"] == "0.49.3"
                and env["commit"] == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
                and env["weights"] == pinned["weights"]
                and all(env[k] == val for k, val in pinned["runtime"].items())
                and env["dynamic"]
                and env["flags"] == ["--disable-all-custom-nodes", "--cache-none"]
                and all(is_digest(env["weights"][m]) for m in MODELS),
                "Unexpected runtime",
            )
            require(
                packaged_hashes(new["package"]) == package,
                "Measured package differs from current sources",
            )
            for name, r in (("stock", ref), ("single", new)):
                impl = r["implementation"]
                require(impl == pinned[name], "Wrong ComfyUI revision or modified core")
                require(impl == common.setdefault(name, impl), "Inconsistent implementation")
                require(
                    all(
                        is_digest(impl[k])
                        for k in ("nodes", "execution", "comfy.sd", "comfy.ldm.wan.vae")
                    ),
                    "Missing sources",
                )
            require(
                all(
                    ref["implementation"][k] == new["implementation"][k]
                    for k in ("nodes", "execution")
                ),
                "Different dispatchers",
            )
            fixed = {k: v for k, v in env.items() if k != "gpu"}
            require(fixed == common.setdefault("settings", fixed), "Runtime changed")
            for idx, (case, a, b) in enumerate(
                zip(plan(group), ref["results"], new["results"], strict=True)
            ):
                records.append(
                    dict(gpu=device, series=group, first_in_process=idx == 0, **pair(a, b, case))
                )
    return records


def summary(rows):
    require(bool(rows), "No cases")
    worst = min(rows, key=lambda r: r["node_x"])
    return dict(
        pairs=len(rows),
        bit_matches=sum(r["bit_match"] for r in rows),
        hits=sum(r["passed"] for r in rows),
        minimum_node_x=worst["node_x"],
        worst=worst,
        total_hits=sum(
            r["bit_match"] and r["stock_total_ms"] >= 2 * r["boost_total_ms"] for r in rows
        ),
        minimum_total_x=min(r["total_x"] for r in rows),
        first_process_min_x=min((r["node_x"] for r in rows if r["first_in_process"]), default=None),
    )


def evaluate(rows):
    main = [r for r in rows if r["series"] != "edge"]
    extra = [r for r in rows if r["series"] == "edge"]
    require(len(main) == 112 and len(extra) == 40, "Incomplete paired runs")
    passed = all(r["passed"] for r in rows)
    return dict(
        goal="ComfyUI native node >= 2x on each call with identical output bits",
        universal="INCOMPLETE" if passed else "FAIL",
        wan_measured_pass=passed,
        primary=summary(main),
        additional_parallel=summary(extra),
        missing=[
            "see portable_goal.py for the separate operator suite",
            "untested providers and architectures",
        ],
        failed=[r for r in rows if not r["passed"]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=BASE / "queue")
    p.add_argument("--write", type=Path)
    opts = p.parse_args()
    try:
        rows = collect(opts.data)
        answer = evaluate(rows)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        import sys

        print(f"Invalid native benchmark: {exc}", file=sys.stderr)
        raise SystemExit(3) from exc
    if opts.write:
        opts.write.mkdir(parents=True, exist_ok=True)
        with (opts.write / "queue.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (opts.write / "verdict.json").write_text(json.dumps(answer, indent=2) + "\n")
    print(json.dumps(answer, indent=2))
    raise SystemExit(1 if answer["universal"] == "FAIL" else 2)
