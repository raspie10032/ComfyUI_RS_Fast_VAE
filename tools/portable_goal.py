"""Score new architectures and orientations independently of the Wan specialization."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from native_goal import BASE, GPUS, SCOPE, is_digest, package_hashes, packaged_hashes, require

DATA = BASE / "portable"
REF = json.loads(Path(__file__).with_name("portable_reference.json").read_text())
HOST = json.loads(Path(__file__).with_name("native_reference.json").read_text())
OPS = {
    "head_tiles",
    "implicit_pad",
    "spatial_bias",
    "folded_conv",
    "implicit_expand",
    "wide_bridge",
    "direct_transfer_bytes",
    "output_copies_avoided",
    "strip_copies_avoided",
    "temporal_slices",
    "point_projection",
    "narrow_output",
    "expand_layout",
    "shuffle_store",
    "shuffle_bias",
    "packed_filter",
    "shuffle_out",
    "project_store",
    "bias_norm_silu",
    "bias_residual_store",
    "residual_head",
    "split_plane_act",
    "band_rows_avoided",
    "band_chains",
    "streamed_expansion",
    "norm_fused",
    "norm_reuse",
    "residual_reuse",
    "mean_only",
    "activation_reuse",
    "norm_silu",
    "residual_store",
    "residual_out",
    "broadcast_expand",
    "mean2x2",
    "zero_pad_avoided",
}


def compare(a, b, case, device, *, local=False, peak_required=True, allow_single=False):
    name, op, h, w = (case[key] for key in ("model", "direction", "h", "w"))
    channels = case.get("pixel_channels", 3)
    require(channels in (3, 4), "Channels")
    latents = case.get("latent")
    require(op in ("encode", "decode") and (op == "decode") == bool(latents), "Direction")
    if local:
        dtype, architecture = a["dtype"], a["architecture"]
        require(
            dtype in {"torch.float32", "torch.bfloat16", "torch.float16"} and bool(architecture),
            "Model",
        )
    else:
        dtype = "torch.float32" if device == "cpu" else REF["gpu_dtype"][name]
        architecture = REF["architecture"][name]
    for r in (a, b):
        require(all(r[k] == v for k, v in case.items()), "Unpaired case")
        require(r["batch"] == 1 and r["released"] is True, "Batch or release")
        require(r["dtype"] == dtype and r["architecture"] == architecture, "Model")
        require(
            r["output_dtype"] == "torch.float32" and r["latent"] == latents,
            "Output dtype or latent",
        )
        require(all(is_digest(r[k]) for k in ("input_hash", "output_hash")), "Digest")
        for k in ("node_ms", "loader_ms", "total_ms"):
            require(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0, "Timing")
        require(abs(r["total_ms"] - r["loader_ms"] - r["node_ms"]) < 1e-5, "Timing boundary")
        require(r.get("pixel_channels", 3) == channels, "Channel metadata")
        require(
            r["input_shape"] == ([1, *latents] if latents else [1, h, w, channels]), "Input shape"
        )
        if latents:
            require(r["output_shape"] == [1, h, w, channels], "Decoded shape")
        if device == "cpu" or not peak_required:
            require(r["peak_mib"] is None, "Unexpected memory counter")
        else:
            require(math.isfinite(r["peak_mib"]) and r["peak_mib"] > 0, "Peak allocation")
    require(
        a["input_hash"] == b["input_hash"] and a["output_shape"] == b["output_shape"],
        "Input or output shape",
    )
    stats = b["stats"]
    fast = allow_single and stats == {"single": 1}
    worked = fast or (stats.get("portable") == 1 and bool(OPS.intersection(stats)))
    native = stats in ({"native": 1}, {"native": 1, "host_io": 1}, {"bypass": 1}, {"oom": 1})
    require(
        a["stats"] == {}
        and (worked or native)
        and (
            fast
            or set(stats)
            <= OPS | {"portable", "omitted_weight_bytes", "host_io", "native", "bypass", "oom"}
        )
        and all(type(v) is int and v > 0 for v in stats.values()),
        "Invalid stats or replay",
    )
    if worked:
        require(not {"native", "bypass", "oom"}.intersection(stats), "Ambiguous path")
    bit_match = a["output_hash"] == b["output_hash"]
    return dict(
        device=device,
        pixel_channels=channels,
        optimized=worked,
        selected_route=b.get("selected_route"),
        model=name,
        architecture=b["architecture"],
        direction=op,
        width=w,
        height=h,
        dtype=dtype,
        seed=case["seed"],
        stock_node_ms=a["node_ms"],
        boost_node_ms=b["node_ms"],
        node_x=a["node_ms"] / b["node_ms"],
        bit_match=bit_match,
        passed=worked and bit_match and a["node_ms"] >= 2 * b["node_ms"],
        stock_peak_mib=a["peak_mib"],
        boost_peak_mib=b["peak_mib"],
        ops=json.dumps(stats, sort_keys=True),
    )


def check_runtime(a, b, stock_path):
    """Only the archived RGB references may lack the newer runner metadata."""
    env, new = a["env"], b["env"]
    core, impl = a["implementation"], b["implementation"]
    current = hashlib.sha256(Path(__file__).with_name("queue_nodes.py").read_bytes()).hexdigest()
    require(new["harness"] == current, "Changed harness")
    if env == new and core == impl:
        return
    # The new runner adds a post-timer route label and an opt-in FP16 flag.
    # Reuse only these exact, pre-existing FP32 records. All active flags,
    # model hashes, core file digests and runtime metadata must still match.
    recorded = hashlib.sha256(stock_path.read_bytes()).hexdigest()
    if recorded in REF["stock_with_route_logging_update"].values():
        require(
            new == {**env, "harness": current}
            and core == impl
            and new["flags"] == ["--disable-all-custom-nodes", "--cache-none"],
            "Changed runtime or implementation",
        )
        return
    require(
        recorded in REF["archived_stock"],
        "Unrecognized baseline",
    )
    require(all(r.get("pixel_channels", 3) == 3 for r in a["results"]), "Unexpected archive")
    require(
        all(new.get(k) == v for k, v in env.items() if k != "harness")
        and set(new) - set(env) <= {"device_type", "hip", "cuda", "cpu_flag", "harness"}
        and new["device_type"] == ("cpu" if env["gpu"] == "cpu" else "cuda")
        and new["cpu_flag"] is (env["gpu"] == "cpu")
        and new["hip"] is None
        and new["cuda"] == "13.0",
        "Different runtime",
    )
    require(
        all(impl.get(k) == v for k, v in core.items())
        and all(impl.get(k) == v for k, v in REF["core"].items())
        and set(impl) - set(core) <= set(REF["core"]),
        "Different core",
    )


def collect(directory):
    pack = package_hashes()
    rows = []
    for index, dev in enumerate([*GPUS, "cpu"]):
        cpu = dev == "cpu"
        key = "cpu" if cpu else str(index)
        cases = json.loads((DATA / ("cases-cpu.json" if cpu else "cases.json")).read_text())
        require(len(cases) == (6 if cpu else 12), "Plan size")
        a, b = (
            json.loads((directory / f"{mode}-{key}.json").read_text())
            for mode in ("stock", "single")
        )
        check_runtime(a, b, directory / f"stock-{key}.json")
        require(
            a["mode"] == "stock" and b["mode"] == "single",
            "Mode or environment",
        )
        env = a["env"]
        require(
            all(a["implementation"].get(k) == v for k, v in HOST["stock"].items()),
            "Different ComfyUI core",
        )
        require(packaged_hashes(b["package"]) == pack, "Different accelerator")
        runtime = {**HOST["runtime"], "allocator": "cpu" if cpu else "cudaMallocAsync"}
        require(
            env["scope"] == SCOPE
            and env["gpu"] == dev
            and env["batch"] == 1
            and env["dynamic"] is (not cpu)
            and env["weights"] == REF["weights"]
            and env["comfy"] == "0.49.3"
            and env["commit"] == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
            and all(env[k] == v for k, v in runtime.items())
            and env["flags"] == ["--disable-all-custom-nodes", "--cache-none"],
            "Unexpected reference",
        )
        latent_shapes = {
            (c["model"], c["h"], c["w"]): c["latent"] for c in cases if c["direction"] == "decode"
        }
        for i, (x, y, case) in enumerate(zip(a["results"], b["results"], cases, strict=True)):
            if case["direction"] == "encode":
                require(
                    x["output_shape"] == [1, *latent_shapes[case["model"], case["h"], case["w"]]],
                    "Encoded shape",
                )
            row = compare(
                x,
                y,
                case,
                dev,
                allow_single=not cpu
                and REF["architecture"][case["model"]] == "comfy.ldm.wan.vae.WanVAE",
            )
            row["first_in_process"] = i == 0
            rows.append(row)
    return rows


def local_pairs(directory, mode="portable", *, mixed=False):
    """Grade a user-supplied case plan without changing the published reference."""
    cases, a, b = (
        json.loads((directory / f"{name}.json").read_text()) for name in ("cases", "stock", mode)
    )
    require(not mixed or mode == "single", "Mixed suite requires single pass mode")
    require(cases and a["mode"] == "stock" and b["mode"] == mode, "Wrong mode or empty plan")
    check_runtime(a, b, directory / "stock.json")
    env = b["env"]
    core = b["implementation"]
    require(
        env["scope"] == SCOPE
        and env["batch"] == 1
        and env["flags"] == ["--disable-all-custom-nodes", "--cache-none"]
        and env["harness"]
        == hashlib.sha256(Path(__file__).with_name("queue_nodes.py").read_bytes()).hexdigest(),
        "Different run settings or harness",
    )
    require(
        {"comfy.sd", "nodes", "execution"} <= core.keys()
        and all(is_digest(val) for val in core.values()),
        "Different ComfyUI core",
    )
    require(packaged_hashes(b["package"]) == package_hashes(), "Different accelerator")
    require(
        {c["model"] for c in cases} == env["weights"].keys()
        and all(is_digest(val) for val in env["weights"].values()),
        "Weights",
    )
    rows = []
    for i, (x, y, case) in enumerate(zip(a["results"], b["results"], cases, strict=True)):
        require(
            {"model", "seed", "direction", "h", "w"} <= case.keys()
            and case.keys()
            <= {"model", "seed", "direction", "h", "w", "latent", "batch", "pixel_channels"}
            and case.get("batch", 1) == 1
            and x["architecture"].rsplit(".", 1)[0] in core,
            "Case",
        )
        if mode == "portable":
            require(
                not (
                    {"norm_fused", "norm_silu", "residual_store", "residual_out", "mean2x2"}
                    & y["stats"].keys()
                ),
                "Unexpected CUDA kernel",
            )
        if case["direction"] == "encode":
            for c in cases:
                if c["direction"] == "decode" and all(c[t] == case[t] for t in ("model", "h", "w")):
                    require(x["output_shape"] == [1, *c["latent"]], "Encoded shape")
                    break
        row = compare(
            x,
            y,
            case,
            env["gpu"],
            local=True,
            peak_required=env["device_type"] == "cuda",
            allow_single=mixed,
        )
        row["first_in_process"] = i == 0
        rows.append(row)
    return rows


def summarize(rows):
    require(bool(rows), "No measurements")
    useful = [r["node_x"] for r in rows if r["optimized"] and r["bit_match"]]
    return {
        "pairs": len(rows),
        "bit_matches": sum(r["bit_match"] for r in rows),
        "hits": sum(r["passed"] for r in rows),
        "native_only": sum(not r["optimized"] for r in rows),
        "slower": sum(r["node_x"] < 1 for r in rows),
        "observed_minimum_x": min(r["node_x"] for r in rows),
        "observed_maximum_x": max(r["node_x"] for r in rows),
        "minimum_node_x": min(useful, default=None),
        "maximum_node_x": max(useful, default=None),
    }


def evaluate(rows):
    require(len(rows) == 30, "Incomplete operator suite")
    groups = {name: [] for name in [*REF["weights"], "cpu"]}
    for row in rows:
        groups["cpu" if row["device"] == "cpu" else row["model"]].append(row)
    return dict(
        goal="Every VAE node >= 2x ComfyUI with identical output bits",
        universal="INCOMPLETE" if all(r["passed"] for r in rows) else "FAIL",
        measured=summarize(rows),
        groups={name: summarize(group) for name, group in groups.items()},
    )


def qwen_pairs(directory):
    rows = []
    for i, dev in enumerate(GPUS):
        folder = directory / f"qwen21-{i}"
        batch = local_pairs(folder, "single")
        stock = json.loads((folder / "stock.json").read_text())
        require(
            stock["env"]["weights"] == REF["qwen21"] and stock["env"]["gpu"] == dev,
            "Qwen 2.1 weights or device",
        )
        require(
            all(stock["implementation"].get(k) == v for k, v in REF["core"].items()),
            "Unexpected core",
        )
        plan = [
            (h, w, op, c)
            for h, w in [(1024, 1024), (976, 1040), (1440, 1440), (2048, 2048)]
            for op, c in [("decode", 4), ("encode", 3), ("encode", 4)]
        ]
        for j, (row, expect) in enumerate(zip(batch, plan, strict=True)):
            require(
                (row["height"], row["width"], row["direction"], row["pixel_channels"]) == expect
                and row["seed"] == 150010 + j
                and row["dtype"] == "torch.bfloat16",
                "Qwen 2.1 plan",
            )
            if row["direction"] == "decode":
                require(
                    stock["results"][j]["latent"] == [64, expect[0] // 16, expect[1] // 16],
                    "Qwen latent",
                )
        rows.extend(batch)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--write", type=Path)
    parser.add_argument(
        "--local", action="store_true", help="Independent stock/portable run with cases.json"
    )
    parser.add_argument("--qwen21", action="store_true")
    opts = parser.parse_args()
    try:
        if opts.local or opts.qwen21:
            rows = qwen_pairs(opts.data) if opts.qwen21 else local_pairs(opts.data)
            result = dict(
                goal="Every VAE node >= 2x ComfyUI with identical output bits",
                scope="Qwen Image 2.1 RGB / RGBA"
                if opts.qwen21
                else "Local portable run without extension CUDA kernels",
                universal="INCOMPLETE" if all(r["passed"] for r in rows) else "FAIL",
                measured=summarize(rows),
            )
        else:
            rows = collect(opts.data)
            result = evaluate(rows)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        print(f"Invalid operator benchmark: {exc}", file=sys.stderr)
        raise SystemExit(3) from exc
    if opts.write:
        opts.write.mkdir(parents=True, exist_ok=True)
        with (opts.write / "pairs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (opts.write / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["universal"] == "FAIL" else 2)
