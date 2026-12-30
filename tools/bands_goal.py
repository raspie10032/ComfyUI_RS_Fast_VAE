"""Validate the measured dev40 build separately from the retry-only follow-up."""

import csv
import json

from fusion_goal import collect as fusion_pairs
from fusion_goal import extra_pairs
from native_goal import BASE, historical, package_hashes, require
from portable_goal import GPUS, qwen_pairs, summarize

HERE = BASE / "bands40"


def compare_runs():
    with historical(40):
        rows = qwen_pairs(HERE)
        check = extra_pairs(HERE)
        measured = package_hashes()
    for row, prev in zip(rows, fusion_pairs(), strict=True):
        require(
            all(
                row[k] == prev[k]
                for k in (
                    "device",
                    "model",
                    "width",
                    "height",
                    "pixel_channels",
                    "direction",
                    "first_in_process",
                    "seed",
                    "stock_node_ms",
                    "stock_peak_mib",
                )
            ),
            "Unmatched references",
        )
        row["dev38_ms"] = prev["dev38_ms"]
        row["dev39_ms"] = prev["boost_node_ms"]
        row["dev39_peak_mib"] = prev["boost_peak_mib"]
        row["dev40_minus_dev39_ms"] = row["boost_node_ms"] - prev["boost_node_ms"]
        row["peak_saved_vs_stock_pct"] = 100 * (1 - row["boost_peak_mib"] / row["stock_peak_mib"])
        row["ms_to_2x"] = row["boost_node_ms"] - 0.5 * row["stock_node_ms"]
    verdict = json.loads((HERE / "verdict.json").read_text())
    require(verdict["measured"] == summarize(rows), "Stale verdict")
    with historical("retry40"):
        retry_package = package_hashes()
    retry = json.loads((HERE / "retry-0.json").read_text())
    stock = json.loads((HERE / "qwen21-0" / "stock.json").read_text())["results"][9]
    require(
        retry["gpu"] == GPUS[0]
        and retry["released"]
        and retry["attempts"] == 2
        and stock["seed"] == retry["seed"]
        and stock["output_hash"] == retry["digest"]
        and retry["package"] == retry_package
        and {k for k in retry["package"] if retry["package"][k] != measured[k]} == {"bands.py"}
        and not (
            {
                "band_chains",
                "band_rows_avoided",
                "split_plane_act",
                "streamed_expansion",
                "residual_head",
            }
            & retry["stats"].keys()
        ),
        "Retry result mismatch",
    )
    kernels = []
    for i, gpu in enumerate(GPUS):
        item = json.loads((HERE / f"math-{i}.json").read_text())
        require(item["gpu"] == gpu and len(item["cases"]) == 41, "GPU diagnostics")
        kernels.extend(item["cases"])
    info = dict(
        parity_only=len(check),
        matches=sum(x["bit_match"] for x in check),
        math_cases=len(kernels),
        math_values=sum(x["values"] for x in kernels),
        math_differences=sum(x["diff"] for x in kernels),
        compact_differences=sum(x.get("compact_diff", 0) for x in kernels),
        retry_verified=True,
    )
    return rows, check, info


if __name__ == "__main__":
    rows, check, info = compare_runs()
    print(json.dumps(dict(measured=summarize(rows), diagnostics=info), indent=2))
    for name, items in [("comparison", rows), ("parity-only", check)]:
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=items[0].keys())
            writer.writeheader()
            writer.writerows(items)
    raise SystemExit(
        1
        if not all(r["passed"] for r in rows)
        or info["matches"] != info["parity_only"]
        or info["math_differences"]
        else 2
    )
