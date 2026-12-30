"""Grade every saved native-node comparison, including slowdowns and fallback.

Exit codes: 1 = target missed, 2 = measured cases pass but coverage incomplete,
3 = invalid records. No GPU, model files or running server are needed.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import native_goal
import portable_goal
import size_goal
from native_goal import BASE, require
from portable_goal import DATA, summarize


def collect():
    main = native_goal.collect(BASE / "queue")
    native_goal.evaluate(main)
    groups = [
        ("native", main),
        ("sizes", size_goal.collect()),
        ("operator", portable_goal.collect(DATA)),
        ("qwen21", portable_goal.qwen_pairs(DATA)),
        ("no-kernels", portable_goal.local_pairs(DATA / "no-kernels")),
        ("chunked", portable_goal.local_pairs(DATA / "chunked")),
    ]
    result = []
    for name, items in groups:
        for source in items:
            row = source.copy()
            if name == "native":
                row.update(device=row["gpu"], optimized=True, ops='{"single": 1}', pixel_channels=3)
            row["suite"] = name + "-" + row.get("series", row.get("suite", "all"))
            row["mode"] = "portable" if name in ("no-kernels", "chunked") else "auto"
            # Provider selection is metadata. Score actual counters only.
            selected = row["selected_route"]
            require(isinstance(selected, str) and selected, "Missing routing decision")
            ops = json.loads(row["ops"])
            if not row["optimized"]:
                row["path"] = "native"
            elif ops == {"single": 1}:
                require(selected == "wan-cuda", "Provider disagrees with counters")
                row["path"] = "wan-cuda"
            elif set(ops) == {"portable", "output_copies_avoided"}:
                require(selected in ("operators", "io"), "I/O disagrees with route")
                row["path"] = "io"
            else:
                require(selected == "operators", "Operators disagree with route")
                row["path"] = "operators"
            require(
                row["passed"]
                == (
                    row["optimized"]
                    and row["bit_match"]
                    and row["stock_node_ms"] >= 2 * row["boost_node_ms"]
                ),
                "Inconsistent score",
            )
            result.append(
                {
                    k: row[k]
                    for k in (
                        "suite",
                        "mode",
                        "device",
                        "model",
                        "direction",
                        "width",
                        "height",
                        "pixel_channels",
                        "seed",
                        "first_in_process",
                        "selected_route",
                        "path",
                        "optimized",
                        "bit_match",
                        "stock_node_ms",
                        "boost_node_ms",
                        "node_x",
                        "passed",
                        "stock_peak_mib",
                        "boost_peak_mib",
                        "ops",
                    )
                }
            )
    require(len(result) == 326, "Incomplete set")
    return result


def evaluate(rows):
    require(bool(rows), "No observations")

    def split(key):
        return {
            str(k): summarize([r for r in rows if r[key] == k])
            for k in sorted({r[key] for r in rows})
        }

    return {
        "goal": "Every individual node must take at most half the stock time and return identical bits. Native-only calls fail.",
        "universal": "INCOMPLETE" if all(r["passed"] for r in rows) else "FAIL",
        "measured": summarize(rows),
        "by_mode": split("mode"),
        "by_suite": split("suite"),
        "by_model": split("model"),
        "by_device": split("device"),
        "by_direction": split("direction"),
        "by_selection": split("selected_route"),
        "by_path": split("path"),
        "by_process_start": split("first_in_process"),
        "missing": [
            "Wan 8x8 encode failed in native SDPA (strideM) on both devices. No speed ratio.",
            "Additional providers, GPU architectures, weights and inputs remain unverified.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    opts = parser.parse_args()
    try:
        # This matrix belongs to the pre-fusion dev38 snapshot.
        with native_goal.historical_dev38():
            rows = collect()
        verdict = evaluate(rows)
        if opts.write:
            opts.write.mkdir(exist_ok=True, parents=True)
            with (opts.write / "all-pairs.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            (opts.write / "overall.json").write_text(json.dumps(verdict, indent=2) + "\n")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as err:
        print(f"Invalid observations: {err}", file=sys.stderr)
        return 3
    print(json.dumps(verdict, indent=2))
    return 1 if verdict["universal"] == "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
