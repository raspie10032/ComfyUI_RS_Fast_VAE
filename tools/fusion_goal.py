"""Check dev39 against the frozen ComfyUI references, separate from the old build."""

import csv
import json

from native_goal import BASE, historical, historical_dev38, package_hashes, require
from portable_goal import GPUS, REF, compare, qwen_pairs, summarize

HERE = BASE / "fusion39"


def extra_pairs(folder=HERE):
    """Shorter, concurrent runs. Times for diagnostics only, never score these."""
    rows = []
    cases = json.loads((folder / "extra-cases.json").read_text())
    require([c["seed"] for c in cases] == [30732, 30733, 30734, 30735], "Extra plan")
    for i, gpu in enumerate(GPUS):
        stock = json.loads((BASE / f"sizes/mixed-{i}/stock.json").read_text())
        new = json.loads((folder / f"extra-{i}.json").read_text())
        main = json.loads((folder / f"qwen21-{i}/single.json").read_text())
        require(new["package"] == package_hashes() and new["mode"] == "single", "Build mismatch")
        require(
            new["env"] == main["env"] and new["implementation"] == main["implementation"],
            "Runner mismatch",
        )
        require(new["env"]["gpu"] == gpu and new["env"]["weights"] == REF["qwen21"], "Target")
        for key, value in new["env"].items():
            if key not in ("harness", "weights"):
                require(stock["env"][key] == value, "Reference runtime")
        require(
            all(stock["implementation"].get(k) == v for k, v in new["implementation"].items()),
            "Core",
        )
        require(all(stock["env"]["weights"][k] == v for k, v in REF["qwen21"].items()), "Weights")
        for y, c in zip(new["results"], cases, strict=True):
            (x,) = [
                r for r in stock["results"] if r["seed"] == c["seed"] and r["model"] == c["model"]
            ]
            r = compare(x, y, c, gpu, local=True)
            rows.append(
                {
                    k: r[k]
                    for k in (
                        "device",
                        "direction",
                        "seed",
                        "width",
                        "height",
                        "bit_match",
                        "stock_node_ms",
                        "boost_node_ms",
                        "node_x",
                    )
                }
            )
    return rows


def collect():
    with historical(39):
        current = qwen_pairs(HERE)
    with historical_dev38():
        old = qwen_pairs(BASE / "portable")
    for a, b in zip(current, old, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in (
                    "device",
                    "model",
                    "direction",
                    "width",
                    "height",
                    "seed",
                    "pixel_channels",
                    "stock_node_ms",
                    "first_in_process",
                )
            ),
            "Reference mismatch",
        )
        a["dev38_ms"] = b["boost_node_ms"]
        a["time_saved_pct"] = 100 * (1 - a["boost_node_ms"] / a["dev38_ms"])
    return current


if __name__ == "__main__":
    data = collect()
    with historical(39):
        extra = extra_pairs()
    for name, rows in [("comparison", data), ("parity-only", extra)]:
        with (HERE / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summarize(data), indent=2))
    print("Extra matches", sum(r["bit_match"] for r in extra), "/", len(extra))
    raise SystemExit(
        1 if any(not r["passed"] for r in data) or any(not r["bit_match"] for r in extra) else 2
    )
