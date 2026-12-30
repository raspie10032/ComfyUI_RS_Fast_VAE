"""Keep the registered node tests and each of the diagnostic studies separate."""

import csv
import json
import statistics
import sys

from bands_goal import compare_runs
from fusion_goal import extra_pairs
from native_goal import BASE, GPUS, historical, package_hashes, require
from portable_goal import REF, compare, local_pairs, qwen_pairs, summarize

HERE = BASE / "tiles41"


def read(name):
    return json.loads((HERE / name).read_text())


def performance():
    rows = qwen_pairs(HERE)
    history = compare_runs()[0]
    for row, prev in zip(rows, history, strict=True):
        require(
            all(
                row[key] == prev[key]
                for key in (
                    "device",
                    "model",
                    "direction",
                    "width",
                    "height",
                    "seed",
                    "pixel_channels",
                    "first_in_process",
                    "stock_node_ms",
                    "stock_peak_mib",
                )
            ),
            "Baseline changed",
        )
        row["dev40_ms"] = prev["boost_node_ms"]
        row["saved_vs_dev40_ms"] = prev["boost_node_ms"] - row["boost_node_ms"]
        row["saved_vs_stock_mib"] = row["stock_peak_mib"] - row["boost_peak_mib"]
        row["ms_to_2x"] = row["boost_node_ms"] - 0.5 * row["stock_node_ms"]
    return rows


def study():
    extra = extra_pairs(HERE)
    matrices = []
    for folder, device in [("rect-0", 0), ("rect-1", 1), ("rect", 1)]:
        cases = local_pairs(HERE / folder, "single")
        baseline = read(f"{folder}/stock.json")
        require(baseline["env"]["weights"] == REF["qwen21"], "Unexpected checkpoint")
        load = HERE / folder / "load.csv"
        shared = None
        if load.exists():
            with load.open() as f:
                samples = list(csv.reader(f))
            require({r[0] for r in samples} == {"stock", "single"}, "Load monitor")
            shared = sum(int(r[2]) > 0 for r in samples)
        for i, (row, height) in enumerate(zip(cases, [1024, 2048, 2048, 1024], strict=True)):
            require(
                row["height"] == height
                and row["width"] * height == 2**21
                and row["seed"] == 41100 + i
                and row["device"] == GPUS[device]
                and row["direction"] == "decode",
                "Invalid rectangle plan",
            )
            row.update(series=folder, external_samples=shared)
            matrices.append(row)
    repeats = []
    stock = read("qwen21-1/stock.json")
    main = read("qwen21-1/single.json")
    for folder in ("diagnostic", "monitored"):
        new = read(folder + "/single.json")
        require(
            new["package"] == package_hashes()
            and new["mode"] == "single"
            and new["env"] == main["env"]
            and new["implementation"] == main["implementation"],
            "Repeat configuration",
        )
        cases = read("diagnostic/cases.json")
        require(cases == read("qwen21-1/cases.json")[8:] * 2, "Repeat plan")
        for i, (x, y, c) in enumerate(
            zip(stock["results"][8:] * 2, new["results"], cases, strict=True)
        ):
            record = compare(x, y, c, GPUS[1], local=True)
            repeats.append(
                dict(
                    series=folder,
                    index=i,
                    seed=record["seed"],
                    bit_match=record["bit_match"],
                    node_ms=record["boost_node_ms"],
                )
            )
    return extra, matrices, repeats


def evidence():
    groups = {}
    for name, counts in [("wide", (86, 86)), ("kernel", (10, 33)), ("axis", (20, 20))]:
        groups[name] = []
        for i, gpu in enumerate(GPUS):
            record = read(f"{name}-{i}.json")
            require(record["gpu"] == gpu and len(record["cases"]) == counts[i], "Device or count")
            groups[name].extend(record["cases"])
    summary = {}
    for key in ("wide", "kernel"):
        cases = groups[key]
        summary[key] = dict(
            cases=len(cases),
            differences=sum(r["diff"] for r in cases),
            values=sum(r["values"] for r in cases),
        )
    for size in (1, 3):
        cases = [e for e in groups["axis"] if e["kernel"] == size]
        require(len(cases) == 20, "Orientation count")
        summary[f"transpose_{size}x{size}"] = dict(
            cases=len(cases),
            matches=sum(e["transpose"]["diff"] == 0 for e in cases),
            mismatched_values=sum(e["transpose"]["diff"] for e in cases),
            faster=sum(e["transpose"]["ms"] < e["regular"]["ms"] for e in cases),
            median_time_ratio=statistics.median(
                e["transpose"]["ms"] / e["regular"]["ms"] for e in cases
            ),
        )
    rotated = read("rotation-0.json")
    require(rotated["gpu"] == GPUS[0] and len(rotated["cases"]) == 40, "Rotation device")
    for size in (1, 3):
        cases = [e for e in rotated["cases"] if e["kernel"] == size]
        require(
            len(cases) == 20
            and len({(*e["hw"], e["channels"], e["quarter_turn"]) for e in cases}) == 20
            and all(e["quarter_turn"] in (-1, 1) for e in cases),
            "Rotation plan",
        )
        summary[f"rotate_{size}x{size}"] = dict(
            cases=len(cases),
            matches=sum(e["rotate"]["diff"] == 0 for e in cases),
            mismatched_values=sum(e["rotate"]["diff"] for e in cases),
            faster=sum(e["rotate"]["ms"] < e["regular"]["ms"] for e in cases),
            median_time_ratio=statistics.median(
                e["rotate"]["ms"] / e["regular"]["ms"] for e in cases
            ),
        )
    experiment = read("node-turn-0.json")
    reference = read("rect-0/stock.json")
    baseline = reference["results"][-1]
    require(
        experiment["env"] == reference["env"]
        and experiment["implementation"] == reference["implementation"]
        and experiment["mode"] == "single"
        and experiment["package"] == package_hashes(),
        "Full-node rotation environment",
    )
    checks = experiment["turn_checks"]
    for a, b, n in zip(checks, experiment["results"], [0, 1, -1], strict=True):
        require(
            a["turns"] == n
            and b["released"]
            and b["selected_route"] == "operators"
            and all(
                b[k] == baseline[k]
                for k in (
                    "seed",
                    "input_hash",
                    "input_shape",
                    "output_shape",
                    "output_dtype",
                    "model",
                    "direction",
                )
            )
            and 0 <= a["diff"] <= a["values"] == 2048 * 1024 * 4
            and (a["diff"] == 0) == (baseline["output_hash"] == b["output_hash"]),
            "Full-node rotation input or output",
        )
    require(checks[0]["diff"] == 0, "Unrotated control failed")
    summary["node_rotation"] = dict(
        seed=baseline["seed"],
        counterclockwise_differences=checks[1]["diff"],
        clockwise_differences=checks[2]["diff"],
        rgba_values=checks[0]["values"],
    )
    timing = read("schedule.json")
    require(len(timing) == 14 and all(r["diff"] == 0 for r in timing), "Schedule experiment")
    summary["tile_order"] = dict(cases=len(timing), differences=sum(r["diff"] for r in timing))
    return summary


@historical(41)
def results():
    rows = performance()
    extra, rect, repeats = study()
    verdict = dict(
        goal="ComfyUI VAE node >= 2x for each case and bit match",
        verdict="FAIL" if any(not r["passed"] for r in rows) else "INCOMPLETE",
        registered=summarize(rows),
        diagnostics=evidence(),
    )
    for name, items in [("extra", extra), ("rectangles", rect), ("repeats", repeats)]:
        verdict[name] = dict(matches=sum(r["bit_match"] for r in items), pairs=len(items))
    if not all(r["bit_match"] for r in extra + rect + repeats) or any(
        verdict["diagnostics"][k]["differences"] for k in ("kernel", "wide", "tile_order")
    ):
        verdict["verdict"] = "FAIL"
    return verdict, {
        "comparison": rows,
        "parity-only": extra,
        "rectangles": rect,
        "repeats": repeats,
    }


if __name__ == "__main__":
    try:
        verdict, tables = results()
    except (ValueError, KeyError, TypeError, IndexError, OSError, csv.Error) as exc:
        print("Incomplete or invalid evidence", exc, file=sys.stderr)
        raise SystemExit(3) from exc
    probes = []
    for op, g in (("axis", 0), ("axis", 1), ("rotation", 0)):
        record = read(f"{op}-{g}.json")
        for row in record["cases"]:
            name = "transpose" if op == "axis" else "rotate"
            raw = row["regular"]["ms"]
            adjusted = row[name]["ms"]
            probes.append(
                dict(
                    device=record["gpu"],
                    transform=name,
                    quarter_turn=row.get("quarter_turn", ""),
                    h=row["hw"][0],
                    w=row["hw"][1],
                    channels=row["channels"],
                    kernel=row["kernel"],
                    reference_ms=raw,
                    transformed_ms=adjusted,
                    time_ratio=adjusted / raw,
                    mismatches=row[name]["diff"],
                    values=row[name]["values"],
                )
            )
    tables["orientation"] = probes
    text = json.dumps(verdict, indent=2)
    print(text)
    (HERE / "verdict.json").write_text(text + "\n")
    for name, rows in tables.items():
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    raise SystemExit(1 if verdict["verdict"] == "FAIL" else 2)
