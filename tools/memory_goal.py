"""Score dev42 and reconstruct the separate RTX 5060 Ti process memory study."""

import csv
import json
import sys

from fusion_goal import extra_pairs
from native_goal import BASE, GPUS, historical, package_hashes, require
from portable_goal import compare, qwen_pairs, summarize

HERE = BASE / "memory42"


def read(name):
    return json.loads((HERE / name).read_text())


def samples(name):
    run = read(f"{name}/run.json")
    with (HERE / name / "samples.csv").open() as f:
        raw = [tuple(map(int, r)) for r in list(csv.reader(f))[1:]]
    for r in run["results"]:
        a, b = r["begin_ns"], r["end_ns"]
        require(abs((b - a) * 1e-6 - r["node_ms"]) < 1e-5, "Clock alignment")
        vals = [v for t, m, v in raw if m and a <= t <= b]
        other = [v for t, m, v in raw if not m and a <= t <= b]
        require(vals and min(vals) > 0 and max(other, default=0) <= 32, "Incomplete or busy")
        r.update(samples=len(vals), process=max(vals), other_peak=max(other, default=0))
    return run


def memory():
    cases = read("qwen21-1/cases.json")[-3:]
    runs = [samples(k) for k in ("stock", "dev41", "dev42")]
    native, old, new = runs
    ref = read("qwen21-1/single.json")
    with historical(41):
        previous = package_hashes()
    require(old["package"] == previous and new["package"] == package_hashes(), "Variant changed")
    for r, mode in zip(runs, ("stock", "single", "single"), strict=True):
        require(
            r["mode"] == mode
            and r["env"] == ref["env"]
            and r["implementation"] == ref["implementation"],
            "Different runtime",
        )
    rows = []
    for i, (a, b, c, case) in enumerate(zip(*(r["results"] for r in runs), cases * 3, strict=True)):
        matches = [compare(a, row, case, GPUS[1], local=True) for row in (b, c)]
        require(all(row["optimized"] for row in matches), "Route")
        expect = "head_tiles" if case["direction"] == "decode" else "implicit_pad"
        require(c["stats"].get(expect, 0) > 0, "Missing new operator")
        row = dict(
            round=i // 3 + 1, direction=a["direction"], channels=a["pixel_channels"], seed=a["seed"]
        )
        for label, r in zip(("native", "dev41", "dev42"), (a, b, c), strict=True):
            row[label + "_process_MiB"] = r["process"]
            row[label + "_ms"] = round(r["node_ms"], 4)
            row[label + "_samples"] = r["samples"]
            row[label + "_other_peak_MiB"] = r["other_peak"]
            row[label + "_allocated_MiB"] = round(r["peak_mib"], 3)
        row.update(
            saved_MiB=a["process"] - c["process"],
            saved_percent=round(100 * (1 - c["process"] / a["process"]), 3),
            speedup_vs_native=matches[1]["node_x"],
            bit_equal=all(m["bit_match"] for m in matches),
            dev42_reserved_peak_MiB=c["pool"][1],
            dev42_used_peak_MiB=c["pool"][3],
            dev42_reserved_after_MiB=c["pool"][0],
        )
        rows.append(row)
    controls = []
    for name in ("before", "streamPolicy", "oldTrace"):
        run = samples(name)
        require(
            run["env"] == ref["env"]
            and run["implementation"] == ref["implementation"]
            and run["mode"] == "single",
            "Diagnostic runtime",
        )
        changed = {
            k
            for k in previous.keys() | run["package"].keys()
            if previous.get(k) != run["package"].get(k)
        }
        require(
            changed == ({"operators.py"} if name == "streamPolicy" else set()), "Diagnostic variant"
        )
        for i, (r, k) in enumerate(zip(run["results"], (0, 1, 2, 0, 0), strict=True)):
            s = compare(native["results"][k], r, cases[k], GPUS[1], local=True)
            controls.append(
                dict(
                    probe=name,
                    index=i + 1,
                    seed=r["seed"],
                    direction=r["direction"],
                    process_MiB=r["process"],
                    reserved_peak_MiB=r["pool"][1],
                    used_peak_MiB=r["pool"][3],
                    reserved_after_MiB=r["pool"][0],
                    transfer_bytes=r["stats"]["direct_transfer_bytes"],
                    bit_equal=s["bit_match"],
                )
            )
    return rows, controls


def results():
    with historical(42):
        rows = qwen_pairs(HERE)
        extra = extra_pairs(HERE)
        repeats, controls = memory()
    verdict = dict(
        goal="All stock ComfyUI VAE node pairs >= 2x with bitwise identical output",
        registered=summarize(rows),
        verdict="FAIL" if any(not r["passed"] for r in rows) else "INCOMPLETE",
        diagnostic_extra_matches=sum(r["bit_match"] for r in extra),
        diagnostic_memory_matches=sum(r["bit_equal"] for r in repeats),
    )
    return verdict, dict(comparison=rows, irregular=extra, vram=repeats, pool=controls)


if __name__ == "__main__":
    try:
        result, tables = results()
    except (ValueError, KeyError, TypeError, IndexError, OSError, csv.Error) as exc:
        print("Invalid evidence", exc, file=sys.stderr)
        raise SystemExit(3) from exc
    for name, rows in tables.items():
        with (HERE / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    report = json.dumps(result, indent=2)
    print(report)
    (HERE / "verdict.json").write_text(report + "\n")
    raise SystemExit(1 if result["verdict"] == "FAIL" else 2)
