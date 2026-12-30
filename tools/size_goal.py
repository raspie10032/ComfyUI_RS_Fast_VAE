"""Check the separate size regression suite. This plan is never imported by the runtime."""

import csv
import hashlib
import json

from native_goal import BASE, GPUS, require
from portable_goal import HOST, REF, local_pairs, summarize

FOLDER = BASE / "sizes"
PLANS = {
    "mixed": "69a2faef75f7b7d9ef8e3b7ab9fbfb5ec4c1350d48f3fc6676d0fd5a092687fc",
    "extreme": "ca479a13cf9a0084d1acb71ec98617f11f5df5931a264f21ec7486c7bbb352f7",
}


def collect(folder=FOLDER):
    records = []
    known = {**REF["weights"], **HOST["weights"], **REF["qwen21"]}
    for i, gpu in enumerate(GPUS):
        for suite, digest in PLANS.items():
            path = folder / f"{suite}-{i}"
            require(
                hashlib.sha256((path / "cases.json").read_bytes()).hexdigest() == digest,
                "Size plan changed",
            )
            stock = json.loads((path / "stock.json").read_text())
            env = stock["env"]
            require(
                env["gpu"] == gpu
                and env["dynamic"]
                and env["device_type"] == "cuda"
                and env["commit"] == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
                and all(env[k] == v for k, v in HOST["runtime"].items())
                and all(stock["implementation"].get(k) == v for k, v in REF["core"].items())
                and all(known.get(k) == v for k, v in env["weights"].items()),
                "Different baseline",
            )
            rows = local_pairs(path, "single", mixed=True)
            for j, (row, source) in enumerate(zip(rows, stock["results"], strict=True)):
                h, w = row["height"], row["width"]
                wan = row["model"] in HOST["weights"]
                q21 = row["model"] in REF["qwen21"]
                require(
                    row["dtype"] == ("torch.bfloat16" if wan or q21 else "torch.float16"),
                    "Precision",
                )
                require(row["ops"] != '{"single": 1}' or wan, "Wrong provider")
                if row["direction"] == "encode":
                    spatial = (
                        [16, 1, h // 8, w // 8] if wan else [64 if q21 else 128, h // 16, w // 16]
                    )
                    require(source["output_shape"] == [1, *spatial], "Native crop or latent shape")
                    require(stock["results"][j + 1]["latent"] == spatial, "Incorrect decode shape")
                row["suite"] = suite
                records.append(row)
    require(len(records) == 112, "Missing sizes")
    return records


def evaluate(rows):
    return dict(
        goal="Every node at least twice as fast as native ComfyUI with identical output bits",
        universal="INCOMPLETE" if all(row["passed"] for row in rows) else "FAIL",
        measured=summarize(rows),
        devices={dev: summarize([r for r in rows if r["device"] == dev]) for dev in GPUS},
        native_error="Wan 8x8 encode on each GPU raised strideM before returning an output. No ratio. 8x8 decode not included.",
    )


if __name__ == "__main__":
    rows = collect()
    result = evaluate(rows)
    with (FOLDER / "pairs.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (FOLDER / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["universal"] == "FAIL" else 2)
