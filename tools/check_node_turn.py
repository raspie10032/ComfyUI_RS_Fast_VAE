"""Check a physical input turn around an unmodified decoder, with a saved stock hash.

Run like queue_nodes.py single OUT.json with RS_CASES=.../rect-0/cases.json.
This is a parity diagnostic. Its elapsed times are not used for scoring.
"""

import json
import time
from pathlib import Path

import queue_nodes as q

torch = q.torch
ref = json.loads(Path(q.custom).with_name("stock.json").read_text())
case = q.cases[-1]
stock = ref["results"][-1]
assert q.MODE == "single" and case["seed"] == stock["seed"] and case["direction"] == "decode"
assert ref["env"]["gpu"] == q.data["env"]["gpu"]
assert not Path(q.filename).exists()
original = q.call


def intercept(node, params):
    if not isinstance(node, q.nodes.VAEDecode):
        return original(node, params)
    x = params["samples"][0]["samples"]
    assert q.digest(x) == stock["input_hash"]
    q.sync()
    begin = time.perf_counter_ns()
    if turns:
        x = torch.rot90(x, turns, (-2, -1)).contiguous()
    y = original(node, {"vae": params["vae"], "samples": [{"samples": x}]})
    if turns:
        y = torch.rot90(y, -turns, (1, 2)).contiguous()
    q.sync()
    elapsed = (time.perf_counter_ns() - begin) * 1e-6
    assert y.dtype == torch.float32 and list(y.shape) == stock["output_shape"]
    if not turns:
        assert q.digest(y) == stock["output_hash"]
        baseline.append(y.contiguous().cpu().clone())
    mismatches = int(
        (baseline[0].view(torch.int32) != y.cpu().contiguous().view(torch.int32)).sum()
    )
    checks.append(dict(turns=turns, diff=mismatches, values=y.numel(), elapsed_ms=elapsed))
    return y


q.call = intercept
baseline = []
checks = []
with torch.inference_mode():
    for turns in (0, 1, -1):  # noqa: B007 - read by intercept during q.measure
        q.measure(
            case["model"],
            case["direction"],
            case["h"],
            case["w"],
            case["seed"],
            latent=case["latent"],
            pixel_channels=case["pixel_channels"],
        )
    q.data["turn_checks"] = checks
    q.finish()
assert ref["env"]["weights"] == q.data["env"]["weights"]
print(checks)
