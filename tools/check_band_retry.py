"""Inject a declined kernel during actual ComfyUI VAE Decode. Parity only."""

import json
import os
import sys
from pathlib import Path

from native_goal import BASE

cases_root = BASE / "bands40" / ("qwen21-" + os.environ["CUDA_VISIBLE_DEVICES"])
os.environ["RS_CASES"] = str(cases_root / "cases.json")
target = Path(sys.argv[1])
assert not target.exists()
sys.argv = [sys.argv[0], "single", str(target)]
import queue_nodes as q  # noqa: E402

m = next(v for k, v in sys.modules.items() if k.endswith(".rs_fast_vae.bands"))
norm = m.norm
layer = sys.modules[m.__package__ + ".strips"]
chain = sys.modules[m.__package__ + ".chain"]
counts = {"attempts": 0}
original = norm.residual_head


def inject(*args):
    counts["attempts"] += 1
    if counts["attempts"] == 2:
        return False
    return original(*args)


stock = json.loads((cases_root / "stock.json").read_text())
try:
    norm.residual_head = inject
    with q.torch.inference_mode():
        case = q.cases[9].copy()
        q.measure(case.pop("model"), **case)
    q.finish()
finally:
    norm.residual_head = original

result = q.data["results"][0]
ref = stock["results"][9]
assert counts["attempts"] == 2
assert all(
    result[k] == ref[k]
    for k in ("input_hash", "output_hash", "output_shape", "output_dtype", "seed", "model")
)
assert result["released"] and layer.pending.get() is None and chain.deferred.get() is None
assert not (
    {"band_chains", "band_rows_avoided", "residual_head", "split_plane_act", "streamed_expansion"}
    & result["stats"].keys()
)
target.write_text(
    json.dumps(
        dict(
            gpu=q.data["env"]["gpu"],
            seed=result["seed"],
            digest=result["output_hash"],
            attempts=counts["attempts"],
            package=q.data["package"],
            released=result["released"],
            stats=result["stats"],
        ),
        indent=2,
    )
    + "\n"
)
print("RECOVERED", result["seed"], result["output_hash"])
