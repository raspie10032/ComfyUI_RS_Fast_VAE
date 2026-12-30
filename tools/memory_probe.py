"""Run queue_nodes with per-call CUDA pool high water marks on the selected GPU."""

import ctypes as c
import json
import os
import pathlib
import sys
import time

P = pathlib.Path
root = P(__file__).resolve().parents[1]
dir = P(os.environ["OUT"])
path = root / "tools" / "queue_nodes.py"
sys.path.insert(0, str(path.parent))
sys.argv = [str(path), os.getenv("MODE", "single"), str(dir / "run.json")]
import queue_nodes as runner  # noqa: E402


class ProbeClock:
    """Keep the harness file and system clock intact, recording only its own reads."""

    def __init__(self):
        self.times = []

    def perf_counter_ns(self):
        value = time.perf_counter_ns()
        self.times.append(value)
        return value


clock = ProbeClock()
runner.time = clock
m = vars(runner)
(dir / "offset").write_text(str(time.time_ns() - time.perf_counter_ns()))
torch = m["torch"]
rt = c.CDLL("libcudart.so.13")
pool = c.c_void_p()
assert rt.cudaDeviceGetDefaultMemPool(c.byref(pool), 0) == 0


def stat(idx):
    val = c.c_size_t()
    assert rt.cudaMemPoolGetAttribute(pool, idx, c.byref(val)) == 0
    return round(val.value / 1048576, 3)


def reset():
    for idx in (6, 8):
        val = c.c_size_t()
        assert rt.cudaMemPoolSetAttribute(pool, idx, c.byref(val)) == 0


def report():
    return (
        stat(5),
        stat(6),
        stat(7),
        stat(8),
        round(torch.cuda.memory_allocated() / 1048576, 3),
        round(torch.cuda.max_memory_allocated() / 1048576, 3),
    )


trace = os.getenv("TRACE", "0")
t = time.perf_counter_ns
if trace != "0":
    src_call = m["call"]
    names = {}

    def call(op, params):
        if "vae" in params:
            names.clear()
            names.update((id(o), n) for n, o in params["vae"][0].first_stage_model.named_modules())
        return src_call(op, params)

    m["call"] = call
    orig = torch.nn.Module._call_impl

    def note(what):
        val = report()
        if (
            not log
            or val[:2] != log[-1][2:4]
            or val[3] != log[-1][5]
            or val[-1] != log[-1][-1]
            or what.startswith("!")
        ):
            log.append([round((t() - start) * 1e-6, 3), what, *val])

    def wrap(mod, *args, **kw):
        n = names.get(id(mod))
        if n is None:
            return orig(mod, *args, **kw)
        flag = "!" if n.count(".") < 2 else ""
        note(flag + ">" + n)
        out = orig(mod, *args, **kw)
        note(flag + "<" + n)
        return out

    torch.nn.Module._call_impl = wrap
with torch.inference_mode():
    for j, case in enumerate(m["cases"]):
        reset()
        log = []
        start = t()
        if trace != "0":
            note("!start")
        clock.times.clear()
        m["measure"](
            case["model"],
            case["direction"],
            case["h"],
            case["w"],
            case["seed"],
            latent=case.get("latent"),
            pixel_channels=case["pixel_channels"],
        )
        _, loaded, stop = clock.times
        result = m["data"]["results"][-1]
        assert result["node_ms"] == (stop - loaded) * 1e-6
        result.update(begin_ns=loaded, end_ns=stop)
        if trace != "0":
            note("!end")
        print("MEM", j, case["direction"], report(), flush=True)
        (dir / f"trace{j}.json").write_text(json.dumps(log))
        m["data"]["results"][-1]["pool"] = report()
    m["finish"]()
