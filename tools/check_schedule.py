import json
import statistics
import sys

import torch
import triton
from tile_schedules import conv_up, interleaved, split_conv

torch.manual_seed(717)


def r(*s):
    return torch.randn(*s, device="cuda", dtype=torch.bfloat16)


def trial(h, w, c, d, parts):
    up = parts == 1
    x = r(h, w, c)
    weight = r(d, 3, 3, c)
    z = torch.empty((h * w * (4 if up else 1), d), device="cuda", dtype=x.dtype)
    f = conv_up if up else (split_conv if parts == 5 else interleaved)

    def run(a):
        grid = (triton.cdiv(z.size(0), 64), triton.cdiv(d, 64))
        if a:
            grid = (grid[0] * grid[1],)
        a0 = [x, weight, z, h, w, c]
        args = [64, 64, 64] if up else [d, 64, 64] if parts == 5 else [d, 64, 64, 64, parts]
        return f[grid](
            *a0, *args, a, num_warps=4, num_stages=1 if parts == 5 else 3, enable_fp_fusion=False
        )

    run(0)
    ref = z.clone()
    styles = [0, 1, 4, 16] + ([-1, -2] if (w * (2 if up else 1)) % 64 == 0 else [])
    values = {i: [] for i in styles}
    for i in styles:
        z.fill_(float("nan"))
        run(i)
        diff = int((z.view(torch.int16) != ref.view(torch.int16)).sum())
        assert diff == 0, (i, diff)
    for j in range(7):
        for i in styles[:: 1 if j % 2 else -1]:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            run(i)
            run(i)
            b.record()
            b.synchronize()
            values[i].append(a.elapsed_time(b) / 2)
    rates = {i: round(statistics.median(v), 4) for i, v in values.items()}
    print(h, w, c, d, parts, rates, round(rates[0] / min(rates.values()), 3), flush=True)
    return dict(
        height=h, width=w, channels=c, out=d, parts=parts, ms=rates, values=ref.numel(), diff=0
    )


with torch.inference_mode():
    data = [
        trial(*case)
        for case in [
            (33, 1024, 288, 288, 5),
            (61, 512, 288, 288, 5),
            (36, 1040, 288, 288, 5),
            (512, 64, 288, 288, 5),
            (61, 512, 576, 576, 3),
            (33, 1024, 576, 288, 3),
            (33, 512, 1152, 576, 3),
            (66, 128, 1152, 1152, 3),
            (88, 256, 576, 576, 2),
            (17, 1024, 288, 288, 1),
            (31, 512, 288, 288, 1),
            (17, 512, 576, 576, 1),
            (31, 256, 576, 576, 1),
            (18, 520, 288, 288, 1),
        ]
    ]
    with open(sys.argv[1], "w") as stream:
        json.dump(data, stream, indent=2)
