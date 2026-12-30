"""Compare quarter turns, including input, weight and the cost of restoring the output."""

import json
import statistics
import sys

import torch
import torch.nn.functional as F

torch.manual_seed(41041)


def measure(fn, ref=None):
    y = fn()
    times = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        z = fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
        del z
    diff = None if ref is None else int((ref.view(torch.int16) != y.view(torch.int16)).sum())
    return y, dict(ms=statistics.median(times), diff=diff, values=y.numel())


records = []
with torch.inference_mode():

    def r(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def rotate(x, direction):
        return torch.rot90(x, direction, (-2, -1)).contiguous(memory_format=torch.channels_last)

    for c, h, w in [
        (96, 171, 1040),
        (96, 1040, 171),
        (288, 61, 520),
        (288, 520, 61),
        (576, 61, 130),
        (576, 130, 61),
        (288, 96, 768),
        (288, 768, 96),
        (288, 488, 520),
        (288, 520, 488),
    ]:
        x = r(1, h, w, c).movedim(-1, 1)
        for s in (1, 3):
            k = r(c, s, s, c).movedim(-1, 1)
            bias = r(c)

            def op(x, k, bias=bias, s=s):
                return F.conv2d(x, k, bias, padding=s // 2)

            a, t = measure(lambda x=x, k=k, op=op: op(x, k))

            def back(x, k, direction, op=op):
                return rotate(op(rotate(x, direction), rotate(k, direction)), -direction)

            for sign in (-1, 1):
                b, u = measure(lambda sign=sign, x=x, k=k, back=back: back(x, k, sign), a)
                records.append(
                    dict(hw=[h, w], channels=c, kernel=s, quarter_turn=sign, regular=t, rotate=u)
                )
                del b
            del a
        del x
with open(sys.argv[1], "w") as stream:
    json.dump(dict(gpu=torch.cuda.get_device_name(), cases=records), stream, indent=2)
