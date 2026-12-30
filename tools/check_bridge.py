import json
import sys

import torch
from torch.nn import functional as F

from rs_fast_vae import norm

torch.manual_seed(113)
results = []
with torch.inference_mode():
    p = torch.cuda.get_device_properties(0)
    for c in (1024, 1152, 1408, 1536, 2048):
        for n in (
            128,
            132,
            260,
            704,
            3072,
            4096,
            6880,
            15 * 128 * 4,
            61 * 260,
            33 * 512,
            56 * 256,
            54 * 256,
            66 * 128,
            128 * 128,
            256 * 256,
            512 * 140,
            102400,
            113320,
            161280,
        ):
            if c != 1152 and n not in (132, 4096, 6880, 61 * 260, 128 * 128, 256 * 256):
                continue
            parts = norm._parts(c, n, p.multi_processor_count, p.max_threads_per_multi_processor)

            def t(*s):
                return torch.randn(*s, device="cuda", dtype=torch.bfloat16)

            x = t(1, c, 1, 1, n + 32)[..., :n]
            g = t(c, 1, 1, 1)
            b = t(c)
            for last in (False, True):
                z = x.contiguous(memory_format=torch.channels_last_3d) if last else x
                bias = b if last else None
                ref = F.silu(
                    F.normalize((z.contiguous() + b.view(1, -1, 1, 1, 1)) if last else z, dim=1)
                    * c**0.5
                    * g
                    + 0
                ).contiguous(memory_format=torch.channels_last_3d)
                got = norm.bridge(z, g, c**0.5, last, bias)
                diff = int((ref.view(torch.int16) != got.view(torch.int16)).sum())
                results.append(
                    dict(channels=c, n=n, last=last, parts=parts, diff=diff, values=ref.numel())
                )
                if diff:
                    print("Failed", c, n, parts, last, diff, flush=True)
                del got, ref
print(p.name, len(results), sum(r["diff"] for r in results))
with open(sys.argv[1], "w") as f:
    json.dump(dict(gpu=p.name, cases=results), f, indent=2)
