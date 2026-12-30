import json
import sys

import torch
from torch.nn import functional as F

from rs_fast_vae import direct, plan

torch.manual_seed(4107)


def rand(*s):
    return torch.randn(*s, device="cuda", dtype=torch.bfloat16)


with torch.inference_mode():
    g = torch.cuda.get_device_capability()
    records = []
    for c, d, sz in [
        (96, 96, [(90, 2048), (171, 1040), (90, 1024), (61, 1280), (256, 512)]),
        (192, 192, [(90, 1024), (175, 1024), (101, 872), (171, 520), (80, 1024)]),
        (
            288,
            288,
            [
                (61, 512),
                (33, 1024),
                (36, 1040),
                (512, 64),
                (72, 441),
                (38, 480),
                (34, 1008),
                (42, 960),
            ],
        ),
        (576, 288, [(33, 1024), (61, 512), (34, 1008)]),
        (576, 576, [(61, 512), (88, 256), (50, 512), (61, 520)]),
        (1152, 576, [(33, 512), (56, 256), (65, 244)]),
    ]:
        if g != (12, 0) and c > 192:
            continue
        for h, w in sz:
            x = rand(1, h, w, c).permute(0, 3, 1, 2).unsqueeze(2)
            k = rand(d, 3, 3, c).permute(0, 3, 1, 2).unsqueeze(2)
            b = rand(d)
            parts = plan.same_fold(x, d, {})
            if parts is None:
                continue
            y = direct.narrow_conv(x, k, b) if parts == 1 else direct.apply(x, k, False, parts)
            assert y is not None, (h, w, c, d, parts)
            ref = F.conv3d(
                x.contiguous(), k.contiguous(), b if parts == 1 else None, padding=(0, 1, 1)
            )
            a = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
            records.append(dict(c=c, d=d, h=h, w=w, parts=parts, diff=a, values=y.numel()))
            print(c, d, h, w, parts, a, flush=True)
    if g == (12, 0):
        for c in (288, 576):
            for h, w in ((31, 256), (17, 512), (17, 1024), (22, 520), (26, 488)):
                x = rand(1, h, w, c).movedim(-1, 1)
                k = rand(c, 3, 3, c).movedim(-1, 1)
                with plan.convolution_scope() as q:
                    if not plan.same_spatial_plan(q, h, w, c) or q.orders.get(
                        ("spatial", h, w, c)
                    ) != (22, {2: 0, 13: 1, 14: 2, 18: 0, 23: 0}):
                        continue
                ref = F.conv2d(
                    F.interpolate(x.contiguous(), scale_factor=2, mode="nearest-exact"),
                    k.contiguous(),
                    padding=1,
                )
                y = direct.apply(x, k, True)
                a = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
                records.append(dict(c=c, d=c, h=h, w=w, up=True, diff=a, values=y.numel()))
                print("up", c, h, w, a, flush=True)
    with open(sys.argv[1], "w") as stream:
        json.dump(dict(gpu=torch.cuda.get_device_name(), cases=records), stream, indent=2)
