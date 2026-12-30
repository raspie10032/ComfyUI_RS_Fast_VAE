import json

import torch
import torch.nn.functional as F

from rs_fast_vae.point import layout, project

torch.manual_seed(121947)
rows = []
with torch.inference_mode():
    for i in range(2):
        with torch.cuda.device(i):

            def r(*s):
                return torch.randn(*s, device="cuda", dtype=torch.bfloat16)

            c, h, w = 768, 64, 64
            for last in [False, True]:
                x = (
                    r(h * w, c)
                    .T.reshape(c, h, w)
                    .unsqueeze(0)
                    .as_strided((1, c, h, w), (c, 1, c * w, c))
                    if last
                    else r(1, c, h, w)
                )
                d = c if last else 3 * c
                k, b = r(d, c, 1, 1), r(d)
                assert (
                    layout(x, d, torch.cuda.get_device_properties(i).multi_processor_count) == last
                )
                y = project(x, k, b)
                assert y is not None
                ref = F.conv2d(x, k, b)
                diff = (y.view(torch.int16) != ref.view(torch.int16)).sum().item()
                assert not diff
                rows.append(
                    dict(
                        device=torch.cuda.get_device_name(i),
                        last=last,
                        elements=y.numel(),
                        bit_differences=diff,
                    )
                )
print(json.dumps(rows, indent=2))
