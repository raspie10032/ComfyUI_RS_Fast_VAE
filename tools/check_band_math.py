"""Optional isolated GPU checks for the new kernels. No VAE weights required."""

import json

import torch
from torch.nn import functional as F

from rs_fast_vae import bands, norm


def delta(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


@torch.inference_mode()
def checks():
    torch.manual_seed(40211)
    out = []
    for c in range(64, 321, 16):
        create = dict(device="cuda", dtype=torch.bfloat16)
        gain = torch.randn(c, 1, 1, 1, **create)
        b = torch.randn(c, **create)
        for width in (132, 2048):
            shape = (1, c, 1, 17, width)
            x = torch.randn(shape, **create).to(memory_format=torch.channels_last_3d)
            skip = torch.randn(1, c, 1, 23, width, **create)[:, :, :, 2:19]
            y = torch.empty(1, c, 1, 39, width, **create)[:, :, :, 7:24]
            z = (x.contiguous() + b.view(1, -1, 1, 1, 1)) + skip
            ref = F.silu(F.normalize(z, dim=1) * c**0.5 * gain + 0)
            assert norm.residual_head(x, b, skip, gain, y, c**0.5)
            out.append(
                dict(
                    op="residual_head",
                    channels=c,
                    width=width,
                    values=y.numel(),
                    diff=delta(ref, y),
                )
            )
        if c >= 128 and c % 32 == 0:
            w = 2048
            h = 1 + 2**30 // ((c - 1) * w)
            assert bands._reduction(c, h * w, 2) == 2
            # Only materialize the test strip. Keep the original channel pitch.
            window = torch.empty((1, c, 1, h, w), **create)[:, :, :, 7:40].normal_()
            compact = window.contiguous()
            ref = F.silu(F.normalize(window, dim=1) * c**0.5 * gain + 0)
            got = norm.split_activation(compact, gain, c**0.5)
            plain = F.silu(F.normalize(compact, dim=1) * c**0.5 * gain + 0)
            out.append(
                dict(
                    op="split_plane_act",
                    channels=c,
                    width=w,
                    height=h,
                    values=got.numel(),
                    diff=delta(got, ref),
                    compact_diff=delta(plain, ref),
                )
            )
            del window
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases=out)


if __name__ == "__main__":
    record = checks()
    print(json.dumps(record, indent=2))
    raise SystemExit(int(any(item["diff"] for item in record["cases"])))
