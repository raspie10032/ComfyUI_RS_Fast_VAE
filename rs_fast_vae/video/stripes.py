"""Move only local layers over a stripe boundary. Never crop attention.
Keep time steps in order and discard border-dependent pixels without blending.
"""

import torch
from comfy.ldm.wan import vae as wan

from . import require


def ranges(width, tiles, pad):
    # Width and padding are counted in quarter-resolution pixels.
    for k in range(tiles):
        start = (width * k) // tiles
        end = (width * (k + 1)) // tiles
        lo = max(0, start - pad)
        hi = min(width, end + pad)
        yield start, end, lo, hi


def decode_stripes(m, z, count, reset, host=False):
    x = m.conv2(z)
    dec = m.decoder
    cache = [None] * wan.count_cache_layers(dec)
    # Each call stops at the entry to layer 7.
    bank = []
    for i in range(0, x.shape[2] // 2 + 1):
        part = x[:, :, :1] if not i else x[:, :, 2 * i - 1 : 2 * i + 1]
        chunk = dec(part, feat_cache=cache, feat_idx=[0])
        if host:
            chunk = [f.cpu() for f in chunk]
        bank.extend(chunk)
    del cache, chunk, part
    w = x.shape[-1] * 2
    frames = (x.shape[2] - 1) * 4 + 1
    y = x.new_empty((1, 3, frames, x.shape[3] * 8, w * 4))
    for start, end, lo, hi in ranges(w, count, 6):
        cache = [None] * wan.count_cache_layers(dec)
        t = 0
        for feat in bank:
            clip = feat[..., lo:hi].contiguous().to(x.device)
            out = []
            wan.Decoder3d.run_up(dec, 7, [clip], cache, [0], out)
            for f in out:
                n = f.size(2)
                y[:, :, t : t + n, :, 4 * start : 4 * end].copy_(
                    f[..., 4 * (start - lo) : 4 * (end - lo)]
                )
                t += n
            del f, out, clip
        require(t == frames)
        reset()
        del cache
    return y


def encode_stripes(m, x, count, reset):
    enc = m.encoder
    w = x.size(-1) // 4
    bank = []
    for start, end, lo, hi in ranges(w, count, 5):
        cache = [None] * wan.count_cache_layers(enc)
        t = 0
        for i in range(1 + (x.size(2) - 1) // 2):
            last = i == (x.size(2) - 1) // 2
            clip = (x[:, :, :1] if not i else x[:, :, 2 * i - 1 : 2 * i + 1])[
                ..., 4 * lo : 4 * hi
            ].contiguous()
            q = enc.conv1(clip, cache[0])
            cache[0] = clip
            idx = [1]
            for k in range(6):
                q = enc.downsamples[k](q, cache, idx, final=last)
            if q is not None:
                if start == 0:
                    bank.append(q.new_empty((*q.shape[:-1], w)))
                bank[t][..., start:end].copy_(q[..., start - lo : end - lo])
                t += 1
            del clip, q
        reset()
        del cache
        require(t == len(bank))
    cache = [None] * wan.count_cache_layers(enc)
    out = []
    for i in range(len(bank)):
        q, bank[i] = bank[i], None
        last = i == len(bank) - 1 and i > 0
        idx = [0]
        for k in range(6, len(enc.downsamples)):
            q = enc.downsamples[k](q, cache, idx, final=last)
            if q is None:
                break
        if q is None:
            continue
        for layer in enc.middle:
            q = layer(q, cache, idx, final=last)
        q = enc.head[1](enc.head[0](q))
        out.append(enc.head[2](q, cache[idx[0]]))
        cache[idx[0]] = q
    return m.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]
