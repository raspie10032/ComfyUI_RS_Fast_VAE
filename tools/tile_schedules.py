import triton
import triton.language as tl


@triton.jit
def sequence(H, L, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, STYLE: tl.constexpr):
    if STYLE == 0:
        pixel = tl.program_id(0)
        channel = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        if STYLE < 0:
            # Visit one column of tiles first. No transposition or filter swap.
            blocks = tl.cdiv(H * L, M)
            cols = L // M
            flat = pid // tl.cdiv(D, N) if STYLE == -1 else pid % blocks
            pixel = (flat % H) * cols + flat // H
            channel = pid % tl.cdiv(D, N) if STYLE == -1 else pid // blocks
        else:
            span = STYLE * tl.cdiv(D, N)
            base = pid // span * STYLE
            remaining = tl.minimum(tl.cdiv(H * L, M) - base, STYLE)
            pixel = base + (pid % span) % remaining
            channel = (pid % span) // remaining
    return pixel * M + tl.arange(0, M), channel * N + tl.arange(0, N)


@triton.jit
def split_conv(
    X,
    W,
    Y,
    H,
    L,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    STYLE: tl.constexpr,
):
    p, n = sequence(H, L, M, N, D, STYLE)
    y = p // L
    x = p % L
    acc = tl.full((M, N), 0.0, tl.float32)
    for g in range((C + 63) // 64):
        k = g * 64 + tl.arange(0, 64)
        t = tl.full((M, N), 0.0, tl.float32)
        for i in tl.static_range(9):
            iy = y + i // 3 - 1
            ix = x + i % 3 - 1
            live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
            a = tl.load(
                X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None] & (k[None, :] < C), 0.0
            )
            b = tl.load(
                W + (n[None, :] * 9 + i) * C + k[:, None], (n[None, :] < D) & (k[:, None] < C), 0.0
            )
            t = tl.dot(a, b, t)
        acc += t
    tl.store(Y + p[:, None] * D + n[None, :], acc, (p[:, None] < H * L) & (n[None, :] < D))


@triton.jit
def interleaved(
    X,
    W,
    Y,
    H,
    L,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    STYLE: tl.constexpr,
):
    p, n = sequence(H, L, M, N, D, STYLE)
    y = p // L
    x = p % L
    acc = tl.full((M, N), 0.0, tl.float32)
    # cuDNN feeds 64-channel groups round-robin to independent accumulators.
    # The final FP32 reduction reads lane 0, then 2, then 1 in the three-part case.
    for g in tl.static_range(PARTS):
        lane = (2 * g) % 3 if PARTS == 3 else g
        t = tl.full((M, N), 0.0, tl.float32)
        for j in tl.range(0, ((C // K + PARTS - 1 - lane) // PARTS) * 9):
            k = (lane + (j // 9) * PARTS) * K + tl.arange(0, K)
            iy = y + j % 9 // 3 - 1
            ix = x + j % 3 - 1
            live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
            a = tl.load(X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None], 0.0)
            b = tl.load(W + (n[None, :] * 9 + j % 9) * C + k[:, None], n[None, :] < D, 0.0)
            t = tl.dot(a, b, t)
        acc += t
    tl.store(Y + p[:, None] * D + n[None, :], acc, (p[:, None] < H * L) & (n[None, :] < D))


@triton.jit
def conv_up(
    X,
    W,
    Y,
    H,
    L,
    C: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STYLE: tl.constexpr,
):
    p, n = sequence(H * 2, L * 2, M, N, C, STYLE)
    y = p // (2 * L)
    x = p % (2 * L)
    acc = tl.full((M, N), 0.0, tl.float32)
    for j in tl.range(0, ((C + K - 1) // K) * 9):
        k = (j // 9) * K + tl.arange(0, K)
        iy = (y + j % 9 // 3 - 1) >> 1
        ix = (x + j % 3 - 1) >> 1
        live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
        a = tl.load(
            X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None] & (k[None, :] < C), 0.0
        )
        b = tl.load(
            W + (n[None, :] * 9 + j % 9) * C + k[:, None], (n[None, :] < C) & (k[:, None] < C), 0.0
        )
        acc = tl.dot(a, b, acc)
    tl.store(Y + p[:, None] * C + n[None, :], acc, (p[:, None] < H * L * 4) & (n[None, :] < C))
