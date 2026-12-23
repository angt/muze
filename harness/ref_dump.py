"""Optional, offline NumPy check for short raw token sequences. No HF runtime."""
import argparse
import struct
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("pack")
p.add_argument("ids", type=int, nargs="+", help="include BOS (200000)")
p.add_argument("--out", help="write last-token float32 logits")
p.add_argument("--compare", help="compare muze --logits FILE")
args = p.parse_args()
H, F, V = 6656, 19968, 202048
with open(args.pack, "rb") as f:
    magic, page, tile, rev, _ = struct.unpack("<8sII40sQ", f.read(64))
assert magic in (b"MUSE15Q1", b"MUSE15Q2") and tile in (8, 16, 32, 64, 128)
assert all(0 <= i < V for i in args.ids)
data = np.memmap(args.pack, dtype=np.uint8, mode="r")
cursor = page


def region(size):
    global cursor
    view = data[cursor:cursor + size]
    assert view.size == size
    cursor = (cursor + size + page - 1) // page * page
    return view


def bf(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def weights(n):
    return (region(n * H * 2).view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(n, H)


def norm(x, w=1., eps=1e-5, scale=1.):
    # Match the 16 separate FP32 accumulation lanes. A double product
    # followed by one cast emulates fused multiply-add with FP32 inputs.
    lanes = x.reshape(*x.shape[:-1], -1, 16).astype(np.float64)
    acc = np.zeros_like(lanes[..., 0, :], dtype=np.float32)
    for i in range(lanes.shape[-2]):
        acc = (lanes[..., i, :] ** 2 + acc).astype(np.float32)
    total = np.add.accumulate(acc, axis=-1)[..., -1:]
    return x * (scale / np.sqrt(total / x.shape[-1] + eps)) * w


def quant(x, levels):
    return np.maximum(x / levels, 2.**-24).astype(np.float16).astype(np.float32)


def linear(x, n, embedding=False):
    # Reconstruct the two half-groups separately, then contract by group.
    k = H if embedding else x.shape[-1]
    g = k // 256
    striped = magic == b"MUSE15Q2" and not embedding
    rows = 16 if striped else min(tile, 64) if n == V else tile
    tiles = region(n*g*132).reshape(n//rows, -1)
    if not embedding:
        scale = quant(np.max(np.abs(x), axis=-1, keepdims=True), 127)
        x = np.clip(np.rint(x / scale), -127, 127).reshape(-1, g, 256)
        sums = x.sum(axis=-1, keepdims=False)
    output = []
    step = max(1, (4 << 20) // (rows*g*128))
    if embedding:
        tiles = tiles[np.array(args.ids) // rows]
    for i in range(0, len(tiles), step):
        slab = tiles[i:i + step]
        if striped:
            groups = slab.reshape(-1, g, 2112)
            code = groups[:, :, :2048].reshape(-1, g, 32, 16, 4)
            codes = code.transpose(0, 3, 1, 2, 4).reshape(-1, g, 128)
            meta = groups[:, :, 2048:].view("<f2").reshape(-1, g, 2, 16)
            pairs = meta.transpose(0, 3, 1, 2).reshape(-1, g, 2).astype(np.float32)
        else:
            codes = slab[:, :rows*g*128].reshape(-1, g, 128)
            pairs = slab[:, rows*g*128:].view("<f2").reshape(-1, g, 2).astype(np.float32)
        s, z = pairs[:, :, 0], pairs[:, :, 1]
        if embedding:
            w = np.concatenate((codes & 15, codes >> 4), axis=2)
            output.append(((w + z[..., None]) * s[..., None]).reshape(-1, H))
            continue
        def dot(w, values):
            return np.einsum("rgi,tgi->trg", w.astype(np.float32), values)
        accum = dot(codes & 15, x[:, :, :128]) + dot(codes >> 4, x[:, :, 128:])
        corrected = (sums[:, None, :] * z.astype(np.float64) + accum).astype(np.float32)
        total = np.zeros(accum.shape[:2], dtype=np.float32)
        for j in range(g):
            total = (s[:, j].astype(np.float64) * corrected[:, :, j] + total).astype(np.float32)
        output.append(total * scale)
    if embedding:
        return np.concatenate(output)[np.arange(len(args.ids))*rows + np.array(args.ids)%rows]
    return np.concatenate(output, axis=1)


def kv4(x):
    a = x.reshape(-1, 32)
    low = a.min(axis=-1, keepdims=True)
    span = a.max(axis=-1, keepdims=True) - low
    s = quant(np.where(span > 0, span, np.abs(low)), 15)
    z = (low / s).astype(np.float16).astype(np.float32)
    return ((np.clip(np.rint(a / s - z), 0, 15) + z) * s).reshape(x.shape)


positions = np.arange(len(args.ids))
phase = positions[:, None, None] * 500000. ** (-np.arange(64) / 64.)
cos, sin = np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def rotate(x):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)



state = norm(linear(None, V, True))
for layer in range(52):
    w = 1 + weights(4)
    x = norm(state, w[0])
    q = norm(linear(x, 4096).reshape(-1, 32, 128), scale=3.87)
    k = norm(linear(x, 256).reshape(-1, 2, 128))
    v = linear(x, 256).reshape(-1, 2, 128)
    gate = linear(x, 4096)
    delta = positions[:, None] - positions[None, :]
    visible = delta >= 0
    if layer % 4 == 3:
        k, v = kv4(k), kv4(v)
    else:
        q, k, v = rotate(q), bf(rotate(k)), bf(v)
        visible &= delta < 2048
    # Causal online softmax, with an accumulator per head.
    vk = k.repeat(16, 1)
    vv = v.repeat(16, 1)
    attn = np.empty_like(q)
    for i in range(len(q)):
        peak = np.full((32, 1), -np.inf, dtype=np.float32)
        mass = np.zeros_like(peak)
        result = np.zeros_like(q[i])
        for t in np.flatnonzero(visible[i]):
            products = (q[i].astype(np.float64) * vk[t]).reshape(32, 8, 16)
            lanes = np.zeros((32, 16), dtype=np.float32)
            for j in range(8):
                lanes = (lanes + products[:, j]).astype(np.float32)
            score = np.add.accumulate(lanes, axis=1)[:, -1:] * np.float32(128.**-0.5)
            new = np.maximum(peak, score)
            old, weight = np.exp(peak-new), np.exp(score-new)
            mass = mass * old + weight
            result = (result * old + weight.astype(np.float64) * vv[t]).astype(np.float32)
            peak = new
        attn[i] = result / mass
    attn = attn.reshape(-1, 4096) / (1 + np.exp(-gate))
    state += norm(linear(attn, H), w[1], 1e-8)
    x = norm(state, w[2])
    gate = linear(x, F)
    state += norm(linear(gate / (1 + np.exp(-gate)) * linear(x, F), H), w[3], 1e-8)
    if layer % 4 == 3:
        print("layers", layer + 1, "last RMS", np.mean(state[-1]**2)**0.5, flush=True)

logits = 20 * np.tanh(linear(norm(state[-1:], weights(1)), V)[0] * (0.19611613513818404 / 20))
print("reference", rev.decode(), "argmax", logits.argmax(), "max", logits.max())
if args.out:
    logits.astype("<f4").tofile(args.out)
if args.compare:
    actual = np.fromfile(args.compare, "<f4")
    assert actual.shape == logits.shape and np.isfinite(actual).all()
    corr = np.corrcoef(logits, actual)[0, 1]
    print("Zig argmax", actual.argmax(), "max", actual.max(), "correlation", corr,
          "RMSE", np.mean((actual - logits)**2)**0.5, "Linf", np.abs(actual - logits).max())
    if logits.argmax() != actual.argmax() or corr < .99:
        raise SystemExit("logits disagree")
