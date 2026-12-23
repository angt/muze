// Optional DFlash-2. Only committed target states enter the draft cache.
// All speculative tokens, including the first mismatch, are scored by Muse.
const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
const E = @import("engine.zig");
const L = @import("layout.zig");
const A = @import("attention.zig");
const Pool = @import("pool.zig");
const Sampler = @import("sampler.zig");
const Draft = @This();
const h = L.h;
const f = L.f;
const q = L.q;
const kv = 8 * 128;
const rank = 256;
const batch = 32;
const groups = h / 16;
const flat = E.flat;
const B = [h]u16;
const Conv = extern struct { base: [2][2]B, projection: [4 * groups]B, norm: B };
const Layer = extern struct { attn: Conv, mlp: Conv, k_norm: [128]u16, q_norm: [128]u16 };

// Exact on-disk order for the pinned assistant revision. No general
// safetensors loader is involved. Check the header before casting.
fn Weight(comptime meta: bool, comptime n: usize, comptime k: usize) type {
    return if (meta) extern struct { offset: [n * k / 256]f16, scale: [n * k / 256]f16 } else [n * k / 2]u8;
}
fn LayerWeights(comptime meta: bool) type {
    return extern struct {
        down: Weight(meta, h, f),
        gate: Weight(meta, f, h),
        up: Weight(meta, f, h),
        k: Weight(meta, kv, h),
        o: Weight(meta, h, q),
        q: Weight(meta, q, h),
        v: Weight(meta, kv, h),
    };
}
const Raw = extern struct {
    projection: [rank]B,
    previous: [L.vocab][rank]u16,
    successor: [L.vocab][rank]u16,
    hidden_norm: B,
    layers: [5]Layer,
    norm: B,
    fc: Weight(true, h, 5 * h),
    metadata: [5]LayerWeights(true),
    fc_codes: Weight(false, h, 5 * h),
    codes: [5]LayerWeights(false),
};
const header_len = 17016;
pub const size = header_len + @sizeOf(Raw);
comptime {
    if (size != 1750416504) @compileError("bad DFlash-2 layout");
}

const KV = [kv]f32;
const Pair = struct { k: KV, v: KV };
const Dynamic = [2][2][groups]f32;
map: Io.File.MemoryMap,
raw: *const Raw,
history: []Pair,
key_buf: []KV,
values: []KV,
kernel: []Dynamic,
projected: [][rank]f32,
count: usize = 0,

pub fn init(a: std.mem.Allocator, io: Io, file: Io.File) !Draft {
    if (try file.length(io) != size) return error.WrongAssistant;
    var map = try Io.File.MemoryMap.create(io, file, .{ .len = size, .protection = .{ .read = true, .write = false }, .populate = false });
    errdefer map.destroy(io);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(map.memory[0..header_len], &digest, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), "1fe22903806e7fcf9ebcd0921cfc80468d75803ec82501a19d1c3dada8d90d2f")) return error.WrongAssistant;
    return .{
        .map = map,
        .raw = @ptrCast(@alignCast(map.memory.ptr + header_len)),
        .history = try a.alloc(Pair, 5 * L.window),
        .key_buf = try a.alloc(KV, batch),
        .values = try a.alloc(KV, batch),
        .kernel = try a.alloc(Dynamic, 16),
        .projected = try a.alloc([rank]f32, 16),
    };
}

const V = @Vector(16, f32);
// The optional assistant is mapped straight from little-endian safetensors.
inline fn le(v: anytype) @TypeOf(v) {
    if (@import("builtin").cpu.arch.endian() == .little) return v;
    if (@TypeOf(v) == f16) return @bitCast(@byteSwap(@as(u16, @bitCast(v))));
    return @byteSwap(v);
}
fn wide(v: @Vector(16, u16)) V {
    return @bitCast(@as(@Vector(16, u32), le(v)) << @splat(16));
}
fn round(v: V) V {
    const U = @Vector(16, u32);
    const bits: U = @bitCast(v);
    return @bitCast((bits +% @as(U, @splat(0x7fff)) +% ((bits >> @splat(16)) & @as(U, @splat(1)))) & @as(U, @splat(0xffff0000)));
}

fn multiply(comptime quantized: bool) *const fn (*const Pool.Job, usize) void {
    return struct {
        fn run(j: *const Pool.Job, tile: usize) void {
            const n = j.out.len / j.stride;
            const k = j.vectors.len / n;
            for (tile * 8..tile * 8 + 8) |r| {
                var sums: [batch]V = undefined;
                @memset(sums[0..n], @splat(0));
                for (0..k / 256) |g| {
                    const index = r * (k / 256) + g;
                    const scale: V = if (quantized) @splat(le(j.scales[index])) else undefined;
                    const offset: V = if (quantized) @splat(le(j.offsets[index])) else undefined;
                    for (0..8) |z| {
                        var w: [2]V = undefined;
                        if (quantized) {
                            const codes: @Vector(16, u8) = j.data[index * 128 + z * 16 ..][0..16].*;
                            const lo = codes & @as(@Vector(16, u8), @splat(15));
                            const unpacked: [2]@Vector(16, u8) = @bitCast(std.simd.interlace(.{ lo, codes >> @splat(4) }));
                            inline for (0..2) |u| w[u] = round((@as(V, @floatFromInt(unpacked[u])) + offset) * scale);
                        } else {
                            const data: [*]const u16 = @ptrCast(@alignCast(j.data.ptr));
                            inline for (0..2) |u| w[u] = wide(data[index * 256 + z * 32 + u * 16 ..][0..16].*);
                        }
                        for (sums[0..n], 0..) |*s, b| {
                            const off = b * k + g * 256 + z * 32;
                            s.* = @mulAdd(V, w[0], j.vectors[off..][0..16].*, s.*);
                            s.* = @mulAdd(V, w[1], j.vectors[off + 16 ..][0..16].*, s.*);
                        }
                    }
                }
                for (sums[0..n], 0..) |sum, b| j.out[b * j.stride + r] = @reduce(.Add, sum);
            }
        }
    }.run;
}

fn linear(e: *E, meta: anytype, weights: anytype, x: anytype, y: anytype, n: usize) void {
    const int4 = @TypeOf(meta) != @TypeOf(null);
    const k = flat(x[0..1]).len;
    const rows = flat(y[0..1]).len;
    const input = flat(x[0..n]);
    for (0..input.len / 16) |i| {
        const v = input[i * 16 ..][0..16];
        v.* = round(v.*);
    }
    const data = std.mem.asBytes(weights);
    std.debug.assert(data.len == if (int4) k * rows / 2 else k * rows * 2);
    e.pool.run(.{
        .vectors = input,
        .data = data,
        .out = flat(y[0..n]),
        .stride = rows,
        .count = rows / 8,
        .scales = if (int4) &meta.scale else &.{},
        .offsets = if (int4) &meta.offset else &.{},
        .kernel = multiply(int4),
    });
}

fn norm(x: []f32, w: []const u16) void {
    A.norm(x, null, 1e-5, 1);
    for (x, w) |*v, b| v.* *= A.fromBf(le(b));
}

fn keys(d: *Draft, e: *E, layer: usize, x: []E.State, n: usize, at: usize) void {
    const m = &d.raw.metadata[layer];
    const c = &d.raw.codes[layer];
    linear(e, &m.k, &c.k, x, d.key_buf, n);
    linear(e, &m.v, &c.v, x, d.values, n);
    for (0..n) |b| {
        const rope = A.Rope.init(at + b);
        for (0..8) |i| {
            const k = d.key_buf[b][i * 128 ..][0..128];
            norm(k, &d.raw.layers[layer].k_norm);
            rope.apply(k);
        }
    }
}

pub fn record(d: *Draft, e: *E, n: usize) void {
    std.debug.assert(e.pos == d.count + n);
    var off: usize = 0;
    while (off < n) : (off += batch) {
        const len = @min(n - off, batch);
        e.pool.use(tune.phase(len).workers);
        linear(e, &d.raw.fc, &d.raw.fc_codes, e.features[off..], e.temp, len);
        for (e.temp[0..len]) |*x| norm(x, &d.raw.hidden_norm);
        for (0..5) |l| d.keysForContext(e, l, len);
        d.count += len;
    }
}

fn keysForContext(d: *Draft, e: *E, l: usize, n: usize) void {
    d.keys(e, l, e.temp, n, d.count);
    for (0..n) |b| d.history[l * L.window + (d.count + b) % L.window] = .{ .k = d.key_buf[b], .v = d.values[b] };
}

fn convolve(d: *Draft, conv: *const Conv, x: []E.State, side: usize) void {
    var n = x.len;
    while (n > 0) {
        n -= 1;
        const w = &d.kernel[n][side];
        const base = &conv.base[side];
        for (&x[n], 0..) |*v, i| {
            v.* *= A.fromBf(le(base[0][i])) + w[0][i / 16];
            if (n != 0) v.* += x[n - 1][i] * (A.fromBf(le(base[1][i])) + w[1][i / 16]);
        }
    }
}

fn prepare(d: *Draft, e: *E, conv: *const Conv, n: usize) void {
    for (0..n) |b| {
        e.temp[b] = e.x[b];
        norm(&e.temp[b], &conv.norm);
    }
    linear(e, null, &conv.projection, e.temp, d.kernel, n);
    d.convolve(conv, e.temp[0..n], 0);
}

fn finish(d: *Draft, e: *E, conv: *const Conv, n: usize) void {
    d.convolve(conv, e.temp[0..n], 1);
    for (flat(e.x[0..n]), flat(e.temp[0..n])) |*x, v| x.* += v;
}

fn attention(d: *Draft, e: *E, l: usize, n: usize) void {
    const m = &d.raw.metadata[l];
    const c = &d.raw.codes[l];
    const layer = &d.raw.layers[l];
    d.prepare(e, &layer.attn, n);
    linear(e, &m.q, &c.q, e.temp, e.q, n);
    d.keys(e, l, e.temp, n, d.count);
    for (0..n) |b| {
        const rope = A.Rope.init(d.count + b);
        const query = &e.q[b];
        for (0..32) |i| {
            const head = query[i * 128 ..][0..128];
            norm(head, &layer.q_norm);
            rope.apply(head);
        }
        var state: A.Attention = .{};
        for (d.count + b + 1 -| L.window..d.count) |i| state.add(query, &d.history[l * L.window + i % L.window]);
        for (0..n) |i| state.add(query, &Pair{ .k = d.key_buf[i], .v = d.values[i] });
        for (query, &state.result, 0..) |*v, val, i| v.* = val / state.mass[i / 128];
    }
    linear(e, &m.o, &c.o, e.q, e.temp, n);
    d.finish(e, &layer.attn, n);
}

// The assistant reranks its 16 raw head candidates using its transition
// correction. Its draws share the target's position and token keys.
fn select(d: *Draft, sampler: Sampler, position: usize, top: []const Sampler.Entry, hidden: *const [rank]f32, prev: u32) u32 {
    var candidates: [16]Sampler.Entry = undefined;
    for (&candidates, top) |*e, v| {
        e.* = v;
        for (hidden, &d.raw.previous[prev], &d.raw.successor[v.id]) |x, a, b| e.raw += x * A.fromBf(le(a)) * A.fromBf(le(b));
    }
    std.mem.sortUnstable(Sampler.Entry, &candidates, {}, Sampler.Entry.better);
    return sampler.pick(position, &candidates).id;
}

pub fn propose(d: *Draft, e: *E, ids: []u32, emitted: usize) !void {
    const n = ids.len;
    std.debug.assert(n >= 2 and n <= 16 and d.count == e.pos);
    e.pool.use(tune.phase(n).workers);
    try e.weights.embed(ids[0], &e.x[0]);
    try e.weights.embed(201818, &e.x[1]);
    for (e.x[2..n]) |*x| x.* = e.x[1];
    for (0..5) |l| {
        const m = &d.raw.metadata[l];
        const c = &d.raw.codes[l];
        d.attention(e, l, n);
        const conv = &d.raw.layers[l].mlp;
        d.prepare(e, conv, n);
        linear(e, &m.gate, &c.gate, e.temp, e.swish, n);
        linear(e, &m.up, &c.up, e.temp, e.up, n);
        Pool.swiglu(flat(e.swish[0..n]), flat(e.up[0..n]));
        linear(e, &m.down, &c.down, e.swish, e.temp, n);
        d.finish(e, conv, n);
    }
    try e.weights.start(L.last + 1, true);
    defer e.weights.stop();
    for (e.x[1..n], 0..) |*x, b| {
        norm(x, &d.raw.norm);
        e.inputs[b].quantize(x);
    }
    linear(e, null, &d.raw.projection, e.x[1..], d.projected, n - 1);
    try e.vocabulary(n - 1, 16);
    for (1..n) |i| ids[i] = d.select(e.sampler, emitted + i - 1, e.row(i - 1), &d.projected[i - 1], ids[i - 1]);
}
