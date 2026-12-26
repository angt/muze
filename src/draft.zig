// Optional DFlash-2. Only committed target states enter the draft cache.
// All speculative tokens, including the first mismatch, are scored by Muse.
const std = @import("std");
const Io = std.Io;
const q4 = @import("q4.zig");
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
const Shared = extern struct {
    projection: [rank]B,
    previous: [L.vocab][rank]u16,
    successor: [L.vocab][rank]u16,
    hidden_norm: B,
    layers: [5]Layer,
    norm: B,
};
const Raw = extern struct {
    shared: Shared,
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

// Q2 matrices use the same lane order and native FP16 pairs as Muse.
// Split the five feature projections so no input exceeds q4.max_k.
fn Matrix(comptime rows: usize, comptime k: usize) type {
    return [rows / 16 * (k / 256)]q4.Stripe;
}
const Projections = extern struct {
    k: Matrix(kv, h),
    v: Matrix(kv, h),
    q: Matrix(q, h),
    o: Matrix(h, q),
    gate: Matrix(f, h),
    up: Matrix(f, h),
    down: Matrix(h, f),
};
const magic = blk: {
    var tag: [64]u8 = @splat(0);
    tag[0..8].* = if (@import("builtin").cpu.arch.endian() == .little) "DF2Q2LE1".* else "DF2Q2BE1".*;
    break :blk tag;
};
const Packed = extern struct {
    tag: [magic.len]u8,
    shared: Shared,
    fc: [5]Matrix(h, h),
    layers: [5]Projections,
};
comptime {
    if (@offsetOf(Packed, "fc") % 64 != 0 or @offsetOf(Packed, "layers") % 64 != 0)
        @compileError("unaligned DFlash-2 stripes");
    if (@sizeOf(Packed) != @sizeOf(Raw) + magic.len) @compileError("bad DFlash-2 packing");
}

fn writeMatrix(io: Io, out: Io.File, meta: anytype, codes: []const u8, k: usize, parts: usize) !void {
    const groups_per_slice = k / 256;
    const rows = codes.len / (parts * k / 2);
    const src = std.mem.bytesAsSlice(q4.Code, codes);
    var buf: [f / 256]q4.Stripe = undefined;
    const stripe = buf[0..groups_per_slice];
    for (0..parts) |part| {
        for (0..rows / 16) |tile| {
            for (0..16) |lane| {
                const offset = ((tile * 16 + lane) * parts + part) * groups_per_slice;
                for (stripe, offset..) |*dst, i| {
                    dst.put(lane, &q4.pack(&src[i]), .{ .scale = le(meta.scale[i]), .offset = le(meta.offset[i]) });
                }
            }
            try out.writeStreamingAll(io, std.mem.sliceAsBytes(stripe));
        }
    }
}

pub fn pack(io: Io, src: Io.File, path: []const u8) !void {
    if (try src.length(io) != size) return error.WrongAssistant;
    var map = try Io.File.MemoryMap.create(io, src, .{ .len = size, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(map.memory[0..header_len], &digest, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), "1fe22903806e7fcf9ebcd0921cfc80468d75803ec82501a19d1c3dada8d90d2f")) return error.WrongAssistant;
    const raw: *const Raw = @ptrCast(@alignCast(map.memory.ptr + header_len));
    try writePack(io, raw, path);
}

fn writePack(io: Io, raw: *const Raw, path: []const u8) !void {
    var tmp = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer tmp.deinit(io);
    const out = tmp.file;
    try out.writeStreamingAll(io, &magic);
    try out.writeStreamingAll(io, std.mem.asBytes(&raw.shared));
    try writeMatrix(io, out, &raw.fc, &raw.fc_codes, h, 5);
    for (&raw.metadata, &raw.codes) |*meta, *codes| {
        inline for (@typeInfo(Projections).@"struct".field_names) |field| {
            const k = comptime if (std.mem.eql(u8, field, "down")) f else if (std.mem.eql(u8, field, "o")) q else h;
            try writeMatrix(io, out, &@field(meta, field), &@field(codes, field), k, 1);
        }
    }
    if (try out.length(io) != @sizeOf(Packed)) return error.WrongAssistant;
    try out.sync(io);
    try tmp.replace(io);
}

const KV = [kv]f32;
const Pair = struct { k: KV, v: KV };
const Dynamic = [2][2][groups]f32;
map: Io.File.MemoryMap,
data: *const Packed,
history: []Pair = &.{},
key_buf: []KV,
values: []KV,
kernel: []Dynamic,
projected: [][rank]f32,
count: usize = 0,

pub fn init(a: std.mem.Allocator, io: Io, file: Io.File) !Draft {
    if (try file.length(io) != @sizeOf(Packed)) return error.WrongAssistant;
    var map = try Io.File.MemoryMap.create(io, file, .{ .len = @sizeOf(Packed), .protection = .{ .read = true, .write = false }, .populate = false });
    errdefer map.destroy(io);
    const data: *const Packed = @ptrCast(@alignCast(map.memory.ptr));
    if (!std.mem.eql(u8, &data.tag, &magic)) return error.WrongAssistant;
    return .{
        .map = map,
        .data = data,
        .key_buf = try a.alloc(KV, batch),
        .values = try a.alloc(KV, batch),
        .kernel = try a.alloc(Dynamic, 16),
        .projected = try a.alloc([rank]f32, 16),
    };
}

// The two transition tables between these ranges use only a few rows per draw.
pub fn dense(d: *const Draft) [2][]const u8 {
    if (d.map.section == null) return @splat(&.{});
    const start = @offsetOf(Packed, "shared") + @offsetOf(Shared, "previous");
    const end = @offsetOf(Packed, "shared") + @offsetOf(Shared, "hidden_norm");
    return .{ d.map.memory[0..start], d.map.memory[std.mem.alignBackward(usize, end, std.heap.pageSize())..] };
}

pub fn reset(d: *Draft, a: std.mem.Allocator, capacity: usize) !usize {
    d.count = 0;
    d.history = try a.alloc(Pair, 5 * @min(capacity, L.window));
    return @sizeOf(Packed) + std.mem.sliceAsBytes(d.history).len;
}

const V = @Vector(16, f32);
// BF16 tensors keep the checkpoint byte order.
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

// The dynamic convolutions and transition projection stay in BF16.
fn multiply(j: *const Pool.Job, tile: usize) void {
    const n = j.out.len / j.stride;
    const data = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(j.data)));
    for (tile * 8..tile * 8 + 8) |r| {
        var sums: [16]V = undefined;
        @memset(sums[0..n], @splat(0));
        for (0..h / 16) |i| {
            const w = wide(data[r * h + i * 16 ..][0..16].*);
            for (sums[0..n], 0..) |*s, b| {
                s.* = @mulAdd(V, w, j.vectors[b * h + i * 16 ..][0..16].*, s.*);
            }
        }
        for (sums[0..n], 0..) |sum, b| j.out[b * j.stride + r] = @reduce(.Add, sum);
    }
}

fn linear(e: *E, weights: []const B, x: []E.State, y: anytype, n: usize) void {
    const input = flat(x[0..n]);
    for (0..input.len / 16) |i| {
        const v = input[i * 16 ..][0..16];
        v.* = round(v.*);
    }
    e.pool.run(.{
        .vectors = input,
        .data = std.mem.sliceAsBytes(weights),
        .out = flat(y[0..n]),
        .stride = weights.len,
        .count = weights.len / 8,
        .kernel = multiply,
    });
}

fn quantize(e: *E, x: anytype, n: usize) void {
    for (e.block.inputs[0..n], x[0..n]) |*input, *row| input.quantize(row);
    e.lap(.quant);
}

fn job(e: *E, comptime kind: L.Kind, matrix: anytype, y: anytype, n: usize) Pool.Job {
    const k = comptime L.shape(kind).k;
    const data = std.mem.asBytes(matrix);
    const rows = data.len / (k / 256 * 132);
    std.debug.assert(flat(y[0..1]).len == rows);
    const s: L.Section = .{ .kind = kind, .start = 0, .k = k, .n = rows, .len = data.len };
    return E.projection(k, s, data, e.block.inputs[0..n], flat(y[0..n]), true, 16);
}

fn norm(x: []f32, w: []const u16) void {
    A.norm(x, null, 1e-5, 1);
    for (x, w) |*v, b| v.* *= A.fromBf(le(b));
}

fn keys(d: *Draft, e: *E, l: usize, rope: []const A.Rope, query: bool) void {
    const n = rope.len;
    const c = &d.data.layers[l];
    const jobs = [_]Pool.Job{
        job(e, .key, &c.k, d.key_buf, n),
        job(e, .value, &c.v, d.values, n),
        job(e, .query, &c.q, e.block.q, n),
    };
    e.pool.runMany(jobs[0..if (query) @as(usize, 3) else 2]);
    e.lap(.qkv);
    for (rope, 0..) |*r, b| {
        for (0..8) |i| {
            const k = d.key_buf[b][i * 128 ..][0..128];
            norm(k, &d.data.shared.layers[l].k_norm);
            r.apply(k);
        }
    }
}

pub fn record(d: *Draft, e: *E, n: usize) void {
    std.debug.assert(e.pos == d.count + n);
    const window = d.history.len / 5;
    var off: usize = 0;
    while (off < n) : (off += batch) {
        const len = @min(n - off, batch);
        e.use(len);
        for (&d.data.fc, 0..) |*matrix, i| {
            for (e.block.inputs[0..len], e.features[off..][0..len]) |*input, *feature| input.quantize(&feature[i]);
            e.lap(.quant);
            e.pool.run(job(e, .query, matrix, if (i == 0) e.block.temp else e.block.x, len));
            if (i != 0) {
                for (flat(e.block.temp[0..len]), flat(e.block.x[0..len])) |*sum, value| sum.* += value;
            }
            e.lap(.features);
        }
        for (e.block.temp[0..len]) |*x| norm(x, &d.data.shared.hidden_norm);
        e.lap(.norm);
        quantize(e, e.block.temp, len);
        for (0..5) |l| {
            d.keys(e, l, e.block.rope[off..][0..len], false);
            for (0..len) |b| d.history[l * window + (d.count + b) % window] = .{ .k = d.key_buf[b], .v = d.values[b] };
            e.lap(.local);
        }
        d.count += len;
    }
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
        e.block.temp[b] = e.block.x[b];
        norm(&e.block.temp[b], &conv.norm);
    }
    e.lap(.norm);
    linear(e, &conv.projection, e.block.temp, d.kernel, n);
    e.lap(.conv_proj);
    d.convolve(conv, e.block.temp[0..n], 0);
    e.lap(.conv);
}

fn finish(d: *Draft, e: *E, conv: *const Conv, n: usize) void {
    d.convolve(conv, e.block.temp[0..n], 1);
    for (flat(e.block.x[0..n]), flat(e.block.temp[0..n])) |*x, v| x.* += v;
    e.lap(.conv);
}

const Query = struct {
    d: *Draft,
    e: *E,
    l: usize,
    n: usize,

    fn run(t: Query, b: usize) void {
        const d = t.d;
        const window = d.history.len / 5;
        const query = &t.e.block.q[b];
        for (0..32) |i| {
            const head = query[i * 128 ..][0..128];
            norm(head, &d.data.shared.layers[t.l].q_norm);
            t.e.block.rope[b].apply(head);
        }
        var state: A.Attention = .{};
        for (d.count + b + 1 -| window..d.count) |i| state.add(query, &d.history[t.l * window + i % window]);
        for (0..t.n) |i| state.add(query, &Pair{ .k = d.key_buf[i], .v = d.values[i] });
        for (query, &state.result, 0..) |*v, val, i| v.* = val / state.mass[i / 128];
    }
};

fn attention(d: *Draft, e: *E, l: usize, n: usize) void {
    const layer = &d.data.shared.layers[l];
    d.prepare(e, &layer.attn, n);
    quantize(e, e.block.temp, n);
    d.keys(e, l, e.block.rope[0..n], true);
    Pool.tokens(&e.pool, n, Query{ .d = d, .e = e, .l = l, .n = n }, Query.run);
    e.lap(.local);
    quantize(e, e.block.q, n);
    e.pool.run(job(e, .output, &d.data.layers[l].o, e.block.temp, n));
    e.lap(.out);
    d.finish(e, &layer.attn, n);
}

// The assistant reranks its 16 raw head candidates using its transition
// correction. Its draws share the target's position and token keys.
fn select(d: *Draft, sampler: Sampler, position: usize, top: []const Sampler.Entry, hidden: *const [rank]f32, prev: u32) u32 {
    var candidates: [16]Sampler.Entry = undefined;
    for (&candidates, top) |*e, v| {
        e.* = v;
        for (hidden, &d.data.shared.previous[prev], &d.data.shared.successor[v.id]) |x, a, b| e.raw += x * A.fromBf(le(a)) * A.fromBf(le(b));
    }
    if (sampler.seed == null) return std.sort.min(Sampler.Entry, &candidates, {}, Sampler.Entry.better).?.id;
    std.mem.sortUnstable(Sampler.Entry, &candidates, {}, Sampler.Entry.better);
    return sampler.propose(position, &candidates).id;
}

pub fn propose(d: *Draft, e: *E, ids: []u32, emitted: usize) !void {
    const n = ids.len;
    std.debug.assert(n >= 2 and n <= 16 and d.count == e.pos);
    e.use(n);
    try e.weights.embed(ids[0], &e.block.x[0]);
    try e.weights.embed(201818, &e.block.x[1]);
    for (e.block.x[2..n]) |*x| x.* = e.block.x[1];
    for (e.block.rope[0..n], d.count..) |*r, position| r.* = A.Rope.init(position);
    e.lap(.embed);
    for (0..5) |l| {
        const c = &d.data.layers[l];
        d.attention(e, l, n);
        const conv = &d.data.shared.layers[l].mlp;
        d.prepare(e, conv, n);
        quantize(e, e.block.temp, n);
        var gate = job(e, .swish, &c.gate, e.block.swish, n);
        const up = job(e, .up, &c.up, e.block.up, n);
        gate.up = &up;
        e.pool.run(gate);
        e.lap(.ffn);
        quantize(e, e.block.swish, n);
        e.pool.run(job(e, .down, &c.down, e.block.temp, n));
        e.lap(.down);
        d.finish(e, conv, n);
    }
    try e.weights.start(L.last + 1, true);
    defer e.weights.stop();
    e.lap(.setup);
    for (e.block.x[1..n], 0..) |*x, b| {
        norm(x, &d.data.shared.norm);
        e.block.inputs[b].quantize(x);
    }
    e.lap(.norm);
    linear(e, &d.data.shared.projection, e.block.x[1..], d.projected, n - 1);
    e.lap(.transition);
    try e.vocabulary(n - 1, 16);
    for (1..n) |i| {
        const top = try e.takeRow(n - 1, i - 1);
        ids[i] = d.select(e.sampler, emitted + i - 1, top.items[0..16], &d.projected[i - 1], ids[i - 1]);
    }
    e.lap(.rerank);
}

test "DFlash stripes retain every nibble and FP16 pair across five feature slices" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "fc", .{ .read = true });
    defer file.close(io);
    const rows = 32;
    const k = 512;
    const slices = 5;
    var meta: Weight(true, rows, slices * k) = undefined;
    var codes: Weight(false, rows, slices * k) = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    rng.random().bytes(&codes);
    for (&meta.scale, &meta.offset, 0..) |*scale, *offset, i| {
        scale.* = le(@as(f16, @floatFromInt(i + 1)));
        offset.* = le(-@as(f16, @floatFromInt(i % 37)));
    }
    try writeMatrix(io, file, &meta, &codes, k, slices);
    var result: [slices]Matrix(rows, k) = undefined;
    try L.readAt(io, file, 0, std.mem.asBytes(&result));
    for (&result, 0..) |*matrix, part| {
        for (0..rows) |row| {
            for (0..k / 256) |g| {
                const i = (row * slices + part) * (k / 256) + g;
                var code: q4.Code = undefined;
                var param: q4.Param = undefined;
                matrix[row / 16 * (k / 256) + g].get(row % 16, &code, &param);
                try std.testing.expectEqual(le(meta.scale[i]), param.scale);
                try std.testing.expectEqual(le(meta.offset[i]), param.offset);
                for (0..256) |j| {
                    const value = codes[i * 128 + j / 2] >> @intCast(j % 2 * 4);
                    const got = code[j % 128] >> @intCast(j / 128 * 4);
                    if (value & 15 != got & 15) return error.WrongNibble;
                }
            }
        }
    }
}
