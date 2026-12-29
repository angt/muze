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
const Tree = @import("tree.zig");
const Draft = @This();
const h = L.h;
const f = L.f;
const q = L.q;
const kv_heads = 8;
const kv = kv_heads * L.d;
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

pub const KV = [kv]f32;
const Pair = struct {
    k: [L.d]f32,
    v: [L.d]f32,

    fn from(k: *const KV, v: *const KV, head: usize) Pair {
        const off = head * L.d;
        return .{ .k = k[off..][0..L.d].*, .v = v[off..][0..L.d].* };
    }
};

// One contiguous ring per KV head. A query group streams only its own ring.
pub const History = struct {
    items: []Pair,

    pub fn init(a: std.mem.Allocator, slots: usize) !History {
        return .{ .items = try a.alloc(Pair, kv_heads * slots) };
    }

    pub fn put(r: History, pos: usize, k: *const KV, v: *const KV) void {
        const window = r.items.len / kv_heads;
        const slot = pos % window;
        for (0..kv_heads) |i| r.items[i * window + slot] = Pair.from(k, v, i);
    }
};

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
    const slots: usize = @min(capacity, L.window);
    d.history = (try History.init(a, 5 * slots)).items;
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
    // A runtime-sized accumulator array spills at wider draft widths.
    // Keep the 16-lane reduction order within each token.
    const n = j.out.len / j.stride;
    const block = if (q4.wide) 8 else 4;
    var first: usize = 0;
    while (n - first >= 8) : (first += block) multiplyRows(j, tile, first, block);
    switch (n - first) {
        0 => {},
        inline 1...7 => |len| multiplyRows(j, tile, first, len),
        else => unreachable,
    }
}

fn multiplyRows(j: *const Pool.Job, tile: usize, first: usize, comptime n: usize) void {
    const data = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(j.data)));
    for (tile * 8..tile * 8 + 8) |r| {
        var sums: [n]V = @splat(@splat(0));
        for (0..h / 16) |i| {
            const w = wide(data[r * h + i * 16 ..][0..16].*);
            inline for (&sums, 0..) |*s, b| {
                s.* = @mulAdd(V, w, j.vectors[(first + b) * h + i * 16 ..][0..16].*, s.*);
            }
        }
        inline for (sums, 0..) |sum, b| j.out[(first + b) * j.stride + r] = @reduce(.Add, sum);
    }
}

const linear_lanes = std.simd.suggestVectorLength(f32) orelse 1;
const linear_tile = if (linear_lanes >= 16) 4 else 2;
const linear_step = if (linear_lanes <= 4) 512 else 256;

// Reuse a strip of inputs across all eight output rows. Each 16-lane
// accumulator needs four NEON registers but only one AVX-512 register.
fn tiled(j: *const Pool.Job, tile: usize) void {
    comptime std.debug.assert(h % linear_step == 0);
    const n = j.out.len / j.stride;
    const data = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(j.data)));
    const block = data[tile * 8 * h ..][0 .. 8 * h];
    var sums: [8][16]V = @splat(@splat(@splat(0)));
    for (0..h / linear_step) |g| {
        for (0..8 / linear_tile) |p| {
            const row = p * linear_tile;
            const weights = block[row * h ..];
            const panel = sums[row..][0..linear_tile];
            var b: usize = 0;
            while (b + linear_tile <= n) : (b += linear_tile)
                accumulate(linear_tile, weights, j.vectors, panel, g, b);
            switch (n - b) {
                inline 1...linear_tile - 1 => |tail| accumulate(tail, weights, j.vectors, panel, g, b),
                else => {},
            }
        }
    }
    for (&sums, 0..) |*row, r| {
        for (row[0..n], 0..) |sum, b| j.out[b * j.stride + tile * 8 + r] = @reduce(.Add, sum);
    }
}

// Continue the same per-lane FMA chain across strips. Only the final
// horizontal sum may combine lanes.
inline fn accumulate(comptime cols: usize, weights: []const u16, x: []const f32, sums: *[linear_tile][16]V, group: usize, first: usize) void {
    var acc: [linear_tile][cols]V = undefined;
    inline for (&acc, sums) |*a, *row| a.* = row[first..][0..cols].*;
    for (0..linear_step / 16) |i| {
        const k = group * linear_step + i * 16;
        inline for (&acc, 0..) |*a, r| {
            const w = wide(weights[r * h + k ..][0..16].*);
            inline for (a, first..) |*sum, b| {
                const off = b * h + k;
                sum.* = @mulAdd(V, w, x[off..][0..16].*, sum.*);
            }
        }
    }
    inline for (acc, sums) |a, *row| row[first..][0..cols].* = a;
}

fn useTile(comptime config: type, rows: usize, n: usize) bool {
    if (!@hasDecl(config, "draft_tiles")) return false;
    const mask = switch (rows) {
        1664 => config.draft_tiles[0],
        256 => config.draft_tiles[1],
        else => return false,
    };
    return n <= 16 and mask & (@as(u32, 1) << @intCast(n)) != 0;
}

pub fn linear(pool: *Pool, weights: []const B, x: []E.State, y: anytype, n: usize) void {
    linearWith(pool, weights, x, y, n, useTile(@import("tune"), weights.len, n));
}

pub fn linearWith(pool: *Pool, weights: []const B, x: []E.State, y: anytype, n: usize, use_tile: bool) void {
    const input = flat(x[0..n]);
    for (0..input.len / 16) |i| {
        const v = input[i * 16 ..][0..16];
        v.* = round(v.*);
    }
    pool.run(.{
        .vectors = input,
        .data = std.mem.sliceAsBytes(weights),
        .out = flat(y[0..n]),
        .stride = weights.len,
        .count = weights.len / 8,
        .kernel = if (use_tile) tiled else multiply,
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
        for (0..kv_heads) |i| {
            const k = d.key_buf[b][i * L.d ..][0..L.d];
            norm(k, &d.data.shared.layers[l].k_norm);
            r.apply(k);
        }
    }
}

fn layerHistory(d: *Draft, l: usize) History {
    const n = d.history.len / 5;
    return .{ .items = d.history[l * n ..][0..n] };
}

// The first draft query includes itself in the sliding window.
// Advance the absolute position even for a fully expired prompt block.
fn expired(pos: usize, n: usize, prompt: usize) usize {
    return @min(n, (prompt -| (L.window - 1)) -| pos);
}

pub fn recordPrompt(d: *Draft, e: *E, n: usize, prompt: usize) void {
    d.recordFrom(e, n, expired(d.count, n, prompt));
}

pub fn record(d: *Draft, e: *E, n: usize) void {
    d.recordFrom(e, n, 0);
}

fn recordFrom(d: *Draft, e: *E, n: usize, skip: usize) void {
    std.debug.assert(e.pos == d.count + n);
    d.count += skip;
    var off = skip;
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
            const history = d.layerHistory(l);
            for (0..len) |b| history.put(d.count + b, &d.key_buf[b], &d.values[b]);
            e.lap(.local);
        }
        d.count += len;
    }
}

// Each dynamic coefficient covers 16 channels. Reuse the BF16 taps for
// two rows. Descend so an in-place write never clobbers the previous row.
fn convolve(comptime side: usize, base: *const [2][2]B, kernel: []const Dynamic, input: []const E.State, out: []E.State) void {
    var end = input.len;
    while (end != 0) : (end -|= 2) {
        for (0..groups) |g| {
            const i = g * 16;
            const a = wide(base[side][0][i..][0..16].*);
            const b = wide(base[side][1][i..][0..16].*);
            var current: V = input[end - 1][i..][0..16].*;
            inline for (0..2) |r| {
                if (end > r) {
                    const n = end - 1 - r;
                    const w = &kernel[n][side];
                    var y = current * (a + @as(V, @splat(w[0][g])));
                    if (n != 0) {
                        current = input[n - 1][i..][0..16].*;
                        y += current * (b + @as(V, @splat(w[1][g])));
                    }
                    const dst = out[n][i..][0..16];
                    if (side == 1) y = @as(V, dst.*) + y;
                    dst.* = y;
                }
            }
        }
    }
}

fn prepare(d: *Draft, e: *E, conv: *const Conv, n: usize) void {
    for (0..n) |b| {
        e.block.temp[b] = e.block.x[b];
        norm(&e.block.temp[b], &conv.norm);
    }
    e.lap(.norm);
    linear(&e.pool, &conv.projection, e.block.temp, d.kernel, n);
    e.lap(.conv_proj);
    const temp = e.block.temp[0..n];
    convolve(0, &conv.base, d.kernel, temp, temp);
    e.lap(.conv);
}

fn finish(d: *Draft, e: *E, conv: *const Conv, n: usize) void {
    convolve(1, &conv.base, d.kernel, e.block.temp[0..n], e.block.x[0..n]);
    e.lap(.conv);
}

pub const Sweep = struct {
    q: []A.Query,
    rope: []const A.Rope,
    weights: *const [L.d]u16,
    history: History,
    pos: usize,
    keys: []const KV,
    values: []const KV,

    pub fn run(t: *const Sweep, pool: *Pool) void {
        // Small widths still have eight independent head groups per token.
        const parallel = t.q.len >= 8 or t.pos + t.q.len >= 32;
        Pool.tokens(if (parallel) pool else null, t.q.len * kv_heads, t, group);
    }

    fn group(t: *const Sweep, index: usize) void {
        const b = index / kv_heads;
        const g = index % kv_heads;
        const width = q / kv_heads;
        const query = t.q[b][g * width ..][0..width];
        for (0..width / L.d) |i| {
            const head = query[i * L.d ..][0..L.d];
            norm(head, t.weights);
            t.rope[b].apply(head);
        }

        // History is windowed. Every token sees the entire current draft block.
        var state: A.Heads(width / L.d) = .{};
        const window = t.history.items.len / kv_heads;
        const ring = t.history.items[g * window ..][0..window];
        const start = t.pos + b + 1 -| window;
        var slot = start % window;
        for (start..t.pos) |_| {
            state.add(query, &ring[slot]);
            slot += 1;
            if (slot == window) slot = 0;
        }
        for (t.keys, t.values) |*k, *v| state.add(query, &Pair.from(k, v, g));
        for (query, &state.result, 0..) |*v, val, i| v.* = val / state.mass[i / L.d];
    }
};

fn attention(d: *Draft, e: *E, l: usize, n: usize) void {
    const layer = &d.data.shared.layers[l];
    d.prepare(e, &layer.attn, n);
    quantize(e, e.block.temp, n);
    d.keys(e, l, e.block.rope[0..n], true);
    const sweep: Sweep = .{
        .q = e.block.q[0..n],
        .rope = e.block.rope[0..n],
        .weights = &layer.q_norm,
        .history = d.layerHistory(l),
        .pos = d.count,
        .keys = d.key_buf[0..n],
        .values = d.values[0..n],
    };
    sweep.run(&e.pool);
    e.lap(.local);
    quantize(e, e.block.q, n);
    e.pool.run(job(e, .output, &d.data.layers[l].o, e.block.temp, n));
    e.lap(.out);
    d.finish(e, &layer.attn, n);
}

// The assistant reranks its 16 raw head candidates using its transition
// correction. Its draws share the target's position and token keys.
fn rerank(d: *Draft, top: []const Sampler.Entry, hidden: *const [rank]f32, prev: u32) [16]Sampler.Entry {
    var candidates: [16]Sampler.Entry = undefined;
    for (&candidates, top) |*e, v| {
        e.* = v;
        for (hidden, &d.data.shared.previous[prev], &d.data.shared.successor[v.id]) |x, a, b| e.raw += x * A.fromBf(le(a)) * A.fromBf(le(b));
    }
    return candidates;
}

fn select(sampler: Sampler, position: usize, row: [16]Sampler.Entry) u32 {
    var candidates = row;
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
    linear(&e.pool, &d.data.shared.projection, e.block.x[1..], d.projected, n - 1);
    e.lap(.transition);
    try e.vocabulary(n - 1, 16);
    if (n >= 3 and e.cache.isResident(e.pos + n)) {
        // Several parents may share the same next depth. Merge each head
        // shortlist at most once and only when a path actually needs it.
        var lists: [15]?*const [16]Sampler.Entry = @splat(null);
        var b: Tree.Builder = .{};
        for (1..n) |i| {
            const depth = b.tree.depth(i - 1);
            if (lists[depth] == null) lists[depth] = (try e.takeRow(n - 1, depth)).items[0..16];
            const row = d.rerank(lists[depth].?, &d.projected[depth], ids[i - 1]);
            ids[i] = b.append(i, e.sampler, emitted + depth, row);
        }
        if (b.branched) e.cache.tree = b.tree;
    } else for (1..n) |i| {
        const top = try e.takeRow(n - 1, i - 1);
        const row = d.rerank(top.items[0..16], &d.projected[i - 1], ids[i - 1]);
        ids[i] = select(e.sampler, emitted + i - 1, row);
    }
    e.lap(.rerank);
}

test "each draft layer has a full ring at the window boundary" {
    const a = std.heap.page_allocator;
    var d: Draft = undefined;
    for ([_]usize{ 819, 820, 1638, 1639, L.window - 1, L.window, L.window + 1 }) |cap| {
        const bytes = try d.reset(a, cap);
        defer a.free(d.history);
        const slots: usize = @min(cap, L.window);
        try std.testing.expectEqual(5 * slots * kv_heads, d.history.len);
        try std.testing.expectEqual(@sizeOf(Packed) + d.history.len * @sizeOf(Pair), bytes);
    }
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

test "grouped draft attention matches full heads before and after the ring wraps" {
    const Full = struct { k: KV, v: KV };
    const window = 23;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const history = try History.init(a, window);
    const rows = try a.alloc(Full, window * 2 + 5);
    const input = try a.alloc(A.Query, 16);
    const got = try a.alloc(A.Query, 16);
    const keys_in = try a.alloc(KV, 16);
    const values = try a.alloc(KV, 16);
    var rope: [16]A.Rope = undefined;
    var weights: [L.d]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (&weights) |*w| w.* = le(@as(u16, 0x3f00) + rng.int(u8));
    for (rows) |*row| {
        for (&row.k, &row.v) |*k, *v| {
            k.* = rng.float(f32) - 0.5;
            v.* = rng.float(f32) - 0.5;
        }
    }
    for (flat(input)) |*v| v.* = rng.float(f32) - 0.5;
    for (flat(keys_in), flat(values)) |*k, *v| {
        k.* = rng.float(f32) - 0.5;
        v.* = rng.float(f32) - 0.5;
    }

    var pool: Pool = .{ .io = std.testing.io };
    try pool.start(&.{ 65535, 65535, 65535 });
    defer pool.stop();
    var saved: usize = 0;
    for ([_]usize{ 0, 7, window, rows.len }) |pos| {
        while (saved < pos) : (saved += 1) history.put(saved, &rows[saved].k, &rows[saved].v);
        for (&rope, pos..) |*r, i| r.* = A.Rope.init(i);
        for (2..17) |n| {
            @memcpy(got[0..n], input[0..n]);
            const sweep: Sweep = .{
                .q = got[0..n],
                .rope = rope[0..n],
                .weights = &weights,
                .history = history,
                .pos = pos,
                .keys = keys_in[0..n],
                .values = values[0..n],
            };
            sweep.run(&pool);
            for (0..n) |b| {
                var query = input[b];
                for (0..32) |i| {
                    const head = query[i * L.d ..][0..L.d];
                    norm(head, &weights);
                    rope[b].apply(head);
                }
                var state: A.Attention = .{};
                for (rows[pos + b + 1 -| window..pos]) |*row| state.add(&query, row);
                for (0..n) |i| state.add(&query, &Full{ .k = keys_in[i], .v = values[i] });
                for (&query, &state.result, 0..) |*v, val, i| v.* = val / state.mass[i / L.d];
                try std.testing.expectEqualSlices(u8, std.mem.asBytes(&query), std.mem.asBytes(&got[b]));
            }
        }
    }
}

test "draft linear projections preserve ordered BF16 products at every width" {
    const a = std.testing.allocator;
    const input = try a.alloc(E.State, 16);
    defer a.free(input);
    const weights = try a.alloc(B, 16);
    defer a.free(weights);
    var rng = std.Random.DefaultPrng.init(1234);
    for (flat(input)) |*v| v.* = rng.random().float(f32) - 0.5;
    for (weights) |*w| for (w) |*v| {
        v.* = le(0x3c00 | (rng.random().int(u16) & 0x83ff));
    };
    var pool: Pool = .{ .io = std.testing.io };
    var out: [16][16]f32 = undefined;
    var want: [16][16]f32 = undefined;
    for (input, &want) |*x, *row| {
        for (row, weights) |*v, *w| {
            var sum: V = @splat(0);
            for (0..h / 16) |i| {
                const off = i * 16;
                sum = @mulAdd(V, wide(w[off..][0..16].*), round(x[off..][0..16].*), sum);
            }
            v.* = @reduce(.Add, sum);
        }
    }
    for (1..17) |n| for ([_]bool{ false, true }) |use_tile| {
        linearWith(&pool, weights, input, &out, n, use_tile);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0..n]), std.mem.sliceAsBytes(out[0..n]));
    };
}

test "BF16 selection keeps the two shapes and cross builds independent" {
    const config = struct {
        pub const draft_tiles = [2]u32{ 0x10020, 0x10 };
    };
    try std.testing.expect(!useTile(config, 1664, 4));
    try std.testing.expect(useTile(config, 256, 4));
    try std.testing.expect(useTile(config, 1664, 5));
    try std.testing.expect(useTile(config, 1664, 16));
    try std.testing.expect(!useTile(config, 256, 5));
    try std.testing.expect(!useTile(config, 8, 5));
    try std.testing.expect(!useTile(struct {}, 1664, 5));
}

test "draft convolution preserves both taps and the residual in order" {
    var base: [2][2]B = undefined;
    var kernel: [3]Dynamic = undefined;
    var src: [3]E.State = undefined;
    var residual: [3]E.State = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (&base) |*pair| {
        for (pair) |*tap| {
            for (tap) |*v| v.* = le((rng.int(u16) & 0x83ff) | 0x3c00);
        }
    }
    for (flat(&kernel)) |*v| v.* = rng.float(f32) - 0.5;
    for (flat(&src)) |*v| v.* = rng.float(f32) - 0.5;
    for (flat(&residual)) |*v| v.* = rng.float(f32) - 0.5;

    inline for (0..2) |side| {
        var got = if (side == 0) src else residual;
        var want: [3]E.State = undefined;
        for (&want, 0..) |*row, n| {
            const w = &kernel[n][side];
            for (row, 0..) |*v, i| {
                v.* = src[n][i] * (A.fromBf(le(base[side][0][i])) + w[0][i / 16]);
                if (n != 0) v.* += src[n - 1][i] * (A.fromBf(le(base[side][1][i])) + w[1][i / 16]);
                if (side == 1) v.* = residual[n][i] + v.*;
            }
        }
        convolve(side, &base, &kernel, if (side == 0) &got else &src, &got);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    }
}

test "split prompts retain exactly the slots visible to the first draft" {
    for ([_]usize{ 1, L.window - 1, L.window, L.window + 1, 2 * L.window + 81 }) |prompt| {
        for ([_]usize{ 1, 31, 128, 512 }) |step| {
            var slots: [L.window]usize = @splat(std.math.maxInt(usize));
            var pos: usize = 0;
            var written: usize = 0;
            while (pos < prompt) {
                const n = @min(step, prompt - pos);
                const skip = expired(pos, n, prompt);
                for (pos + skip..pos + n) |i| slots[i % L.window] = i;
                written += n - skip;
                pos += n;
            }
            try std.testing.expectEqual(@min(prompt, L.window - 1), written);
            for (0..16) |b| {
                const start = prompt + b + 1 -| L.window;
                for (start..prompt) |i| try std.testing.expectEqual(i, slots[i % L.window]);
            }
        }
    }
}
