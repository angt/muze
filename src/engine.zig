const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
const L = @import("layout.zig");
const Weights = @import("weights.zig");
const Cache = @import("attention.zig");
const Pool = @import("pool.zig");
const Sampler = @import("sampler.zig");
const q4 = @import("q4.zig");
const host = @import("host.zig");
const Schedule = @import("schedule.zig");
const Engine = @This();

pub const State = [L.h]f32;
pub const Ffn = [L.f]f32;
const Norms = [4]State;
pub const Feature = [5]State;

weights: Weights,
cache: Cache,
pool: Pool,
x: []State,
temp: []State,
q: []Cache.Query,
k: []Cache.KV,
v: []Cache.KV,
gate: []Cache.Query,
swish: []Ffn,
up: []Ffn,
rope: []Cache.Rope,
inputs: []q4.Input,
norms: *Norms,
partial: []Sampler.Top,
sampler: Sampler = .{ .seed = null },
dump: ?[]f32 = null,
features: []Feature,
batch: usize,
pos: usize = 0,

pub fn kvBytes(capacity: usize) usize {
    return Cache.localBytes(capacity) + Cache.globalBytes(capacity);
}

pub fn autoBudget(plan: host.Plan, capacity: usize, extra: usize) usize {
    return plan.withWeights(kvBytes(capacity) + extra, Weights.scan_bytes);
}

pub fn init(e: *Engine, a: std.mem.Allocator, io: Io, file: Io.File, head: L.Header, prompt: usize, capacity: usize, ram: usize, verify: usize, draft: bool) !void {
    const local = Cache.localBytes(capacity);
    const global = @min(ram -| local, Cache.globalBytes(capacity));
    var cache = try Cache.init(a, io, capacity, global);
    errdefer cache.deinit();
    var weights = try Weights.init(a, io, file, head.tile_rows, ram -| local -| global, draft);
    weights.stripes = head.stripes();
    errdefer weights.deinit();
    // Allocate just the workspace needed by this prompt and verifier.
    const ram_bytes = if (tune.ram != 0) tune.ram else std.process.totalSystemMemory() catch 0;
    // A mapped prompt can start streaming between batches. Reserve address
    // space for that transition, but only touch the tuned rows while hot.
    const hot = weights.cold == L.parts.len and ram_bytes >= Weights.scan_bytes;
    const batch = if (hot) L.max_prefill else promptBatch(weights.layerBytes(), draft, ram_bytes);
    const n = @min(capacity, @max(verify, @min(prompt, batch)));
    e.* = .{
        .weights = weights,
        .cache = cache,
        .pool = .{ .io = io },
        .x = try a.alloc(State, n),
        .temp = try a.alloc(State, n),
        .q = try a.alloc(Cache.Query, n),
        .gate = try a.alloc(Cache.Query, n),
        .k = try a.alloc(Cache.KV, n),
        .v = try a.alloc(Cache.KV, n),
        .up = try a.alloc(Ffn, n),
        .swish = try a.alloc(Ffn, n),
        .rope = try a.alloc(Cache.Rope, n),
        .inputs = try a.alloc(q4.Input, n),
        .norms = try a.create(Norms),
        .partial = try a.alloc(Sampler.Top, verify * tune.cores.len),
        .features = try a.alloc(Feature, if (draft) n else 0),
        .batch = if (hot) @min(tune.prefill, n) else n,
    };
    try Schedule.start(&e.pool, tune);
    e.cache.pool = &e.pool;
    // A streaming reader without a spare CPU inherits the caller's mask.
    if (tune.reader != host.any or @import("builtin").os.tag == .macos or weights.cold == L.parts.len)
        host.place(tune.cores[0], false);
}

pub fn deinit(e: *Engine) void {
    e.pool.stop();
    e.weights.deinit();
    e.cache.deinit();
}

pub fn flat(x: anytype) []f32 {
    return std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(x));
}

fn job(e: *Engine, comptime k: usize, s: L.Section, bytes: []const u8, n: usize, out: []f32) Pool.Job {
    return projection(k, s, bytes, e.inputs[0..n], out, e.weights.stripes, e.weights.packed_rows);
}

fn phaseIndex(n: usize) usize {
    return if (n == 2) 1 else if (n < tune.cutoff) 0 else 2;
}

pub fn projection(comptime k: usize, s: L.Section, bytes: []const u8, inputs: []const q4.Input, out: []f32, stripes: bool, rows: usize) Pool.Job {
    const tile = if (stripes) null else L.tileRows(s.n, rows);
    const stage = Schedule.Stage.from(s.kind);
    const n = inputs.len;
    inline for (.{ tune.decode, tune.pair, tune.prompt }, .{ tune.prefetch, if (tune.cutoff == 2) 0 else tune.prefetch, 0 }, 0..) |phase, distance, i| if (phaseIndex(n) == i) {
        const base = comptime Schedule.Kernel.configured(phase, distance);
        const profile = comptime Schedule.Profile.from(phase);
        inline for (Schedule.stages) |kind| {
            if (comptime (kind == .down and k != L.f) or (kind == .out and k != L.q) or (kind != .down and kind != .out and k != L.h)) continue;
            if (stage == kind) {
                const kernel = comptime profile.get(kind, base);
                return kernel.job(k, kind == .head, kernel.rows, kernel.workers, tile, bytes, inputs, out, s.n);
            }
        }
        unreachable;
    };
    unreachable;
}

pub fn headWorkers(n: usize) usize {
    inline for (.{ tune.decode, tune.pair, tune.prompt }, 0..) |p, i| {
        if (phaseIndex(n) == i) return comptime Schedule.Profile.from(p).get(.head, Schedule.Kernel.configured(p, 0)).workers;
    }
    unreachable;
}

fn matrix(e: *Engine, comptime k: usize, id: usize, n: usize, out: []f32) !void {
    const s = L.parts[id];
    std.debug.assert(s.k == k and out.len >= s.n * n);
    var off: usize = 0;
    while (off < s.len) {
        const bytes = try e.weights.take(id, off);
        const first = off / (k / 256 * 132);
        var task = e.job(k, s, bytes, n, out[first..]);
        task.softcap = s.kind == .head;
        if (s.kind == .up) task.gate = flat(e.swish)[first..];
        e.pool.run(task);
        e.weights.release(id);
        off += bytes.len;
    }
}

// Dispatch the mapped projections together, preserving the producer's
// section order for any tail that crosses the residency boundary.
fn projections(e: *Engine, start: usize, n: usize, outputs: []const []f32) !void {
    var jobs: [4]Pool.Job = undefined;
    const mapped = @min(outputs.len, e.weights.cold -| start);
    for (outputs[0..mapped], 0..) |out, i| {
        const id = start + i;
        jobs[i] = e.job(L.h, L.parts[id], try e.weights.take(id, 0), n, out);
    }
    const ffn = L.parts[start].kind == .swish;
    if (ffn and mapped == 2) {
        jobs[0].up = &jobs[1];
        return e.pool.run(jobs[0]);
    }
    if (mapped != 0) e.pool.runMany(jobs[0..mapped]);
    for (outputs[mapped..], start + mapped..) |out, id| try e.matrix(L.h, id, n, out);
}

fn readNorms(e: *Engine, id: usize) !void {
    const bytes = try e.weights.take(id, 0);
    defer e.weights.release(id);
    const values = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(bytes)));
    const delta: f32 = if (id == L.last) 0 else 1;
    for (flat(e.norms[0..4])[0..values.len], values) |*w, v| w.* = Cache.fromBf(v) + delta;
}

fn pre(e: *Engine, b: usize, idx: usize) void {
    const V = @Vector(16, f32);
    const r: V = @splat(Cache.factor(&e.x[b], 1e-5, 1));
    var peak: V = @splat(0);
    for (0..L.h / 16) |i| {
        const j = i * 16;
        const x: V = e.x[b][j..][0..16].*;
        const w: V = e.norms[idx][j..][0..16].*;
        const v = x * r * w;
        e.temp[b][j..][0..16].* = v;
        peak = @max(peak, @abs(v));
    }
    e.inputs[b].fromPeak(&e.temp[b], @reduce(.Max, peak));
}

fn post(e: *Engine, b: usize, idx: usize) void {
    const r = Cache.factor(&e.temp[b], 1e-8, 1);
    for (&e.x[b], &e.temp[b], &e.norms[idx]) |*x, y, w| x.* += y * r * w;
}

fn beforeAttention(e: *Engine, b: usize) void {
    e.pre(b, 0);
}

fn afterAttention(e: *Engine, b: usize) void {
    e.inputs[b].quantize(&e.q[b]);
}

fn beforeFfn(e: *Engine, b: usize) void {
    e.post(b, 1);
    e.pre(b, 2);
}

fn afterGate(e: *Engine, b: usize) void {
    e.inputs[b].quantize(&e.swish[b]);
}

fn afterFfn(e: *Engine, b: usize) void {
    e.post(b, 3);
}

// The last row can be materialized as model logits without touching
// the sampler. Generation instead ranks tiles as the head is projected.
pub const Output = union(enum) {
    none,
    rank: usize,
    logits: *[L.vocab]f32,
};

// One storage pass serves a causal batch. Time bounds within
// each attention job ensure that no token can see later prompt tokens.
pub fn forward(e: *Engine, ids: []const u32, output: Output) !void {
    const outputs = switch (output) {
        .none => 0,
        .rank => |count| count,
        .logits => 1,
    };
    var n = ids.len;
    if (n == 0 or n > e.x.len or e.pos + n > e.cache.capacity) return error.ContextExceeded;
    e.pool.use(tune.phase(n).workers);
    try e.weights.start(1, outputs != 0);
    defer e.weights.stop();
    // Independent prompt lookups can fault on different embedding pages.
    // Validate before dispatch so workers need no error channel.
    const Input = struct {
        engine: *Engine,
        ids: []const u32,

        fn prepare(input: @This(), b: usize) void {
            const engine = input.engine;
            if (engine.weights.mapping != null) engine.weights.mappedEmbed(input.ids[b], &engine.x[b]);
            Cache.norm(&engine.x[b], null, 1e-5, 1);
            engine.rope[b] = Cache.Rope.init(engine.pos + b);
        }
    };
    if (e.weights.mapping != null) {
        for (ids) |id| if (id >= L.vocab) return error.InvalidToken;
    } else for (ids, 0..) |id, b| try e.weights.embed(id, &e.x[b]);
    Pool.tokens(&e.pool, n, Input{ .engine = e, .ids = ids }, Input.prepare);
    for (0..L.layers) |l| {
        const id = L.base(l);
        try e.readNorms(id);
        Pool.tokens(&e.pool, n, e, beforeAttention);
        try e.projections(id + 1, n, &.{ flat(e.q), flat(e.k), flat(e.v), flat(e.gate) });
        try e.cache.applyBatch(l, e.pos, e.rope[0..n], e.q[0..n], e.k[0..n], e.v[0..n], e.gate[0..n]);
        // Once the last layer has saved every KV, only the requested
        // suffix needs an output projection, residual and FFN.
        if (l + 1 == L.layers and outputs < n) {
            if (outputs == 0) break;
            @memmove(e.x[0..outputs], e.x[n - outputs .. n]);
            @memmove(e.q[0..outputs], e.q[n - outputs .. n]);
            n = outputs;
            e.pool.use(tune.phase(n).workers);
        }
        Pool.tokens(&e.pool, n, e, afterAttention);
        try e.matrix(L.q, id + 5, n, flat(e.temp));
        Pool.tokens(&e.pool, n, e, beforeFfn);
        try e.projections(id + 6, n, &.{ flat(e.swish), flat(e.up) });
        Pool.tokens(&e.pool, n, e, afterGate);
        try e.matrix(L.f, id + 8, n, flat(e.temp));
        Pool.tokens(&e.pool, n, e, afterFfn);
        if (e.features.len != 0 and l % 12 == 1) for (0..n) |b| {
            e.features[b][l / 12] = e.x[b];
        };
    }
    if (e.weights.cold < L.parts.len) e.batch = e.x.len;
    e.pos += ids.len;
    if (outputs == 0) return;
    try e.readNorms(L.last);
    for (e.x[0..outputs], 0..) |*x, i| {
        Cache.norm(x, &e.norms[0], 1e-5, 1);
        e.inputs[i].quantize(x);
    }
    if (output == .logits) {
        try e.matrix(L.h, L.last + 1, 1, output.logits);
    } else try e.vocabulary(outputs, if (e.sampler.seed == null) 1 else Sampler.k);
}

// Rank each block before returning its storage to the reader. A worker's
// local top k is sufficient to reconstruct the exact global top k.
pub fn vocabulary(e: *Engine, n: usize, limit: usize) !void {
    const id = L.last + 1;
    const s = L.parts[id];
    const workers = headWorkers(n);
    const partial = e.partial[0 .. n * workers];
    for (partial) |*top| top.* = .{ .limit = limit };
    var off: usize = 0;
    while (off < s.len) {
        const bytes = try e.weights.take(id, off);
        var j = e.job(L.h, s, bytes, n, &.{});
        j.head = .{ .partial = partial, .first = off / (L.h / 256 * 132), .dump = e.dump };
        e.pool.run(j);
        e.weights.release(id);
        off += bytes.len;
    }
    for (partial[0..n], 0..) |*top, b| {
        for (1..workers) |slot| top.merge(&partial[slot * n + b]);
        try top.sort();
    }
}

pub fn row(e: *const Engine, b: usize) []const Sampler.Entry {
    const top = &e.partial[b];
    return top.items[0..top.len];
}

// A virtual mapping can exceed physical RAM. Reuse each weight page
// across a longer prompt in that case, just as for explicitly read slabs.
const pass = L.parts[L.last - 1].end() - L.parts[1].start;
fn promptBatch(mapped: usize, draft: bool, ram: usize) usize {
    const missing = pass -| if (ram != 0) @min(mapped, ram) else mapped;
    if (missing == 0) return tune.prefill;
    const bytes = 2 * (@sizeOf(State) + @sizeOf(Cache.Query) + @sizeOf(Cache.KV) + @sizeOf(Ffn)) +
        @sizeOf(Cache.Rope) + @sizeOf(q4.Input) + (if (draft) @as(usize, @sizeOf(Feature)) else 0);
    const n = @min(ram / 64, missing / 8) / bytes;
    return std.math.floorPowerOfTwo(usize, std.math.clamp(n, 128, L.max_prefill));
}

test "long cold prompts amortize reads while mapped prompts use the tuned batch" {
    try std.testing.expectEqual(tune.prefill, promptBatch(pass, false, 24 << 30));
    try std.testing.expectEqual(tune.prefill, promptBatch(Weights.scan_bytes, false, 24 << 30));
    try std.testing.expectEqual(128, promptBatch(pass - (64 << 20), false, 24 << 30));
    try std.testing.expectEqual(512, promptBatch(0, false, 10 << 30));
    try std.testing.expectEqual(512, promptBatch(Weights.scan_bytes, false, 10 << 30));
    try std.testing.expectEqual(128, promptBatch(0, true, 1 << 30));
}
