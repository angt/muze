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
const Profile = @import("profile.zig");
const Engine = @This();

const Block = @import("block.zig");
pub const State = Block.State;
pub const Ffn = Block.Ffn;
pub const flat = Block.flat;
pub const Feature = [5]State;
pub const Session = @import("session.zig");

test {
    _ = Session;
}

weights: Weights,
cache: Cache,
pool: Pool,
block: Block,
partial: []Sampler.Top,
sampler: Sampler = .{ .seed = null },
dump: ?[]f32 = null,
head_ns: ?*u64 = null,
timer: ?Profile.Timer = null,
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
        .block = try Block.init(a, n),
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

fn job(e: *Engine, comptime k: usize, s: L.Section, bytes: []const u8, inputs: []const q4.Input, out: []f32) Pool.Job {
    return projection(k, s, bytes, inputs, out, e.weights.stripes, e.weights.packed_rows);
}

fn phaseIndex(n: usize) usize {
    return if (n == 2) 1 else if (n < tune.cutoff) 0 else 2;
}

pub fn projection(comptime k: usize, s: L.Section, bytes: []const u8, inputs: []const q4.Input, out: []f32, stripes: bool, rows: usize) Pool.Job {
    var j = projectionJob(k, s, bytes, inputs, out, stripes, rows);
    if (k == L.f) Schedule.limitDown5(&j, tune.down5_rows);
    return j;
}

inline fn projectionJob(comptime k: usize, s: L.Section, bytes: []const u8, inputs: []const q4.Input, out: []f32, stripes: bool, rows: usize) Pool.Job {
    const tile = if (stripes) null else L.tileRows(s.n, rows);
    const stage = Schedule.Stage.from(s.kind);
    const n = inputs.len;
    inline for (Schedule.widths, comptime Schedule.verification(tune)) |width, kernel| {
        if (kernel.workers != 0 and n == width)
            return kernel.job(k, stage == .head, kernel.rows, kernel.workers, tile, bytes, inputs, out, s.n);
    }
    inline for (.{ tune.decode, tune.pair, tune.prompt }, .{ tune.prefetch, if (tune.cutoff == 2) 0 else tune.prefetch, 0 }, 0..) |phase, distance, i| if (phaseIndex(n) == i) {
        const base = comptime Schedule.Kernel.configured(phase, distance);
        const profile = comptime Schedule.Profile.from(phase);
        inline for (Schedule.stages) |kind| {
            if (comptime (kind == .down and k != L.f) or (kind == .out and k != L.q) or (kind != .down and kind != .out and k != L.h)) continue;
            if (stage == kind) {
                const kernel = comptime profile.get(kind, base);
                if (comptime kernel.mode.mm8Tokens() != 0) {
                    const short = comptime kernel.short();
                    if (n < q4.min_prefill)
                        return short.job(k, kind == .head, short.rows, short.workers, tile, bytes, inputs, out, s.n);
                }
                return kernel.job(k, kind == .head, kernel.rows, kernel.workers, tile, bytes, inputs, out, s.n);
            }
        }
        unreachable;
    };
    unreachable;
}

pub fn headWorkers(n: usize) usize {
    inline for (Schedule.widths, comptime Schedule.verification(tune)) |width, kernel| {
        if (kernel.workers != 0 and n == width) return kernel.workers;
    }
    inline for (.{ tune.decode, tune.pair, tune.prompt }, 0..) |p, i| {
        if (phaseIndex(n) == i) return comptime Schedule.Profile.from(p).get(.head, Schedule.Kernel.configured(p, 0)).workers;
    }
    unreachable;
}

fn matrix(e: *Engine, comptime k: usize, id: usize, inputs: []const q4.Input, out: []f32) !void {
    const s = L.parts[id];
    std.debug.assert(s.k == k and out.len >= s.n * inputs.len);
    var off: usize = 0;
    while (off < s.len) {
        const bytes = try e.weights.take(id, off);
        const first = off / (k / 256 * 132);
        var task = e.job(k, s, bytes, inputs, out[first..]);
        task.softcap = s.kind == .head;
        if (s.kind == .up) task.gate = flat(e.block.swish)[first..];
        e.pool.run(task);
        e.weights.release(id);
        off += bytes.len;
    }
}

// Fuse the mapped prefix. Once a projection streams, consume the rest
// in file order even if the next matrix is mapped again.
fn projections(e: *Engine, start: usize, n: usize, outputs: []const []f32) !void {
    var jobs: [4]Pool.Job = undefined;
    var mapped: usize = 0;
    while (mapped < outputs.len and e.weights.isMapped(start + mapped)) : (mapped += 1) {
        const id = start + mapped;
        jobs[mapped] = e.job(L.h, L.parts[id], try e.weights.take(id, 0), e.block.inputs[0..n], outputs[mapped]);
    }
    const ffn = L.parts[start].kind == .swish;
    if (ffn and mapped == 2) {
        jobs[0].up = &jobs[1];
        return e.pool.run(jobs[0]);
    }
    if (mapped != 0) e.pool.runMany(jobs[0..mapped]);
    for (outputs[mapped..], start + mapped..) |out, id| try e.matrix(L.h, id, e.block.inputs[0..n], out);
}

fn readNorms(e: *Engine, id: usize) !void {
    const bytes = try e.weights.take(id, 0);
    defer e.weights.release(id);
    const values = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(bytes)));
    const delta: f32 = if (id == L.last) 0 else 1;
    for (flat(e.block.norms[0..4])[0..values.len], values) |*w, v| w.* = Cache.fromBf(v) + delta;
}

pub fn use(e: *Engine, n: usize) void {
    e.pool.use(Schedule.teamSize(tune, n));
}

pub inline fn lap(e: *Engine, comptime stage: Profile.Stage) void {
    if (e.timer) |*t| t.lap(stage, Io.Timestamp.now(e.pool.io, .awake), e.weights.wait_ns.?);
}

pub fn project(e: *Engine, comptime stage: Schedule.Stage, l: usize, n: usize) !void {
    // Block.run quantizes after attention and SwiGLU. The other two
    // projections follow fused residual, RMSNorm and quantization work.
    e.lap(comptime if (stage == .out or stage == .down) .quant else .norm);
    const id = L.base(l);
    const b = &e.block;
    switch (stage) {
        .out => try e.matrix(L.q, id + 5, b.inputs[0..n], flat(b.temp)),
        .ffn => try e.projections(id + 6, n, &.{ flat(b.swish), flat(b.up) }),
        .down => try e.matrix(L.f, id + 8, b.inputs[0..n], flat(b.temp)),
        .qkv, .head => unreachable,
    }
    e.lap(comptime @field(Profile.Stage, @tagName(stage)));
}

pub fn attend(e: *Engine, l: usize, batch: usize, n: usize) !void {
    const b = &e.block;
    const id = L.base(l);
    e.lap(.norm);
    if (n == batch) {
        try e.projections(id + 1, n, &.{ flat(b.q), flat(b.k), flat(b.v), flat(b.gate) });
    } else {
        // Preserve file order. Query and gate share the suffix, K and V
        // share the full batch. Never interleave different inputs together.
        const suffix = b.inputs[batch - n .. batch];
        if (n != 0) try e.matrix(L.h, id + 1, suffix, flat(b.q));
        try e.projections(id + 2, batch, &.{ flat(b.k), flat(b.v) });
        if (n != 0) try e.matrix(L.h, id + 4, suffix, flat(b.gate));
    }
    e.lap(.qkv);
    try e.cache.applyBatch(l, e.pos, b.rope[0..batch], b.q[0..n], b.k[0..batch], b.v[0..batch], b.gate[0..n]);
    if (L.local(l)) e.lap(.local) else e.lap(.global);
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
    return e.runPass(ids, output, 0);
}

// A one-row prompt tail also requests one rank. Only decode should
// contribute to the reader trial for that width.
pub fn verifyBatch(e: *Engine, ids: []const u32) !void {
    return e.runPass(ids, .{ .rank = ids.len }, ids.len);
}

fn runPass(e: *Engine, ids: []const u32, output: Output, width: usize) !void {
    const outputs = switch (output) {
        .none => 0,
        .rank => |count| count,
        .logits => 1,
    };
    const n = ids.len;
    if (n == 0 or outputs > n or n > e.block.x.len or e.pos + n > e.cache.capacity) return error.ContextExceeded;
    e.use(n);
    try e.weights.startPass(1, outputs != 0, width);
    defer e.weights.endTarget();
    errdefer e.weights.stop();
    // Only a real reduction in mapped weights changes the next batch.
    const streamed = e.weights.cold < L.parts.len;
    if (!streamed and e.pos == 0 and width == 0 and n >= q4.min_prefill)
        e.weights.bufferPrefill(outputs != 0);
    e.lap(.setup);
    // Independent prompt lookups can fault on different embedding pages.
    // Validate before dispatch so workers need no error channel.
    const Input = struct {
        engine: *Engine,
        ids: []const u32,

        fn prepare(input: @This(), b: usize) void {
            const engine = input.engine;
            if (engine.weights.mapping != null) engine.weights.mappedEmbed(input.ids[b], &engine.block.x[b]);
            Cache.norm(&engine.block.x[b], null, 1e-5, 1);
            engine.block.rope[b] = Cache.Rope.init(engine.pos + if (engine.cache.tree) |*t| t.depth(b) else b);
        }
    };
    if (e.weights.mapping != null) {
        for (ids) |id| if (id >= L.vocab) return error.InvalidToken;
    } else for (ids, 0..) |id, b| try e.weights.embed(id, &e.block.x[b]);
    Pool.tokens(&e.pool, n, Input{ .engine = e, .ids = ids }, Input.prepare);
    e.lap(.embed);
    for (0..L.layers) |l| {
        try e.readNorms(L.base(l));
        try e.block.run(&e.pool, e, l, n, outputs);
        if (e.features.len != 0 and l % 12 == 1) {
            e.lap(.norm);
            for (0..n) |b| e.features[b][l / 12] = e.block.x[b];
            e.lap(.features);
        }
    }
    if (streamed) e.batch = e.block.x.len;
    e.pos += ids.len;
    if (outputs == 0) return;
    try e.readNorms(L.last);
    e.block.finish(outputs);
    e.lap(.norm);
    if (output == .logits) {
        try e.matrix(L.h, L.last + 1, e.block.inputs[0..1], output.logits);
    } else try e.vocabulary(outputs, if (e.sampler.seed == null) 1 else Sampler.k);
}

// Rank each block before returning its storage to the reader. A worker's
// local top k is sufficient to reconstruct the exact global top k.
pub fn vocabulary(e: *Engine, n: usize, limit: usize) !void {
    const id = L.last + 1;
    const s = L.parts[id];
    const start = if (e.head_ns != null) Io.Timestamp.now(e.pool.io, .awake) else undefined;
    defer if (e.head_ns) |ns| {
        ns.* += @intCast(start.untilNow(e.pool.io, .awake).toNanoseconds());
    };
    const workers = headWorkers(n);
    const partial = e.partial[0 .. n * workers];
    for (partial) |*top| top.* = .{ .limit = limit };
    var off: usize = 0;
    while (off < s.len) {
        const bytes = try e.weights.take(id, off);
        var j = e.job(L.h, s, bytes, e.block.inputs[0..n], &.{});
        j.head = .{ .partial = partial, .first = off / (L.h / 256 * 132), .dump = e.dump };
        e.pool.run(j);
        e.weights.release(id);
        off += bytes.len;
    }
    e.lap(.head);
}

// Parents precede children, so moving a path left cannot clobber a later source.
pub fn compact(e: *Engine, start: usize, leaf: usize) void {
    const tree = &e.cache.tree.?;
    var dst: usize = 0;
    for (0..leaf + 1) |src| {
        if (!tree.sees(leaf, src)) continue;
        if (src != dst) {
            e.cache.move(start + src, start + dst);
            e.features[dst] = e.features[src];
            e.block.rope[dst] = e.block.rope[src];
        }
        dst += 1;
    }
    std.debug.assert(start + dst == e.pos);
}

// Consume each row at most once. Rejected suffixes never need a merge.
pub fn takeRow(e: *Engine, n: usize, b: usize) !*Sampler.Top {
    return mergeRow(e.partial[0 .. n * headWorkers(n)], n, b);
}

pub fn mergeRow(partial: []Sampler.Top, n: usize, b: usize) !*Sampler.Top {
    const top = &partial[b];
    for (1..partial.len / n) |slot| top.merge(&partial[slot * n + b]);
    if (top.len != top.limit) return error.InvalidLogits;
    return top;
}

pub fn draw(e: *Engine, n: usize, b: usize, pos: usize) !Sampler.Entry {
    const top = try e.takeRow(n, b);
    try top.sort();
    return e.sampler.pick(pos, top.items[0..top.len]);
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

test "tree commits the same path in each KV ring, feature tap and rotary position" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const start = L.window + 13;
    var e: Engine = undefined;
    e.cache = try Cache.init(a, std.testing.io, start + 5, Cache.globalBytes(start + 5));
    defer e.cache.deinit();
    e.features = try a.alloc(Feature, 5);
    e.block.rope = try a.alloc(Cache.Rope, 5);
    e.cache.tree = .{};
    e.cache.tree.?.paths[0..5].* = .{ 1, 3, 5, 11, 21 };
    const ring = e.cache.local.len / 39;
    const keep = e.cache.global.len / 13;
    for (0..5) |i| {
        const x: f32 = @floatFromInt(i + 1);
        e.features[i] = @splat(@splat(x));
        e.block.rope[i] = Cache.Rope.init(start + e.cache.tree.?.depth(i));
        for (0..39) |l| e.cache.local[l * ring + (start + i) % ring] = .{ .k = @splat(@intCast(i)), .v = @splat(@intCast(i + 1)) };
        for (0..13) |l| @memset(std.mem.asBytes(&e.cache.global[l * keep + start + i]), @intCast(i));
    }
    e.pos = start + 3;
    e.compact(start, 4);
    for ([_]u8{ 0, 2, 4 }, 0..) |src, i| {
        for (0..39) |l| try std.testing.expectEqual(@as(u16, src), e.cache.local[l * ring + (start + i) % ring].k[0]);
        for (0..13) |l| try std.testing.expectEqual(src, std.mem.asBytes(&e.cache.global[l * keep + start + i])[0]);
        for (e.features[i]) |state| try std.testing.expectEqual(@as(f32, @floatFromInt(src + 1)), state[0]);
        try std.testing.expectEqualDeep(Cache.Rope.init(start + i), e.block.rope[i]);
    }
}
