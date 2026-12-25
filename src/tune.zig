const std = @import("std");
const Io = std.Io;
const host = @import("host.zig");
const Host = host.Host;
const Predictor = @import("predictor.zig");
const Sampler = @import("sampler.zig");
const Pool = @import("pool.zig");
const q4 = @import("q4.zig");
const A = @import("attention.zig");
const L = @import("layout.zig");
const Paired = @import("paired.zig");
const Mode = Pool.Mode;
const Schedule = @import("schedule.zig");
const Kernel = Schedule.Kernel;
const Profile = Schedule.Profile;
const Stage = Schedule.Stage;
const modes = std.enums.values(Mode);
const widths = [_]u8{ 16, 32, 64 };

const blocks = [_]u8{ 8, 16, 32, 64, 128 };

pub const phase_header = "\nphase   kernel    ISA        workers  rows  SIMD  local  global  long\n";
pub const phase_row = "{s:<6}  {s:<8}  {s:<9}  {d:7}  {d:4}  {d:2} B  {d:4}{s:1}  {d:5}{s:1}  {d:3}{s}\n";

const groups = [_]u8{ 2, 4, 8 };
const Heads = extern struct {
    heads: u8 = 4,
    transpose: u8 = 0,

    fn valid(p: Heads) bool {
        return std.mem.findScalar(u8, &groups, p.heads) != null and p.transpose <= 1;
    }

    fn from(comptime settings: anytype) Heads {
        return .{ .heads = settings.heads, .transpose = @intFromBool(settings.transpose) };
    }
};

const Attention = extern struct {
    local: Heads = .{},
    global: Heads = .{},
    long: Heads = .{},
};

const Pick = extern struct {
    rows: u8,
    bytes: u8,
    workers: u8,
    mode: Mode,
    prefetch: u8 = 0,
    attention: Attention = .{},

    fn distance(p: Pick, ahead: u8) Pick {
        var q = p;
        if (q.mode != .planar) {
            q.prefetch = ahead;
            if (q.mode != .masked) q.mode = if (ahead == 0) .stripe2 else .ahead;
        }
        return q;
    }

    fn valid(p: Pick, h: *const Host) bool {
        if (std.mem.findScalar(u8, p.mode.prefetches(), p.prefetch) == null) return false;
        if (!p.attention.local.valid() or !p.attention.global.valid() or !p.attention.long.valid()) return false;
        if (p.workers == 0 or p.workers > h.threads()) return false;
        if (!std.math.isPowerOfTwo(p.rows) or p.rows < 8 or p.rows > 128) return false;
        if (std.mem.findScalar(u8, &widths, p.bytes) == null) return false;
        if (p.bytes > q4.width or (p.bytes == 16 and q4.width > 16)) return false;
        return (p.mode == .planar or p.rows >= 16) and p.mode.supports(p.bytes);
    }

    fn kernel(p: Pick) Kernel {
        return .{ .dot = q4.Dot.native(p.bytes), .mode = p.mode, .workers = p.workers, .rows = p.rows, .prefetch = p.prefetch };
    }

    fn emit(p: Pick, w: *Io.Writer, name: []const u8, profile: Profile) !void {
        // Keep a stripe kernel for an existing Q2 file if the build picked Q1.
        const mode: Mode = if (p.mode != .planar) p.mode else if (p.bytes == 64) .stripe4 else .stripe2;
        const a = p.attention;
        try w.print("pub const {s}: Phase = .{{ .workers = {d}, .rows = {d}, .bytes = {d}, .mode = \"{s}\", .isa = \"{s}\", .heads = {d}, .transpose = {}", .{ name, p.workers, p.rows, p.bytes, @tagName(mode), p.kernel().isa(std.mem.eql(u8, name, "pair")), a.local.heads, a.local.transpose != 0 });
        inline for (.{ "global", "long" }) |field| {
            const s = @field(a, field);
            try w.print(", .{s} = .{{ .heads = {d}, .transpose = {} }}", .{ field, s.heads, s.transpose != 0 });
        }
        if (!std.meta.eql(profile, Profile{})) {
            try w.writeAll(", .jobs = .{");
            for (profile.jobs) |j| {
                if (j.workers == 0) try w.writeAll(".{},") else try w.print(".{{ .isa = \"{s}\", .mode = \"{s}\", .workers = {d}, .rows = {d}, .prefetch = {d} }},", .{ @tagName(j.dot), @tagName(j.mode), j.workers, j.rows, j.prefetch });
            }
            try w.print("}}, .teams = .{{ {d}, {d}, {d} }}", .{ profile.teams[0], profile.teams[1], profile.teams[2] });
        }
        try w.writeAll(" };\n");
        std.debug.print(phase_row, .{
            name,
            @tagName(p.mode),
            p.kernel().isa(std.mem.eql(u8, name, "pair")),
            p.workers,
            p.rows,
            p.bytes,
            a.local.heads,
            if (a.local.transpose != 0) "T" else "",
            a.global.heads,
            if (a.global.transpose != 0) "T" else "",
            a.long.heads,
            if (a.long.transpose != 0) "T" else "",
        });
        var buf: [1024]u8 = undefined;
        var line = Io.Writer.fixed(&buf);
        try profile.print(&line);
        std.debug.print("{s}", .{line.buffered()});
    }
};

const batches = [_]u16{ q4.min_prefill, 64, 128, 256, 512 };
const max_batch = L.max_prefill;

fn promptMode(mode: Mode, batch: u16) bool {
    // The original mm8 also runs the 32-token batch with a half-full tile.
    return switch (mode) {
        .masked, .ahead => false,
        .mm8 => true,
        else => mode.mm8Tokens() <= batch,
    };
}

const Plan = extern struct {
    decode: Pick,
    prompt: Pick,
    pair: Attention = .{},
    cutoff: u8 = 2,
    pin: u8 = 1,
    batch: u16 = 32,
    verify_us: [2][2]u32 = .{ .{ 1, 1 }, .{ 1, 1 } },

    profiles: [3]Profile = @splat(.{}),

    fn teamSize(p: Plan) usize {
        var count = @max(p.decode.workers, p.prompt.workers);
        for (p.profiles) |profile| count = @max(count, profile.maxWorkers());
        return count;
    }

    fn initial(h: *const Host) Plan {
        // Q2 without software prefetch, one thread per physical core.
        const workers = h.threads() - h.smt;
        const rows = @min(128, std.math.floorPowerOfTwo(usize, L.q / workers));
        const d = Pick{ .rows = @intCast(rows), .workers = @intCast(workers), .mode = .stripe2, .bytes = q4.width };
        var p = d;
        p.mode = .stripe4;
        return .{ .decode = d, .prompt = p, .pin = @intFromBool(h.cores[0] != host.any), .batch = max_batch };
    }

    fn id(p: Plan, seed: u64) u64 {
        var hash = std.hash.Wyhash.init(seed);
        std.hash.autoHash(&hash, p);
        return hash.final();
    }

    fn coupled(old: Plan, new: Plan) bool {
        return (old.decode.mode == .planar) != (new.decode.mode == .planar) or
            (old.decode.mode == .planar and old.decode.rows != new.decode.rows);
    }

    fn select(old: Plan, new: Plan, decode: bool, prompt: bool) Plan {
        if (old.coupled(new) and !(decode and prompt)) return old;
        var p = old;
        if ((old.decode.mode == .planar) != (new.decode.mode == .planar)) p.profiles = @splat(.{});
        if (decode) p.decode = new.decode;
        if (prompt) {
            p.prompt = new.prompt;
            p.batch = new.batch;
        }
        return p;
    }

    // Verification uses the matrix team selected by the crossover.
    // Two queries can use fewer heads per job than a full prompt.
    fn pairPick(p: Plan) Pick {
        var pick = if (p.cutoff == 2) p.prompt else p.decode;
        pick.attention = p.pair;
        return pick;
    }

    fn calibrated(p: Plan) bool {
        return p.verify_us[0][0] != 0 and p.verify_us[0][1] != 0 and
            p.verify_us[1][0] != 0 and p.verify_us[1][1] != 0;
    }

    fn sameVerifier(p: Plan, prior: Plan) bool {
        if (!prior.calibrated() or p.pin != prior.pin or !std.meta.eql(p.decode, prior.decode)) return false;
        return std.meta.eql(p.pairPick(), prior.pairPick()) and std.meta.eql(p.profiles[0..2].*, prior.profiles[0..2].*);
    }

    fn valid(p: Plan, h: *const Host) bool {
        if (p.teamSize() > h.threads()) return false;
        for (p.profiles, 0..) |profile, i| {
            for (profile.jobs, Schedule.stages) |j, stage| {
                if (j.workers == 0) {
                    if (!std.meta.eql(j, Kernel{})) return false;
                    continue;
                }
                if (!j.dot.supports(j.mode) or (j.mode == .planar) != (p.decode.mode == .planar)) return false;
                if (!std.math.isPowerOfTwo(j.rows) or j.rows < (if (j.mode == .planar) @as(u8, 8) else 16) or j.rows > 128) return false;
                if (std.mem.findScalar(u8, j.mode.prefetches(), j.prefetch) == null) return false;
                if (i == 2 and stage == .head or i != 0 and j.prefetch != 0 or i != 2 and j.mode.mm8Tokens() != 0) return false;
            }
        }
        return p.decode.valid(h) and p.prompt.valid(h) and p.pairPick().valid(h) and p.prompt.prefetch == 0 and
            p.decode.mode.mm8Tokens() == 0 and promptMode(p.prompt.mode, p.batch) and
            (p.decode.mode == .planar) == (p.prompt.mode == .planar) and
            (p.calibrated() or std.meta.eql(p.verify_us, @as([2][2]u32, @splat(@splat(0))))) and
            p.cutoff >= 2 and p.cutoff <= 17 and p.pin <= 1 and
            std.mem.findScalar(u16, &batches, p.batch) != null;
    }
};

const hdim = L.h;
const fdim = L.f;
const size = fdim * hdim / 256 * 132;
const projection = L.q * hdim / 256 * 132;
const qkv_rows = 2 * (L.q + L.kv);
const qkv = qkv_rows * hdim / 256 * 132;

fn median(times: []i64) i64 {
    std.mem.sort(i64, times, {}, std.sort.asc(i64));
    return @divTrunc(times[(times.len - 1) / 2] + times[times.len / 2], 2);
}

const Trial = struct {
    pick: Pick = undefined,
    us: i64 = std.math.maxInt(i64),
    fn consider(t: *Trial, p: Pick, us: i64) void {
        if (us < t.us) t.* = .{ .pick = p, .us = us };
    }
};

// Shapes, fusion boundaries and block sizes match Engine.projection.
// Reuse a single physical layer across the 39 local and 13 global layers.
const Layer = struct {
    jobs: [8]Pool.Job,
    head: Pool.Job,
    tops: []Sampler.Top,

    fn run(l: *Layer, pool: *Pool, stage: Stage) void {
        switch (stage) {
            .qkv => pool.runMany(l.jobs[0..4]),
            .out => pool.run(l.jobs[4]),
            .ffn => {
                var gate = l.jobs[5];
                gate.up = &l.jobs[6];
                pool.run(gate);
            },
            .down => pool.run(l.jobs[7]),
            .head => l.rank(pool, L.vocab),
        }
    }

    fn rank(l: *Layer, pool: *Pool, rows: usize) void {
        var j = l.head;
        const n = j.x.len;
        const tops = l.tops[0 .. n * j.workers];
        for (tops) |*top| top.* = .{ .limit = Sampler.k };
        const bytes = L.h / 256 * 132;
        var first: usize = 0;
        while (first < rows) {
            const count = @min(rows - first, l.head.data.len / bytes);
            j.data = l.head.data[0 .. count * bytes];
            j.count = (count + j.block - 1) / j.block;
            j.head = .{ .partial = tops, .first = first, .dump = null };
            pool.run(j);
            first += count;
        }
        for (tops[0..n], 0..) |*top, b| {
            for (1..j.workers) |slot| top.merge(&tops[slot * n + b]);
            top.sort() catch unreachable;
        }
    }

    fn setBatch(l: *Layer, x: []const q4.Input) void {
        for (&l.jobs) |*j| j.x = x;
        l.head.x = x;
    }

    fn digest(l: *Layer, stage: Stage) u64 {
        var hash = std.hash.Wyhash.init(0);
        if (stage == .head) {
            for (l.tops[0..l.head.x.len]) |*top| hash.update(std.mem.asBytes(&top.items));
        } else {
            const start: usize = switch (stage) {
                .qkv => 0,
                .out => 4,
                .ffn => 5,
                .down => 7,
                .head => unreachable,
            };
            for (l.jobs[start..][0..if (stage == .qkv) @as(usize, 4) else 1]) |j| {
                hash.update(std.mem.sliceAsBytes(j.out[0 .. j.x.len * j.stride]));
            }
        }
        return hash.final();
    }

    fn finish(l: *Layer, pool: *Pool) void {
        inline for (.{ Stage.out, Stage.ffn, Stage.down }) |stage| l.run(pool, stage);
    }
};

// The search can select any compiled implementation. Only its winners
// are instantiated in the installed engine.
fn buildJob(comptime k: usize, comptime head: bool, kernel: Kernel, tile: ?usize, data: []const u8, x: []const q4.Input, out: []f32, stride: usize) Pool.Job {
    inline for (std.enums.values(q4.Dot)) |dot| {
        if (comptime !dot.available()) continue;
        inline for (modes) |mode| {
            if (comptime !dot.supports(mode)) continue;
            inline for (comptime mode.prefetches()) |ahead| {
                if (kernel.dot == dot and kernel.mode == mode and kernel.prefetch == ahead) {
                    const path = comptime Kernel{ .dot = dot, .mode = mode, .prefetch = ahead };
                    return path.job(k, head, kernel.rows, kernel.workers, tile, data, x, out, stride);
                }
            }
        }
    }
    unreachable;
}

const Fixture = struct {
    data: []u8,
    x: []q4.Input,
    y: []f32,
    z: []f32,
    tops: []Sampler.Top,
    packed_rows: ?u8 = null,
    batches: []const u16 = &.{},
    verify: ?*const Verify = null,
    once: bool = false,
    profile: Profile = .{},

    fn init(a: std.mem.Allocator) !Fixture {
        const data = try a.alignedAlloc(u8, .@"64", 3 * size + projection + qkv);
        // Keep every adjacent byte pair finite when reinterpreted as FP16
        // metadata by either packing format.
        for (data, 0..) |*b, i| b.* = @intCast(1 + (i * 37) % 57);
        const x = try a.alloc(q4.Input, max_batch);
        var prng = std.Random.DefaultPrng.init(42);
        for (x) |*v| {
            var values: [fdim]f32 = undefined;
            for (&values) |*value| value.* = prng.random().float(f32) * 2 - 1;
            v.quantize(&values);
        }
        const len = @as(usize, max_batch) * fdim;
        return .{ .data = data, .x = x, .y = try a.alloc(f32, len), .z = try a.alloc(f32, len), .tops = try a.alloc(Sampler.Top, host.max_workers * 2) };
    }

    fn layer(f: Fixture, base: Kernel, n: usize) Layer {
        var l: Layer = undefined;
        const tile: ?usize = if (base.mode == .planar) f.packed_rows orelse base.rows else null;
        var off: usize = 0;
        var output: usize = 0;
        inline for (0..8) |i| {
            const s = comptime L.shape(@fromBackingInt(@intCast(@backingInt(L.Kind.query) + i)));
            const stage = comptime Stage.from(s.kind);
            const kernel = f.profile.get(stage, base);
            const out = if (i < 4) f.y[output..] else if (i == 6) f.z else f.y;
            l.jobs[i] = buildJob(s.k, false, kernel, tile, f.data[off..][0..s.len], f.x[0..n], out, s.n);
            off += s.len;
            if (i < 4) output += s.n * max_batch;
        }
        const head = f.profile.get(.head, base);
        const chunk = 65536 * (L.h / 256 * 132);
        l.head = buildJob(L.h, true, head, if (tile) |r| L.tileRows(L.vocab, r) else null, f.data[0..chunk], f.x[0..n], &.{}, L.vocab);
        l.tops = f.tops;
        return l;
    }

    fn screen(f: Fixture, h: *const Host, pool: *Pool, workers: usize, mode: Mode) ?Trial {
        var best: Trial = .{};
        for (widths) |n| {
            for (blocks) |rows| {
                const p = Pick{ .rows = rows, .bytes = n, .workers = @intCast(workers), .mode = mode, .prefetch = mode.prefetches()[0] };
                if (p.valid(h)) best.consider(p, f.measure(pool, p, false));
            }
        }
        return if (best.us == std.math.maxInt(i64)) null else best;
    }

    fn measure(f: Fixture, pool: *Pool, p: Pick, full: bool) i64 {
        var work = f.layer(p.kernel(), f.batches[0]);
        var times: [5]i64 = undefined;
        const reps: usize = if (full and f.batches[0] * f.batches.len < max_batch) 5 else 3;
        for (0..reps + 1) |i| {
            const start = Io.Timestamp.now(pool.io, .awake);
            for (f.batches, 0..) |batch, b| {
                work.setBatch(f.x[0..batch]);
                if (full) {
                    work.run(pool, .qkv);
                    if (f.verify) |v| v.attend(pool, p, f.profile, b, batch);
                    work.finish(pool);
                    if (f.verify != null) work.rank(pool, std.mem.alignForward(usize, L.vocab / L.layers, 64));
                } else {
                    var gate = work.jobs[5];
                    gate.data = f.data[(i + b) % 3 * size ..][0..size];
                    pool.run(gate);
                }
                std.mem.doNotOptimizeAway(f.y[16]);
            }
            const us = start.untilNow(pool.io, .awake).toMicroseconds();
            if (f.once) return us;
            if (i != 0) times[i - 1] = us;
        }
        return median(times[0..reps]);
    }
};

// Screen both phases against both physical layouts. One contender per
// worker count and kernel advances to the full FFN / output benchmark.
fn race(io: Io, h: *const Host, fixture: Fixture, prompt: bool, packed_rows: ?u8) ![2]Trial {
    const limit = h.threads();
    const physical = limit - h.smt;
    const counts = [_]usize{
        1,
        (h.performance + 1) / 2,
        (h.performance * 3 + 3) / 4,
        h.performance,
        (h.performance + physical + 1) / 2,
        physical,
        (physical + limit + 1) / 2,
        limit,
    };
    var winners: [2][host.max_workers + modes.len]Trial = @splat(@splat(.{}));
    var f = fixture;
    f.packed_rows = packed_rows;
    f.batches = if (prompt) &.{16} else &.{ 1, 1, 1 };
    for (1..limit + 1) |threads| {
        // Try every count on laptops. Bound the search on large servers.
        if (limit > 12 and std.mem.findScalar(usize, &counts, threads) == null) continue;
        var pool: Pool = .{ .io = io };
        try pool.start(h.cores[0..threads]);
        defer pool.stop();
        for (modes, 0..) |mode, m| {
            if (mode.mm8Tokens() != 0) continue; // Needs at least 32 tokens.
            switch (mode) {
                .planar, .stripe2 => {},
                .masked => if (prompt) continue,
                .ahead => continue, // Tune distance on the selected decode shape.
                else => if (!prompt) continue,
            }
            const t = f.screen(h, &pool, threads, mode) orelse continue;
            const group = &winners[@intFromBool(mode != .planar)];
            group[threads - 1].consider(t.pick, t.us);
            group[host.max_workers + m].consider(t.pick, t.us);
        }
    }

    if (prompt) f.batches = &.{32};
    var best: [2]Trial = @splat(.{});
    for (&winners, &best) |*group, *b| {
        retry: for (group, 0..) |t, i| {
            if (t.us == std.math.maxInt(i64)) continue;
            for (group[0..i]) |other| if (other.us != std.math.maxInt(i64) and std.meta.eql(other.pick, t.pick)) continue :retry;
            var pool: Pool = .{ .io = io };
            try pool.start(h.cores[0..t.pick.workers]);
            defer pool.stop();
            b.consider(t.pick, f.measure(&pool, t.pick, true));
        }
    }
    return best;
}

// Refine just the striped decode finalist. Run in both orders to
// balance clock drift while keeping the dot product and tiling fixed.
fn tunePrefetch(io: Io, h: *const Host, f: Fixture, pick: Pick) !Trial {
    var pool: Pool = .{ .io = io };
    try pool.start(h.cores[0..pick.workers]);
    defer pool.stop();
    const count = q4.distances.len;
    var times: [count]i64 = undefined;
    var best: Trial = .{};
    for (0..2 * count) |i| {
        const j = @min(i, 2 * count - 1 - i);
        const p = pick.distance(q4.distances[j]);
        const us = f.measure(&pool, p, true);
        if (i < count) {
            times[j] = us;
        } else {
            const avg = @divTrunc(times[j] + us, 2);
            std.debug.print("  prefetch {d}  {d:7} us\n", .{ p.prefetch, avg });
            best.consider(p, avg);
        }
    }
    return best;
}

// Find one crossover for the entire range of speculative widths. Minimize
// total time on both sides, so a noisy win at one width cannot force a switch.
fn crossover(fixture: Fixture, pool: *Pool, plan: Plan) u8 {
    var f = fixture;
    var delta: i64 = 0;
    var best: i64 = 0;
    var cutoff: u8 = 2;
    for (2..17) |n| {
        f.batches = &.{@intCast(n)};
        pool.use(plan.decode.workers);
        f.profile = if (n == 2) plan.profiles[1] else plan.profiles[0];
        delta += f.measure(pool, plan.decode, true);
        pool.use(plan.prompt.workers);
        f.profile = if (n == 2) plan.profiles[1] else plan.profiles[2];
        delta -= f.measure(pool, plan.prompt, true);
        if (delta < best) {
            best = delta;
            cutoff = @intCast(n + 1);
        }
    }
    return cutoff;
}

fn pp512(fixture: Fixture, pool: *Pool, pick: Pick, batch: u16) i64 {
    var f = fixture;
    const schedule: [max_batch / batches[0]]u16 = @splat(batch);
    f.batches = schedule[0 .. max_batch / batch];
    return f.measure(pool, pick, true);
}

// Keep one finalist per batch. At this point the short-prompt race
// has not even exercised I8MM's large prompt kernels.
fn finalists(h: *const Host, fixture: Fixture, pool: *Pool, plan: Plan) [batches.len]Pick {
    var f = fixture;
    var picks: [batches.len]Pick = undefined;
    for (batches, &picks) |batch, *pick| {
        f.batches = &.{batch};
        var finalist: Trial = .{};
        for (modes) |mode| {
            if ((mode == .planar) != (plan.prompt.mode == .planar)) continue;
            if (!promptMode(mode, batch)) continue;
            const winner = f.screen(h, pool, plan.prompt.workers, mode) orelse continue;
            finalist.consider(winner.pick, pp512(f, pool, winner.pick, batch));
        }
        pick.* = finalist.pick;
        pick.attention = plan.prompt.attention;
    }
    return picks;
}

// Compare the actual finalists on each team, in both batch orders.
// This only nominates a schedule for the independent paired test.
fn tunePrompt(io: Io, h: *const Host, fixture: Fixture, plan: *Plan) !void {
    const counts = [_]usize{ plan.prompt.workers, h.performance, h.threads() - h.smt, h.threads() };
    var picks: [batches.len]Pick = undefined;
    var best: i64 = std.math.maxInt(i64);
    var f = fixture;
    f.once = true;
    for (counts, 0..) |workers, i| {
        if (std.mem.findScalar(usize, counts[0..i], workers) != null) continue;
        var pool: Pool = .{ .io = io };
        try pool.start(h.cores[0..workers]);
        defer pool.stop();
        if (i == 0) picks = finalists(h, fixture, &pool, plan.*);
        var times: [batches.len]i64 = undefined;
        for (&picks) |*p| p.workers = @intCast(workers);
        _ = pp512(f, &pool, picks[0], batches[0]);
        for (batches, picks, &times) |b, p, *t| t.* = pp512(f, &pool, p, b);
        for (0..batches.len) |idx| {
            const j = batches.len - 1 - idx;
            const b = batches[j];
            const pick = picks[j];
            const us = @divTrunc(times[j] + pp512(f, &pool, pick, b), 2);
            std.debug.print("  prefill {d:3}  {s:<7} × {d:3}  {d:3} rows  {d:2} B  {d:7} us\n", .{ b, @tagName(pick.mode), workers, pick.rows, pick.bytes, us });
            if (us < best) {
                best = us;
                plan.prompt = pick;
                plan.batch = b;
            }
        }
    }
}

// Cost of one vs two outputs with the selected kernels. Four layers
// preserve the model's three local attention calls per global call.
const Verify = struct {
    pos: usize,
    local: []A.Local,
    global: []A.Global,

    fn attend(v: *const Verify, pool: *Pool, pick: Pick, profile: Profile, layer: usize, n: usize) void {
        const pos = v.pos;
        const gate: [2]A.Query = @splat(@splat(1));
        var q = gate;
        const long = pos + n > L.window;
        const index: usize = if (L.local(layer)) 0 else if (long) 2 else 1;
        const team = profile.teams[index];
        pool.use(if (team == 0) pick.workers else team);
        defer pool.use(pick.workers);
        if (!L.local(layer)) {
            const shape = if (long) pick.attention.long else pick.attention.global;
            sweep(A.Global, shape, pool, v.global[0 .. pos + n], pos, q[0..n], gate[0..n]);
        } else sweep(A.Local, pick.attention.local, pool, v.local, pos, q[0..n], gate[0..n]);
    }
};

const Verification = struct {
    f: Fixture,
    pool: *Pool,
    plan: Plan,

    // Report the selected schedule on the whole model. These fixed-input
    // passes are a diagnostic, never a substitute for the paired tests.
    fn audit(t: Verification) !void {
        var times: [2]i64 = undefined;
        var first: [Sampler.k]Sampler.Entry = undefined;
        for (&times, 0..) |*us, i| {
            const n = i + 1;
            const pick = if (i == 0) t.plan.decode else t.plan.pairPick();
            t.pool.use(pick.workers);
            var f = t.f;
            f.profile = t.plan.profiles[i];
            var layer = f.layer(pick.kernel(), n);
            const start = Io.Timestamp.now(t.pool.io, .awake);
            for (0..L.layers) |l| {
                layer.run(t.pool, .qkv);
                f.verify.?.attend(t.pool, pick, f.profile, l, n);
                layer.finish(t.pool);
            }
            layer.rank(t.pool, L.vocab);
            us.* = start.untilNow(t.pool.io, .awake).toMicroseconds();
            if (i == 0) first = layer.tops[0].items else if (!std.meta.eql(first, layer.tops[0].items)) return error.HeadOutputMismatch;
        }
        std.debug.print("  synthetic {d} layers + head @{d}  single/pair {d}/{d} us\n", .{ L.layers, t.f.verify.?.pos, times[0], times[1] });
    }

    pub fn time(t: Verification, i: usize) i64 {
        const n: u16 = @intCast(i + 1);
        const pick = if (n == 1) t.plan.decode else t.plan.pairPick();
        t.pool.use(pick.workers);
        var f = t.f;
        const batch: [4]u16 = @splat(n);
        f.batches = &batch;
        f.profile = t.plan.profiles[i];
        f.once = true;
        return f.measure(t.pool, pick, true);
    }
};

fn tuneLookup(tests: *Paired, a: std.mem.Allocator, fixture: Fixture, pool: *Pool, plan: Plan, prior: ?Plan) ![2][2]u32 {
    var check = Verify{
        .pos = 0,
        .local = try a.alloc(A.Local, L.window + 2),
        .global = try a.alloc(A.Global, Predictor.contexts[1] + 2),
    };
    @memset(std.mem.sliceAsBytes(check.local), 0x3e);
    @memset(std.mem.sliceAsBytes(check.global), 0x30);
    var result: [2][2]u32 = undefined;
    var trial = Verification{ .f = fixture, .pool = pool, .plan = plan };
    trial.f.verify = &check;
    for (Predictor.contexts, &result, 0..) |pos, *us, index| {
        check.pos = pos;
        try trial.audit();
        const kind: Paired.Check = if (index == 0) .short_pair else .long_pair;
        const samples = tests.measure(pool.io, kind, trial) orelse {
            if (prior) |p| return p.verify_us;
            std.debug.print("  no reliable calibration, automatic pairs disabled\n", .{});
            return @splat(@splat(0));
        };
        var singles: [Paired.count]i64 = undefined;
        var prices: [Paired.count]i64 = undefined;
        for (samples, &singles, &prices) |s, *single, *price| {
            single.* = s[0];
            price.* = Predictor.Timing.premium(@intCast(s[0]), @intCast(s[1]));
        }
        // The same order statistics bound the median premium. Keep a
        // compatible calibration unless the evidence moves it to a new tier.
        const mid = median(&prices);
        const lo = prices[Paired.trim];
        const hi = prices[prices.len - 1 - Paired.trim];
        const stable = Predictor.tier(lo) == Predictor.tier(hi);
        const price = if (stable) mid else hi;
        if (prior) |p| {
            const old = p.verify_us[index];
            if (!stable or Predictor.tier(Predictor.Timing.premium(old[0], old[1])) == Predictor.tier(price)) {
                us.* = old;
                std.debug.print("  lookup @{d:<5}  [{d:3}, {d:3}]/1000  keep\n", .{ pos, lo, hi });
                continue;
            }
        }
        const single = @max(1, @divTrunc(median(&singles) * (L.layers / 4), 2));
        us[0] = std.math.lossyCast(u32, single);
        us[1] = std.math.lossyCast(u32, single + @divTrunc(single * price, 1000));
        std.debug.print("  lookup @{d:<5}  [{d:3}, {d:3}]/1000  {s}\n", .{ pos, lo, hi, if (stable) "stable" else "upper bound" });
    }
    return result;
}

// A trial compares complete schedules. Use the same split pool for
// both worker counts and keep setup outside the measured interval.
const Matrices = struct {
    f: Fixture,
    pool: *Pool,
    picks: [2]Pick,
    rows: [2]u8,
    profiles: [2]Profile,
    pair: ?Profile = null,
    batch: [2]u16 = .{ 0, 0 },
    affinity: ?*const Host = null,
    pin: u8 = 0,

    pub fn time(t: Matrices, i: usize) i64 {
        var f = t.f;
        f.once = true;
        if (t.affinity) |h| place(h, t.pin ^ @as(u8, @intCast(i)));
        f.packed_rows = t.rows[i];
        const p = t.picks[i];
        t.pool.use(p.workers);
        const b = t.batch[i];
        const schedule: [max_batch / batches[0]]u16 = @splat(b);
        if (b != 0) f.batches = schedule[0 .. max_batch / b];
        f.profile = t.profiles[i];
        // At the crossover only width two has its own overrides.
        if (t.pair) |pair| {
            var elapsed: i64 = 0;
            for (t.f.batches) |*n| {
                f.batches = @as(*const [1]u16, n);
                f.profile = if (n.* == 2) pair else t.profiles[i];
                elapsed += f.measure(t.pool, p, true);
            }
            return elapsed;
        }
        return f.measure(t.pool, p, true);
    }
};

fn improves(tests: *Paired, io: Io, h: *const Host, f: Fixture, before: Plan, after: Plan, decision: Paired.Check) !bool {
    const prompt = decision == .prompt;
    const a = if (prompt) before.prompt else before.decode;
    const b = if (prompt) after.prompt else after.decode;
    if (std.meta.eql(a, b) and (!prompt or (before.batch == after.batch and
        (a.mode != .planar or before.decode.rows == after.decode.rows)))) return true;
    var pool: Pool = .{ .io = io };
    var teams = Teams.init(h, before);
    teams.add(b.workers);
    try pool.startTeams(h.cores[0..@max(before.teamSize(), b.workers)], teams.list());
    defer pool.stop();
    const profile = if (prompt) before.profiles[2] else before.profiles[0];
    var t = Matrices{
        .f = f,
        .pool = &pool,
        .picks = .{ a, b },
        .rows = .{ before.decode.rows, after.decode.rows },
        .profiles = .{ profile, if ((a.mode == .planar) == (b.mode == .planar)) profile else .{} },
    };
    t.f.batches = &.{ 1, 1, 1 };
    if (prompt) t.batch = .{ before.batch, after.batch };
    return tests.faster(io, decision, t);
}

fn place(h: *const Host, pin: u8) void {
    if (pin == 1 or h.cores[0] == host.any) host.place(h.cores[0], false) else _ = h.unpin();
}

// Changing the file format needs both phases. If they disagree, use
// the incumbent layout so either phase can still improve independently.
fn layout(plan: Plan, decode: [2]Trial, prompt: [2]Trial) usize {
    const old = @intFromBool(plan.decode.mode != .planar);
    const other = 1 - old;
    return if (decode[other].us < decode[old].us and prompt[other].us < prompt[old].us) other else old;
}

test "a split layout vote keeps independently tunable kernels" {
    const plan = Plan.initial(&.{ .performance = 2, .page = 4096 });
    const planar = [2]Trial{ .{ .us = 1 }, .{ .us = 2 } };
    const striped = [2]Trial{ planar[1], planar[0] };
    try std.testing.expectEqual(0, layout(plan, planar, planar));
    try std.testing.expectEqual(1, layout(plan, striped, planar));
    try std.testing.expectEqual(1, layout(plan, planar, striped));
}

// Ordered prefixes are performance cores, physical cores including E
// cores, then SMT siblings. Keep any intermediate team from the prior.
const Teams = struct {
    counts: [host.max_workers]usize = undefined,
    len: usize = 0,

    fn add(t: *Teams, workers: usize) void {
        if (workers == 0 or std.mem.findScalar(usize, t.list(), workers) != null) return;
        t.counts[t.len] = workers;
        t.len += 1;
    }

    fn list(t: *const Teams) []const usize {
        return t.counts[0..t.len];
    }

    fn init(h: *const Host, p: Plan) Teams {
        var t = Teams{};
        t.add(p.decode.workers);
        t.add(p.prompt.workers);
        t.add((h.performance + 1) / 2);
        t.add(h.performance);
        const physical = h.threads() - h.smt;
        if (physical > h.performance) {
            t.add(h.performance + 1);
            t.add((h.performance + physical + 1) / 2);
            t.add(physical - 1); // leave an efficiency core available to the reader
        }
        t.add(physical);
        t.add((physical + h.threads() + 1) / 2);
        t.add(h.threads());
        for (p.profiles) |profile| {
            for (profile.jobs) |job| t.add(job.workers);
            for (profile.teams) |team| t.add(team);
        }
        return t;
    }
};

const StageTrial = struct {
    pool: *Pool,
    work: [2]Layer,
    stage: ?Stage,
    rank: bool,

    pub fn time(t: *StageTrial, i: usize) i64 {
        const l = &t.work[i];
        const start = Io.Timestamp.now(t.pool.io, .awake);
        if (t.stage) |stage| l.run(t.pool, stage) else {
            l.run(t.pool, .qkv);
            l.finish(t.pool);
            if (t.rank) l.rank(t.pool, std.mem.alignForward(usize, L.vocab / L.layers, 64));
        }
        return @intCast(start.untilNow(t.pool.io, .awake).toNanoseconds());
    }

    fn digest(t: *StageTrial, i: usize) u64 {
        _ = t.time(i);
        return t.work[i].digest(t.stage.?);
    }
};

// Screen all supported dot products on each job, including AVX2 on
// VNNI hosts. Limit screening to a tile of prompt positions. Confirmation
// uses the real prompt batch, the full vocabulary and fresh samples.
fn stageTime(f: Fixture, pool: *Pool, stage: Stage, k: Kernel, n: usize, quick: bool) i64 {
    // Compare equal work even when I8MM variants have different tile sizes.
    const batch = @min(n, if (q4.i8mm) Mode.mm8_128.mm8Tokens() else q4.min_prefill);
    var work = f.layer(k, batch);
    var times: [3]i64 = undefined;
    for (0..times.len + 1) |i| {
        const start = Io.Timestamp.now(pool.io, .awake);
        if (stage == .head) work.rank(pool, if (quick) L.q else L.f) else work.run(pool, stage);
        if (i != 0) times[i - 1] = @intCast(start.untilNow(pool.io, .awake).toNanoseconds());
    }
    return median(&times);
}

fn nominate(f: Fixture, pool: *Pool, stage: Stage, base: Kernel, current: Kernel, n: usize, teams: []const usize) Kernel {
    var best = current;
    var fastest = stageTime(f, pool, stage, current, n, false);
    for (std.enums.values(q4.Dot)) |dot| {
        if (!dot.available()) continue;
        var path = base;
        path.dot = dot;
        var contender = path;
        var time: i64 = std.math.maxInt(i64);
        for (modes) |mode| {
            if ((mode == .planar) != (base.mode == .planar) or !dot.supports(mode)) continue;
            if (n == 1 and mode != .planar and mode != .stripe2 and mode != .masked and mode != .ahead) continue;
            if (n > 1 and !promptMode(mode, @intCast(n))) continue;
            if (n == 2 and (mode.mm8Tokens() != 0 or mode == .mm4 or mode == .half4 or mode == .stripe4 or mode == .stripe8)) continue;
            path.mode = mode;
            for (mode.prefetches()) |distance| {
                path.prefetch = distance;
                const ns = stageTime(f, pool, stage, path, n, true);
                if (ns < time) {
                    time = ns;
                    contender = path;
                }
            }
        }
        if (time == std.math.maxInt(i64)) continue;
        for (teams) |team| {
            contender.workers = @intCast(team);
            if (std.meta.eql(contender, current)) continue;
            const ns = stageTime(f, pool, stage, contender, n, false);
            if (ns < fastest) {
                best = contender;
                fastest = ns;
            }
        }
    }
    return best;
}

fn tuneStages(tests: *Paired, fixture: Fixture, pool: *Pool, plan: *Plan, teams: []const usize) !void {
    const picks = [_]Pick{ plan.decode, plan.pairPick(), plan.prompt };
    const batches_used = [_]usize{ 1, 2, plan.batch };
    var f = fixture;
    inline for (Schedule.phases, 0..) |phase, i| {
        const base = picks[i].kernel();
        pool.use(base.workers);
        const n = batches_used[i];
        const old = plan.profiles[i];
        var next = old;
        inline for (Schedule.stages, 0..) |stage, j| {
            if (i == 2 and stage == .head) continue;
            const current = old.get(stage, base);
            const candidate = nominate(f, pool, stage, base, current, n, teams);
            if (!std.meta.eql(candidate, current)) {
                const check = @field(Paired.Check, phase ++ "_" ++ @tagName(stage));
                var trial = StageTrial{ .pool = pool, .work = .{ f.layer(current, n), f.layer(candidate, n) }, .stage = stage, .rank = false };
                if (trial.digest(0) != trial.digest(1)) return error.KernelOutputMismatch;
                if (tests.faster(pool.io, check, &trial)) {
                    next.jobs[j] = if (std.meta.eql(candidate, base)) .{} else candidate;
                }
            }
        }
        if (!std.meta.eql(old, next)) {
            f.profile = old;
            const before = f.layer(base, n);
            f.profile = next;
            var trial = StageTrial{ .pool = pool, .work = .{ before, f.layer(base, n) }, .stage = null, .rank = i != 2 };
            if (tests.faster(pool.io, @field(Paired.Check, phase ++ "_mix"), &trial)) plan.profiles[i] = next;
            f.profile = .{};
        }
    }
}

fn search(init: std.process.Init, h: *const Host, prior: ?Plan, same_source: bool) !Plan {
    const a = init.arena.allocator();
    var f = try Fixture.init(a);
    var plan = prior orelse Plan.initial(h);
    var tests: Paired = .{};
    place(h, plan.pin);
    const decode = try race(init.io, h, f, false, null);
    const prompt = try race(init.io, h, f, true, decode[0].pick.rows);
    // Screening only. The final comparison uses fresh measurements.
    const which = layout(plan, decode, prompt);
    var candidate = Plan{ .decode = decode[which].pick.distance(plan.decode.prefetch), .prompt = prompt[which].pick };
    candidate.decode.attention = plan.decode.attention;
    candidate.prompt.attention = plan.prompt.attention;
    f.packed_rows = candidate.decode.rows;
    try tunePrompt(init.io, h, f, &candidate);
    std.debug.print("  candidates  {s} × {d}  {d} rows  {d} B  |  {s} × {d}  {d} rows  {d} B  batch {d}\n", .{
        @tagName(candidate.decode.mode), candidate.decode.workers, candidate.decode.rows, candidate.decode.bytes,
        @tagName(candidate.prompt.mode), candidate.prompt.workers, candidate.prompt.rows, candidate.prompt.bytes,
        candidate.batch,
    });
    const d_wins = try improves(&tests, init.io, h, f, plan, candidate, .decode);
    const p_wins = try improves(&tests, init.io, h, f, plan, candidate, .prompt);
    if (plan.coupled(candidate) and !(d_wins and p_wins))
        std.debug.print("  keep shared layout and both phases\n", .{});
    plan = plan.select(candidate, d_wins, p_wins);
    f.packed_rows = plan.decode.rows;
    if (plan.decode.mode != .planar) {
        f.batches = &.{ 1, 1, 1 };
        var next = plan;
        next.decode = (try tunePrefetch(init.io, h, f, plan.decode)).pick;
        if (try improves(&tests, init.io, h, f, plan, next, .prefetch)) plan.decode = next.decode;
    }
    const d = plan.decode.workers;
    const p = plan.prompt.workers;
    var pool: Pool = .{ .io = init.io };
    const teams = Teams.init(h, plan);
    try pool.startTeams(h.cores[0..h.threads()], teams.list());
    defer pool.stop();
    {
        const cut = crossover(f, &pool, plan);
        if (cut != plan.cutoff) {
            // Only widths between the two cutoffs change kernels.
            const lo = @min(cut, plan.cutoff);
            const hi = @max(cut, plan.cutoff);
            var changed: [15]u16 = undefined;
            for (lo..hi, 0..) |n, i| changed[i] = @intCast(n);
            var trial = Matrices{
                .f = f,
                .pool = &pool,
                .rows = @splat(plan.decode.rows),
                .picks = if (cut > plan.cutoff) .{ plan.prompt, plan.decode } else .{ plan.decode, plan.prompt },
                .profiles = if (cut > plan.cutoff) .{ plan.profiles[2], plan.profiles[0] } else .{ plan.profiles[0], plan.profiles[2] },
                .pair = plan.profiles[1],
            };
            trial.f.batches = changed[0 .. hi - lo];
            if (tests.faster(init.io, .cutoff, trial)) plan.cutoff = cut;
        }
        if (h.cores[0] != host.any and @max(d, p) > 1 and h.unpin()) {
            // Affinity is shared. A prefill win cannot buy a decode regression.
            var t = Matrices{ .f = f, .pool = &pool, .picks = @splat(plan.decode), .rows = @splat(plan.decode.rows), .profiles = @splat(plan.profiles[0]), .affinity = h, .pin = plan.pin };
            t.f.batches = &.{ 1, 1, 1 };
            if (tests.faster(init.io, .decode_pin, t)) {
                t.picks = @splat(plan.prompt);
                t.profiles = @splat(plan.profiles[2]);
                t.batch = @splat(plan.batch);
                if (tests.faster(init.io, .prompt_pin, t)) plan.pin ^= 1;
            }
            place(h, plan.pin);
        }
    }
    std.debug.print("  projection teams {any}  dot products", .{teams.list()});
    for (std.enums.values(q4.Dot)) |dot| if (dot.available()) {
        std.debug.print(" {s}", .{@tagName(dot)});
    };
    std.debug.print("\n", .{});
    try tuneStages(&tests, f, &pool, &plan, teams.list());
    try tuneAttention(&tests, a, &pool, &plan, teams.list());
    const compatible = same_source and plan.sameVerifier(prior.?);
    plan.verify_us = try tuneLookup(&tests, a, f, &pool, plan, if (compatible) prior else null);
    return plan;
}

// Only the tuner dispatches at runtime. The engine receives constants.
fn sweep(comptime T: type, shape: Heads, pool: *Pool, items: []const T, pos: usize, q: []A.Query, gate: []const A.Query) void {
    inline for (groups) |n| inline for (.{ false, true }) |transpose| {
        if (shape.heads == n and shape.transpose == @intFromBool(transpose))
            return A.sweep(n, transpose, pool, T, items, pos, q, gate, &.{});
    };
    unreachable;
}

fn TrialSweep(comptime T: type) type {
    return struct {
        pool: *Pool,
        items: []const T,
        input: []const A.Query,
        q: []A.Query,
        picks: [2]Heads,
        workers: [2]u8,

        pub fn time(t: @This(), i: usize) i64 {
            t.pool.use(t.workers[i]);
            @memcpy(t.q, t.input);
            const start = Io.Timestamp.now(t.pool.io, .awake);
            sweep(T, t.picks[i], t.pool, t.items, t.items.len - t.q.len, t.q, t.input);
            const ns = start.untilNow(t.pool.io, .awake).toNanoseconds();
            std.mem.doNotOptimizeAway(t.q[0][16]);
            return @intCast(ns);
        }

        fn choose(t: *@This(), tests: *Paired, check: Paired.Check, short: ?Paired.Check, teams: []const usize, base: u8, team: *u8) Heads {
            const old = t.picks[0];
            var best = old;
            var fastest: i64 = std.math.maxInt(i64);
            var best_team = t.workers[0];
            for (teams) |workers| {
                t.workers[1] = @intCast(workers);
                for (groups) |heads| for ([_]u8{ 0, 1 }) |transpose| {
                    t.picks[1] = .{ .heads = heads, .transpose = transpose };
                    var times: [5]i64 = undefined;
                    _ = t.time(1);
                    for (&times) |*ns| ns.* = t.time(1);
                    const ns = median(&times);
                    if (ns < fastest) {
                        fastest = ns;
                        best = t.picks[1];
                        best_team = t.workers[1];
                    }
                };
            }
            t.picks[1] = best;
            t.workers[1] = best_team;
            if ((std.meta.eql(old, best) and best_team == t.workers[0]) or !tests.faster(t.pool.io, check, t.*)) return old;
            if (short) |guard| {
                var trial = t.*;
                trial.items = t.items[0..Predictor.contexts[0]];
                if (!tests.faster(t.pool.io, guard, trial)) return old;
            }
            team.* = if (best_team == base) 0 else best_team;
            return best;
        }
    };
}

fn tuneAttention(tests: *Paired, a: std.mem.Allocator, pool: *Pool, plan: *Plan, teams: []const usize) !void {
    const local = try a.alloc(A.Local, L.window);
    defer a.free(local);
    const global = try a.alloc(A.Global, Predictor.contexts[1]);
    defer a.free(global);
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    for (local) |*entry| for (&entry.k, &entry.v) |*k, *v| {
        k.* = @truncate(@as(u32, @bitCast(rand.float(f32) * 2 - 1)) >> 16);
        v.* = @truncate(@as(u32, @bitCast(rand.float(f32) * 2 - 1)) >> 16);
    };
    for (global) |*entry| {
        var kv: A.KV = undefined;
        for (&kv) |*x| x.* = rand.float(f32) * 2 - 1;
        entry.* = A.Global.init(&kv, &kv);
    }
    const input = try a.alloc(A.Query, 16);
    defer a.free(input);
    const q = try a.alloc(A.Query, input.len);
    defer a.free(q);
    for (input) |*row| for (row) |*x| {
        x.* = rand.float(f32) * 2 - 1;
    };
    const pair = plan.pairPick();
    inline for (Schedule.phases, .{ 1, 2, 16 }, .{ &plan.decode, &pair, &plan.prompt }, 0..) |phase, n, pick, i| {
        pool.use(pick.workers);
        const choices = if (n == 2) &plan.pair else &pick.attention;
        inline for (Schedule.attention, .{ local, global[0..L.window], global }, 0..) |name, items, j| {
            const team = &plan.profiles[i].teams[j];
            const current = &@field(choices, name);
            const T = std.meta.Elem(@TypeOf(items));
            var trial = TrialSweep(T){ .pool = pool, .items = items, .input = input[0..n], .q = q[0..n], .picks = @splat(current.*), .workers = @splat(if (team.* == 0) pick.workers else team.*) };
            const id = phase ++ "_" ++ name;
            const guard: ?Paired.Check = if (comptime std.mem.eql(u8, name, "long")) null else @field(Paired.Check, id ++ "256");
            current.* = trial.choose(tests, @field(Paired.Check, id), guard, teams, pick.workers, team);
        }
    }
}

// One compatible incumbent per machine and compiler. Edits invalidate
// the cache hit but leave a baseline for fresh head-to-head tests.
const Cache = extern struct {
    source: u64,
    checksum: u64,
    plan: Plan,

    fn read(bytes: []const u8, h: *const Host, machine: u64) ?Cache {
        if (bytes.len != @sizeOf(Cache)) return null;
        const c = std.mem.bytesToValue(Cache, bytes);
        if (!c.plan.valid(h) or c.plan.id(c.source ^ machine) != c.checksum) return null;
        return c;
    }

    fn v2(bytes: []const u8, h: *const Host, machine: u64) ?Cache {
        const Old = extern struct {
            source: u64,
            checksum: u64,
            plan: extern struct { decode: Pick, prompt: Pick, pair: Attention, cutoff: u8, pin: u8, batch: u16, verify_us: [2][2]u32 },
        };
        if (bytes.len != @sizeOf(Old)) return null;
        const c = std.mem.bytesToValue(Old, bytes);
        var hash = std.hash.Wyhash.init(c.source ^ machine);
        std.hash.autoHash(&hash, c.plan);
        if (hash.final() != c.checksum) return null;
        const plan: Plan = .{ .decode = c.plan.decode, .prompt = c.plan.prompt, .pair = c.plan.pair, .cutoff = c.plan.cutoff, .pin = c.plan.pin, .batch = c.plan.batch, .verify_us = c.plan.verify_us };
        if (!plan.valid(h)) return null;
        return .{ .source = c.source, .checksum = plan.id(c.source ^ machine), .plan = plan };
    }

    // A previous build chose one grouping per phase. Start each new
    // measurement against that choice, keeping all matrix settings.
    fn previous(bytes: []const u8, h: *const Host, machine: u64) ?Cache {
        const OldPick = extern struct {
            rows: u8,
            bytes: u8,
            workers: u8,
            mode: Mode,
            prefetch: u8,
            heads: u8,
            transpose: u8,
            fn expand(p: @This()) Pick {
                const s = Heads{ .heads = p.heads, .transpose = p.transpose };
                return .{ .rows = p.rows, .bytes = p.bytes, .workers = p.workers, .mode = p.mode, .prefetch = p.prefetch, .attention = .{ .local = s, .global = s, .long = s } };
            }
        };
        const Old = extern struct {
            source: u64,
            checksum: u64,
            plan: extern struct { decode: OldPick, prompt: OldPick, cutoff: u8, pin: u8, batch: u16, verify_us: [2][2]u32 },
        };
        if (bytes.len != @sizeOf(Old)) return null;
        const c = std.mem.bytesToValue(Old, bytes);
        var hash = std.hash.Wyhash.init(c.source ^ machine);
        std.hash.autoHash(&hash, c.plan);
        if (hash.final() != c.checksum) return null;
        const p = c.plan;
        const plan = Plan{
            .decode = p.decode.expand(),
            .prompt = p.prompt.expand(),
            .pair = if (p.cutoff == 2) p.prompt.expand().attention else p.decode.expand().attention,
            .cutoff = p.cutoff,
            .pin = p.pin,
            .batch = p.batch,
            .verify_us = p.verify_us,
        };
        if (!plan.valid(h)) return null;
        return .{ .source = c.source, .checksum = plan.id(c.source ^ machine), .plan = plan };
    }
};

// Reconstruct the native plan from the constants the engine actually uses.
// Planar packs carry a separate stripe fallback for existing Q2 files.
pub fn checkConfig(comptime t: type) void {
    @setEvalBranchQuota(50000);
    if (t.cores.len < @max(t.decode.workers, t.prompt.workers) or t.cores.len > host.max_workers)
        @compileError("invalid Muze worker pool");
    if (t.slab % t.page != 0 or t.slab < L.f / 256 * 132 * 128)
        @compileError("invalid Muze slab size");
    const plan_id = t.plan_id orelse return; // Cross build.
    const h = Host{ .performance = t.cores.len, .page = t.page };
    var p = Plan{
        .decode = undefined,
        .prompt = undefined,
        .profiles = .{ Profile.from(t.decode), Profile.from(t.pair), Profile.from(t.prompt) },
        .pin = @intFromBool(t.cores[0] != host.any),
        .pair = .{ .local = Heads.from(t.pair), .global = Heads.from(t.pair.global), .long = Heads.from(t.pair.long) },
        .batch = t.prefill,
        .cutoff = t.cutoff,
        .verify_us = t.verify_us,
    };
    for (.{ &p.decode, &p.prompt }, .{ t.phase(1), t.phase(t.prefill) }, .{ t.prefetch, 0 }) |pick, phase, distance| {
        pick.* = .{
            .workers = phase.workers,
            .rows = phase.rows,
            .bytes = phase.bytes,
            .mode = if (t.stripes) @field(Mode, phase.mode) else .planar,
            .prefetch = distance,
            .attention = .{ .local = Heads.from(phase), .global = Heads.from(phase.global), .long = Heads.from(phase.long) },
        };
    }
    const source = if (t.cutoff == 2) t.prompt else t.decode;
    if (t.pair.bytes != source.bytes or t.pair.rows != source.rows or t.pair.workers != source.workers or
        !std.mem.eql(u8, t.pair.mode, source.mode)) @compileError("invalid Muze pair kernel");
    if (!p.valid(&h) or p.teamSize() != t.cores.len or p.id(0) != plan_id) @compileError("Muze configuration does not match the tuned plan");
}

pub fn main(init: std.process.Init) !void {
    return configure(init, false);
}

pub fn configure(init: std.process.Init, comptime frozen: bool) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3) return error.MissingPath;
    if (frozen and args.len != 3) return error.FrozenTuning;
    for (args[3..]) |arg| if (!std.mem.eql(u8, arg, "--retune")) return error.UnknownOption;
    const h = Host.probe(init.io);
    var hash = std.hash.Wyhash.init(h.fingerprint());
    hash.update(@import("builtin").zig_version_string);
    const machine = hash.final();
    const path = try std.fmt.allocPrint(a, "{s}/muze-v3-{x}", .{ args[2], machine });
    const cwd = Io.Dir.cwd();
    var buf: [@sizeOf(Cache) + 1]u8 = undefined;
    const saved = if (cwd.readFile(init.io, path, &buf)) |data| Cache.read(data, &h, machine) else |err| switch (err) {
        error.FileNotFound => blk: {
            const v2 = try std.fmt.allocPrint(a, "{s}/muze-v2-{x}", .{ args[2], machine });
            if (Cache.v2(cwd.readFile(init.io, v2, &buf) catch "", &h, machine)) |c| break :blk c;
            const old = try std.fmt.allocPrint(a, "{s}/muze-v1-{x}", .{ args[2], machine });
            break :blk Cache.previous(cwd.readFile(init.io, old, &buf) catch "", &h, machine);
        },
        else => return err,
    };
    const key = if (frozen) blk: {
        const c = saved orelse {
            std.log.err("no compatible saved plan, run zig build first", .{});
            return error.NoSavedPlan;
        };
        std.debug.print("Frozen ", .{});
        break :blk c.source;
    } else blk: {
        hash = std.hash.Wyhash.init(machine);
        inline for (.{ "tune.zig", "paired.zig", "host.zig", "pool.zig", "schedule.zig", "q4.zig", "attention.zig", "sampler.zig", "predictor.zig", "engine.zig", "layout.zig", "weights.zig" }) |name|
            hash.update(@embedFile(name));
        break :blk hash.final();
    };
    const plan = blk: {
        if (frozen) break :blk saved.?.plan;
        if (saved) |c| if (args.len == 3 and c.source == key) break :blk c.plan;
        std.debug.print("Tuning {s}, {d} performance + {d} efficiency cores, {d} SMT siblings, {d} MiB RAM\n", .{ @import("builtin").cpu.model.name, h.performance, h.efficiency, h.smt, h.ram >> 20 });
        std.debug.print("  baseline {s}  require {d}/{d} fresh blocks and lower total time\n", .{
            if (saved == null) "physical cores" else "saved", Paired.needed, Paired.count,
        });
        const p = try search(init, &h, if (saved) |c| c.plan else null, saved != null and saved.?.source == key);
        if (!p.valid(&h)) return error.InvalidPlan;
        const cache = Cache{ .source = key, .checksum = p.id(key ^ machine), .plan = p };
        var tmp = try cwd.createFileAtomic(init.io, path, .{ .replace = true });
        defer tmp.deinit(init.io);
        try tmp.file.writeStreamingAll(init.io, std.mem.asBytes(&cache));
        try tmp.replace(init.io);
        break :blk p;
    };
    const stripes = plan.decode.mode != .planar;
    const workers = plan.teamSize();
    const reader = h.readerCore(workers);
    const estimate = if (h.l1 == 0 and h.l3 == 0) 8 << 20 else @max(h.l2 * 2, h.l3 / 4);
    const slab = std.mem.alignForward(usize, std.math.clamp(estimate, 2 << 20, 16 << 20), h.page);
    var w: Io.Writer.Allocating = .init(a);
    try w.writer.print(
        \\// Generated by zig build. Fingerprint {x}
        \\pub const plan_id: ?u64 = 0x{x};
        \\pub const page = {d};
        \\pub const ram = {d};
        \\pub const l1 = {d};
        \\pub const l2 = {d};
        \\pub const l3 = {d};
        \\pub const slab = {d};
        \\pub const stripes = {};
        \\pub const prefetch = {d};
        \\pub const verify_us = [2][2]u32{{ .{{ {d}, {d} }}, .{{ {d}, {d} }} }};
        \\pub const cutoff = {d};
        \\pub const prefill = {d};
        \\pub const reader = {d};
        \\pub const cores = [_]u16{{
    , .{ key, plan.id(0), h.page, h.ram, h.l1, h.l2, h.l3, slab, stripes, plan.decode.prefetch, plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1], plan.cutoff, plan.batch, reader });
    for (h.cores[0..workers], 0..) |id, i| try w.writer.print("{d},", .{if (i == 0 and plan.pin == 0) host.any else id});
    try w.writer.writeAll("};\n");
    try w.writer.writeAll(
        \\pub const Heads = struct { heads: usize = 4, transpose: bool = false };
        \\pub const Job = struct { isa: []const u8 = "", mode: []const u8 = "", workers: u8 = 0, rows: u8 = 0, prefetch: u8 = 0 };
        \\pub const Phase = struct { isa: []const u8 = "", jobs: [5]Job = @splat(.{}), teams: [3]u16 = @splat(0), workers: usize, rows: usize, bytes: usize, mode: []const u8, heads: usize, transpose: bool, global: Heads = .{}, long: Heads = .{} };
        \\pub fn phase(n: usize) Phase { return if (n < cutoff) decode else prompt; }
        \\
    );
    const affinity = if (h.cores[0] == host.any) "" else if (plan.pin == 1) "  main pinned" else "  main unpinned";
    std.debug.print("plan {x}  MUSE15Q{d}  prefill {d}  switch at {d} tokens  prefetch {d}{s}\n", .{ plan.id(0), @as(u8, @intFromBool(stripes)) + 1, plan.batch, plan.cutoff, plan.decode.prefetch, affinity });
    std.debug.print("lookup  single/pair {d}/{d} us at 256, {d}/{d} us at 32K\n", .{ plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1] });
    std.debug.print(phase_header, .{});
    try plan.decode.emit(&w.writer, "decode", plan.profiles[0]);
    try plan.pairPick().emit(&w.writer, "pair", plan.profiles[1]);
    try plan.prompt.emit(&w.writer, "prompt", plan.profiles[2]);
    try cwd.writeFile(init.io, .{ .sub_path = args[1], .data = w.written() });
}

test "cached phases may differ but must use one weight layout" {
    _ = Paired;
    const h: Host = .{ .performance = 4, .page = 4096 };
    var p = Plan{
        .decode = .{ .rows = 32, .bytes = q4.width, .workers = 2, .mode = .stripe2 },
        .prompt = .{ .rows = 128, .bytes = q4.width, .workers = 4, .mode = .stripe4, .attention = .{ .local = .{ .heads = 8, .transpose = 1 } } },
    };
    try std.testing.expect(p.valid(&h));
    p.decode.mode = .ahead;
    try std.testing.expect(!p.valid(&h));
    p.decode.prefetch = 8;
    try std.testing.expect(p.valid(&h));
    p.decode.prefetch = 3;
    try std.testing.expect(!p.valid(&h));
    p.decode.prefetch = 0;
    p.decode.mode = .stripe2;
    p.prompt.mode = .planar;
    try std.testing.expect(!p.valid(&h));
    p.decode.mode = .planar;
    try std.testing.expect(p.valid(&h));
    p.prompt.workers = 5;
    try std.testing.expect(!p.valid(&h));
    p.prompt.workers = 1;
    p.cutoff = 1;
    try std.testing.expect(!p.valid(&h));
    p.cutoff = 17;
    try std.testing.expect(p.valid(&h));
}

test "initial and prefetched phases fit each physical team" {
    for (1..host.max_workers + 1) |n| {
        const h = Host{ .page = 4096, .performance = n, .smt = @min(n, host.max_workers - n) };
        const plan = Plan.initial(&h);
        try std.testing.expect(plan.valid(&h));
        try std.testing.expectEqual(n, plan.decode.workers);
        for (q4.distances) |d| try std.testing.expect(plan.decode.distance(d).valid(&h));
    }
}

test "cached plans respect SMT capacity and full prompt schedules" {
    var h = Host{ .page = 4096, .performance = 2, .smt = 2 };
    h.cores[0..4].* = .{ 0, 2, 1, 3 };
    try std.testing.expectEqual(2, h.readerCore(1));
    try std.testing.expectEqual(1, h.readerCore(2));
    try std.testing.expectEqual(host.any, h.readerCore(4));
    const pick = Pick{ .rows = 32, .bytes = q4.width, .workers = 4, .mode = .stripe4 };
    var p = Plan{ .decode = pick, .prompt = pick, .pin = 0 };
    for (batches) |b| {
        p.batch = b;
        try std.testing.expect(p.valid(&h));
    }
    p.batch = 384;
    try std.testing.expect(!p.valid(&h));
    p.batch = 512;
    p.pin = 2;
    try std.testing.expect(!p.valid(&h));
    p.pin = 1;
    h.smt = 0;
    try std.testing.expect(!p.valid(&h));
}

test "I8MM token tiles are prompt-only and fit the selected schedule" {
    const h: Host = .{ .performance = 1, .page = 4096 };
    const pick = Pick{ .rows = 16, .bytes = 16, .workers = 1, .mode = .stripe2 };
    var plan = Plan{ .decode = pick, .prompt = pick };
    for (modes) |mode| {
        const tokens = mode.mm8Tokens();
        if (tokens == 0) continue;
        try std.testing.expect(tokens % 8 == 0 and tokens <= 128);
        plan.prompt.mode = mode;
        for (batches) |b| {
            plan.batch = b;
            try std.testing.expectEqual(q4.i8mm and (mode == .mm8 or b >= tokens), plan.valid(&h));
        }
        plan.decode.mode = mode;
        try std.testing.expect(!plan.valid(&h));
        plan.decode = pick;
    }
}

test "shared format and Q1 tile changes require both phases" {
    const h = Host{ .performance = 2, .page = 4096 };
    const base = Plan.initial(&h);
    var challenger = base;
    challenger.decode.rows /= 2;
    challenger.batch /= 2;
    const mixed = base.select(challenger, false, true);
    try std.testing.expectEqualDeep(base.decode, mixed.decode);
    try std.testing.expectEqual(challenger.batch, mixed.batch);

    challenger.decode.mode = .planar;
    challenger.prompt.mode = .planar;
    try std.testing.expectEqualDeep(base, base.select(challenger, true, false));
    try std.testing.expectEqualDeep(challenger, base.select(challenger, true, true));
    var other = challenger;
    other.decode.rows /= 2;
    try std.testing.expectEqualDeep(challenger, challenger.select(other, false, true));
}

test "cache rejects truncated, foreign and silently changed plans" {
    const h = Host{ .performance = 2, .page = 4096 };
    const p = Plan.initial(&h);
    var c = Cache{ .plan = p, .source = 12, .checksum = p.id(12 ^ 34) };
    const bytes = std.mem.asBytes(&c);
    try std.testing.expectEqualDeep(p, Cache.read(bytes, &h, 34).?.plan);
    try std.testing.expect(Cache.read(bytes[0 .. bytes.len - 1], &h, 34) == null);
    try std.testing.expect(Cache.read(bytes, &h, 35) == null);
    c.plan.batch /= 2;
    try std.testing.expect(c.plan.valid(&h) and Cache.read(bytes, &h, 34) == null);
}

test "lookup timing reuse follows the kernels for one and two tokens" {
    const h = Host{ .performance = 2, .page = 4096 };
    const plan = Plan.initial(&h);
    var next = plan;
    next.batch /= 2;
    try std.testing.expect(next.sameVerifier(plan));
    next.cutoff = 3;
    try std.testing.expect(!next.sameVerifier(plan));
    const prior = next;
    next.prompt.attention.local.heads = 8;
    try std.testing.expect(next.sameVerifier(prior));
    next.decode.rows /= 2;
    try std.testing.expect(!next.sameVerifier(prior));
}

test "pair attention follows its own measurements and shares the selected matrix team" {
    const h = Host{ .performance = 8, .page = 4096 };
    const old = Plan.initial(&h);
    var p = old;
    p.decode.workers = 6;
    p.decode.attention.global.heads = 8;
    p.pair.long.heads = 2;
    try std.testing.expect(p.valid(&h));
    try std.testing.expectEqual(8, p.pairPick().workers);
    p.cutoff = 3;
    try std.testing.expectEqual(6, p.pairPick().workers);
    try std.testing.expectEqual(2, p.pairPick().attention.long.heads);
    try std.testing.expectEqual(4, p.pairPick().attention.global.heads);
    const prior = p;
    p.pair.long.transpose = 1;
    try std.testing.expect(!p.sameVerifier(prior));
    try std.testing.expect(p.id(0) != prior.id(0));
    p.prompt.attention.global.heads = 3;
    try std.testing.expect(!p.valid(&h));
    p = old;
    p.pair.local.transpose = 2;
    try std.testing.expect(!p.valid(&h));
}

test "hybrid teams include the P cores, partial E teams, spare reader and SMT" {
    var h = Host{ .performance = 4, .efficiency = 4, .smt = 4, .page = 4096, .reader = 7 };
    for (&h.cores, 0..) |*core, i| core.* = @intCast(i);
    var plan = Plan.initial(&h);
    plan.decode.workers = 4;
    plan.prompt.workers = 6;
    const teams = Teams.init(&h, plan);
    for ([_]usize{ 2, 4, 5, 6, 7, 8, 10, 12 }) |n| try std.testing.expect(std.mem.findScalar(usize, teams.list(), n) != null);
    try std.testing.expectEqual(7, h.readerCore(plan.teamSize()));
    const old = plan;
    plan.profiles[0].teams[2] = 8;
    try std.testing.expectEqual(8, plan.teamSize());
    try std.testing.expect(!old.sameVerifier(plan));
    try std.testing.expectEqual(8, h.readerCore(plan.teamSize()));
    plan.profiles[1].jobs[0] = plan.decode.kernel();
    plan.profiles[1].jobs[0].workers = 12;
    try std.testing.expectEqual(12, plan.teamSize());
    try std.testing.expectEqual(host.any, h.readerCore(plan.teamSize()));
    try std.testing.expect(plan.valid(&h));
    plan.profiles[1].jobs[0].workers = 13;
    try std.testing.expect(!plan.valid(&h));
}

test "reject unsupported dots and invalid combinations in the saved plan" {
    const h = Host{ .performance = 4, .page = 4096 };
    var p = Plan.initial(&h);
    const k = &p.profiles[0].jobs[0];
    k.* = p.decode.kernel();
    for (std.enums.values(q4.Dot)) |d| {
        k.dot = d;
        k.mode = .stripe2;
        try std.testing.expectEqual(d.available(), p.valid(&h));
        k.mode = .masked;
        try std.testing.expectEqual(d.available() and (d == .vnni256 or d == .vnni512), p.valid(&h));
    }
    k.dot = @fromBackingInt(@intCast(250));
    try std.testing.expect(!p.valid(&h));
}

test "the benchmark covers all projection shapes and exactly one 3:1 attention cycle" {
    var bytes: usize = 0;
    for (L.parts[L.base(0) + 1 .. L.base(1)]) |section| bytes += section.len;
    try std.testing.expectEqual(3 * size + projection + qkv, bytes);
    for (0..L.layers) |l| {
        for (0..8) |i| {
            const s = L.parts[L.base(l) + 1 + i];
            const base = L.parts[L.base(0) + 1 + i];
            try std.testing.expectEqual(Stage.from(base.kind), Stage.from(s.kind));
            try std.testing.expectEqual(base.len, s.len);
        }
        try std.testing.expectEqual(L.local(l % 4), L.local(l));
    }
}
