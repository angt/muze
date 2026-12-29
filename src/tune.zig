const std = @import("std");
const Io = std.Io;
const host = @import("host.zig");
const Host = host.Host;
const Predictor = @import("predictor.zig");
const Sampler = @import("sampler.zig");
const Pool = @import("pool.zig");
const q4 = @import("q4.zig");
const A = @import("attention.zig");
const Block = @import("block.zig");
const Pack = @import("pack.zig");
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

pub const phase_header = "\nphase     kernel    ISA        workers  rows  SIMD  local  global  long\n";
pub const verify_row = "verify{d:<2}  {s:<8}  {s:<9}  {d:7}  {d:4}  {d:2} B\n";
pub const phase_row = "{s:<8}  {s:<8}  {s:<9}  {d:7}  {d:4}  {d:2} B  {d:4}{s:1}  {d:5}{s:1}  {d:3}{s}\n";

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

fn emitJob(w: *Io.Writer, j: Kernel) !void {
    if (j.workers == 0) try w.writeAll(".{},") else try w.print(".{{ .isa = \"{s}\", .mode = \"{s}\", .workers = {d}, .rows = {d}, .prefetch = {d} }},", .{ @tagName(j.dot), @tagName(j.mode), j.workers, j.rows, j.prefetch });
}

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

    // Runtime falls back to stripe4 below the prompt threshold. Apply it
    // to both the phase and its overrides without changing the saved plan.
    fn forBatch(p: Pick, profile: Profile, n: usize) struct { Pick, Profile } {
        if (n >= q4.min_prefill) return .{ p, profile };
        var pick = p;
        pick.mode = p.kernel().short().mode;
        var short = profile;
        for (&short.jobs) |*job| job.* = job.short();
        return .{ pick, short };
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
            for (profile.jobs) |j| try emitJob(w, j);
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

const spin_counts = [_]u32{ 0, Pool.default_spins, 1024, 4096, 16384, 80000 };

const Plan = extern struct {
    decode: Pick,
    prompt: Pick,
    pair: Attention = .{},
    cutoff: u8 = 2,
    pin: u8 = 1,
    batch: u16 = 32,
    verify_us: [2][2]u32 = .{ .{ 1, 1 }, .{ 1, 1 } },

    profiles: [3]Profile = @splat(.{}),
    verify: Schedule.Verify = @splat(.{}),
    down5_rows: u8 = 0,
    spins: u32 = Pool.default_spins,
    spec_us: [Predictor.Spec.widths.len]u32 = @splat(0),

    fn teamSize(p: Plan) usize {
        var count = @max(p.decode.workers, p.prompt.workers);
        for (p.profiles) |profile| count = @max(count, profile.maxWorkers());
        for (p.verify) |job| count = @max(count, job.workers);
        return count;
    }

    fn teams(p: Plan) Schedule.Boundaries {
        return Schedule.boundaries(p.decode.workers, p.prompt.workers, p.profiles, p.verify);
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
        if (old.coupled(new)) {
            p.verify = @splat(.{});
            p.down5_rows = 0;
        }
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

    fn verifier(p: *const Plan, n: usize) ?Kernel {
        for (Schedule.widths, p.verify) |width, job| {
            if (n == width and job.workers != 0) return job;
        }
        return null;
    }

    fn calibrated(p: Plan) bool {
        return p.verify_us[0][0] != 0 and p.verify_us[0][1] != 0 and
            p.verify_us[1][0] != 0 and p.verify_us[1][1] != 0;
    }

    fn sameVerifier(p: Plan, prior: Plan) bool {
        if (!prior.calibrated() or p.spins != prior.spins or p.pin != prior.pin or !std.meta.eql(p.decode, prior.decode)) return false;
        if (p.prompt.workers != prior.prompt.workers or !std.meta.eql(p.profiles, prior.profiles)) return false;
        return std.meta.eql(p.pairPick(), prior.pairPick()) and std.meta.eql(p.teams(), prior.teams());
    }

    // Width pricing never reaches long attention, prompt batches or
    // the width-five down projection. Worker wake boundaries still matter.
    fn sameWidths(p: Plan, other: Plan) bool {
        var q = other;
        q.verify_us = p.verify_us;
        q.spec_us = p.spec_us;
        q.decode.attention.long = p.decode.attention.long;
        q.prompt.attention.long = p.prompt.attention.long;
        q.pair.long = p.pair.long;
        q.batch = p.batch;
        q.down5_rows = p.down5_rows;
        for (Schedule.widths, p.verify, &q.verify) |n, job, *other_job| {
            if (job.workers != other_job.workers) return false;
            if (std.mem.findScalar(usize, &Predictor.Spec.widths, n) == null) other_job.* = job;
        }
        return std.meta.eql(p, q);
    }

    // A wider kernel can be faster. Only a partial table is invalid.
    fn specReady(p: Plan) bool {
        const s = p.spec_us;
        return std.mem.allEqual(u32, &s, 0) or std.mem.findScalar(u32, &s, 0) == null;
    }

    fn validKernel(p: Plan, j: Kernel, width: usize) bool {
        if (j.workers == 0) return std.meta.eql(j, Kernel{});
        if (!j.dot.supports(j.mode) or (j.mode == .planar) != (p.decode.mode == .planar)) return false;
        if (j.mode.exactBatch()) |n| if (width != n) return false;
        if (j.dot == .sdot and j.mode == .half8 and width != 8) return false;
        if (!std.math.isPowerOfTwo(j.rows) or j.rows < (if (j.mode == .planar) @as(u8, 8) else 16) or j.rows > 128) return false;
        return std.mem.findScalar(u8, j.mode.prefetches(), j.prefetch) != null;
    }

    fn valid(p: Plan, h: *const Host) bool {
        if (std.mem.findScalar(u32, &spin_counts, p.spins) == null) return false;
        if (p.down5_rows != 0 and p.down5_rows != 32) return false;
        for (p.verify, Schedule.widths) |job, n| if (!p.validKernel(job, n) or job.prefetch != 0) return false;
        if (p.teamSize() > h.threads()) return false;
        for (p.profiles, 0..) |profile, i| {
            for (profile.jobs, Schedule.stages) |j, stage| {
                if (!p.validKernel(j, 0)) return false;
                if (j.workers == 0) continue;
                if (i == 2 and stage == .head or i != 0 and j.prefetch != 0 or i != 2 and j.mode.mm8Tokens() != 0) return false;
            }
        }
        return p.decode.valid(h) and p.prompt.valid(h) and p.pairPick().valid(h) and p.prompt.prefetch == 0 and
            p.decode.mode.mm8Tokens() == 0 and promptMode(p.prompt.mode, p.batch) and
            (p.decode.mode == .planar) == (p.prompt.mode == .planar) and
            (p.calibrated() or std.meta.eql(p.verify_us, @as([2][2]u32, @splat(@splat(0))))) and p.specReady() and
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
pub const Layer = struct {
    jobs: [8]Pool.Job,
    head: Pool.Job,
    tops: []Sampler.Top,

    pub fn run(l: *Layer, pool: *Pool, stage: Stage) void {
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

    pub fn digest(l: *Layer, stage: Stage) u64 {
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
    @setEvalBranchQuota(2048);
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
    data: []align(64) u8,
    x: []q4.Input,
    y: []f32,
    z: []f32,
    tops: []Sampler.Top,
    packed_rows: ?u8 = null,
    batches: []const u16 = &.{},
    head_data: []const u8,
    once: bool = false,
    profile: Profile = .{},
    down5_rows: u8 = 0,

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
        return .{ .data = data, .head_data = data[0..size], .x = x, .y = try a.alloc(f32, len), .z = try a.alloc(f32, len), .tops = try a.alloc(Sampler.Top, host.max_workers * Schedule.widths[Schedule.widths.len - 1]) };
    }

    // Generate the same logical rows for every finalist. Q2 goes through
    // the checkpoint packer's transpose, outside all timed regions.
    fn pack(f: *Fixture, a: std.mem.Allocator, p: Plan) !void {
        f.packed_rows = p.decode.rows;
        const head = try a.alignedAlloc(u8, .@"64", size);
        f.head_data = head;
        var rng = std.Random.DefaultPrng.init(42);
        var off: usize = 0;
        inline for (0..L.names.len + 1) |i| {
            const s = comptime if (i == L.names.len) L.shape(.head) else L.shape(@fromBackingInt(@intCast(@backingInt(L.Kind.query) + i)));
            const data: []align(2) u8 = if (i == L.names.len) head else @alignCast(f.data[off..][0..s.len]);
            const rows = L.tileRows(s.n, p.decode.rows);
            if (p.decode.mode == .planar) {
                q4.synthetic(rng.random(), data, s.k, rows);
            } else {
                const step = s.tile(rows);
                const tile = std.mem.sliceAsBytes(f.y)[0..step];
                var j: usize = 0;
                while (j < data.len) : (j += step) {
                    q4.synthetic(rng.random(), tile, s.k, rows);
                    Pack.transpose(true, tile, @alignCast(data[j..][0..step]), s.k, rows);
                }
            }
            off += s.len;
        }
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
        l.head = buildJob(L.h, true, head, if (tile) |r| L.tileRows(L.vocab, r) else null, f.head_data, f.x[0..n], &.{}, L.vocab);
        Schedule.limitDown5(&l.jobs[7], f.down5_rows);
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
                    work.finish(pool);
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
            if (mode.mm8Tokens() != 0) continue; // Jointly screen all I8MM tiles in tunePrompt.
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
fn tunePrefetch(pool: *Pool, f: Fixture, pick: Pick) Trial {
    pool.use(pick.workers);
    const count = q4.distances.len;
    var times: [count]i64 = undefined;
    var best: Trial = .{};
    for (0..2 * count) |i| {
        const j = @min(i, 2 * count - 1 - i);
        const p = pick.distance(q4.distances[j]);
        const us = f.measure(pool, p, true);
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
    f.down5_rows = plan.down5_rows;
    var delta: i64 = 0;
    var best: i64 = 0;
    var cutoff: u8 = 2;
    for (2..17) |n| {
        // The cutoff cannot change a dedicated projection. The final
        // paired graph comparison still includes attention at every width.
        if (plan.verifier(n) != null) continue;
        f.batches = &.{@intCast(n)};
        const decode, f.profile = plan.decode.forBatch(if (n == 2) plan.profiles[1] else plan.profiles[0], n);
        pool.use(decode.workers);
        delta += f.measure(pool, decode, true);
        const prompt, f.profile = plan.prompt.forBatch(if (n == 2) plan.profiles[1] else plan.profiles[2], n);
        pool.use(prompt.workers);
        delta -= f.measure(pool, prompt, true);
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

pub const fillHistory = Graph.history;

// Run the chosen paths on the same transformer block as inference. Reuse
// one physical layer and one chunk of the head, keeping separate KV per layer.
const Graph = struct {
    pool: *Pool,
    f: Fixture,
    plan: *Plan,
    block: Block,
    cache: A,
    input: []Block.State,
    pos: usize = Predictor.contexts[0],
    work: Layer = undefined,
    pick: Pick = undefined,
    teams: [3]u8 = undefined,

    const cycle = 4;
    const cycle_rows = std.mem.alignForward(usize, L.vocab / (L.layers / cycle), 64);

    fn init(a: std.mem.Allocator, fixture: Fixture, pool: *Pool, plan: *Plan, cap: usize) !Graph {
        var f = fixture;
        var rng = std.Random.DefaultPrng.init(42);
        const random = rng.random();
        try f.pack(a, plan.*);
        var cache = try A.init(a, pool.io, cap, A.globalBytes(cap));
        cache.pool = pool;
        history(&cache);
        const b = try Block.init(a, max_batch);
        b.norms.* = @splat(@splat(1));
        const input = try a.alloc(Block.State, max_batch);
        for (input) |*x| {
            for (x) |*v| v.* = random.float(f32) * 2 - 1;
            A.norm(x, null, 1e-5, 1);
        }
        return .{ .pool = pool, .f = f, .plan = plan, .block = b, .cache = cache, .input = input };
    }

    fn startPool(g: *Graph, pool: *Pool, h: *const Host) !void {
        const ids = g.plan.teams();
        try pool.startTeams(h.cores[0..g.plan.teamSize()], &ids);
        g.pool = pool;
        g.cache.pool = pool;
    }

    fn history(cache: *A) void {
        const local = cache.local[0 .. cache.local.len / 39];
        const global = cache.global[0 .. cache.global.len / 13];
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
        // Repeat one generated history, then let each layer append its own KV.
        for (1..39) |i| @memcpy(cache.local[i * local.len ..][0..local.len], local);
        for (1..13) |i| @memcpy(cache.global[i * global.len ..][0..global.len], global);
    }

    pub fn use(g: *Graph, n: usize) void {
        const phase: usize = if (n == 2) 1 else if (n < g.plan.cutoff) 0 else 2;
        const pick = switch (phase) {
            0 => g.plan.decode,
            1 => g.plan.pairPick(),
            else => g.plan.prompt,
        };
        var f = g.f;
        f.down5_rows = g.plan.down5_rows;
        g.pick, f.profile = pick.forBatch(g.plan.profiles[phase], n);
        g.teams = f.profile.teams;
        var kernel = g.pick.kernel();
        if (g.plan.verifier(n)) |job| {
            f.profile.jobs = @splat(.{});
            kernel = job;
            g.pick.workers = job.workers;
        }
        g.pool.use(g.pick.workers);
        g.work = f.layer(kernel, n);
        const b = &g.block;
        g.work.setBatch(b.inputs[0..n]);
        const out = .{ b.q, b.k, b.v, b.gate, b.temp, b.swish, b.up, b.temp };
        inline for (&g.work.jobs, out) |*j, y| j.out = Block.flat(y);
    }

    pub fn project(g: *Graph, comptime stage: Stage, _: usize, _: usize) !void {
        g.work.run(g.pool, stage);
    }

    pub fn attend(g: *Graph, l: usize, batch: usize, n: usize) !void {
        std.debug.assert(batch == n);
        g.work.run(g.pool, .qkv);
        const b = &g.block;
        const q = b.q[0..n];
        const k = b.k[0..n];
        const v = b.v[0..n];
        const gate = b.gate[0..n];
        g.cache.prepareBatch(l, b.rope[0..n], q, k);
        const index: usize = if (L.local(l)) 0 else if (g.pos + n > L.window) 2 else 1;
        const team = g.teams[index];
        if (team != 0) g.pool.use(team);
        defer g.pool.use(g.pick.workers);
        const attn = g.pick.attention;
        const shape = switch (index) {
            0 => attn.local,
            1 => attn.global,
            else => attn.long,
        };
        inline for (groups) |heads| inline for (.{ false, true }) |transpose| {
            if (shape.heads == heads and shape.transpose == @intFromBool(transpose)) {
                if (L.local(l)) return g.cache.attendLocal(heads, transpose, l, g.pos, q, k, v, gate);
                const p = comptime .{ .heads = heads, .transpose = transpose };
                return g.cache.attendGlobal(p, l, g.pos, q, k, v, gate);
            }
        };
        unreachable;
    }

    fn run(g: *Graph, n: usize, layers: usize, rows: usize) i64 {
        g.use(n);
        @memcpy(g.block.x[0..n], g.input[0..n]);
        for (g.block.rope[0..n], g.pos..) |*r, pos| r.* = A.Rope.init(pos);
        const start = Io.Timestamp.now(g.pool.io, .awake);
        for (0..layers) |l| {
            // The synthetic cache is fully resident. No I/O can fail.
            g.block.run(g.pool, g, l, n, n) catch unreachable;
        }
        if (rows != 0) {
            g.block.finish(n);
            g.work.rank(g.pool, rows);
        }
        return start.untilNow(g.pool.io, .awake).toMicroseconds();
    }

    fn audit(g: *Graph) !void {
        if (g.pos == Predictor.contexts[0]) {
            _ = g.run(1, cycle, 0);
            const first = g.block.x[0];
            const us = g.run(g.plan.batch, cycle, 0);
            if (!std.mem.eql(f32, &first, &g.block.x[0])) return error.PromptOutputMismatch;
            std.debug.print("  graph {d} layers  prefill {d}  {d} us\n", .{ cycle, g.plan.batch, us });
        }
        const single = g.run(1, L.layers, L.vocab);
        const first = g.work.tops[0].items;
        const pair = g.run(2, L.layers, L.vocab);
        if (!std.meta.eql(first, g.work.tops[0].items)) return error.HeadOutputMismatch;
        std.debug.print("  graph {d} layers + head @{d}  single/pair {d}/{d} us\n", .{ L.layers, g.pos, single, pair });
    }

    // Replay the same 512 positions whatever the chosen batch size.
    fn prefill(g: *Graph) i64 {
        const pos = g.pos;
        const input = g.input;
        defer {
            g.pos = pos;
            g.input = input;
        }
        var us: i64 = 0;
        const n = g.plan.batch;
        for (0..max_batch / n) |_| {
            us += g.run(n, 1, 0);
            g.pos += n;
            g.input = g.input[n..];
        }
        return us;
    }

    pub fn time(g: *Graph, i: usize) i64 {
        return g.run(i + 1, cycle, cycle_rows);
    }
};

// Switch on one pool so two teams never compete for the same cores.
// Finish an untimed layer to retire waits started under the previous limit.
const SpinTrial = struct {
    graph: *Graph,
    spins: u32 = Pool.default_spins,

    pub fn time(t: SpinTrial, i: usize) i64 {
        const g = t.graph;
        g.pool.spins.store(if (i == 0) Pool.default_spins else t.spins, .monotonic);
        _ = g.run(1, 1, 0);
        return g.time(0);
    }
};

fn tuneSpins(tests: *Paired, g: *Graph) !void {
    g.plan.spins = Pool.default_spins;
    if (g.pool.running == 0) return;
    const expected = verifyDigest(g, 1);
    var best = SpinTrial{ .graph = g };
    var fastest: i64 = std.math.maxInt(i64);
    for (spin_counts) |spins| {
        const trial = SpinTrial{ .graph = g, .spins = spins };
        var times: [3]i64 = undefined;
        for (&times) |*us| us.* = trial.time(1);
        if (verifyDigest(g, 1) != expected) return error.SpinOutputMismatch;
        const us = median(&times);
        std.debug.print("  spins {d:5}  {d:7} us\n", .{ spins, us });
        if (us < fastest) {
            fastest = us;
            best = trial;
        }
    }
    if (best.spins != Pool.default_spins and tests.faster(g.pool.io, .spins, best))
        g.plan.spins = best.spins;
    g.pool.spins.store(g.plan.spins, .monotonic);
}

fn tuneLookup(tests: *Paired, g: *Graph, prior: ?Plan) ![2][2]u32 {
    var result: [2][2]u32 = undefined;
    for (Predictor.contexts) |pos| {
        g.pos = pos;
        Graph.history(&g.cache);
        try g.audit();
    }
    for (Predictor.contexts, &result, 0..) |pos, *us, index| {
        g.pos = pos;
        Graph.history(&g.cache);
        const kind: Paired.Check = if (index == 0) .short_pair else .long_pair;
        const samples = tests.measure(g.pool.io, kind, g) orelse {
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
        const single = @max(1, @divTrunc(median(&singles) * (L.layers / Graph.cycle), 2));
        us[0] = std.math.lossyCast(u32, single);
        us[1] = std.math.lossyCast(u32, single + @divTrunc(single * price, 1000));
        std.debug.print("  lookup @{d:<5}  [{d:3}, {d:3}]/1000  {s}\n", .{ pos, lo, hi, if (stable) "stable" else "upper bound" });
    }
    return result;
}

// Alternate two schedules on the same buffers, inputs and history.
// Only a physical layout change needs more weights.
const TrialGraph = struct {
    graphs: [2]*Graph,
    check: Paired.Check,
    host: *const Host,

    pub fn time(t: TrialGraph, i: usize) i64 {
        const g = t.graphs[i];
        if (t.check == .decode_pin or t.check == .prompt_pin) place(t.host, g.plan.pin);
        if (sdotWidth(t.check)) |n| return g.run(n, Graph.cycle, Graph.cycle_rows);
        inline for (Schedule.widths) |n| {
            if (t.check == verifyCheck(n)) return g.run(n, Graph.cycle, Graph.cycle_rows);
        }
        return switch (t.check) {
            .verify5_down => g.run(5, Graph.cycle, Graph.cycle_rows),
            .prompt, .prompt_pin => g.prefill(),
            .prompt_mix => g.run(g.plan.batch, 1, 0),
            .pair_mix => g.time(1),
            .cutoff => blk: {
                const a = t.graphs[0].plan.cutoff;
                const b = t.graphs[1].plan.cutoff;
                var us: i64 = 0;
                for (@min(a, b)..@max(a, b)) |n| us += g.run(n, 1, 0);
                break :blk us;
            },
            .decode, .decode_pin, .prefetch, .decode_mix => g.time(0),
            else => unreachable,
        };
    }
};

fn improves(tests: *Paired, h: *const Host, g: *Graph, next: *Graph, check: Paired.Check) !bool {
    const p = g.plan;
    const q = next.plan;
    const same = switch (check) {
        .prompt => p.batch == q.batch and !p.coupled(q.*) and std.meta.eql(p.prompt, q.prompt),
        .decode, .prefetch => std.meta.eql(p.decode, q.decode),
        else => false,
    };
    if (same) return true;
    // The screening pool has extra wake boundaries. Use exactly the ones
    // each plan would compile into the engine, outside the measurements.
    var before = g.*;
    var after = next.*;
    var a = Pool{ .io = g.pool.io };
    var b = Pool{ .io = g.pool.io };
    try before.startPool(&a, h);
    defer a.stop();
    const shared = std.meta.eql(p.teams(), q.teams()) or sdotWidth(check) != null;
    if (shared) {
        after.pool = &a;
        after.cache.pool = &a;
    } else try after.startPool(&b, h);
    defer if (!shared) b.stop();
    const trial = TrialGraph{ .graphs = .{ &before, &after }, .check = check, .host = h };
    return tests.faster(g.pool.io, check, trial);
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
        for (p.verify) |job| t.add(job.workers);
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
    stage: Stage,

    pub fn time(t: *StageTrial, i: usize) i64 {
        const start = Io.Timestamp.now(t.pool.io, .awake);
        t.work[i].run(t.pool, t.stage);
        return @intCast(start.untilNow(t.pool.io, .awake).toNanoseconds());
    }

    fn digest(t: *StageTrial, i: usize) u64 {
        _ = t.time(i);
        return t.work[i].digest(t.stage);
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
        candidates: for (modes) |mode| {
            if ((mode == .planar) != (base.mode == .planar) or !dot.supports(mode)) continue;
            if (mode.exactBatch()) |batch| if (batch != n) continue;
            // Skip only the SDOT modes that get a separate trial in tuneVerify.
            if (dot == .sdot) {
                for (sdot_trials) |trial| if (trial.mode == mode) continue :candidates;
            }
            if (n == 1 and mode != .planar and mode != .stripe2 and mode != .masked and mode != .ahead) continue;
            if (n > 1 and !promptMode(mode, @intCast(n)) and !(n >= 8 and mode == .mm8_16)) continue;
            if (n == 2 and mode != .planar and mode != .stripe2) continue;
            if (n < 8 and (mode == .half8 or mode == .stripe8 or mode.mm8Tokens() != 0)) continue;
            if (n <= 16 and mode.mm8Tokens() != 0 and mode != .mm8_16) continue;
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

fn tuneStages(tests: *Paired, h: *const Host, g: *Graph, teams: []const usize) !void {
    const pool = g.pool;
    const plan = g.plan;
    const picks = [_]Pick{ plan.decode, plan.pairPick(), plan.prompt };
    const batches_used = [_]usize{ 1, 2, plan.batch };
    const f = g.f;
    inline for (Schedule.phases, 0..) |phase, i| {
        const n = batches_used[i];
        const pick, const old = picks[i].forBatch(plan.profiles[i], n);
        const base = pick.kernel();
        pool.use(base.workers);
        var next = old;
        inline for (Schedule.stages, 0..) |stage, j| {
            if (i == 2 and stage == .head) continue;
            const current = old.get(stage, base);
            const candidate = nominate(f, pool, stage, base, current, n, teams);
            if (!std.meta.eql(candidate, current)) {
                const check = @field(Paired.Check, phase ++ "_" ++ @tagName(stage));
                var trial = StageTrial{ .pool = pool, .work = .{ f.layer(current, n), f.layer(candidate, n) }, .stage = stage };
                if (trial.digest(0) != trial.digest(1)) return error.KernelOutputMismatch;
                if (tests.faster(pool.io, check, &trial)) {
                    next.jobs[j] = if (std.meta.eql(candidate, base)) .{} else candidate;
                }
            }
        }
        if (!std.meta.eql(old, next)) {
            var proposed = plan.*;
            proposed.profiles[i] = next;
            var other = g.*;
            other.plan = &proposed;
            if (try improves(tests, h, g, &other, @field(Paired.Check, phase ++ "_mix"))) plan.profiles[i] = next;
        }
    }
}

fn verifyCheck(comptime n: usize) Paired.Check {
    return @field(Paired.Check, std.fmt.comptimePrint("verify{d}", .{n}));
}

// Each challenger inherits the incumbent's team and gets a fresh paired test.
const sdot_trials = [_]struct { mode: Mode, check: Paired.Check }{
    .{ .mode = .zip5, .check = .verify5_zip },
    .{ .mode = .zip6, .check = .verify6_zip },
    .{ .mode = .zip7, .check = .verify7_zip },
    .{ .mode = .half8, .check = .verify8_sdot },
    .{ .mode = .lane4, .check = .verify4_lane },
    .{ .mode = .lane5, .check = .verify5_lane },
    .{ .mode = .lane6, .check = .verify6_lane },
    .{ .mode = .lane7, .check = .verify7_lane },
    .{ .mode = .lane8, .check = .verify8_lane },
};

fn sdotWidth(check: Paired.Check) ?usize {
    for (sdot_trials) |trial| {
        if (check == trial.check) return if (trial.mode == .half8) 8 else trial.mode.exactBatch().?;
    }
    return null;
}

fn verifyDigest(g: *Graph, n: usize) u64 {
    _ = g.run(n, Graph.cycle, Graph.cycle_rows);
    return std.hash.Wyhash.hash(g.work.digest(.head), std.mem.sliceAsBytes(g.block.x[0..n]));
}

fn confirmVerify(tests: *Paired, h: *const Host, g: *Graph, comptime i: usize, job: Kernel, check: Paired.Check) !void {
    if (std.meta.eql(job, g.plan.verify[i])) return;
    var proposed = g.plan.*;
    proposed.verify[i] = job;
    var other = g.*;
    other.plan = &proposed;
    const n = Schedule.widths[i];
    const expected = verifyDigest(g, n);
    if (verifyDigest(&other, n) != expected) return error.VerifyOutputMismatch;
    if (try improves(tests, h, g, &other, check)) g.plan.verify[i] = job;
}

// Screen on the dominant gate/up pair. Confirm the whole local/global
// cycle, including down projection, attention and its share of the head.
fn tuneVerify(tests: *Paired, h: *const Host, g: *Graph, teams: []const usize) !void {
    const plan = g.plan;
    inline for (Schedule.widths, 0..) |n, i| {
        const phase: usize = if (n < plan.cutoff) 0 else 2;
        const base = (if (phase == 0) plan.decode else plan.prompt).kernel().short();
        const saved = plan.verify[i];
        const current = if (saved.workers != 0) saved else plan.profiles[phase].get(.ffn, base).short();
        g.pool.use(current.workers);
        // The new tiles must not introduce another worker wakeup on decode.
        const choices: []const usize = if (n >= 5 and n <= 7) &.{base.workers} else teams;
        var best = nominate(g.f, g.pool, .ffn, base, current, n, choices);
        var fastest = stageTime(g.f, g.pool, .ffn, best, n, true);
        for (blocks) |rows| {
            if (rows == best.rows or (rows < 16 and best.mode != .planar)) continue;
            var trial = best;
            trial.rows = rows;
            const ns = stageTime(g.f, g.pool, .ffn, trial, n, true);
            if (ns < fastest) {
                best = trial;
                fastest = ns;
            }
        }
        // A prefetch hint is only consumed by a one-token remainder.
        if (best.mode == .ahead or best.mode == .masked) best.mode = .stripe2;
        best.prefetch = 0;
        try confirmVerify(tests, h, g, i, if (std.meta.eql(best, base)) .{} else best, verifyCheck(n));

        // Challenge the selected Q2 graph without adding a worker boundary.
        if (q4.Dot.sdot.available() and base.mode != .planar) {
            inline for (sdot_trials) |trial| {
                if (comptime sdotWidth(trial.check) != n) continue;
                const pick = if (plan.verify[i].workers != 0) plan.verify[i] else base;
                try confirmVerify(tests, h, g, i, .{
                    .dot = .sdot,
                    .mode = trial.mode,
                    .rows = pick.rows,
                    .workers = pick.workers,
                }, trial.check);
            }
        }
    }
}

// Only challenge the down partition. Compare with the uncapped plan on
// retunes, preserving the incumbent when the full cycle is inconclusive.
fn tuneDown5(tests: *Paired, h: *const Host, g: *Graph) !void {
    var proposed = g.plan.*;
    proposed.down5_rows = if (g.plan.down5_rows == 0) 32 else 0;
    var other = g.*;
    other.plan = &proposed;
    g.use(5);
    other.use(5);
    if (g.work.jobs[7].block == other.work.jobs[7].block) {
        g.plan.down5_rows = 0;
        return;
    }
    const expected = verifyDigest(g, 5);
    if (verifyDigest(&other, 5) != expected) return error.VerifyOutputMismatch;
    if (try improves(tests, h, g, &other, .verify5_down)) g.plan.down5_rows = proposed.down5_rows;
}

// Measure each width at every position, in both directions. Keep a sweep
// together so a page-in never changes the sample mix for just one width.
const Calibration = struct {
    const sizes = Predictor.Spec.widths;
    const rounds = 2 * sizes.len;
    const Sweep = [sizes.len]i64;
    const Costs = [sizes.len]u32;

    samples: [rounds]Sweep = undefined,
    len: usize = 0,

    fn index(round: usize, pos: usize) usize {
        const i = if (round % 2 == 0) pos else sizes.len - 1 - pos;
        return (round / 2 + i) % sizes.len;
    }

    const Reference = struct { graph: *Graph, times: *Calibration };

    fn measure(h: *const Host, g: *Graph, reference: ?Reference) Calibration {
        var result: Calibration = .{};
        const old = if (reference) |r| r.graph else g;
        const move = old.plan.pin != g.plan.pin;
        defer if (move) place(h, g.plan.pin);
        const count: usize = if (reference == null) 1 else 2;
        for (0..rounds + 1) |pass| {
            const faults = host.pageIns();
            var valid = true;
            for (0..sizes.len) |j| {
                const k = index(pass, j);
                // Alternate which schedule goes first at each width.
                for (0..count) |step| {
                    const before = (pass + step) % count != 0;
                    const trial = if (before) old else g;
                    if (move) place(h, trial.plan.pin);
                    const us = trial.run(sizes[k], Graph.cycle, Graph.cycle_rows);
                    if (us <= 0) valid = false;
                    const out = if (before) reference.?.times else &result;
                    out.samples[result.len][k] = us;
                }
            }
            if (pass != 0 and valid and host.pageIns() == faults) result.len += 1;
        }
        if (reference) |r| r.times.len = result.len;
        return result;
    }

    fn reliable(c: *const Calibration) bool {
        return c.len > rounds / 2;
    }

    // Only transfer an early measurement when whole sweeps have clearly
    // slowed down. A noisy ratio of two schedules can be worse than either.
    fn faster(a: *const Calibration, b: *const Calibration) bool {
        var times: [2][rounds]i64 = undefined;
        for ([_]*const Calibration{ a, b }, &times) |c, *row| {
            for (c.samples[0..c.len], 0..) |s, i| {
                row[i] = 0;
                for (s) |us| row[i] += us;
            }
            std.mem.sort(i64, row[0..c.len], {}, std.sort.asc(i64));
        }
        // Require disjoint ranges after trimming one tail sample on each side.
        return times[0][a.len - 2] < times[1][1];
    }

    fn costs(c: *const Calibration, extra: ?*const Calibration) Costs {
        var result: Costs = undefined;
        for (&result, 0..) |*us, k| {
            var times: [2 * rounds]i64 = undefined;
            for (c.samples[0..c.len], 0..) |s, i| times[i] = s[k];
            var n = c.len;
            if (extra) |e| {
                for (e.samples[0..e.len], n..) |s, i| times[i] = s[k];
                n += e.len;
            }
            us.* = std.math.lossyCast(u32, median(times[0..n]) * (L.layers / Graph.cycle));
        }
        return result;
    }

    const Method = enum { direct, early, pooled, adjusted, off };

    fn method(final: *const Calibration, early: *const Calibration, baseline: ?*const Calibration) Method {
        if (!final.reliable()) return if (baseline == null and early.reliable()) .early else .off;
        if (!early.reliable()) return .direct;
        if (baseline) |old| return if (early.faster(old)) .adjusted else .direct;
        if (early.faster(final)) return .early;
        return if (final.faster(early)) .direct else .pooled;
    }

    // The first build can change kernels. Apply the paired speed ratio
    // at each width to its own pre-search measurement.
    fn adjust(final: *const Calibration, old: *const Calibration, early: Costs) Costs {
        var result = early;
        for (&result, 0..) |*us, k| {
            var adjusted: [rounds]i64 = undefined;
            for (final.samples[0..final.len], old.samples[0..old.len], 0..) |s, b, j| {
                const t = @as(i128, us.*) * s[k] + @divTrunc(b[k], 2);
                adjusted[j] = std.math.lossyCast(u32, @divTrunc(t, b[k]));
            }
            us.* = @intCast(@max(1, median(adjusted[0..final.len])));
        }
        return result;
    }
};

fn earlyWidths(io: Io, h: *const Host, plan: *Plan) !Calibration {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pool: Pool = .{ .io = io };
    var g = try Graph.init(a, try Fixture.init(a), &pool, plan, Predictor.contexts[0] + Predictor.Spec.max_width);
    pool.spins.store(plan.spins, .monotonic);
    try g.startPool(&pool, h);
    defer pool.stop();
    return Calibration.measure(h, &g, null);
}

fn finalWidths(h: *const Host, g: *Graph, original: *Graph, early: *const Calibration) Calibration.Costs {
    if (!g.plan.calibrated()) return @splat(0);
    g.pos = Predictor.contexts[0];
    Graph.history(&g.cache);
    const changed = early.reliable() and !g.plan.sameWidths(original.plan.*);
    const separate = changed and (original.plan.spins != g.plan.spins or
        !std.meta.eql(original.plan.teams(), g.plan.teams()));
    var pool: Pool = .{ .io = g.pool.io };
    if (separate) {
        pool.spins.store(original.plan.spins, .monotonic);
        // The extra pool is optional. Its worker limit can differ from
        // the winner's, even on a host where the search succeeded.
        original.startPool(&pool, h) catch |err| {
            std.log.warn("cannot replay original schedule ({s}), measuring winner alone", .{@errorName(err)});
            const direct = Calibration.measure(h, g, null);
            return if (direct.reliable()) direct.costs(null) else @splat(0);
        };
    }
    defer if (separate) pool.stop();
    var baseline: Calibration = .{};
    const final = Calibration.measure(h, g, if (changed) .{ .graph = original, .times = &baseline } else null);
    const method = final.method(early, if (changed) &baseline else null);
    std.debug.print("  width calibration  {s}  {d}/{d} clean sweeps before/after search{s}\n", .{
        @tagName(method), early.len, final.len, if (changed) ", paired schedules" else "",
    });
    return switch (method) {
        .direct => final.costs(null),
        .early => early.costs(null),
        .pooled => final.costs(early),
        .adjusted => final.adjust(&baseline, early.costs(null)),
        .off => @splat(0),
    };
}

fn search(init: std.process.Init, h: *const Host, prior: ?Plan, same_source: bool) !Plan {
    const a = init.arena.allocator();
    var initial = prior orelse Plan.initial(h);
    var plan = initial;
    var tests: Paired = .{};
    place(h, plan.pin);
    const early = earlyWidths(init.io, h, &initial) catch |err| blk: {
        std.log.warn("skipping early width measurement ({s})", .{@errorName(err)});
        break :blk Calibration{};
    };
    var f = try Fixture.init(a);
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
    var pool: Pool = .{ .io = init.io };
    var graph = try Graph.init(a, f, &pool, &plan, Predictor.contexts[1] + 2);
    // Retain the original layout if the winner needs a repack.
    var original = graph;
    original.plan = &initial;
    {
        var teams = Teams.init(h, plan);
        teams.add(candidate.decode.workers);
        teams.add(candidate.prompt.workers);
        try pool.startTeams(h.cores[0..h.threads()], teams.list());
        defer pool.stop();

        var proposed = plan.select(candidate, true, true);
        var other = graph;
        other.plan = &proposed;
        const repack = plan.coupled(candidate);
        if (repack) {
            other.f.data = try a.alignedAlloc(u8, .@"64", graph.f.data.len);
            try other.f.pack(a, proposed);
            _ = graph.time(0);
            const first = graph.work.tops[0].items;
            _ = other.time(0);
            if (!std.meta.eql(first, other.work.tops[0].items)) return error.LayoutOutputMismatch;
        }
        const d_wins = try improves(&tests, h, &graph, &other, .decode);
        const p_wins = try improves(&tests, h, &graph, &other, .prompt);
        if (repack) {
            if (d_wins and p_wins) {
                graph.f = other.f;
            } else std.debug.print("  keep shared layout and both phases\n", .{});
        }
        plan = plan.select(candidate, d_wins, p_wins);
        graph.f.packed_rows = plan.decode.rows;
        f = graph.f;

        if (plan.decode.mode != .planar) {
            f.batches = &.{ 1, 1, 1 };
            proposed = plan;
            proposed.decode = tunePrefetch(&pool, f, plan.decode).pick;
            other = graph;
            other.plan = &proposed;
            if (try improves(&tests, h, &graph, &other, .prefetch)) plan.decode = proposed.decode;
        }
        proposed = plan;
        proposed.cutoff = crossover(f, &pool, plan);
        other = graph;
        other.plan = &proposed;
        if (proposed.cutoff != plan.cutoff and try improves(&tests, h, &graph, &other, .cutoff)) plan.cutoff = proposed.cutoff;
        if (h.cores[0] != host.any and plan.teamSize() > 1 and h.unpin()) {
            proposed = plan;
            proposed.pin ^= 1;
            if (try improves(&tests, h, &graph, &other, .decode_pin) and
                try improves(&tests, h, &graph, &other, .prompt_pin)) plan.pin = proposed.pin;
            place(h, plan.pin);
        }
        std.debug.print("  projection teams {any}  dot products", .{teams.list()});
        for (std.enums.values(q4.Dot)) |dot| if (dot.available()) {
            std.debug.print(" {s}", .{@tagName(dot)});
        };
        std.debug.print("\n", .{});
        try tuneAttention(&tests, a, &graph, teams.list());
        try tuneStages(&tests, h, &graph, teams.list());
        try tuneVerify(&tests, h, &graph, teams.list());
        try tuneDown5(&tests, h, &graph);
    }
    pool = .{ .io = init.io };
    try graph.startPool(&pool, h);
    defer pool.stop();
    place(h, plan.pin);
    try tuneSpins(&tests, &graph);
    const compatible = same_source and plan.sameVerifier(prior.?);
    plan.verify_us = try tuneLookup(&tests, &graph, if (compatible) prior else null);
    plan.spec_us = finalWidths(h, &graph, &original, &early);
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

fn tuneAttention(tests: *Paired, a: std.mem.Allocator, g: *Graph, teams: []const usize) !void {
    const pool = g.pool;
    const plan = g.plan;
    const local = g.cache.local[0..L.window];
    const global = g.cache.global[0..Predictor.contexts[1]];
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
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

    const current = 10;

    fn name(buf: *[32]u8, version: u8, machine: u64) []const u8 {
        return std.fmt.bufPrint(buf, "muze-v{d}-{x}", .{ version, machine }) catch unreachable;
    }

    fn load(dir: Io.Dir, io: Io, h: *const Host, machine: u64) !?Cache {
        var path: [32]u8 = undefined;
        var buf: [@sizeOf(Cache) + 1]u8 = undefined;
        // An incompatible experiment must not hide a valid older plan.
        inline for (.{ current, 9, 8, 7, 6, 5, 4, 3, 2, 1 }) |version| {
            const data = dir.readFile(io, name(&path, version, machine), &buf) catch |err| switch (err) {
                error.FileNotFound => "",
                else => return err,
            };
            const saved = switch (version) {
                current => read(data, h, machine),
                1 => previous(data, h, machine),
                else => migrate(version, data, h, machine),
            };
            if (saved) |c| return c;
        }
        return null;
    }

    fn read(bytes: []const u8, h: *const Host, machine: u64) ?Cache {
        if (bytes.len != @sizeOf(Cache)) return null;
        const c = std.mem.bytesToValue(Cache, bytes);
        if (!c.plan.valid(h) or c.plan.id(c.source ^ machine) != c.checksum) return null;
        return c;
    }

    fn legacyWidths(comptime version: u8) []const usize {
        return switch (version) {
            7, 8, 9 => &.{ 4, 5, 6, 7, 8, 12, 16 },
            5, 6 => &.{ 4, 5, 6, 8, 12, 16 },
            4 => &.{ 4, 8, 12, 16 },
            else => &.{},
        };
    }

    fn Legacy(comptime version: u8) type {
        return extern struct {
            source: u64,
            checksum: u64,
            plan: extern struct {
                decode: Pick,
                prompt: Pick,
                pair: Attention,
                cutoff: u8,
                pin: u8,
                batch: u16,
                verify_us: [2][2]u32,
                profiles: [if (version >= 3) 3 else 0]Profile,
                verify: [legacyWidths(version).len]Kernel,
                down5_rows: if (version >= 8) u8 else void,
                spins: if (version >= 9) u32 else void,
            },
        };
    }

    fn migrate(comptime version: u8, bytes: []const u8, h: *const Host, machine: u64) ?Cache {
        const Old = Legacy(version);
        if (bytes.len != @sizeOf(Old)) return null;
        const c = std.mem.bytesToValue(Old, bytes);
        var hash = std.hash.Wyhash.init(c.source ^ machine);
        std.hash.autoHash(&hash, c.plan);
        if (hash.final() != c.checksum) return null;
        const p = c.plan;
        var plan = Plan{ .decode = p.decode, .prompt = p.prompt, .pair = p.pair, .cutoff = p.cutoff, .pin = p.pin, .batch = p.batch, .verify_us = p.verify_us };
        if (version >= 3) plan.profiles = p.profiles;
        if (version >= 8) plan.down5_rows = p.down5_rows;
        if (version >= 9) plan.spins = p.spins;
        for (p.verify, legacyWidths(version)) |job, n| {
            plan.verify[std.mem.findScalar(usize, &Schedule.widths, n).?] = job;
        }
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
        .verify = Schedule.verification(t),
        .down5_rows = t.down5_rows,
        .spins = t.spins,
        .spec_us = t.spec_us,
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
    const cwd = Io.Dir.cwd();
    const dir = try cwd.openDir(init.io, args[2], .{});
    defer dir.close(init.io);
    const saved = try Cache.load(dir, init.io, &h, machine);
    const key = if (frozen) blk: {
        const c = saved orelse {
            std.log.err("no compatible plan for this host and Zig version in {s}, run zig build first", .{args[2]});
            return error.NoSavedPlan;
        };
        std.debug.print("Frozen ", .{});
        break :blk c.source;
    } else blk: {
        hash = std.hash.Wyhash.init(machine);
        inline for (.{ "tune.zig", "paired.zig", "host.zig", "pool.zig", "schedule.zig", "q4.zig", "attention.zig", "sampler.zig", "predictor.zig", "engine.zig", "block.zig", "pack.zig", "layout.zig", "weights.zig" }) |name|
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
        var path: [32]u8 = undefined;
        var tmp = try dir.createFileAtomic(init.io, Cache.name(&path, Cache.current, machine), .{ .replace = true });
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
        \\pub const spins = {d};
        \\pub const verify_us = [2][2]u32{{ .{{ {d}, {d} }}, .{{ {d}, {d} }} }};
        \\pub const spec_us = [{d}]u32{{ {d}, {d}, {d}, {d}, {d} }};
        \\pub const cutoff = {d};
        \\pub const prefill = {d};
        \\pub const reader = {d};
        \\pub const cores = [_]u16{{
    , .{ key, plan.id(0), h.page, h.ram, h.l1, h.l2, h.l3, slab, stripes, plan.decode.prefetch, plan.spins, plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1], plan.spec_us.len, plan.spec_us[0], plan.spec_us[1], plan.spec_us[2], plan.spec_us[3], plan.spec_us[4], plan.cutoff, plan.batch, reader });
    for (h.cores[0..workers], 0..) |id, i| try w.writer.print("{d},", .{if (i == 0 and plan.pin == 0) host.any else id});
    try w.writer.writeAll("};\n");
    try w.writer.writeAll(
        \\pub const Heads = struct { heads: usize = 4, transpose: bool = false };
        \\pub const Job = struct { isa: []const u8 = "", mode: []const u8 = "", workers: u8 = 0, rows: u8 = 0, prefetch: u8 = 0 };
        \\pub const Phase = struct { isa: []const u8 = "", jobs: [5]Job = @splat(.{}), teams: [3]u16 = @splat(0), workers: usize, rows: usize, bytes: usize, mode: []const u8, heads: usize, transpose: bool, global: Heads = .{}, long: Heads = .{} };
        \\pub fn phase(n: usize) Phase { return if (n < cutoff) decode else prompt; }
        \\
    );
    try w.writer.print("pub const down5_rows: u8 = {d};\n", .{plan.down5_rows});
    try w.writer.print("pub const verify = [{d}]Job{{", .{plan.verify.len});
    for (plan.verify) |job| try emitJob(&w.writer, job);
    try w.writer.writeAll("};\n");
    const affinity = if (h.cores[0] == host.any) "" else if (plan.pin == 1) "  main pinned" else "  main unpinned";
    std.debug.print("plan {x}  MUSE15Q{d}  prefill {d}  switch at {d} tokens  prefetch {d}  spins {d}{s}\n", .{ plan.id(0), @as(u8, @intFromBool(stripes)) + 1, plan.batch, plan.cutoff, plan.decode.prefetch, plan.spins, affinity });
    std.debug.print("lookup  single/pair {d}/{d} us at 256, {d}/{d} us at 32K\n", .{ plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1] });
    std.debug.print("spec    1/2/4/8/16  {d}/{d}/{d}/{d}/{d} us\n", .{ plan.spec_us[0], plan.spec_us[1], plan.spec_us[2], plan.spec_us[3], plan.spec_us[4] });
    std.debug.print(phase_header, .{});
    try plan.decode.emit(&w.writer, "decode", plan.profiles[0]);
    try plan.pairPick().emit(&w.writer, "pair", plan.profiles[1]);
    try plan.prompt.emit(&w.writer, "prompt", plan.profiles[2]);
    for (Schedule.widths, plan.verify) |n, job| {
        if (job.workers != 0) std.debug.print(verify_row, .{ n, @tagName(job.mode), job.isa(false), job.workers, job.rows, job.dot.bytes() });
        if (n == 5 and plan.down5_rows != 0) std.debug.print("verify5 down    {d} rows\n", .{plan.down5_rows});
    }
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

test "verification preserves untested widths and validates its team and layout" {
    const h = Host{ .performance = 4, .page = 4096 };
    var p = Plan.initial(&h);
    const old = p;
    const job = &p.verify[1];
    job.* = .{ .dot = .simd, .mode = .stripe4, .rows = 32, .workers = 3 };
    try std.testing.expect(p.valid(&h));
    try std.testing.expect(std.mem.findScalar(usize, &p.teams(), 3) != null);
    try std.testing.expect(!p.sameVerifier(old));
    job.workers = 5;
    try std.testing.expect(!p.valid(&h));
    job.workers = 3;
    job.mode = .planar;
    try std.testing.expect(!p.valid(&h));
    job.mode = .mm8_16;
    try std.testing.expectEqual(Mode.stripe4, job.short().mode);
    try std.testing.expectEqual(Mode.mm8_16, job.mode);
}

test "fixed verification tiles never leak to a different batch or a phase" {
    const h = Host{ .performance = 4, .page = 4096 };
    var p = Plan.initial(&h);
    for (modes) |mode| {
        const batch = mode.exactBatch() orelse continue;
        const bytes: usize = if (mode.fullStripe()) @min(32, q4.width) else q4.width;
        const dot = if (mode.interleaved()) q4.Dot.sdot else q4.Dot.native(bytes);
        const tile = Kernel{ .dot = dot, .mode = mode, .rows = 128, .workers = 4 };
        if (mode.interleaved()) try std.testing.expect(!q4.Dot.simd.supports(mode));
        for (Schedule.widths, &p.verify) |n, *job| {
            job.* = tile;
            try std.testing.expectEqual(batch == n and dot.available() and (!mode.mmla() or q4.i8mm), p.valid(&h));
            job.* = .{};
        }
        p.profiles[2].jobs[0] = tile;
        try std.testing.expect(!p.valid(&h));
        p.profiles[2].jobs[0] = .{};
    }
}

test "SDOT half8 is only valid for Q2 verification at width eight" {
    const h = Host{ .performance = 4, .page = 4096 };
    var p = Plan.initial(&h);
    const tile = Kernel{ .dot = .sdot, .mode = .half8, .rows = 128, .workers = 4 };
    for (Schedule.widths, &p.verify) |n, *job| {
        job.* = tile;
        try std.testing.expectEqual(n == 8 and q4.Dot.sdot.available(), p.valid(&h));
        job.* = .{};
    }
    p.profiles[2].jobs[0] = tile;
    try std.testing.expect(!p.valid(&h));
}

test "I8MM token tiles fit the selected prompt schedule" {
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
    c.plan.down5_rows = 32;
    try std.testing.expect(c.plan.valid(&h) and Cache.read(bytes, &h, 34) == null);
    c.plan.down5_rows = 8;
    try std.testing.expect(!c.plan.valid(&h));
    c.plan.down5_rows = 0;
    c.plan.batch /= 2;
    try std.testing.expect(c.plan.valid(&h) and Cache.read(bytes, &h, 34) == null);
}

test "cache migration preserves verification kernels by width and ignores incompatible files" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const h = Host{ .performance = 2, .page = 4096 };
    const p = Plan.initial(&h);
    const eight = Kernel{ .dot = .simd, .mode = .stripe4, .workers = 2, .rows = 32 };
    const machine = 0x22;
    const incompatible: [@sizeOf(Cache) + 1]u8 = @splat(0);
    try tmp.dir.writeFile(io, .{ .sub_path = "muze-v10-22", .data = &incompatible });
    inline for (.{ 4, 5, 6, 7, 8, 9 }) |version| {
        const five = Kernel{ .dot = .simd, .mode = .tile5, .workers = 2, .rows = 64 };
        var old = Cache.Legacy(version){ .source = 12, .checksum = 0, .plan = .{
            .decode = p.decode,
            .prompt = p.prompt,
            .pair = p.pair,
            .cutoff = p.cutoff,
            .pin = p.pin,
            .batch = p.batch,
            .verify_us = p.verify_us,
            .profiles = p.profiles,
            .down5_rows = if (version >= 8) 32 else {},
            .spins = if (version >= 9) 4096 else {},
            .verify = switch (version) {
                4 => .{ .{}, eight, .{}, .{} },
                7, 8, 9 => .{ .{}, five, .{}, .{}, eight, .{}, .{} },
                else => .{ .{}, five, .{}, eight, .{}, .{} },
            },
        } };
        var hash = std.hash.Wyhash.init(old.source ^ machine);
        std.hash.autoHash(&hash, old.plan);
        old.checksum = hash.final();
        var path: [32]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = Cache.name(&path, version, machine), .data = std.mem.asBytes(&old) });
        const saved = (try Cache.load(tmp.dir, io, &h, machine)).?;
        var expected = p;
        if (version >= 8) expected.down5_rows = 32;
        if (version >= 9) expected.spins = 4096;
        if (version != 4) expected.verify[std.mem.findScalar(usize, &Schedule.widths, 5).?] = five;
        expected.verify[std.mem.findScalar(usize, &Schedule.widths, 8).?] = eight;
        try std.testing.expectEqualDeep(expected, saved.plan);
    }
}

test "spin counts affect plan identity and lookup calibration" {
    const h = Host{ .performance = 2, .page = 4096 };
    const plan = Plan.initial(&h);
    try std.testing.expectEqual(128, plan.spins);
    var p = plan;
    for (spin_counts) |spins| {
        p.spins = spins;
        try std.testing.expect(p.valid(&h));
        try std.testing.expectEqual(spins == plan.spins, p.sameVerifier(plan));
        try std.testing.expectEqual(spins == plan.spins, p.id(0) == plan.id(0));
    }
    p.spins = 1;
    try std.testing.expect(!p.valid(&h));
}

test "speculation costs must be complete but faster wide kernels are valid" {
    const h = Host{ .performance = 2, .page = 4096 };
    const plan = Plan.initial(&h);
    var p = plan;
    try std.testing.expect(p.specReady() and p.valid(&h));
    p.spec_us = .{ 265, 297, 330, 606, 847 };
    try std.testing.expect(p.specReady() and p.valid(&h) and p.id(0) != plan.id(0));
    p.spec_us[2] = 290;
    try std.testing.expect(p.specReady() and p.valid(&h));
    p.spec_us = .{ 265, 0, 0, 0, 0 };
    try std.testing.expect(!p.specReady() and !p.valid(&h));
    p.spec_us = .{ 0, 297, 0, 0, 0 };
    try std.testing.expect(!p.specReady() and !p.valid(&h));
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
    next.profiles[2].teams[0] = 1;
    try std.testing.expect(!next.sameVerifier(prior));
    next = prior;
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

test "different packed row counts preserve the generated Q4 matrix" {
    const k = 256;
    const n = 128;
    var planar: [n * 132]u8 align(2) = undefined;
    var striped: @TypeOf(planar) align(2) = undefined;
    var expected: @TypeOf(planar) align(2) = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    q4.synthetic(rng.random(), &planar, k, 8);
    Pack.transpose(true, &planar, &expected, k, 8);
    rng = std.Random.DefaultPrng.init(42);
    q4.synthetic(rng.random(), &planar, k, n);
    Pack.transpose(true, &planar, &striped, k, n);
    try std.testing.expectEqualSlices(u8, &expected, &striped);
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

test "lookup sweeps balance order and position" {
    const n = Calibration.sizes.len;
    var counts: [n][n][2]u8 = @splat(@splat(@splat(0)));
    for (1..Calibration.rounds + 1) |i| {
        var seen: [n]bool = @splat(false);
        for (&counts, 0..) |*row, j| {
            const k = Calibration.index(i, j);
            try std.testing.expect(!seen[k]);
            seen[k] = true;
            row[k][i % 2] += 1;
        }
    }
    for (counts) |row| for (row) |c| try std.testing.expectEqual([2]u8{ 1, 1 }, c);
}

test "short lookup ignores a long-only win but tracks kernels and wake boundaries" {
    const p = Plan.initial(&.{ .performance = 8, .page = 4096 });
    var q = p;
    q.prompt.attention.long = .{ .heads = 8, .transpose = 1 };
    q.verify_us = @splat(.{ 100, 120 });
    q.spec_us = @splat(200);
    q.batch /= 2;
    q.down5_rows = 32;
    try std.testing.expect(p.sameWidths(q));
    q.prompt.attention.global.heads = 8;
    try std.testing.expect(!p.sameWidths(q));
    q = p;
    q.verify[0] = p.prompt.kernel();
    try std.testing.expect(!p.sameWidths(q));
    q = p;
    q.profiles[2].teams[2] = 4;
    try std.testing.expect(!p.sameWidths(q));
    q = p;
    q.spins = 0;
    try std.testing.expect(!p.sameWidths(q));
}

test "only sustained drift justifies adjusting the winning schedule" {
    const early: Calibration = .{ .len = Calibration.rounds, .samples = @splat(@splat(100)) };
    var late = early;
    late.samples[0] = @splat(1000);
    try std.testing.expectEqual(.pooled, late.method(&early, null));
    try std.testing.expectEqual(.direct, late.method(&early, &late));
    try std.testing.expectEqual(early.costs(null), late.costs(&early));

    late.samples = @splat(.{ 110, 125, 150, 200, 300 });
    var final = late;
    final.samples = @splat(.{ 110, 100, 135, 120, 150 });
    final.samples[0] = @splat(800);
    try std.testing.expectEqual(.early, late.method(&early, null));
    try std.testing.expectEqual(.direct, early.method(&late, null));
    try std.testing.expectEqual(.adjusted, final.method(&early, &late));
    const result = final.adjust(&late, early.costs(null));
    try std.testing.expectEqual(Calibration.Costs{ 1300, 1040, 1170, 780, 650 }, result);
    try std.testing.expectEqual(.direct, final.method(&.{}, null));
    final.len = Calibration.rounds / 2;
    try std.testing.expectEqual(.off, final.method(&early, &late));
    try std.testing.expectEqual(.early, final.method(&early, null));
    try std.testing.expectEqual(.off, final.method(&final, null));
    try std.testing.expectEqual(.off, final.method(&early, &late));
    try std.testing.expectEqual(.direct, early.method(&final, null));
}

test "screen short phases with the same kernels as the graph" {
    const h = Host{ .performance = 8, .page = 4096 };
    var p = Plan.initial(&h);
    p.prompt.mode = .mm8_128;
    p.prompt.bytes = 16;
    var profile = Profile{};
    profile.jobs[0] = p.prompt.kernel();
    profile.jobs[0].mode = .mm8_32;
    profile.jobs[0].workers = 4;
    profile.jobs[1] = p.decode.kernel();
    profile.teams[0] = 3;
    for ([_]usize{ 2, 4, 8, 16, q4.min_prefill - 1 }) |n| {
        const pick, const short = p.prompt.forBatch(profile, n);
        try std.testing.expectEqualDeep(p.prompt.kernel().short(), pick.kernel());
        try std.testing.expectEqualDeep(profile.jobs[0].short(), short.jobs[0]);
        try std.testing.expectEqualDeep(profile.jobs[1], short.jobs[1]);
        try std.testing.expectEqualDeep(profile.teams, short.teams);
        try std.testing.expectEqualDeep(Kernel{}, short.jobs[2]);
    }
    const pick, const full = p.prompt.forBatch(profile, q4.min_prefill);
    try std.testing.expectEqualDeep(p.prompt, pick);
    try std.testing.expectEqualDeep(profile, full);
    try std.testing.expectEqual(Mode.mm8_32, full.jobs[0].mode);
}

test "only dedicated projection widths bypass crossover" {
    const h = Host{ .performance = 8, .page = 4096 };
    var p = Plan.initial(&h);
    for (Schedule.widths, 0..) |width, i| {
        p.verify = @splat(.{});
        p.verify[i] = p.prompt.kernel();
        for (2..17) |n| try std.testing.expectEqual(n == width, p.verifier(n) != null);
    }
}
