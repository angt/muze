const std = @import("std");
const Io = std.Io;
const host = @import("host.zig");
const q4 = @import("q4.zig");
const sampler = @import("sampler.zig");
const Top = sampler.Top;
const Pool = @This();
const Counter = std.atomic.Value(u32);
const tuning = @import("builtin").is_test or @import("root") == @import("tune.zig");
pub const default_spins = 128;
const Kernel = *const fn (*const Job, usize) void;

pub const Job = struct {
    data: []const u8,
    block: usize = 0,
    packed_rows: usize = 0,
    x: []const q4.Input = &.{},
    zip: if (q4.Dot.sdot.available()) struct {
        prepare: ?*const fn (*Pool, []const Job) void = null,
        codes: [*]const i8 = undefined,
    } else struct {} = .{},
    vectors: []const f32 = &.{},
    out: []f32,
    stride: usize,
    count: usize,
    workers: u8 = 0,
    kernel: Kernel,
    up: ?*const Job = null,
    gate: ?[]f32 = null,
    softcap: bool = false,
    head: ?struct { partial: []Top, first: usize, dump: ?[]f32 } = null,

    noinline fn rank(j: *const Job, i: usize, slot: usize) void {
        const head = j.head.?;
        const bytes = 6656 / 256 * 132;
        const offset = i * j.block;
        const rows = @min(j.block, j.data.len / bytes - offset);
        var scratch: [16 * 128]f32 = undefined;
        var tile = j.*;
        tile.data = j.data[offset * bytes ..][0 .. rows * bytes];
        tile.out = &scratch;
        tile.stride = j.block;
        tile.kernel(&tile, 0);
        const first = head.first + offset;
        if (head.dump) |dump| for (dump[first..][0..rows], scratch[0..rows]) |*v, raw| {
            v.* = sampler.cap(raw);
        };
        for (0..j.x.len) |b| {
            const top = &head.partial[slot * j.x.len + b];
            top.feed(first, scratch[b * j.block ..][0..rows]);
        }
    }

    fn execute(j: *const Job, i: usize, slot: usize) void {
        if (j.head != null) return j.rank(i, slot);
        j.kernel(j, i);
        if (j.softcap) {
            const begin = i * j.block;
            const end = @min(begin + j.block, j.data.len / (6656 / 256 * 132));
            for (j.out[begin..end]) |*v| v.* = sampler.cap(v.*);
            return;
        }
        // A mapped pair computes both tiles. A streamed up projection
        // consumes the gate computed earlier in the same pass.
        if (j.up) |up| up.kernel(up, i) else if (j.gate == null) return;
        const gate = j.gate orelse j.out;
        const values = if (j.up) |up| up.out else j.out;
        const first = i * j.block;
        const rows = j.data.len / (6656 / 256 * 132);
        const len = @min(rows - first, j.block);
        for (0..j.x.len) |b| {
            const off = b * j.stride + first;
            swiglu(gate[off..][0..len], values[off..][0..len]);
        }
    }
};

pub const gate_lanes = q4.width / @sizeOf(f32);
const Gate = @Vector(gate_lanes, f32);

// Both gates divide by 1 + exp(-g). Match Zig 0.17.1's expf arithmetic
// before quantization, including the linear approximation near zero.
pub inline fn gateDenominator(g: Gate) Gate {
    const I = @Vector(gate_lanes, i32);
    const U = @Vector(gate_lanes, u32);
    const one: Gate = @splat(1);
    // Below -18 the addition rounds to one. At 128 ln(2) expf overflows.
    const limit: Gate = @splat(128.0 * std.math.ln2);
    const x = @min(limit, @max(@as(Gate, @splat(-18)), -g));
    const half: Gate = @splat(0.5);
    const bias = @select(f32, x < @as(Gate, @splat(0)), -half, half);
    const k: I = @intFromFloat(x * @as(Gate, @splat(std.math.log2e)) + bias);
    // Reduce x by k * ln(2) in two parts, then restore 2^k in the exponent.
    const fk: Gate = @floatFromInt(k);
    const hi = x - fk * @as(Gate, @splat(0x1.62e4p-1));
    const lo = fk * @as(Gate, @splat(1.4286067653e-6));
    const r = hi - lo;
    const t = r * r;
    const c = r - t * (@as(Gate, @splat(1.6666625440e-1)) - t * @as(Gate, @splat(2.7667332906e-3)));
    const y = one + (r * c / (@as(Gate, @splat(2)) - c) - lo + hi);
    const v = @select(f32, @abs(x) <= @as(Gate, @splat(0x1p-13)), one + x, y);
    const bits = @as(U, @bitCast(v)) +% (@as(U, @bitCast(k)) << @splat(23));
    const d = @select(f32, x == limit, @as(Gate, @splat(std.math.inf(f32))), one + @as(Gate, @bitCast(bits)));
    return @select(f32, g == g, d, g);
}

pub fn swiglu(gate: []f32, up: []const f32) void {
    const n = gate_lanes;
    var i: usize = 0;
    while (i + n <= gate.len) : (i += n) {
        const g: Gate = gate[i..][0..n].*;
        const u: Gate = up[i..][0..n].*;
        gate[i..][0..n].* = g / gateDenominator(g) * u;
    }
    for (gate[i..], up[i..]) |*g, u| g.* = g.* / (1 + @exp(-g.*)) * u;
}

pub const Mode = q4.Mode;

// row_tile describes the planar Q1 file. Q2 always uses 16-row stripes.
pub fn matrix(comptime k: usize, comptime path: q4.Dot, comptime mode: Mode, comptime ahead: usize, block: usize, row_tile: ?usize, data: []const u8, x: []const q4.Input, out: []f32, stride: usize) Job {
    const reuse = comptime switch (mode) {
        .stripe2, .masked, .ahead => 2,
        .stripe8, .half8, .mm8, .mm8_16, .mm8_32, .mm8_128 => 8,
        .stripe4, .half4, .mm4, .planar => 4,
        else => mode.exactBatch().?,
    };
    const row_bytes = k / 256 * 132;
    const kernel = struct {
        fn prepare(pool: *Pool, jobs: []const Job) void {
            pool.interleave(k, reuse, mode, jobs);
        }

        fn run(j: *const Job, i: usize) void {
            var first = i * j.block;
            const end = @min(first + j.block, j.data.len / row_bytes);
            while (first < end) {
                const panel = q4.Panel(k).view(j.data, j.packed_rows, first, end);
                var b: usize = 0;
                inline for (.{ 4, 2, 1 }) |batch| {
                    while (b + batch <= j.x.len) : (b += batch)
                        panel.mul(path, batch, j.x[b..], j.out[b * j.stride + first ..], j.stride);
                }
                first += panel.codes.len;
            }
        }
        fn stripes(j: *const Job, i: usize) void {
            const first = i * j.block;
            const end = @min(first + j.block, j.data.len / row_bytes);
            const groups = std.mem.bytesAsSlice(q4.Stripe, @as([]align(2) const u8, @alignCast(j.data)));
            var done: usize = 0;
            const tokens_per_tile = comptime mode.mm8Tokens();
            // Only materialize an unpacked tile when at least two octets share it.
            if (tokens_per_tile != 0 and j.x.len >= 16) {
                const lo = first / 16 * (k / 256);
                const hi = end / 16 * (k / 256);
                done = q4.Stripe.mm8(k, tokens_per_tile, groups[lo..hi], j.x, j.out[first..], j.stride);
                if (done == j.x.len) return;
            }
            var row = first;
            while (row < end) : (row += 16) {
                const stripe = groups[row / 16 * (k / 256) ..][0 .. k / 256];
                if (comptime mode.exactBatch()) |batch| {
                    const codes = if (comptime mode.interleaved()) j.zip.codes else {};
                    q4.Stripe.mul(stripe, path, batch, mode, ahead, j.x, codes, j.out[row..], j.stride);
                    continue;
                }
                var b: usize = done;
                // Three tokens share one unpack, including the draft-4 vocabulary pass.
                inline for (.{ 8, 4, 3, 2, 1 }) |batch| {
                    if (batch > reuse) continue;
                    while (b + batch <= j.x.len) : (b += batch)
                        q4.Stripe.mul(stripe, path, batch, mode, ahead, j.x[b..], {}, j.out[b * j.stride + row ..], j.stride);
                }
            }
        }
    };
    std.debug.assert(row_tile != null or block % 16 == 0);
    if (comptime mode.exactBatch()) |batch| std.debug.assert(x.len == batch);
    return .{
        .data = data,
        .count = std.math.divCeil(usize, data.len / row_bytes, block) catch unreachable,
        .block = block,
        .packed_rows = row_tile orelse 0,
        .zip = if (comptime mode.interleaved()) .{ .prepare = if (row_tile == null) kernel.prepare else null } else .{},
        .x = x,
        .stride = stride,
        .out = out,
        .kernel = if (row_tile != null) kernel.run else kernel.stripes,
    };
}

io: Io,
spins: if (tuning) Counter else void = if (tuning) .init(default_spins) else {},
threads: [host.max_workers - 1]std.Thread = undefined,
running: u32 = 0,
ends: [host.max_workers]u8 = @splat(0),
active: u32 = 0,
jobs: []const Job = &.{},
epoch: [host.max_workers]Counter align(128) = @splat(.init(0)),
next: Counter align(128) = .init(0),
pending: Counter align(128) = .init(0),

pub fn start(p: *Pool, cores: []const u16) !void {
    try p.startSplit(cores, cores.len);
}

pub fn startSplit(p: *Pool, cores: []const u16, small: usize) !void {
    try p.startTeams(cores, &.{small});
}

// Each selected prefix has a wake boundary. Unused cores stay asleep.
pub fn startTeams(p: *Pool, cores: []const u16, teams: []const usize) !void {
    std.debug.assert(cores.len > 0 and cores.len <= host.max_workers);
    errdefer p.stop();
    var group: usize = 0;
    for (cores[1..], 1..) |id, slot| {
        if (std.mem.findScalar(usize, teams, slot) != null) group += 1;
        p.threads[p.running] = try std.Thread.spawn(.{}, worker, .{ p, id, slot, &p.epoch[group] });
        p.running += 1;
        p.ends[group] = @intCast(p.running);
    }
    p.active = p.running;
}

pub fn use(p: *Pool, workers: usize) void {
    std.debug.assert(workers > 0 and workers <= p.running + 1);
    std.debug.assert(workers == 1 or std.mem.findScalar(u8, &p.ends, @intCast(workers - 1)) != null);
    p.active = @intCast(workers - 1);
}

const stopped = std.math.maxInt(u32);

fn signal(p: *Pool, n: u32, stop_workers: bool) void {
    var prev: u32 = 0;
    for (&p.epoch, &p.ends) |*epoch, end| {
        if (prev == n) return;
        std.debug.assert(end <= n);
        if (end != 0) {
            // Only the caller writes epochs. Reserve one value for shutdown.
            const next = epoch.load(.monotonic) + 1;
            epoch.store(if (stop_workers) stopped else if (next == stopped) 0 else next, .release);
            p.io.futexWake(u32, &epoch.raw, end - prev);
        }
        prev = end;
    }
}

pub fn stop(p: *Pool) void {
    p.signal(p.running, true);
    for (p.threads[0..p.running]) |t| t.join();
}

fn work(p: *Pool, slot: usize) void {
    work_loop: while (true) {
        var i: usize = p.next.fetchAdd(1, .monotonic);
        for (p.jobs) |*j| {
            if (i < j.count) {
                j.execute(i, slot);
                continue :work_loop;
            }
            i -= j.count;
        }
        return;
    }
}

fn awaitChange(p: *Pool, c: *const Counter, was: u32) u32 {
    const limit = if (tuning) p.spins.load(.monotonic) else @import("tune").spins;
    for (0..limit) |_| {
        const v = c.load(.acquire);
        if (v != was) return v;
        std.atomic.spinLoopHint();
    }
    while (c.load(.acquire) == was) p.io.futexWaitUncancelable(u32, &c.raw, was);
    return c.load(.acquire);
}

// The high bits hold the last slot allowed to join, the low byte counts
// workers inside work(). A wake can arrive late, even during a new job.
// Claim the current dispatch before touching the job slice.
const joined = std.math.maxInt(u8);
comptime {
    std.debug.assert(host.max_workers - 1 <= joined);
}

fn enter(p: *Pool, slot: usize) bool {
    var state = p.pending.load(.monotonic);
    while (slot <= state >> 8) {
        state = p.pending.cmpxchgWeak(state, state + 1, .acquire, .monotonic) orelse return true;
    }
    return false;
}

fn worker(p: *Pool, id: u16, slot: usize, epoch: *const Counter) void {
    host.place(id, false);
    var seq: u32 = 0;
    while (true) {
        seq = p.awaitChange(epoch, seq);
        if (seq == stopped) return;
        if (!p.enter(slot)) continue;
        p.work(slot);
        if (p.pending.fetchSub(1, .acq_rel) == 1) p.io.futexWake(u32, &p.pending.raw, 1);
    }
}

// The per-token transforms have disjoint outputs. Small batches stay on
// the caller to avoid a barrier on the decode path.
pub fn tokens(p: ?*Pool, n: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize) void) void {
    if (p == null or n < 8 or p.?.active == 0) {
        for (0..n) |i| f(ctx, i);
        return;
    }
    const Task = struct {
        fn apply(j: *const Job, i: usize) void {
            const arg: *const @TypeOf(ctx) = @ptrCast(@alignCast(j.data.ptr));
            f(arg.*, i);
        }
    };
    p.?.run(.{ .data = std.mem.asBytes(&ctx), .out = &.{}, .stride = 0, .count = n, .kernel = Task.apply });
}

pub fn run(p: *Pool, j: Job) void {
    p.runMany(&.{j});
}

// Independent projections sharing one input can use the same wake/barrier.
pub fn runMany(p: *Pool, jobs: []const Job) void {
    std.debug.assert(jobs.len != 0);
    if (comptime q4.Dot.sdot.available()) {
        if (jobs[0].zip.prepare) |prepare| return prepare(p, jobs);
    }
    p.dispatch(jobs);
}

// Each pair addresses the low and high nibbles of one, two or four stripe words.
// Pack once per dispatch, shared by Q/K/V/gate or both MLP projections.
fn interleave(p: *Pool, comptime k: usize, comptime n: usize, comptime mode: Mode, jobs: []const Job) void {
    const half = comptime mode.words() * 4;
    const step = comptime if (mode.mmla() or mode.words() == 1) 2 else 1;
    const pairs = (n + step - 1) / step;
    const x = jobs[0].x;
    std.debug.assert(x.len == n);
    var codes: [pairs * step * k]i8 align(64) = undefined;
    var next: usize = 0;
    for (0..k / 256) |g| {
        for (0..128 / half) |i| {
            const off = g * 256 + i * half;
            // SMMLA consumes two tokens at a time. Repeat the last input
            // for odd widths, but only correct and store real outputs.
            inline for (0..pairs) |pair| {
                inline for (0..2) |high| {
                    const pos = off + high * 128;
                    inline for (0..step) |lane| {
                        const b = @min(pair * step + lane, n - 1);
                        codes[next..][0..half].* = x[b].q[pos..][0..half].*;
                        next += half;
                    }
                }
            }
        }
    }
    var batch: [4]Job = undefined;
    var up: Job = undefined;
    for (jobs, batch[0..jobs.len]) |job, *j| {
        std.debug.assert(job.x.ptr == x.ptr and job.x.len == n and job.zip.prepare == jobs[0].zip.prepare);
        j.* = job;
        j.zip.codes = &codes;
        if (job.up) |u| {
            std.debug.assert(jobs.len == 1 and u.x.ptr == x.ptr and u.zip.prepare == job.zip.prepare);
            up = u.*;
            up.zip.codes = &codes;
            j.up = &up;
        }
    }
    p.dispatch(batch[0..jobs.len]);
}

fn dispatch(p: *Pool, jobs: []const Job) void {
    const active = if (jobs[0].workers != 0) jobs[0].workers - 1 else p.active;
    if (active == 0 or (jobs.len == 1 and jobs[0].count == 1)) {
        for (jobs) |*j| for (0..j.count) |i| j.execute(i, 0);
        return;
    }
    p.jobs = jobs;
    p.next.store(0, .monotonic);
    p.pending.store(active << 8, .release);
    p.signal(active, false);
    p.work(0);
    // Every task has been claimed. Close entry and count the workers
    // still using jobs in the same operation.
    var left = p.pending.fetchAnd(joined, .acq_rel) & joined;
    while (left != 0) left = p.awaitChange(&p.pending, left);
}

test "SwiGLU matches scalar exp at reduction boundaries, outliers and tails" {
    var rng = std.Random.DefaultPrng.init(52);
    var gate: [67]f32 = undefined;
    var up: [67]f32 = undefined;
    var want: [67]f32 = undefined;
    for (0..256) |_| {
        for (&gate, &up) |*g, *u| {
            g.* = (rng.random().float(f32) - 0.5) * 32;
            u.* = rng.random().float(f32) - 0.5;
        }
        for ([_]f32{ 0x1p-13, std.math.ln2 / 2.0, 1.5 * std.math.ln2, 80 }, 0..) |v, i| {
            gate[i] = v;
            gate[4 + i] = -v;
        }
        gate[16] = 100;
        gate[17] = -100;
        gate[18] = -128.0 * std.math.ln2;
        gate[19] = 18;
        gate[20] = -0.00007;
        for (&gate, &up, &want) |g, u, *y| y.* = g / (1 + @exp(-g)) * u;
        swiglu(&gate, &up);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&gate));
    }
}

test "a streamed up slab only gates its own rows including a short last job" {
    const rows = 48;
    const stride = 128;
    const a = std.testing.allocator;
    const data = try a.alignedAlloc(u8, .@"64", rows * (6656 / 256 * 132));
    defer a.free(data);
    @memset(data, 1);
    const x = try a.alloc(q4.Input, 2);
    defer a.free(x);
    for (x) |*v| {
        v.q = @splat(1);
        v.sums = @splat(256);
        v.scale = 0.25;
    }
    var gate: [stride * 2]f32 = @splat(2);
    var up: [stride * 2]f32 = @splat(0);
    var task = matrix(6656, comptime q4.Dot.native(q4.width), .stripe2, 0, 32, null, data, x, up[16..], stride);
    task.gate = gate[16..];
    var p: Pool = .{ .io = std.testing.io };
    p.run(task);
    var expected: [stride * 2]f32 = @splat(2);
    for (0..2) |b| {
        const offset = b * stride + 16;
        swiglu(expected[offset..][0..rows], up[offset..][0..rows]);
    }
    try std.testing.expectEqualSlices(f32, &expected, &gate);
}

test "phase switches leave the extra workers asleep and join them on stop" {
    const Task = struct {
        fn add(counts: *[37]u32, i: usize) void {
            counts[i] += 1;
        }
    };
    for ([_]usize{ 1, 2, 4 }) |small| {
        var pool: Pool = .{ .io = std.testing.io };
        try pool.startSplit(&@as([4]u16, @splat(host.any)), small);
        defer pool.stop();
        var counts: [37]u32 = @splat(0);
        for (0..100) |_| {
            pool.use(4);
            tokens(&pool, counts.len, &counts, Task.add);
            const epoch = pool.epoch[1].load(.acquire);
            pool.use(small);
            tokens(&pool, counts.len, &counts, Task.add);
            try std.testing.expectEqual(epoch, pool.epoch[1].load(.acquire));
        }
        for (counts) |count| try std.testing.expectEqual(200, count);
    }
}

test "job teams wake only the requested prefix and preserve the phase team" {
    const Task = struct {
        fn run(j: *const Job, i: usize) void {
            j.out[i] += 1;
        }
    };
    var pool: Pool = .{ .io = std.testing.io };
    try pool.startTeams(&@as([6]u16, @splat(host.any)), &.{ 4, 2, 1, 2 });
    defer pool.stop();
    pool.use(4);
    var out: [31]f32 = @splat(0);
    for (0..100) |_| {
        for ([_]u8{ 6, 1, 2, 0 }) |workers| {
            const last = pool.epoch[3].load(.acquire);
            pool.run(.{ .data = &.{}, .out = &out, .stride = 0, .count = out.len, .kernel = Task.run, .workers = workers });
            try std.testing.expectEqual(last + @as(u32, @intFromBool(workers == 6)), pool.epoch[3].load(.acquire));
        }
    }
    for (out) |v| try std.testing.expectEqual(400, v);
}

test "late workers can only enter an open dispatch on their team" {
    var p: Pool = .{ .io = std.testing.io };
    p.pending.store(3 << 8, .release);
    try std.testing.expect(p.enter(3));
    try std.testing.expectEqual(1, p.pending.fetchAnd(joined, .acq_rel) & joined);
    try std.testing.expect(!p.enter(2));
    try std.testing.expectEqual(1, p.pending.fetchSub(1, .acq_rel));
    try std.testing.expect(!p.enter(1));

    p.pending.store(1 << 8, .release);
    try std.testing.expect(!p.enter(3));
    try std.testing.expect(p.enter(1));
    try std.testing.expectEqual(257, p.pending.fetchSub(1, .acq_rel));
    try std.testing.expectEqual(0, p.pending.fetchAnd(joined, .acq_rel) & joined);
}
