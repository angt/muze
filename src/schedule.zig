const std = @import("std");
const q4 = @import("q4.zig");
const L = @import("layout.zig");
const Pool = @import("pool.zig");

// These are the five independent dispatches in a Muse forward pass.
// Fused jobs must keep the same partition and worker team.
pub const Stage = enum(u8) {
    qkv,
    out,
    ffn,
    down,
    head,

    pub fn from(kind: L.Kind) Stage {
        return switch (kind) {
            .query, .key, .value, .gate => .qkv,
            .output => .out,
            .swish, .up => .ffn,
            .down => .down,
            .head => .head,
            else => unreachable,
        };
    }
};
pub const stages = std.enums.values(Stage);
pub const phases = .{ "decode", "pair", "prompt" };
pub const attention = .{ "local", "global", "long" };

pub const Kernel = extern struct {
    dot: q4.Dot = .simd,
    mode: q4.Mode = .stripe2,
    workers: u8 = 0,
    rows: u8 = 0,
    prefetch: u8 = 0,

    pub fn isa(k: Kernel, pair: bool) []const u8 {
        return if (!pair and (k.mode.mmla() or k.mode == .mm4 or k.mode.mm8Tokens() != 0)) "i8mm" else @tagName(k.dot);
    }

    pub fn configured(comptime phase: anytype, comptime prefetch: usize) Kernel {
        return .{ .dot = q4.Dot.native(phase.bytes), .mode = @field(q4.Mode, phase.mode), .rows = phase.rows, .workers = phase.workers, .prefetch = prefetch };
    }

    // Until a small-batch trial wins, preserve the pre-existing stripe4
    // path for short inputs on machines with a tiled prompt kernel.
    pub fn short(k: Kernel) Kernel {
        var result = k;
        if (result.mode.mm8Tokens() != 0) result.mode = .stripe4;
        return result;
    }

    fn from(comptime j: anytype) Kernel {
        if (j.workers == 0) return .{};
        return .{ .dot = @field(q4.Dot, j.isa), .mode = @field(q4.Mode, j.mode), .rows = j.rows, .workers = j.workers, .prefetch = j.prefetch };
    }

    pub fn job(comptime kernel: Kernel, comptime k: usize, head: bool, rows: u8, workers: u8, tile: ?usize, data: []const u8, x: []const q4.Input, out: []f32, stride: usize) Pool.Job {
        const count = data.len / (k / 256 * 132);
        const min: usize = if (tile == null) 16 else 8;
        var block: usize = @max(min, rows);
        while (block > min and block * workers > count) block /= 2;
        if (head) block = @max(block, tile orelse 16);
        const mode = comptime if (kernel.mode == .planar) (if (kernel.dot.bytes() == 64) q4.Mode.stripe4 else q4.Mode.stripe2) else kernel.mode;
        var j = Pool.matrix(k, kernel.dot, mode, kernel.prefetch, block, tile, data, x, out, stride);
        j.workers = workers;
        return j;
    }
};

// Gate/up and down share a kernel, but down has a third as many rows.
// A zero cap keeps the normal partition, including on cross builds.
pub fn limitDown5(j: *Pool.Job, rows: u8) void {
    if (rows == 0 or j.x.len != 5 or j.block <= rows) return;
    const count = j.data.len / (L.f / 256 * 132);
    j.block = rows;
    j.count = (count + rows - 1) / rows;
}

pub const Profile = extern struct {
    jobs: [stages.len]Kernel = @splat(.{}),
    teams: [attention.len]u8 = @splat(0),

    pub fn from(comptime p: anytype) Profile {
        var result: Profile = .{};
        if (@hasField(@TypeOf(p), "jobs")) {
            for (&result.jobs, p.jobs) |*k, j| k.* = Kernel.from(j);
            for (&result.teams, p.teams) |*team, n| team.* = @intCast(n);
        }
        return result;
    }

    pub fn get(p: Profile, stage: Stage, base: Kernel) Kernel {
        const k = p.jobs[@backingInt(stage)];
        return if (k.workers == 0) base else k;
    }

    pub fn maxWorkers(p: Profile) u8 {
        var n: u8 = 0;
        for (p.jobs) |job| n = @max(n, job.workers);
        for (p.teams) |team| n = @max(n, team);
        return n;
    }

    pub fn print(p: Profile, w: *std.Io.Writer) !void {
        for (stages, p.jobs) |stage, k| {
            if (k.workers == 0) continue;
            try w.print("          {s:<7}  {s:<8} {d:3} workers  {s}  {d} rows  prefetch {d}\n", .{ @tagName(stage), k.isa(false), k.workers, @tagName(k.mode), k.rows, k.prefetch });
        }
        inline for (attention, p.teams) |name, workers| {
            if (workers != 0) try w.print("          {s:<7}           {d:3} workers\n", .{ name, workers });
        }
    }
};

// Only override widths that beat the normal phase on this host.
pub const widths = [_]usize{ 4, 5, 6, 7, 8, 12, 16 };
pub const Verify = [widths.len]Kernel;

pub fn verification(comptime t: type) Verify {
    var result: Verify = @splat(.{});
    if (@hasDecl(t, "verify")) {
        for (&result, t.verify) |*k, j| k.* = Kernel.from(j);
    }
    return result;
}

pub fn teamSize(comptime t: type, n: usize) usize {
    inline for (widths, comptime verification(t)) |width, k| {
        if (k.workers != 0 and n == width) return k.workers;
    }
    return t.phase(n).workers;
}

pub fn start(pool: *Pool, comptime t: type) !void {
    const profiles = comptime [3]Profile{ Profile.from(t.decode), Profile.from(t.pair), Profile.from(t.prompt) };
    const teams = comptime boundaries(t.decode.workers, t.prompt.workers, profiles, verification(t));
    try pool.startTeams(&t.cores, &teams);
}

pub const Boundaries = [2 + widths.len + phases.len * (stages.len + attention.len)]usize;

pub fn boundaries(decode: usize, prompt: usize, profiles: [3]Profile, verify: Verify) Boundaries {
    var ids: Boundaries = undefined;
    ids[0..2].* = .{ decode, prompt };
    var i: usize = 2;
    for (profiles) |profile| {
        for (profile.jobs) |job| {
            ids[i] = job.workers;
            i += 1;
        }
        for (profile.teams) |n| {
            ids[i] = n;
            i += 1;
        }
    }
    for (verify) |job| {
        ids[i] = job.workers;
        i += 1;
    }
    return ids;
}

test "width five down jobs keep the final partial stripe and the output stride" {
    const rows = 48;
    var data: [rows * (L.f / 256 * 132)]u8 align(64) = undefined;
    var inputs: [6]q4.Input = undefined;
    var out: [5 * L.h]f32 = undefined;
    var j = Pool.matrix(L.f, .simd, .stripe4, 0, 128, null, &data, &inputs, &out, L.h);
    limitDown5(&j, 32);
    try std.testing.expectEqual(128, j.block);
    j.x = inputs[0..5];
    limitDown5(&j, 0);
    try std.testing.expectEqual(128, j.block);
    limitDown5(&j, 32);
    try std.testing.expectEqual(32, j.block);
    try std.testing.expectEqual(2, j.count);
    try std.testing.expectEqual(L.h, j.stride);
    j.block = 16;
    j.count = 3;
    limitDown5(&j, 32);
    try std.testing.expectEqual(16, j.block);
    try std.testing.expectEqual(3, j.count);
}
