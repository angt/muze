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
        return if (!pair and (k.mode == .mm4 or k.mode.mm8Tokens() != 0)) "i8mm" else @tagName(k.dot);
    }

    pub fn configured(comptime phase: anytype, comptime prefetch: usize) Kernel {
        return .{ .dot = q4.Dot.native(phase.bytes), .mode = @field(q4.Mode, phase.mode), .rows = phase.rows, .workers = phase.workers, .prefetch = prefetch };
    }

    pub fn job(comptime kernel: Kernel, comptime k: usize, comptime head: bool, rows: u8, workers: u8, tile: ?usize, data: []const u8, x: []const q4.Input, out: []f32, stride: usize) Pool.Job {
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

pub const Profile = extern struct {
    jobs: [stages.len]Kernel = @splat(.{}),
    teams: [attention.len]u8 = @splat(0),

    pub fn from(comptime p: anytype) Profile {
        var result: Profile = .{};
        if (@hasField(@TypeOf(p), "jobs")) {
            for (&result.jobs, p.jobs) |*k, j| {
                if (j.workers != 0) k.* = .{ .dot = @field(q4.Dot, j.isa), .mode = @field(q4.Mode, j.mode), .rows = j.rows, .workers = j.workers, .prefetch = j.prefetch };
            }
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
            try w.print("        {s:<7}  {s:<8} {d:3} workers  {s}  {d} rows  prefetch {d}\n", .{ @tagName(stage), k.isa(false), k.workers, @tagName(k.mode), k.rows, k.prefetch });
        }
        inline for (attention, p.teams) |name, workers| {
            if (workers != 0) try w.print("        {s:<7}           {d:3} workers\n", .{ name, workers });
        }
    }
};

pub fn start(pool: *Pool, comptime t: type) !void {
    const teams = comptime blk: {
        var ids: [phases.len * (1 + stages.len + attention.len)]usize = undefined;
        var i: usize = 0;
        for (phases) |name| {
            const phase = @field(t, name);
            const profile = Profile.from(phase);
            ids[i] = phase.workers;
            i += 1;
            for (profile.jobs) |job| {
                ids[i] = job.workers;
                i += 1;
            }
            for (profile.teams) |n| {
                ids[i] = n;
                i += 1;
            }
        }
        break :blk ids;
    };
    try pool.startTeams(&t.cores, &teams);
}
