// Fixed-sample, paired sign test. Screening never contributes a sample.
const std = @import("std");
const host = @import("host.zig");
const Paired = @This();

pub const Check = enum {
    decode,
    prompt,
    prefetch,
    spins,
    cutoff,
    decode_local,
    decode_global,
    decode_long,
    pair_local,
    pair_global,
    pair_long,
    pair_local256,
    pair_global256,
    prompt_local,
    prompt_global,
    prompt_long,
    decode_local256,
    decode_global256,
    prompt_local256,
    prompt_global256,
    decode_pin,
    prompt_pin,
    decode_qkv,
    decode_out,
    decode_ffn,
    decode_down,
    decode_head,
    decode_mix,
    pair_qkv,
    pair_out,
    pair_ffn,
    pair_down,
    pair_head,
    pair_mix,
    prompt_qkv,
    prompt_out,
    prompt_ffn,
    prompt_down,
    prompt_mix,
    verify4,
    verify5,
    verify5_down,
    verify6,
    verify7,
    verify5_zip,
    verify6_zip,
    verify7_zip,
    verify8,
    verify8_sdot,
    verify4_lane,
    verify5_lane,
    verify6_lane,
    verify7_lane,
    verify8_lane,
    verify12,
    verify16,
    short_pair,
    long_pair,
};

used: std.EnumSet(Check) = .empty,

// Choose the shortest test with <=5% family-wise error (both tails,
// all checks) and >=80% power for a 90% block winner. Exact binomial
// sums, assuming independent signs. No repeated looks or retries.
const design = blk: {
    @setEvalBranchQuota(10000);
    var fair = 1;
    var total = 1;
    var wins = 1;
    for (1..65) |n| {
        fair *= 2;
        total *= 10;
        wins *= 9;
        var choose = 1;
        var tail = 0;
        var power = 0;
        var weight = wins;
        for (0..n) |losses| {
            tail += choose;
            if (20 * 2 * std.enums.values(Check).len * tail > fair) break;
            power += choose * weight;
            if (5 * power >= 4 * total) break :blk .{ .n = n, .losses = losses };
            choose = @divExact(choose * (n - losses), losses + 1);
            weight = @divExact(weight, 9);
        }
    }
    @compileError("paired test exceeds the available random order bits");
};
pub const count = design.n;
pub const trim = design.losses;
pub const needed = count - trim;
const Sample = [2]i64;
const Series = [count]Sample;

// One ABBA or BAAB block has equal mean positions for both alternatives.
fn block(trial: anytype, i: usize) Sample {
    var t: Sample = .{ 0, 0 };
    for ([_]usize{ i, 1 - i, 1 - i, i }) |j| {
        const elapsed = trial.time(j);
        if (elapsed <= 0) return .{ 0, 0 };
        t[j] += elapsed;
    }
    return t;
}

pub fn measure(p: *Paired, io: std.Io, check: Check, trial: anytype) ?Series {
    if (p.used.contains(check)) @panic("repeated tuning decision");
    p.used.insert(check);
    _ = trial.time(0);
    _ = trial.time(1);
    var order: u64 = undefined;
    io.random(std.mem.asBytes(&order));
    const faults = host.pageIns();
    var samples: Series = undefined;
    for (&samples) |*s| {
        s.* = block(trial, order & 1);
        order >>= 1;
        if (@min(s[0], s[1]) <= 0 or host.pageIns() != faults) {
            std.debug.print("  {s:<16}  inconclusive (clock or page-ins)\n", .{@tagName(check)});
            return null;
        }
    }
    return samples;
}

const Result = struct {
    wins: usize = 0,
    losses: usize = 0,
    old: i64 = 0,
    new: i64 = 0,

    fn passed(r: Result) bool {
        return r.wins >= needed and r.new < r.old;
    }
};

fn score(samples: Series) Result {
    var r: Result = .{};
    for (samples) |s| {
        r.wins += @intFromBool(s[1] < s[0]);
        r.losses += @intFromBool(s[1] > s[0]);
        r.old += s[0];
        r.new += s[1];
    }
    return r;
}

pub fn faster(p: *Paired, io: std.Io, check: Check, trial: anytype) bool {
    const r = score(p.measure(io, check, trial) orelse return false);
    const delta = 100 * @as(f64, @floatFromInt(r.new - r.old)) / @as(f64, @floatFromInt(r.old));
    const verdict = if (r.passed()) "wins" else if (r.losses >= needed and r.new > r.old) "keep (slower)" else "keep (inconclusive)";
    std.debug.print("  {s:<16}  {d:2}/{d} faster  time {d:7.2}%  {s}\n", .{
        @tagName(check), r.wins, count, delta, verdict,
    });
    return r.passed();
}

test "all fair sign patterns respect the risk per build" {
    const patterns = @as(usize, 1) << count;
    var hits: usize = 0;
    for (0..patterns) |bits| hits += @intFromBool(@popCount(bits) >= needed);
    try std.testing.expect(hits != 0 and hits * 2 * std.enums.values(Check).len * 20 <= patterns);
}

test "ties, one lucky run and a slower total cannot win" {
    var samples: Series = @splat(.{ 10, 10 });
    samples[0][1] = 1;
    try std.testing.expect(!score(samples).passed());
    @memset(samples[0 .. needed - 1], .{ 10, 9 });
    try std.testing.expect(!score(samples).passed());
    samples[needed - 1][1] = 9;
    try std.testing.expect(score(samples).passed());
    samples[count - 1][1] = 100;
    try std.testing.expect(!score(samples).passed());
}

test "both orders cancel linear drift" {
    const Clock = struct {
        tick: i64 = 0,
        fn time(c: *@This(), i: usize) i64 {
            c.tick += 1;
            return c.tick + if (i == 0) @as(i64, 10) else 9;
        }
    };
    var c: Clock = .{};
    for (0..2) |i| {
        const t = block(&c, i);
        try std.testing.expectEqual(2, t[0] - t[1]);
    }
}
