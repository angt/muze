// One candidate after each suffix of one to four committed tokens.
const std = @import("std");
const Predictor = @This();
pub const contexts = [_]usize{ 256, 32768 };

// Price in thousandths of one single-token pass. These are the two
// cold-start priors used below, before any history has been scored.
pub fn tier(price: i64) enum { weak, strong, learned, off } {
    if (price * 16 < 1000) return .weak;
    if (price < 500) return .strong;
    if (price < 1000) return .learned;
    return .off;
}

// High hash bits select a slot. A tag collision can only waste a proposal.
const Entry = packed struct(u32) { tag: u12 = 0, token: u18 = 0, strength: u2 = 0 };

const Score = struct {
    hits: u64 = 0,
    count: u8 = 0,

    fn add(s: *Score, hit: bool) void {
        s.hits = s.hits << 1 | @intFromBool(hit);
        s.count = @min(64, s.count + 1);
    }

    fn useful(s: Score, price: u16, strong: bool) bool {
        // A one-token match seen once needs evidence before we use it.
        if (s.count == 0) return strong and switch (tier(price)) {
            .weak, .strong => true,
            else => false,
        };
        return @as(u32, @popCount(s.hits)) * 1000 > price * (s.count + 1);
    }
};

table: [4][4096]Entry = @splat(@splat(.{})),
keys: [4]u32 = @splat(0),
len: usize = 0,
scores: [4][2]Score = @splat(@splat(.{})),
pending: ?struct { order: usize, repeated: usize, token: u32 } = null,
fallback: Score = .{},
guess: ?u32 = null,
pause: u8 = 0,
space: u32,

pub fn push(p: *Predictor, token: u32) void {
    // Score the history candidate even if verification was skipped.
    if (p.pending) |g| {
        p.scores[g.order][g.repeated].add(g.token == token);
        p.pending = null;
    }
    if (p.guess) |id| {
        p.fallback.add(id == token);
        p.guess = null;
    }
    for (p.keys[0..p.len], 0..) |key, i| {
        const e = &p.table[i][key >> 20];
        const tag: u12 = @truncate(key);
        if (e.tag == tag and e.token == token) {
            e.strength +|= 1;
        } else if (e.tag == tag and e.strength > 1) {
            e.strength -= 1;
        } else e.* = .{ .tag = tag, .token = @intCast(token), .strength = 1 };
    }
    var prev: u32 = 0;
    for (&p.keys) |*key| {
        const old = key.*;
        key.* = (prev ^ token) *% 0x9e3779b9;
        prev = old;
    }
    p.len = @min(p.len + 1, p.keys.len);
}

pub fn propose(p: *Predictor, block: []u32, carry: ?u32, price: ?u16) usize {
    if (block.len < 2) return 1;
    var i = p.len;
    while (i != 0) {
        i -= 1;
        const key = p.keys[i];
        const e = p.table[i][key >> 20];
        if (e.tag != @as(u12, @truncate(key)) or e.strength == 0) continue;
        const repeated = @intFromBool(e.strength > 1);
        p.pending = .{ .order = i, .repeated = repeated, .token = e.token };
        if (p.scores[i][repeated].useful(price orelse 0, i != 0 or repeated != 0)) {
            block[1] = e.token;
            return 2;
        }
        break;
    }

    // Pay for weak guesses only on cheap pairs. Start with one hit in
    // sixteen, then let observed hits fund further attempts.
    if (price) |cost| {
        if (cost == 1000) return 1;
        if (p.pause != 0) {
            p.pause -= 1;
            return 1;
        }
        const s = p.fallback;
        if (s.count < 16) {
            if (tier(cost) != .weak) return 1;
        } else if (s.hits & 0xffff == 0 or !s.useful(cost, false)) {
            p.fallback = .{};
            p.pause = 15;
            return 1;
        }
    }
    // A weak match or a space can start a new chain after a hit.
    block[1] = carry orelse if (p.pending) |g| g.token else p.space;
    p.guess = block[1];
    return 2;
}

// A pair costs one pass plus a premium and saves one pass on a hit.
// Compare the extra time per thousand singles to the recent hit rate.
pub const Timing = struct {
    mapped: usize = 0,
    single: Samples = .{},
    pair: Samples = .{},
    singles: usize = 0,
    pairs: usize = 0,

    const Samples = struct {
        us: [3]u64 = @splat(0),
        fn add(s: *Samples, us: u64) void {
            s.us = .{ s.us[1], s.us[2], us };
        }
        fn median(s: Samples) ?u64 {
            const a, const b, const c = s.us;
            if (a == 0) return null;
            return @max(@min(a, b), @min(@max(a, b), c));
        }
    };

    pub fn record(t: *Timing, mapped: usize, n: usize, us: i64) void {
        if (t.mapped != mapped) t.* = .{ .mapped = mapped };
        const elapsed: u64 = @intCast(@max(1, us));
        if (n == 1) {
            t.single.add(elapsed);
            t.pairs = 0;
            t.singles += 1;
            if (t.singles == 32) t.pair = .{};
        } else if (n == 2) {
            // Wider blocks are priced by Spec, not by the pair premium.
            t.pair.add(elapsed);
            t.singles = 0;
            t.pairs += 1;
        }
    }

    pub fn price(t: Timing, estimates: [2][2]u32, pos: usize) u16 {
        // Occasionally refresh the baseline even in a run of cheap pairs.
        if (t.pairs >= 15) return 1000;
        const span = contexts[1] - contexts[0];
        const offset: u64 = @min(span, pos -| contexts[0]);
        var cpu: [2]u64 = undefined;
        for (&cpu, estimates[0], estimates[1]) |*v, lo, hi|
            v.* = ((span - offset) * lo + offset * hi) / span;
        // The build measures compute. Storage can dominate both widths.
        // Until we have both medians, charge the full extra CPU time
        // against the observed pass, whichever width we have sampled.
        const single = t.single.median();
        const pair = t.pair.median();
        if (single != null and pair != null) return premium(single.?, pair.?);
        const extra = cpu[1] -| cpu[0];
        const base = @max(cpu[0], single orelse ((pair orelse 0) -| extra));
        return premium(base, base + extra);
    }

    pub fn premium(single: u64, pair: u64) u16 {
        if (single == 0 or pair >= 2 * single) return 1000;
        return @intCast(((pair -| single) * 1000 + single - 1) / single);
    }
};

// A wider block costs one pass and saves one pass per accepted proposal.
// Choose the width whose measured pass cost leaves the most tokens per
// millisecond at the recent hit rate. Widths match the tuned cost table.
pub const Spec = struct {
    pub const widths = [_]usize{ 1, 2, 4, 8, 16 };
    pub const max_width = widths[widths.len - 1];
    pub const samples = 256;

    hits: u32 = 0,
    trials: u32 = 0,
    pending: ?u32 = null,

    // Score the first repeat even when we decline to verify it. A later
    // pair proposal may overwrite the block before the next draw.
    pub fn select(s: *Spec, costs: [widths.len]u32, block: []const u32) usize {
        s.pending = if (block.len > 1) block[1] else null;
        return if (s.pending != null) s.width(costs, block.len) else 1;
    }

    pub fn observe(s: *Spec, id: u32, proposals: []const u32) void {
        const guess = s.pending orelse return;
        const hit = id == guess;
        s.add(hit);
        s.pending = if (hit and proposals.len > 1) proposals[1] else null;
    }

    pub fn add(s: *Spec, hit: bool) void {
        s.hits += @intFromBool(hit);
        s.trials += 1;
        if (s.trials >= samples) {
            s.hits = (s.hits + 1) / 2;
            s.trials = (s.trials + 1) / 2;
        }
    }

    // One miss and one hit before any evidence: start near a pair.
    pub fn rate(s: Spec) f64 {
        return (@as(f64, @floatFromInt(s.hits)) + 1) / (@as(f64, @floatFromInt(s.trials)) + 2);
    }

    // A pass commits its own draw and then every proposal that matches, so
    // the expected number of committed tokens is 1 + p + p^2 + ... over k.
    pub fn width(s: Spec, costs: [widths.len]u32, cap: usize) usize {
        const p = s.rate();
        var best: usize = 1;
        var best_rate: f64 = 0;
        for (widths, costs) |k, cost| {
            if (cost == 0 or k > cap) continue;
            var expected: f64 = 1;
            var term: f64 = 1;
            for (1..k) |_| {
                term *= p;
                expected += term;
            }
            const gain = expected / @as(f64, @floatFromInt(cost));
            if (gain > best_rate) {
                best_rate = gain;
                best = k;
            }
        }
        return best;
    }
};

test "skipped repeats can recover and only reached guesses count" {
    const costs = [5]u32{ 265, 297, 330, 606, 847 };
    var s: Spec = .{};
    const block = [_]u32{ 1, 2, 3, 4, 5 };
    for (0..7) |_| {
        const n = s.select(costs, &block);
        s.observe(99, block[1..n]);
    }
    try std.testing.expectEqual(1, s.select(costs, &block));
    s.observe(2, &.{});
    try std.testing.expectEqual(2, s.select(costs, &block));
    s.observe(2, block[1..2]);
    s.observe(99, &.{});
    try std.testing.expectEqual(2, s.hits);
    try std.testing.expectEqual(9, s.trials);

    s = .{ .hits = 64, .trials = 64 };
    try std.testing.expectEqual(4, s.select(costs, &block));
    s.observe(2, block[1..4]);
    s.observe(99, block[2..4]);
    try std.testing.expectEqual(65, s.hits);
    try std.testing.expectEqual(66, s.trials);
    try std.testing.expect(s.pending == null);
}

test "speculation width follows the measured pass cost and hit rate" {
    const costs = [5]u32{ 265, 297, 330, 606, 847 };
    var s: Spec = .{};
    try std.testing.expectEqual(4, s.width(costs, 16));
    for (0..8) |_| s.add(true);
    try std.testing.expectEqual(4, s.width(costs, 16));
    for (0..20) |_| s.add(true);
    try std.testing.expectEqual(16, s.width(costs, 16));
    for (0..40) |_| s.add(false);
    try std.testing.expectEqual(4, s.width(costs, 16));
    for (0..64) |_| s.add(false);
    try std.testing.expectEqual(2, s.width(costs, 16));
    for (0..110) |_| s.add(false);
    try std.testing.expectEqual(1, s.width(costs, 16));
    const hot: Spec = .{ .hits = 64, .trials = 64 };
    try std.testing.expectEqual(16, hot.width(costs, 16));
    try std.testing.expectEqual(8, hot.width(costs, 8));
    try std.testing.expectEqual(4, hot.width(costs, 5));
    try std.testing.expectEqual(1, hot.width(@splat(0), 16));
}

test "a rejected branch supplies at most one guess and never enters history" {
    var p: Predictor = .{ .space = 220 };
    var b = [_]u32{ 2, 0 };
    for ([_]u32{ 1, 2, 3, 5, 2, 4, 1, 2 }) |token| p.push(token);
    try std.testing.expectEqual(2, p.propose(&b, 9, 14));
    try std.testing.expectEqual(3, b[1]); // longer match
    p.push(8);
    try std.testing.expectEqual(2, p.propose(&b, 9, 14));
    try std.testing.expectEqual(9, b[1]);
    p.push(7);
    p.push(8);
    try std.testing.expectEqual(2, p.propose(&b, null, null));
    try std.testing.expectEqual(7, b[1]); // 8 was followed by 7, never by 9
    try std.testing.expectEqual(1, p.propose(b[0..1], 9, null));
}

test "learn from skipped history matches without counting bonus tokens" {
    var p: Predictor = .{ .space = 220 };
    var b = [_]u32{ 1, 0 };
    for ([_]u32{ 1, 2, 3, 4, 5, 1 }) |token| p.push(token);
    try std.testing.expectEqual(1, p.propose(&b, null, 200));
    p.push(2);
    p.push(6);
    p.push(3);
    b[0] = 3;
    try std.testing.expectEqual(2, p.propose(&b, null, 200));
    try std.testing.expectEqual(4, b[1]);
    p.push(4);
    try std.testing.expectEqual(2, p.scores[0][0].count);
    try std.testing.expectEqual(3, p.scores[0][0].hits);
}

test "unprofitable guesses pause and retry, explicit pairs still work" {
    var p: Predictor = .{ .space = 220 };
    var b = [_]u32{ 0, 0 };
    for (0..32) |i| {
        p.push(@intCast(i));
        try std.testing.expectEqual(if (i < 16) @as(usize, 2) else 1, p.propose(&b, 999, 14));
    }
    p.push(32);
    try std.testing.expectEqual(2, p.propose(&b, null, 14));
    try std.testing.expectEqual(p.space, b[1]);
    p.push(33);
    try std.testing.expectEqual(1, p.propose(&b, 999, 500));
    p.push(34);
    try std.testing.expectEqual(2, p.propose(&b, 999, null));
}

test "pair cost tracks context, ignores one stall and resets after a mapping change" {
    const us = [2][2]u32{ .{ 144700, 146610 }, .{ 200000, 300000 } };
    var t: Timing = .{};
    try std.testing.expectEqual(14, t.price(us, 0));
    try std.testing.expectEqual(500, t.price(us, 1 << 20));
    for (0..3) |_| t.record(0, 2, 2000000);
    try std.testing.expectEqual(53, t.price(us, 32768));
    for (0..3) |_| t.record(1, 1, 2000000);
    try std.testing.expectEqual(50, t.price(us, 32768));
    for ([_]i64{ 2100000, 60000000, 2050000 }) |v| t.record(1, 2, v);
    try std.testing.expectEqual(50, t.price(us, 256));
    for (0..32) |_| t.record(1, 1, 2000000);
    try std.testing.expectEqual(1, t.price(us, 256));
    t.record(2, 2, 146610);
    try std.testing.expectEqual(14, t.price(us, 256));
    for (0..14) |_| t.record(2, 2, 146610);
    try std.testing.expectEqual(1000, t.price(us, 256));
    t.record(2, 1, 144700);
    try std.testing.expectEqual(14, t.price(us, 256));
}
