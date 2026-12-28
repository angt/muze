// Fixed Muse decoding. Logit softcapping is monotone, so first rank the
// raw head outputs and evaluate tanh only on the short list.
const std = @import("std");
const Sampler = @This();
pub const k = 64;
const top_p = 0.95;
seed: ?u64, // null selects greedy decoding

pub fn cap(raw: f32) f32 {
    return 20 * std.math.tanh(raw * (0.19611613513818404 / 20.0));
}

pub const Entry = struct {
    raw: f32,
    id: u32,

    pub fn better(_: void, a: Entry, b: Entry) bool {
        return a.raw > b.raw or (a.raw == b.raw and a.id < b.id);
    }
};

// One bounded heap per worker and output position. The worst candidate
// sits at the root. Ties are ordered by token id regardless of scheduling.
pub const Top = struct {
    items: [k]Entry align(128) = undefined,
    len: usize = 0,
    limit: usize,

    fn insert(t: *Top, e: Entry) void {
        if (std.math.isNan(e.raw)) return;
        if (t.limit == 1 and t.len == 1) {
            const old = t.items[0];
            if (e.raw <= old.raw and e.id >= old.id) return;
            const x = cap(e.raw);
            const y = cap(old.raw);
            if (x > y or (x == y and e.id < old.id)) t.items[0] = e;
            return;
        }
        if (t.len < t.limit) {
            var i = t.len;
            t.len += 1;
            while (i != 0) {
                const parent = (i - 1) / 2;
                if (!Entry.better({}, t.items[parent], e)) break;
                t.items[i] = t.items[parent];
                i = parent;
            }
            t.items[i] = e;
            return;
        }
        if (!Entry.better({}, e, t.items[0])) return;
        var i: usize = 0;
        while (2 * i + 1 < t.len) {
            var child = 2 * i + 1;
            if (child + 1 < t.len and Entry.better({}, t.items[child], t.items[child + 1])) child += 1;
            if (!Entry.better({}, e, t.items[child])) break;
            t.items[i] = t.items[child];
            i = child;
        }
        t.items[i] = e;
    }

    pub fn feed(t: *Top, first: usize, scores: []const f32) void {
        std.debug.assert(scores.len % 8 == 0);
        // Once full, the threshold can only rise. Later ids lose ties.
        if (t.len < t.limit or first < t.items[0].id) {
            for (scores, first..) |raw, id| t.insert(.{ .raw = raw, .id = @intCast(id) });
            return;
        }
        const threshold: @Vector(8, f32) = @splat(t.items[0].raw);
        for (0..scores.len / 8) |i| {
            const v: @Vector(8, f32) = scores[i * 8 ..][0..8].*;
            var mask: u8 = @bitCast(v > threshold);
            while (mask != 0) : (mask &= mask - 1) {
                const j = i * 8 + @ctz(mask);
                t.insert(.{ .raw = scores[j], .id = @intCast(first + j) });
            }
        }
    }

    pub fn merge(t: *Top, other: *const Top) void {
        for (other.items[0..other.len]) |e| t.insert(e);
    }

    pub fn sort(t: *Top) !void {
        if (t.len != t.limit) return error.InvalidLogits;
        std.mem.sortUnstable(Entry, t.items[0..t.len], {}, Entry.better);
    }
};

fn nucleus(list: []const Entry, weights: *[k]f64) usize {
    // Temperature 1.0, followed by top-k then top-p. Keep the token
    // crossing the threshold. No normalization is needed for the race.
    const max: f64 = cap(list[0].raw);
    weights[0] = 1;
    var total: f64 = 1;
    for (list[1..], 1..) |e, i| {
        weights[i] = @exp(@as(f64, cap(e.raw)) - max);
        // Even if all remaining tokens tie the runner-up, the first wins alone.
        if (i == 1 and weights[i] * @as(f64, @floatFromInt(list.len - 1)) < 1 - top_p) return 1;
        total += weights[i];
    }
    var mass: f64 = 0;
    for (weights[0..list.len], 0..) |weight, i| {
        mass += weight;
        if (mass >= total * top_p) return i + 1;
    }
    return list.len;
}

// The DFlash-2 selector already produces conditional logits at T=1.
// Keep the full sorted shortlist, including its low-probability tail.
fn draftWeights(list: []const Entry, weights: *[k]f64) usize {
    const max: f64 = list[0].raw;
    weights[0] = 1;
    for (list[1..], 1..) |e, i| {
        weights[i] = @exp(@as(f64, e.raw) - max);
        if (weights[i] == 0) return i; // Underflow. All later weights are zero too.
    }
    return list.len;
}

pub fn propose(s: Sampler, pos: usize, list: []const Entry) Entry {
    const seed = s.seed orelse return list[0];
    var weights: [k]f64 = undefined;
    const count = draftWeights(list, &weights);
    return race(seed, pos, list[0..count], weights[0..count]);
}

pub fn pick(s: Sampler, pos: usize, list: []const Entry) Entry {
    const seed = s.seed orelse return list[0];
    var weights: [k]f64 = undefined;
    const count = nucleus(list, &weights);
    return race(seed, pos, list[0..count], weights[0..count]);
}

pub fn uniform(seed: u64, pos: usize, id: u32) f64 {
    const key = @as(u64, pos) << 32 | id;
    var random = std.Random.SplitMix64.init(seed ^ key);
    return (@as(f64, @floatFromInt(random.next() >> 12)) + 0.5) * 0x1p-52;
}

// Exponential race, equivalent to Gumbel-max. Give each (position, id)
// its own draw. Proposals and verification share these draws, and a
// rejected suffix consumes no random state. Only target picks are emitted.
fn race(seed: u64, pos: usize, list: []const Entry, weights: []const f64) Entry {
    if (list.len == 1) return list[0];
    var winner: usize = 0;
    var best = std.math.inf(f64);
    for (list, weights, 0..) |e, weight, i| {
        const u = uniform(seed, pos, e.id);
        // -log(u) >= 1-u. Only possible winners need a log and division.
        if (1 - u > best * weight) continue;
        const time = -@log(u) / weight;
        if (time < best) {
            best = time;
            winner = i;
        }
    }
    return list[winner];
}

test "DFlash-2 samples raw scores, including the tail, without changing target draws" {
    const s: Sampler = .{ .seed = 42 };
    const row = [_]Entry{ .{ .id = 5, .raw = 103 }, .{ .id = 9, .raw = 100 } };
    var weights: [k]f64 = undefined;
    try std.testing.expectEqual(2, draftWeights(&row, &weights));
    try std.testing.expectApproxEqAbs(@exp(@as(f64, -3)), weights[1], 1e-14);
    var tail: usize = 0;
    for (0..10000) |pos| {
        const target = s.pick(pos, &row);
        if (s.propose(pos, &row).id == 9) tail += 1;
        try std.testing.expectEqual(target, s.pick(pos, &row));
    }
    // exp(-3) / (1 + exp(-3)) is just below 5%. A top-p filter would drop it.
    try std.testing.expect(tail > 350 and tail < 600);
    const wide = [_]Entry{ .{ .id = 5, .raw = 0 }, .{ .id = 9, .raw = -1000 } };
    try std.testing.expectEqual(1, draftWeights(&wide, &weights));
}

test "parallel top-k matches full vocabulary sort, including ties" {
    const vocab = 202048;
    const a = std.testing.allocator;
    const all = try a.alloc(Entry, vocab);
    defer a.free(all);
    var prng = std.Random.DefaultPrng.init(57);
    var heaps: [7]Top = @splat(.{ .limit = k });
    for (0..vocab / 64) |i| {
        var row: [64]f32 = undefined;
        for (&row, all[i * 64 ..][0..64], 0..) |*x, *e, j| {
            x.* = @as(f32, @floatFromInt(prng.random().int(i16))) / 512;
            e.* = .{ .id = @intCast(i * 64 + j), .raw = x.* };
        }
        heaps[(i * 5) % 7].feed(i * 64, &row);
    }
    var top: Top = .{ .limit = k };
    for (&heaps) |*t| top.merge(t);
    try top.sort();
    std.mem.sortUnstable(Entry, all, {}, Entry.better);
    try std.testing.expectEqualSlices(Entry, all[0..k], &top.items);
}

test "top-p keeps the crossing token, races match normalized probabilities" {
    var flat: [k]Entry = undefined;
    for (&flat, 0..) |*e, i| e.* = .{ .id = @intCast(i), .raw = 0 };
    var w: [k]f64 = undefined;
    try std.testing.expectEqual(61, nucleus(&flat, &w));
    const dist = [_]Entry{ .{ .id = 2, .raw = 7 }, .{ .id = 9, .raw = 0 }, .{ .id = 8, .raw = -30 } };
    try std.testing.expectEqual(2, nucleus(&dist, &w));
    const s: Sampler = .{ .seed = 42 };
    var hits: usize = 0;
    for (0..20000) |pos| {
        const id = s.pick(pos, &dist).id;
        try std.testing.expect(id == 2 or id == 9);
        hits += @intFromBool(id == 2);
    }
    const p = 1.0 / (1.0 + @exp(-@as(f64, cap(7))));
    try std.testing.expectApproxEqAbs(p, @as(f64, @floatFromInt(hits)) / 20000, 0.015);
    const original = s.pick(7, &flat);
    _ = s.pick(8, &dist);
    try std.testing.expectEqual(original, s.pick(7, &flat));
    try std.testing.expectEqual(1, nucleus(&.{ .{ .id = 2, .raw = 100 }, .{ .id = 3, .raw = -100 } }, &w));
}

test "greedy keeps earliest softcap tie across workers" {
    var a: Top = .{ .limit = 1 };
    var b: Top = .{ .limit = 1 };
    a.feed(8, &.{ 0, 3000, 0, 1, 2, 3, 4, 5 });
    b.feed(0, &.{ 0, 2000, 0, 1, 2, 3, 4, 5 });
    a.merge(&b);
    try std.testing.expectEqual(1, a.items[0].id);
}

test "sparse masks keep ascending ids, skip NaNs and handle earlier tiles" {
    const nan = std.math.nan(f32);
    var top: Top = .{ .limit = 3 };
    top.feed(16, &.{ 0, 0, 0, 0, 0, 0, 0, 0 });
    top.feed(24, &.{ 1, nan, 0, 1, 0, 0, nan, 1 });
    top.feed(8, &.{ 0, 1, 0, 0, nan, 0, 0, 0 });
    try top.sort();
    try std.testing.expectEqual(9, top.items[0].id);
    try std.testing.expectEqual(24, top.items[1].id);
    try std.testing.expectEqual(27, top.items[2].id);
}

test "pruned race matches every draw of the full race" {
    var random = std.Random.DefaultPrng.init(77);
    var items: [k]Entry = undefined;
    for (0..4096) |pos| {
        const s: Sampler = .{ .seed = random.random().int(u64) };
        const list = items[0..if (pos % 2 == 0) k else 16];
        const span: f32 = @floatFromInt(pos % 128);
        for (list, 0..) |*e, i| e.* = .{ .raw = span * random.random().float(f32), .id = @intCast(i) };
        if (pos % 3 == 0) list[0].raw += 200;
        std.mem.sortUnstable(Entry, list, {}, Entry.better);

        var weights: [k]f64 = undefined;
        var total: f64 = 0;
        for (list, 0..) |e, i| {
            weights[i] = @exp(@as(f64, cap(e.raw)) - cap(list[0].raw));
            total += weights[i];
        }
        var best = std.math.inf(f64);
        var mass: f64 = 0;
        var expected = list[0];
        for (list, 0..) |e, i| {
            var rng = std.Random.SplitMix64.init(s.seed.? ^ (@as(u64, pos) << 32 | e.id));
            const u = (@as(f64, @floatFromInt(rng.next() >> 12)) + 0.5) * 0x1p-52;
            const time = -@log(u) / weights[i];
            if (time < best) {
                best = time;
                expected = e;
            }
            mass += weights[i];
            if (mass >= total * top_p) break;
        }
        try std.testing.expectEqual(expected, s.pick(pos, list));
    }
}
