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
        for (0..scores.len / 8) |i| {
            const v: @Vector(8, f32) = scores[i * 8 ..][0..8].*;
            if (t.len == t.limit and @reduce(.Max, v) <= t.items[0].raw) continue;
            for (scores[i * 8 ..][0..8], 0..) |raw, j| {
                if (t.len == t.limit and raw <= t.items[0].raw) continue;
                t.insert(.{ .raw = raw, .id = @intCast(first + i * 8 + j) });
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
    var total: f64 = 0;
    for (list, 0..) |e, i| {
        weights[i] = @exp(@as(f64, cap(e.raw)) - max);
        total += weights[i];
    }
    var mass: f64 = 0;
    for (weights[0..list.len], 0..) |weight, i| {
        mass += weight;
        if (mass >= total * top_p) return i + 1;
    }
    return list.len;
}

// Exponential race, equivalent to Gumbel-max. Give each (position, id)
// its own draw. Proposals and verification share these draws, and a
// rejected suffix consumes no random state. Only target picks are emitted.
pub fn pick(s: Sampler, pos: usize, list: []const Entry) Entry {
    const seed = s.seed orelse return list[0];
    var weights: [k]f64 = undefined;
    const count = nucleus(list, &weights);
    if (count == 1) return list[0];
    var winner: usize = 0;
    var best = std.math.inf(f64);
    for (list[0..count], 0..) |e, i| {
        const key = @as(u64, pos) << 32 | e.id;
        var random = std.Random.SplitMix64.init(seed ^ key);
        const u = (@as(f64, @floatFromInt(random.next() >> 12)) + 0.5) * 0x1p-52;
        const time = -@log(u) / weights[i];
        if (time < best) {
            best = time;
            winner = i;
        }
    }
    return list[winner];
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
