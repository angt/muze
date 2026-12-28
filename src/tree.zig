// One bit per verification row, including the anchor. Parents always precede
// children, so each path gives the committed rows in their original order.
const std = @import("std");
const Sampler = @import("sampler.zig");
const Tree = @This();

paths: [16]u16 = @splat(1),

fn bit(i: usize) u16 {
    return @as(u16, 1) << @intCast(i);
}

pub fn depth(t: *const Tree, row: usize) usize {
    return @popCount(t.paths[row]) - 1;
}

pub fn sees(t: *const Tree, row: usize, key: usize) bool {
    return t.paths[row] & bit(key) != 0;
}

pub fn child(t: *const Tree, row: usize, ids: []const u32, id: u32) ?usize {
    for (row + 1..ids.len) |i| {
        if (ids[i] == id and t.paths[i] == t.paths[row] | bit(i)) return i;
    }
    return null;
}

const Choice = struct {
    id: u32,
    chance: f64,

    fn best(row: *const [16]Choice) usize {
        var i: usize = 0;
        for (row[1..], 1..) |c, j| {
            if (c.chance > row[i].chance or (c.chance == row[i].chance and c.id < row[i].id)) i = j;
        }
        return i;
    }
};

pub const Builder = struct {
    tree: Tree = .{},
    branched: bool = false,
    reach: [16]f64 = @splat(1),
    choices: [15][16]Choice = undefined,
    best: [15]usize = undefined,

    // The drafter supplies one shortlist per depth. Each additional row goes
    // to the most likely remaining continuation across all current parents.
    pub fn append(b: *Builder, i: usize, sampler: Sampler, pos: usize, entries: [16]Sampler.Entry) u32 {
        const last = i - 1;
        const row = &b.choices[last];
        for (row, entries) |*c, entry| {
            var score: f64 = entry.raw;
            // Equivalent to the sampler's keyed exponential race.
            if (sampler.seed) |seed| score -= @log(-@log(Sampler.uniform(seed, pos, entry.id)));
            c.* = .{ .id = entry.id, .chance = score };
        }
        b.best[last] = Choice.best(row);
        const peak = row[b.best[last]].chance;
        // Soften the selector's confidence only for estimating path reach.
        // Neither the target's scores nor its random draws change.
        var sum: f64 = 0;
        for (row) |*c| {
            c.chance = @exp((c.chance - peak) / 1.5);
            sum += c.chance;
        }
        for (row) |*c| c.chance *= b.reach[last] / sum;

        // Prefer continuing the chain on ties. Only the chosen parent needs
        // a new best child, so no shortlist has to be sorted.
        var parent = last;
        for (0..last) |p| {
            if (b.choices[p][b.best[p]].chance > b.choices[parent][b.best[parent]].chance) parent = p;
        }
        const winner = &b.choices[parent][b.best[parent]];
        b.reach[i] = winner.chance;
        b.tree.paths[i] = b.tree.paths[parent] | bit(i);
        b.branched = b.branched or parent != last;
        winner.chance = -1;
        b.best[parent] = Choice.best(&b.choices[parent]);
        return winner.id;
    }
};

test "straight paths share the sampler's position and token draws" {
    var entries: [16]Sampler.Entry = undefined;
    for (&entries, 0..) |*entry, i| entry.* = .{ .id = @intCast(i + 100), .raw = -@as(f32, @floatFromInt(i / 2)) * 0.3 };
    for ([_]?u64{ null, 0, 42, 0x8899aabbccddeeff }) |seed| {
        const s = Sampler{ .seed = seed };
        for (0..256) |pos| {
            var b: Builder = .{};
            try std.testing.expectEqual(s.propose(pos, &entries).id, b.append(1, s, pos, entries));
        }
    }
}

test "all draft widths keep confident chains and spend spare rows on alternatives" {
    const s = Sampler{ .seed = null };
    var sharp: [16]Sampler.Entry = undefined;
    var flat: [16]Sampler.Entry = undefined;
    for (&sharp, &flat, 0..) |*a, *b, i| {
        a.* = .{ .id = @intCast(i), .raw = if (i == 0) 0 else -80 };
        b.* = .{ .id = @intCast(15 - i), .raw = 0 };
    }
    var chain: Builder = .{};
    var fan: Builder = .{};
    var ids: [16]u32 = undefined;
    ids[0] = 100;
    for (1..16) |i| {
        try std.testing.expectEqual(0, chain.append(i, s, i, sharp));
        try std.testing.expect(!chain.branched);
        try std.testing.expectEqual(i, chain.tree.depth(i));
        ids[i] = fan.append(i, s, 1, flat);
        try std.testing.expectEqual(i - 1, ids[i]);
        try std.testing.expectEqual(i > 1, fan.branched);
        try std.testing.expectEqual(1, fan.tree.depth(i));
        try std.testing.expectEqual(@as(?usize, i), fan.tree.child(0, ids[0 .. i + 1], ids[i]));
    }
}

test "identical tokens under different parents follow different paths" {
    var t: Tree = .{};
    t.paths[0..5].* = .{ 1, 3, 5, 13, 19 };
    const ids = [_]u32{ 1, 10, 11, 21, 21 };
    try std.testing.expectEqual(@as(?usize, 3), t.child(2, &ids, 21));
    try std.testing.expectEqual(@as(?usize, 4), t.child(1, &ids, 21));
    try std.testing.expect(t.child(0, &ids, 21) == null);
}
