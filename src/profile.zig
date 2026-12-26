// Decode wall time, in nanoseconds. Only the thread dispatching the real
// graph reads the clock. Each interval belongs to exactly one stage.
const std = @import("std");
const Io = std.Io;
const Profile = @This();

pub const Part = enum { target, draft, record };
pub const Stage = enum {
    embed,
    norm,
    quant,
    qkv,
    local,
    global,
    out,
    ffn,
    down,
    features,
    conv_proj,
    conv,
    transition,
    head,
    rerank,
    setup,
    wait,
};

const Times = std.enums.EnumFieldStruct(Stage, u64, 0);
target: Times = .{},
draft: Times = .{},
record: Times = .{},
loop_ns: u64 = 0,
full_passes: usize = 0,

pub const Timer = struct {
    totals: *Times,
    prev: Io.Timestamp,
    waited: u64,

    pub fn lap(t: *Timer, comptime stage: Stage, now: Io.Timestamp, waited: u64) void {
        const elapsed: u64 = @intCast(t.prev.durationTo(now).toNanoseconds());
        // Weights.take measures only the blocking part of a streamed read.
        const wait = waited - t.waited;
        t.totals.wait += wait;
        @field(t.totals, @tagName(stage)) += elapsed - wait;
        t.prev = now;
        t.waited = waited;
    }
};

pub fn begin(p: *Profile, comptime part: Part, now: Io.Timestamp, waited: u64) Timer {
    return .{ .totals = &@field(p, @tagName(part)), .prev = now, .waited = waited };
}

test "stage times exclude weight waits and include repeated visits" {
    const at = Io.Timestamp.fromNanoseconds;
    var p: Profile = .{};
    var t = p.begin(.draft, at(10), 8);
    t.lap(.ffn, at(20), 8);
    t.lap(.down, at(25), 8);
    t.lap(.ffn, at(40), 13);
    t = p.begin(.target, at(50), 13);
    t.lap(.ffn, at(100), 53);
    try std.testing.expectEqualDeep(Times{ .ffn = 20, .down = 5, .wait = 5 }, p.draft);
    try std.testing.expectEqualDeep(Times{ .ffn = 10, .wait = 40 }, p.target);
    try std.testing.expectEqualDeep(Times{}, p.record);
}
