//! One target-only conversation. The caller owns the engine and supplies
//! separate scratch for one token ID per context slot. While the session
//! is live, run all forwards through it. Sampling stays with the caller.
//! Use .none, .{ .rank = 1 } or .{ .logits = scores } for the last row.
//! Reset before switching conversations. This does not reset sampler state.
const std = @import("std");
const Engine = @import("engine.zig");
const L = @import("layout.zig");
const Session = @This();

engine: *Engine,
tokens: []u32,
len: usize = 0,
oldest: usize = 0,

pub fn init(e: *Engine, storage: []u32) !Session {
    if (e.features.len != 0 or e.cache.tree != null) return error.DraftSession;
    if (storage.len < e.cache.capacity) return error.ContextExceeded;
    e.pos = 0;
    return .{ .engine = e, .tokens = storage[0..e.cache.capacity] };
}

pub fn reset(s: *Session) void {
    s.len = 0;
    s.oldest = 0;
    s.engine.pos = 0;
}

// A token at 'start' needs the preceding window-1 local entries. The
// oldest surviving entry cannot move backwards on consecutive rewinds.
fn reusable(previous: []const u32, ids: []const u32, oldest: usize, last: bool) usize {
    const common = std.mem.findDiff(u32, previous, ids) orelse ids.len;
    const start = @min(common, ids.len - @as(usize, @intFromBool(last)));
    return if (oldest <= start + 1 -| L.window) start else 0;
}

/// Submit the entire tokenized transcript. Return the number of skipped
/// rows. Recompute the final row when scores for a cached prompt are needed.
pub fn prefill(s: *Session, ids: []const u32, output: Engine.Output) !usize {
    if (ids.len == 0 or ids.len > s.tokens.len) return error.ContextExceeded;
    const start = reusable(s.tokens[0..s.len], ids, s.oldest, output != .none);
    try s.write(start, ids[start..], output);
    return start;
}

/// Append committed tokens without rescanning the transcript.
pub fn append(s: *Session, ids: []const u32, output: Engine.Output) !void {
    if (ids.len == 0 or ids.len > s.tokens.len - s.len) return error.ContextExceeded;
    try s.write(s.len, ids, output);
}

fn write(s: *Session, start: usize, ids: []const u32, output: Engine.Output) !void {
    const e = s.engine;
    if (e.pos != s.len or e.cache.tree != null) return error.InvalidSession;
    if (output == .rank and output.rank != 1) return error.InvalidRank;
    for (ids) |id| if (id >= L.vocab) return error.InvalidToken;

    // A failed pass can already have overwritten some layers of the ring.
    errdefer s.reset();
    e.pos = start;
    const end = start + ids.len;
    while (e.pos < end) {
        const next = @min(end, e.pos + e.batch);
        try e.forward(ids[e.pos - start .. next - start], if (next == end) output else .none);
    }
    @memcpy(s.tokens[start..end], ids);
    s.len = end;
    const slots = e.cache.local.len / 39; // same ring stride as attendLocal
    s.oldest = @max(if (start == 0) 0 else s.oldest, end -| slots);
}

test "reuse exact IDs and replay a requested score" {
    const a = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectEqual(4, reusable(&a, &.{ 1, 2, 3, 4, 5 }, 0, true));
    try std.testing.expectEqual(2, reusable(&a, &.{ 1, 2, 5, 4 }, 0, true));
    try std.testing.expectEqual(0, reusable(&a, &.{ 2, 3, 4 }, 0, true));
    try std.testing.expectEqual(1, reusable(&a, a[0..2], 0, true));
    try std.testing.expectEqual(3, reusable(&a, &a, 0, true));
    try std.testing.expectEqual(4, reusable(&a, &a, 0, false));
    try std.testing.expectEqual(0, reusable(&a, a[0..1], 0, true));
}

test "an edit must retain all local history for its first new query" {
    const a: [L.window + 32]u32 = @splat(1);
    const oldest = 17;
    const first = oldest + L.window - 1;
    try std.testing.expectEqual(first, reusable(&a, a[0 .. first + 1], oldest, true));
    try std.testing.expectEqual(0, reusable(&a, a[0..first], oldest, true));
    try std.testing.expectEqual(0, reusable(a[0 .. first + 1], a[0..first], oldest, true));
}

test "session validates a turn before changing its position" {
    var e: Engine = undefined;
    e.features = &.{};
    e.cache.tree = null;
    e.cache.capacity = 4;
    var storage: [4]u32 = .{ 7, 8, 9, 0 };
    try std.testing.expectError(error.ContextExceeded, Session.init(&e, storage[0..3]));
    var s = try Session.init(&e, &storage);
    e.pos = 3;
    s.len = 3;
    try std.testing.expectError(error.ContextExceeded, s.append(&.{ 1, 2 }, .none));
    try std.testing.expectError(error.ContextExceeded, s.prefill(&.{}, .none));
    try std.testing.expectError(error.InvalidToken, s.prefill(&.{ 7, L.vocab }, .none));
    try std.testing.expectError(error.InvalidRank, s.prefill(&.{ 7, 8 }, .{ .rank = 2 }));
    try std.testing.expectEqual(3, e.pos);
    try std.testing.expectEqual(3, s.len);
    e.pos = 2;
    try std.testing.expectError(error.InvalidSession, s.append(&.{1}, .none));
    s.reset();
    try std.testing.expectEqual(0, e.pos);
    try std.testing.expectEqual(0, s.len);
}
