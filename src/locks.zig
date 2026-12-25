// Best-effort locks on the existing read-only mappings. Each slot names
// one stable range. Only the length of its locked prefix can change.
const std = @import("std");
const os = @import("builtin").os.tag;
const posix = std.posix;
const host = @import("host.zig");
const L = @import("layout.zig");
const Locks = @This();
const supported = os == .macos or os == .linux;
const page = std.heap.pageSize;

// Head, two dense DFlash ranges, then the target sections in pass order.
pub const Ranges = [L.parts.len + 1][]const u8;
held: Ranges = @splat(&.{}),
bytes: usize = 0,
peak: usize = 0,
limit: usize = 0,
reason: ?[]const u8 = null,

pub fn init() Locks {
    if (!supported) return .{};
    const cap = posix.getrlimit(.MEMLOCK) catch return .{ .reason = "getrlimit failed" };
    const limit = std.mem.alignBackward(usize, cap.cur, page());
    if (limit == 0) return .{ .reason = "zero lock allowance" };
    return .{ .limit = limit };
}

pub fn draftBytes(l: *const Locks) usize {
    return rounded(l.held[1].len) + rounded(l.held[2].len);
}

fn rounded(n: usize) usize {
    return std.mem.alignForward(usize, n, page());
}

fn trim(l: *Locks, range: *[]const u8, keep: usize) void {
    if (!supported or keep >= range.len) return;
    const tail = range.*[keep..];
    const rc = posix.system.munlock(@ptrCast(@alignCast(tail.ptr)), tail.len);
    if (posix.errno(rc) != .SUCCESS) return;
    l.bytes -= rounded(tail.len);
    range.* = range.*[0..keep];
}

pub fn release(l: *Locks) void {
    if (l.bytes == 0) return;
    for (&l.held) |*range| l.trim(range, 0);
}

// A later mapping check must not restart a failed lock attempt.
pub fn stop(l: *Locks, reason: []const u8) void {
    l.limit = 0;
    l.reason = reason;
    l.release();
}

pub fn retain(l: *Locks, ranges: *Ranges, budget: usize) void {
    var left = std.mem.alignBackward(usize, @min(budget, l.limit), page());
    // Drop streamed sections first, including any holes in a mapped layer.
    for (ranges, &l.held) |*want, *have| {
        want.* = want.*[0..@min(want.len, left)];
        left -= rounded(want.len);
        l.trim(have, want.len);
    }
}

pub fn resize(l: *Locks, ranges: *Ranges, budget: usize) void {
    l.acquire(ranges, budget, host.normalPressure);
}

fn acquire(l: *Locks, ranges: *Ranges, budget: usize, comptime normal: fn () bool) void {
    if (!supported or l.limit == 0) return;
    const cap = @min(budget, l.limit);
    if (cap < page()) return l.stop("no lock budget");
    l.retain(ranges, cap);
    var step = rounded(@import("tune").slab);
    for (ranges, &l.held) |want, *have| {
        while (have.len < want.len) {
            if (!normal()) return l.stop("memory pressure");
            const end = @min(want.len, have.len + step);
            const chunk = want[have.len..end];
            if (l.bytes + rounded(chunk.len) > cap) return;
            const err = posix.errno(posix.system.mlock(@ptrCast(@alignCast(chunk.ptr)), chunk.len));
            if (err != .SUCCESS) {
                if (os == .linux) _ = std.os.linux.munlock(chunk.ptr, chunk.len);
                // Other locks may have already consumed part of the allowance.
                if (err == .NOMEM and chunk.len > page()) {
                    step = rounded(chunk.len / 2);
                    continue;
                }
                l.limit = l.bytes;
                l.reason = std.enums.tagName(posix.E, err) orelse "mlock failed";
                return;
            }
            l.bytes += rounded(chunk.len);
            l.peak = @max(l.peak, l.bytes);
            have.* = want[0..end];
        }
    }
    if (!normal()) l.stop("memory pressure");
}

test "lock caps, shared head priority and switching a mapped section to streaming" {
    if (!supported or !host.normalPressure()) return error.SkipZigTest;
    const p = page();
    var locks = init();
    if (locks.limit < 4 * p) return error.SkipZigTest;
    locks.limit = 4 * p;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "weights", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, 6 * p);
    var view = try std.Io.File.MemoryMap.create(io, file, .{
        .len = 6 * p,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer view.destroy(io);
    defer locks.release();
    const mem = view.memory;
    var ranges: Ranges = @splat(&.{});
    ranges[0] = mem[0 .. p - 1];
    ranges[1] = mem[p .. 3 * p];
    ranges[3] = mem[3 * p .. 5 * p];
    ranges[4] = mem[5 * p ..];
    const all = ranges;
    locks.resize(&ranges, 6 * p);
    if (locks.bytes == 0) return error.SkipZigTest;
    try std.testing.expectEqual(4 * p, locks.bytes);
    try std.testing.expectEqual(p, locks.held[3].len);
    ranges = all;
    ranges[3] = &.{};
    locks.resize(&ranges, 4 * p);
    try std.testing.expectEqual(0, locks.held[3].len);
    try std.testing.expectEqual(p, locks.held[4].len);
    locks.resize(&ranges, 3 * p - 1);
    try std.testing.expectEqual(2 * p, locks.bytes);
    try std.testing.expectEqual(p, locks.draftBytes());
    ranges = all;
    locks.retain(&ranges, 4 * p);
    try std.testing.expectEqual(2 * p, locks.bytes);
    ranges[0] = &.{};
    locks.retain(&ranges, 4 * p);
    try std.testing.expectEqual(p, locks.bytes);
    locks.release();
    try std.testing.expectEqual(0, locks.bytes);
}

test "pressure releases a partial lock and later checks cannot restart it" {
    if (!supported or !host.normalPressure()) return error.SkipZigTest;
    const p = page();
    var locks = init();
    if (locks.limit < 2 * p) return error.SkipZigTest;
    const mem = try std.heap.page_allocator.alloc(u8, 2 * p);
    defer std.heap.page_allocator.free(mem);
    defer locks.release();
    var ranges: Ranges = @splat(&.{});
    ranges[0] = mem[0..p];
    ranges[1] = mem[p..];
    const Pressure = struct {
        var calls: usize = 0;
        fn normal() bool {
            calls += 1;
            return calls == 1;
        }
    };
    locks.acquire(&ranges, mem.len, Pressure.normal);
    if (locks.peak == 0) return error.SkipZigTest;
    try std.testing.expectEqual(p, locks.peak);
    try std.testing.expectEqualStrings("memory pressure", locks.reason.?);
    try std.testing.expectEqual(0, locks.bytes);
    locks.resize(&ranges, mem.len);
    try std.testing.expectEqual(0, locks.bytes);
    try std.testing.expectEqual(0, locks.limit);
}
