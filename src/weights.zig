// A pass visits each section once, from layer 0 through the vocabulary.
// With DFlash the vocabulary is also read between target passes.
const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
const L = @import("layout.zig");
const linux = std.os.linux;
const os = @import("builtin").os.tag;
const host = @import("host.zig");
const q4 = @import("q4.zig");
const Weights = @This();
const begin = L.parts[1].start;
const head = L.parts[L.last + 1];
pub const scan_bytes = head.end() - begin;
const slab = tune.slab;
const Slot = struct {
    free: Io.Event = .is_set,
    ready: Io.Event = .unset,
    bytes: []u8,
    err: ?anyerror = null,
};
io: Io,
file: Io.File,
direct: ?i32 = null,
packed_rows: usize,
stripes: bool = false,
mapping: ?Io.File.MemoryMap = null,
vocab: ?Io.File.MemoryMap = null,
cold: usize = 1,
slots: [2]Slot = undefined,
reader: ?std.Thread = null,
cancel: std.atomic.Value(bool) = .init(false),
index: usize = 0,
read_bytes: usize = 0,

pub fn init(a: std.mem.Allocator, io: Io, file: Io.File, packed_rows: usize, budget: usize, draft: bool) !Weights {
    var w: Weights = .{ .io = io, .file = file, .packed_rows = packed_rows };
    errdefer w.deinit();
    const hot = draft and budget >= head.len and budget < scan_bytes;
    const prefix = if (hot) budget - head.len else budget;
    while (w.cold < L.parts.len and L.parts[w.cold].end() - begin <= prefix) w.cold += 1;
    if (w.cold < L.parts.len) {
        for (&w.slots) |*s| s.* = .{ .bytes = try a.alignedAlloc(u8, .fromByteUnits(L.page), slab) };
        if (os == .macos) _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1));
        if (os == .linux) {
            // A separate description keeps unaligned embedding reads buffered.
            // Reopen the same inode even if an update replaced the pack.
            var path: [48]u8 = undefined;
            const name = std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{file.handle}, 0) catch unreachable;
            const fd = linux.open(name, .{ .DIRECT = true, .CLOEXEC = true }, 0);
            if (linux.errno(fd) == .SUCCESS) w.direct = @intCast(fd);
        }
    }
    if (hot) w.vocab = try map(io, file, head.start, head.len);
    if (w.cold > 1) w.mapping = try map(io, file, begin, L.parts[w.cold - 1].end() - begin);
    return w;
}

fn map(io: Io, file: Io.File, start_at: usize, len: usize) !Io.File.MemoryMap {
    return Io.File.MemoryMap.create(io, file, .{
        .offset = start_at,
        .len = len,
        .protection = .{ .read = true, .write = false },
        .populate = true,
    });
}

pub fn mappedBytes(w: *const Weights) usize {
    return (if (w.mapping) |m| m.memory.len else 0) + (if (w.vocab) |m| m.memory.len else 0);
}

pub fn deinit(w: *Weights) void {
    w.stop();
    if (os == .linux) if (w.direct) |fd| {
        _ = linux.close(fd);
    };
    if (os == .macos and w.cold < L.parts.len) _ = std.c.fcntl(w.file.handle, std.c.F.NOCACHE, @as(c_int, 0));
    if (w.mapping) |*mm| mm.destroy(w.io);
    if (w.vocab) |*mm| mm.destroy(w.io);
}

pub fn embed(w: *Weights, id: u32, out: *[L.h]f32) !void {
    if (id >= L.vocab) return error.InvalidToken;
    const groups = L.h / 256;
    const rows = L.tileRows(L.vocab, w.packed_rows);
    const tile = L.parts[0].start + (id / rows) * rows * groups * 132;
    const row = id % rows;
    var codes: [groups]q4.Code = undefined;
    var params: [groups]q4.Param = undefined;
    try L.readAt(w.io, w.file, tile + row * @sizeOf(@TypeOf(codes)), std.mem.asBytes(&codes));
    try L.readAt(w.io, w.file, tile + rows * groups * 128 + row * @sizeOf(@TypeOf(params)), std.mem.asBytes(&params));
    for (&codes, &params, 0..) |*code, p, g| q4.unpack(out[g * 256 ..][0..256], code, p);
}

pub fn start(w: *Weights, first: usize, logits: bool) !void {
    const end: usize = if (!logits) L.base(L.layers - 1) + 5 else if (w.vocab != null) L.last + 1 else L.parts.len;
    if (@max(w.cold, first) >= end) return;
    w.index = 0;
    w.cancel.store(false, .release);
    for (&w.slots) |*s| s.* = .{ .bytes = s.bytes };
    w.reader = try std.Thread.spawn(.{}, produce, .{ w, @max(first, w.cold), end });
}

pub fn stop(w: *Weights) void {
    const thread = w.reader orelse return;
    w.cancel.store(true, .release);
    for (&w.slots) |*s| s.free.set(w.io);
    thread.join();
    w.reader = null;
}

fn chunk(w: *const Weights, s: L.Section) usize {
    if (s.k == 0) return s.len;
    const size = s.tile(if (w.stripes) 16 else w.packed_rows);
    const aligned = size * (L.page / std.math.gcd(size, L.page));
    const step = if (aligned <= slab) aligned else size;
    return slab / step * step;
}

fn produce(w: *Weights, first: usize, end: usize) void {
    host.place(tune.reader, true);
    var i: usize = 0;
    for (L.parts[first..end]) |s| {
        var pos = s.start;
        const step = w.chunk(s);
        while (pos < s.end()) {
            const slot = &w.slots[i % 2];
            slot.free.waitUncancelable(w.io);
            slot.free.reset();
            if (w.cancel.load(.acquire)) return;
            const n = @min(s.end() - pos, step);
            // A device can require stricter alignment or reject direct I/O.
            // On a partial read retry the entire slab through the regular fd.
            const bypass = if (os == .linux and w.direct != null) blk: {
                const bytes = std.mem.alignForward(usize, n, L.page);
                const got = linux.pread(w.direct.?, slot.bytes.ptr, bytes, @intCast(pos));
                break :blk linux.errno(got) == .SUCCESS and got >= n;
            } else false;
            if (!bypass) L.readAt(w.io, w.file, pos, slot.bytes[0..n]) catch |err| {
                slot.err = err;
                slot.ready.set(w.io);
                return;
            };
            slot.ready.set(w.io);
            if (os == .linux and !bypass) {
                _ = linux.fadvise(w.file.handle, @intCast(pos), @intCast(n), linux.POSIX_FADV.DONTNEED);
            }
            pos += n;
            i += 1;
        }
    }
}

// Bytes are borrowed until release. Section ids and offsets follow the
// same fixed schedule as produce(), including the short last tile group.
pub fn take(w: *Weights, id: usize, offset: usize) ![]const u8 {
    const s = L.parts[id];
    if (id == L.last + 1) if (w.vocab) |m| return m.memory[offset..head.len];
    if (id < w.cold) return w.mapping.?.memory[s.start - begin + offset .. s.end() - begin];
    const slot = &w.slots[w.index % 2];
    slot.ready.waitUncancelable(w.io);
    slot.ready.reset();
    if (slot.err) |err| return err;
    const n = @min(s.len - offset, w.chunk(s));
    w.read_bytes += n;
    return slot.bytes[0..n];
}

pub fn release(w: *Weights, id: usize) void {
    if (id < w.cold or (id == L.last + 1 and w.vocab != null)) return;
    w.slots[w.index % 2].free.set(w.io);
    w.index += 1;
}

test "mapped and streamed tiles agree, early stop joins, truncation propagates" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "sparse", .{ .read = true });
    defer f.close(io);
    const s = L.parts[2];
    try f.setLength(io, s.end());
    try f.writePositionalAll(io, "tile", s.start);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var mapped = try init(a, io, f, 128, s.end() - begin, false);
    defer mapped.deinit();
    var stream = try init(a, io, f, 128, 0, true);
    defer stream.deinit();
    try stream.start(2, false);
    const from_disk = try stream.take(2, 0);
    try std.testing.expectEqualSlices(u8, from_disk, (try mapped.take(2, 0))[0..from_disk.len]);
    try std.testing.expectEqualStrings("tile", from_disk[0..4]);
    stream.release(2);
    stream.stop();
    try stream.start(3, false);
    try std.testing.expectError(error.ShortRead, stream.take(3, 0));
}

test "a multi-slab down projection keeps tile boundaries and a short tail" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "down", .{ .read = true });
    defer f.close(io);
    const id = L.base(0) + 8;
    const s = L.parts[id];
    try f.setLength(io, s.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, f, 128, 0, false);
    defer w.deinit();
    for ([_]bool{ true, false }) |stripes| {
        w.stripes = stripes;
        const step = w.chunk(s);
        try std.testing.expect(step > 0 and step <= slab);
        try std.testing.expectEqual(0, step % s.tile(if (stripes) 16 else 128));
        var pos: usize = 0;
        while (pos < s.len) : (pos += step) {
            const tag: u8 = @intCast(pos / step + 1);
            try f.writePositionalAll(io, &.{tag}, s.start + pos);
            try f.writePositionalAll(io, &.{~tag}, s.start + @min(pos + step, s.len) - 1);
        }
        try w.start(id, false);
        pos = 0;
        while (pos < s.len) {
            const bytes = try w.take(id, pos);
            const tag: u8 = @intCast(pos / step + 1);
            try std.testing.expectEqual(@min(s.len - pos, step), bytes.len);
            try std.testing.expectEqual(tag, bytes[0]);
            try std.testing.expectEqual(~tag, bytes[bytes.len - 1]);
            pos += bytes.len;
            w.release(id);
        }
        w.stop();
    }
}
