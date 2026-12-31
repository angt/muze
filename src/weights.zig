// A pass visits each section once, from layer 0 through the vocabulary.
// With DFlash the vocabulary is also read between target passes.
const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
const L = @import("layout.zig");
const linux = std.os.linux;
const os = @import("builtin").os.tag;
const host = @import("host.zig");
const Locks = @import("locks.zig");
const q4 = @import("q4.zig");
const Weights = @This();
const begin = L.parts[1].start;
const head = L.parts[L.last + 1];
const output = L.parts[L.base(0) + 5];
const down = L.parts[L.base(0) + 8];
pub const scan_bytes = head.end() - begin;
const slab = tune.slab;
const Slot = struct {
    free: Io.Event = .is_set,
    ready: Io.Event = .unset,
    bytes: []u8 = &.{},
    err: ?anyerror = null,
};
io: Io,
file: Io.File,
direct: ?i32 = null,
packed_rows: usize,
stripes: bool = false,
mapping: ?Io.File.MemoryMap = null,
draft: bool = false,
hot_head: bool = false,
cold: usize = 1,
outputs: usize = 0,
ffns: usize = 0,
mapped: usize = 0,
low: usize = 0,
automatic: ?struct { allocator: std.mem.Allocator, fixed: usize } = null,
locks: Locks = .{},
assistant: [2][]const u8 = @splat(&.{}),
restore: usize = 0,
evicted: bool = false,
quiet: u8 = 0,
passes: usize = 0,
page_ins: usize = 0,
target_end: ?usize = null,
slots: [2]Slot = @splat(.{}),
reader: ?std.Thread = null,
second: ?std.Thread = null,
trials: [16]ReaderTrial = @splat(.{}),
sample: ?struct { width: usize, start: Io.Timestamp } = null,
cancel: std.atomic.Value(bool) = .init(false),
index: usize = 0,
read_bytes: usize = 0,
wait_ns: ?u64 = null,
prefill: ?[]align(L.page) u8 = null,

pub fn init(a: std.mem.Allocator, io: Io, file: Io.File, packed_rows: usize, budget: usize, draft: bool) !Weights {
    var w: Weights = .{ .io = io, .file = file, .packed_rows = packed_rows, .draft = draft };
    errdefer w.deinit();
    w.split(budget);
    if (w.cold > 1 or w.hot_head) {
        // One view from byte zero covers sparse embedding lookups and
        // avoids nonzero section offsets on Windows. Reserve the whole
        // file so a later pass can restore a full mapping after memory
        // frees, without touching pages outside the hot range.
        const end = try file.length(io);
        w.mapping = try map(Io.Threaded.global_single_threaded.io(), file, end);
        if (w.mapping == null) {
            w.split(0);
        } else {
            // A near-fit scan maps the vocabulary as well. The virtual view
            // lets any prefix mapping grow once the memory budget allows it.
            w.restore = @min(scan_bytes, end -| begin);
        }
    }
    if (w.cold < L.parts.len) try w.streaming(a);
    w.low = w.mapped;
    return w;
}

fn split(w: *Weights, budget: usize) void {
    const previous = w.mapped;
    defer if (w.mapped != previous) {
        w.trials = @splat(.{});
    };
    // Stream outputs and down first. With a larger draft shortfall,
    // split only the SwiGLU pairs we need to, keeping QKV together.
    const gap = scan_bytes -| budget;
    const excess = gap -| L.layers * output.len;
    const per_layer: usize = if (w.draft) 3 else 1;
    w.ffns = if (excess <= per_layer * L.layers * down.len)
        std.math.divCeil(usize, excess, down.len) catch unreachable
    else
        0;
    const rest = gap - w.ffns * down.len;
    w.outputs = if (rest <= head.len + L.layers * output.len)
        @min(L.layers, std.math.divCeil(usize, rest, output.len) catch unreachable)
    else
        0;
    w.hot_head = (w.draft or w.outputs != 0) and budget >= head.len and gap != 0;
    w.mapped = if (w.hot_head) head.len else 0;
    w.cold = 1;
    var pos: usize = begin;
    while (w.cold < L.parts.len) : (w.cold += 1) {
        const s = L.parts[w.cold];
        if (w.hot_head and s.kind == .head) break;
        const bytes = s.end() - pos - if (w.interleaved(w.cold)) s.len else 0;
        if (bytes > budget - w.mapped) break;
        w.mapped += bytes;
        pos = s.end();
    }
    // A feed-forward matrix is almost five times larger than an output.
    // Use the space left at that boundary to keep more outputs in RAM.
    if (w.outputs == L.layers and budget - w.mapped >= output.len) {
        w.outputs -= (budget - w.mapped) / output.len;
        for (0..L.layers) |l| {
            const id = L.base(l) + 5;
            if (id >= w.cold) break;
            if (!w.interleaved(id)) w.mapped += output.len;
        }
    }
}

fn interleaved(w: *const Weights, id: usize) bool {
    if (w.outputs == 0) return false;
    const count = switch (L.parts[id].kind) {
        .output => w.outputs,
        .down => w.ffns,
        // Keep a mapped up projection between two streamed matrices.
        .swish => w.ffns -| L.layers,
        .up => w.ffns -| 2 * L.layers,
        else => return false,
    };
    const layer = (id - 1) / 9;
    // Keep previously streamed layers cold as the count grows.
    comptime std.debug.assert(std.math.gcd(19, L.layers) == 1);
    return layer * 19 % L.layers < count;
}

pub fn isMapped(w: *const Weights, id: usize) bool {
    if (id == L.last + 1 and w.hot_head) return true;
    return id < w.cold and !w.interleaved(id);
}

// On Darwin leave the sequential target scan pageable. Only DFlash
// reuses the vocabulary head between passes.
pub fn useLocks(w: *const Weights) bool {
    return w.automatic != null and (os == .linux or (os == .macos and w.draft)) and
        L.page % std.heap.pageSize() == 0;
}

pub fn beginDecode(w: *Weights, assistant: [2][]const u8) void {
    if (!w.useLocks()) return;
    // Exclude the last prefill pass even if no pages are locked.
    w.page_ins = host.pageIns();
    w.locks = Locks.init();
    if (w.locks.limit == 0) return;
    w.assistant = assistant;
    const plan = host.memory(w.io);
    const fixed = w.automatic.?.fixed;
    if (plan.budget >= scan_bytes + fixed + 2 * slab) w.recover(plan, fixed);
    // Darwin wires the shared head and assistant at the expense of the
    // pageable target. A speculative file-cache allowance cannot pay for it.
    if (os == .macos and !w.canWire(plan, fixed)) return w.locks.stop("insufficient target headroom");
    w.balance(plan, true);
}

fn canWire(w: *const Weights, plan: host.Plan, fixed: usize) bool {
    return plan.budget >= w.mapped +| fixed +| 2 * w.slots[0].bytes.len;
}

fn lockRanges(w: *const Weights, comptime shared_only: bool) Locks.Ranges {
    var ranges: Locks.Ranges = @splat(&.{});
    ranges[1..3].* = w.assistant;
    if (w.mapping) |m| {
        if (w.isMapped(L.last + 1)) ranges[0] = m.memory[head.start..head.end()];
        if (!shared_only) for (L.parts[1 .. L.last + 1], 1..) |s, id| {
            if (w.isMapped(id)) ranges[id + 2] = m.memory[s.start..s.end()];
        };
    }
    return ranges;
}

fn balance(w: *Weights, plan: host.Plan, comptime grow: bool) void {
    if (w.locks.limit == 0) return;
    if (plan.file_limit == 0) return w.locks.stop("memory guard");
    var ranges = w.lockRanges(os == .macos);
    // The fixed cost already includes the whole assistant. Charge only
    // its sparse tables here, since the dense ranges share the lock budget.
    const fixed = w.automatic.?.fixed -| (w.assistant[0].len + w.assistant[1].len);
    const buffers = 2 * w.slots[0].bytes.len;
    const budget = plan.budget -| fixed -| buffers;
    if (grow) {
        w.locks.resize(&ranges, budget);
        // Setup faults include any pages we had to release again.
        w.page_ins = host.pageIns();
    } else {
        w.locks.retain(&ranges, budget);
    }
    if (os == .macos) w.locks.limit = @min(w.locks.limit, w.locks.bytes);
}

fn streaming(w: *Weights, a: std.mem.Allocator) !void {
    if (w.slots[0].bytes.len == 0) {
        for (&w.slots) |*s| s.* = .{ .bytes = try a.alignedAlloc(u8, .fromByteUnits(L.page), slab) };
    }
    if (os == .macos) _ = std.c.fcntl(w.file.handle, std.c.F.NOCACHE, @as(c_int, 1));
    if (os == .linux and w.direct == null) {
        // A separate description keeps unaligned embedding reads buffered.
        // Reopen the same inode even if an update replaced the pack.
        var path: [48]u8 = undefined;
        const name = std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{w.file.handle}, 0) catch unreachable;
        const fd = linux.open(name, .{ .DIRECT = true, .CLOEXEC = true }, 0);
        if (linux.errno(fd) == .SUCCESS) w.direct = @intCast(fd);
    }
}

// A single missing query sample represents an entire ~238 MiB layer.
// Before resizing, also sample the three large FFN matrices. A KV-only
// pass skips the last query and FFN. Sample the final key instead.
fn missingBytes(w: *const Weights, recovering: bool) ?usize {
    const page = std.heap.pageSize();
    const count = 32;
    // Darwin may report 4 KiB kernel pages for a 16 KiB userspace.
    var status: [if (os == .macos) 4 * count else count]u8 = undefined;
    var missing: usize = 0;
    var total: usize = 0;
    for ([_]usize{ 1, 6, 7, 8 }) |part| {
        if (part != 1 and missing == 0 and !recovering) break;
        const layers: usize = if (part == 1) L.layers else L.layers - 1;
        for (0..layers) |l| {
            const id = if (l + 1 == L.layers) final_query + 1 else L.base(l) + part;
            if (id >= w.cold) break;
            if (!w.isMapped(id)) continue;
            const s = L.parts[id];
            const off = std.mem.alignForward(usize, s.start + (if (part == 1) 0 else s.len / 2), page);
            std.posix.mincore(@alignCast(w.mapping.?.memory.ptr + off), count * page, &status) catch return null;
            for (status[0..count]) |v| missing += 1 - (v & 1);
            total += count;
        }
    }
    return if (total == 0) null else w.mapped * missing / total;
}

// Small losses need room for the evicted pages and the two read buffers.
// Keep the larger cut for a scan that is repeatedly faulting in pages.
fn adjusted(mapped: usize, missing: usize, repeated: usize) usize {
    const thrashing = repeated > mapped / 8;
    if (!thrashing and missing <= mapped / 64) return mapped;
    const cut = if (thrashing) @min(mapped, head.start - begin) / 16 else 0;
    return mapped -| @max(cut, missing + 2 * slab);
}

// DFlash reads its own weights and the shared head between target scans.
// Those faults say nothing about whether the target layers stayed resident.
pub fn endTarget(w: *Weights) void {
    const sample = w.sample;
    w.stop();
    if (sample) |t| {
        const ns = t.start.untilNow(w.io, .awake).toNanoseconds();
        w.trials[t.width - 1].record(@intCast(@max(0, ns)));
    }
    if (w.draft and w.automatic != null) w.target_end = host.pageIns();
}

fn targetFaults(w: *Weights, now: usize) usize {
    const end = w.target_end orelse now;
    const faults = end -| w.page_ins;
    w.page_ins = now;
    return if (w.passes >= 2) faults else 0;
}

// A target can be quiet while the assistant is paging. Count the entire
// interval before targetFaults advances the baseline.
fn probe(w: *Weights, now: usize) bool {
    if (!w.evicted or w.restore <= w.mapped or w.passes < 2 or
        now -| w.page_ins > w.mapped / std.heap.pageSize() / 256)
    {
        w.quiet = 0;
        return false;
    }
    w.quiet = (w.quiet + 1) % 4;
    return w.quiet == 0;
}

fn adapt(w: *Weights) !void {
    if (os != .macos and os != .linux) return;
    const auto = w.automatic orelse return;
    // Sample before unlocking. Darwin's counters may still include the
    // wired pages for a while after munlock.
    const pressure = w.locks.bytes != 0 and !host.normalPressure();
    const ceiling = if (pressure) blk: {
        const plan = host.includingLocked(w.io, w.locks.bytes);
        w.locks.stop("memory pressure");
        break :blk plan.budget -| auto.fixed -| 2 * slab;
    } else std.math.maxInt(usize);
    // A fully streamed pass can still have a mapping to recover after unlock.
    if (w.cold <= 1 and w.locks.limit == 0 and w.restore <= w.mapped) return;
    const now = host.pageIns();
    const retry = w.probe(now);
    const repeated = w.targetFaults(now) * std.heap.pageSize();
    defer w.passes += 1;
    const mapped = w.mapped;
    const can_grow = repeated <= mapped / 256;
    const pinned = os == .macos and w.locks.bytes != 0;
    // Loading the assistant can evict target pages even without locks.
    const check = pressure or retry or (w.draft and !can_grow) or
        ((w.restore > mapped or w.locks.limit != 0) and w.passes % 16 == 4);
    if (!check and w.passes % 16 != 1 and repeated <= mapped / 8) return;
    const missing = w.missingBytes(check);
    const budget = @min(ceiling, adjusted(mapped, missing orelse 0, repeated));
    // Darwin can evict target layers while system pressure is still normal.
    // Let the OS reclaim the shared head and draft for the rest of the session.
    if (pinned and (!can_grow or budget < mapped)) w.locks.stop("target paging");
    if (budget < mapped) {
        try w.shrink(auto.allocator, budget);
        if (!pressure and w.locks.limit != 0) w.balance(host.includingLocked(w.io, w.locks.bytes), os != .macos);
    } else if (check and !pressure) {
        const plan = host.includingLocked(w.io, w.locks.bytes);
        if ((missing == 0 or w.cold <= 1) and can_grow and (!w.evicted or retry)) {
            w.recover(plan, auto.fixed);
            if (retry and w.outputs != 0 and w.mapped == mapped) w.growPartial(plan, auto.fixed);
        }
        w.balance(plan, os != .macos);
    }
}

fn shrink(w: *Weights, a: std.mem.Allocator, budget: usize) !void {
    if (w.cold == L.parts.len) {
        try w.streaming(a);
        // A previous full restore spent the optimistic allowance. Keep the
        // real mapping available for another recovery under the hard budget.
        w.restore = w.mapped;
    }
    w.evicted = true;
    w.split(budget);
    w.low = @min(w.low, w.mapped);
    w.passes = 0;
}

pub fn report(w: *const Weights, planned: usize, label: []const u8) void {
    const gap = if (label.len == 0) "" else "  ";
    if (w.locks.bytes != 0) std.debug.print("{s}{s}locked {d} MiB including {d} MiB draft\n", .{ label, gap, w.locks.bytes >> 20, w.locks.draftBytes() >> 20 });
    if (w.low < planned) std.debug.print("{s}{s}auto reduced mapped weights from {d} to {d} MiB\n", .{ label, gap, planned >> 20, w.low >> 20 });
    if (w.mapped > w.low) std.debug.print("{s}{s}auto restored mapped weights from {d} to {d} MiB\n", .{ label, gap, w.low >> 20, w.mapped >> 20 });
}

// After four quiet scans, reclaim at most one normal eviction step.
// Leave space for both read buffers and ignore the first refill faults.
fn growPartial(w: *Weights, plan: host.Plan, fixed: usize) void {
    const room = @min(plan.budget, plan.file_limit) -| fixed -| 2 * slab;
    const next = @min(room, w.mapped + w.mapped / 16);
    if (next < w.mapped + down.len or next >= w.restore) return;
    w.split(next);
    w.passes = 0;
}

// Only try an optimistic full restore once.
fn recover(w: *Weights, plan: host.Plan, fixed: usize) void {
    if (w.restore <= w.mapped or plan.file_limit == 0) return;
    const need = w.restore +| fixed +| 2 * slab;
    // A quiet smaller scan does not validate the estimate that just failed.
    if (!plan.fits(fixed, need) or (w.evicted and plan.budget < need)) {
        // A lock allowance can also cover a partial restore.
        const target = w.locks.limit -| (w.assistant[0].len + w.assistant[1].len);
        const room = @min(target, @min(plan.budget, plan.file_limit) -| fixed -| 2 * slab);
        if ((w.outputs == 0 or w.draft) and room > w.mapped) w.split(@min(room, w.restore));
        return;
    }
    w.split(w.restore);
    if (os == .macos and w.cold == L.parts.len) _ = std.c.fcntl(w.file.handle, std.c.F.NOCACHE, @as(c_int, 0));
    w.restore = 0;
    w.passes = 0;
}

// The single-threaded Io has a failing allocator. If native mapping is
// unavailable, never let MemoryMap silently read a 14 GB file into a buffer.
fn map(io: Io, file: Io.File, len: usize) !?Io.File.MemoryMap {
    return Io.File.MemoryMap.create(io, file, .{
        .len = len,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    }) catch |err| switch (err) {
        error.Canceled => |e| return e,
        else => return null,
    };
}

pub fn layerBytes(w: *const Weights) usize {
    return if (w.hot_head) w.mapped - head.len else w.mapped;
}

pub fn deinit(w: *Weights) void {
    w.stop();
    w.locks.release();
    if (os == .linux) if (w.direct) |fd| {
        _ = linux.close(fd);
    };
    if (os == .macos and w.cold < L.parts.len) _ = std.c.fcntl(w.file.handle, std.c.F.NOCACHE, @as(c_int, 0));
    if (w.mapping) |*mm| mm.destroy(Io.Threaded.global_single_threaded.io());
}

pub fn mappedEmbed(w: *const Weights, id: u32, out: *[L.h]f32) void {
    const rows = L.tileRows(L.vocab, w.packed_rows);
    const panel = q4.Panel(L.h).view(w.mapping.?.memory[L.page..], rows, id, id + 1);
    for (&panel.codes[0], panel.params[0], 0..) |*code, p, g| q4.unpack(out[g * 256 ..][0..256], code, p);
}

pub fn embed(w: *const Weights, id: u32, out: *[L.h]f32) !void {
    if (id >= L.vocab) return error.InvalidToken;
    if (w.mapping != null) return w.mappedEmbed(id, out);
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

// A prompt pass without logits ends after the final value matrix.
const final_query = L.base(L.layers - 1) + 1;
const kv_end = final_query + 3;

// Use real target scans in both orders. The device and its current load
// are unknown at build time. Keep one reader unless both pairs save over 3%.
const ReaderTrial = struct {
    times: [3]u64 = @splat(0),
    count: u8 = 0,
    dual: bool = false,

    fn wins(one: u64, two: u64) bool {
        return @as(u128, two) * 100 < @as(u128, one) * 97;
    }

    fn record(t: *ReaderTrial, ns: u64) void {
        if (ns == 0) {
            t.* = .{ .count = 4 };
            return;
        }
        if (t.count < 3) {
            t.times[t.count] = ns;
            t.dual = t.count < 2;
        } else {
            const a, const b, const c = t.times;
            t.dual = wins(a, b) and wins(ns, c);
        }
        t.count += 1;
    }
};

pub fn start(w: *Weights, first: usize, logits: bool) !void {
    return w.startPass(first, logits, 0);
}

// A full mapping can still be cold on its first visit. Use one cached
// reader for that pass only, leaving the pages available for the next one.
pub fn bufferPrefill(w: *Weights, logits: bool) void {
    if (os != .macos and os != .linux) return;
    if (w.automatic == null or w.draft or w.passes != 1 or w.cold != L.parts.len or
        w.restore != scan_bytes or w.slots[0].bytes.len != 0) return;

    // One resident page is enough to skip the survey on a warm start.
    const page = std.heap.pageSize();
    const off = std.mem.alignBackward(usize, down.start + down.len / 2, page);
    var status: [4]u8 = undefined;
    std.posix.mincore(@alignCast(w.mapping.?.memory.ptr + off), page, &status) catch return;
    if (status[0] & 1 != 0) return;
    const missing = w.missingBytes(false) orelse return;
    // Require a mostly cold scan. Recheck room for both temporary slots
    // against the fixed budget as well as the file-cache allowance.
    if (missing >= scan_bytes * 7 / 8) w.startBuffered(logits, host.memory(w.io));
}

fn startBuffered(w: *Weights, logits: bool, plan: host.Plan) void {
    const fixed = w.automatic.?.fixed +| 2 * slab;
    if (!plan.fits(fixed, fixed +| scan_bytes)) return;
    // Do not call streaming(): its uncached I/O would defeat the refill.
    const buf = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(L.page), 2 * slab) catch return;
    w.prefill = buf;
    w.slots[0].bytes = buf[0..slab];
    w.slots[1].bytes = buf[slab..];
    w.cold = 1;
    w.launch(1, if (logits) L.parts.len else kv_end, false);
    if (w.reader == null) w.finishBuffered();
}

fn finishBuffered(w: *Weights) void {
    std.heap.page_allocator.free(w.prefill.?);
    w.prefill = null;
    w.slots = @splat(.{});
    w.index = 0;
    w.cold = L.parts.len;
}

pub fn startPass(w: *Weights, first: usize, logits: bool, width: usize) !void {
    const before = w.mapped;
    if (first == 1) try w.adapt();
    const end: usize = if (!logits) kv_end else if (w.hot_head) L.last + 1 else L.parts.len;
    const start_id = @max(first, if (w.outputs == 0) w.cold else L.base(0) + 5);
    if (start_id >= end) return;

    // Leave refills, tiny tails, prefill and head-only reads alone.
    if (width != 0 and width <= w.trials.len and before == w.mapped and scan_bytes - w.mapped >= 4 * slab) {
        const trial = &w.trials[width - 1];
        if (trial.count < 4) w.sample = .{ .width = width, .start = Io.Timestamp.now(w.io, .awake) };
        w.launch(start_id, end, trial.dual);
        if (w.reader != null) return;
        // A missing producer must never leave the consumer waiting for its slot.
        w.sample = null;
        trial.* = .{ .count = 4 };
    }
    w.launch(start_id, end, false);
}

fn launch(w: *Weights, first: usize, end: usize, dual: bool) void {
    w.index = 0;
    w.cancel.store(false, .release);
    for (&w.slots) |*s| s.* = .{ .bytes = s.bytes };
    w.reader = std.Thread.spawn(.{}, produce, .{ w, first, end, if (dual) @as(?usize, 0) else null }) catch return;
    if (dual) w.second = std.Thread.spawn(.{}, produce, .{ w, first, end, @as(?usize, 1) }) catch return w.stop();
}

pub fn stop(w: *Weights) void {
    const thread = w.reader orelse return;
    w.cancel.store(true, .release);
    for (&w.slots) |*s| s.free.set(w.io);
    thread.join();
    if (w.second) |t| t.join();
    w.second = null;
    w.reader = null;
    w.sample = null;
    if (w.prefill != null) w.finishBuffered();
}

fn chunk(w: *const Weights, s: L.Section) usize {
    if (s.k == 0) return s.len;
    const size = s.tile(if (w.stripes) 16 else w.packed_rows);
    const aligned = size * (L.page / std.math.gcd(size, L.page));
    const step = if (aligned <= slab) aligned else size;
    return slab / step * step;
}

fn produce(w: *Weights, first: usize, end: usize, lane: ?usize) void {
    host.place(tune.reader, true);
    var i: usize = 0;
    for (L.parts[first..end], first..) |s, id| {
        if (w.isMapped(id) or (end == kv_end and id == final_query)) continue;
        var pos = s.start;
        const step = w.chunk(s);
        while (pos < s.end()) {
            // With two producers each owns one slot. Both walk the same
            // schedule, including interleaved mappings and short tails.
            const n = @min(s.end() - pos, step);
            const index = i % 2;
            i += 1;
            if (lane != null and lane.? != index) {
                pos += n;
                continue;
            }
            const slot = &w.slots[index];
            slot.free.waitUncancelable(w.io);
            slot.free.reset();
            if (w.cancel.load(.acquire)) return;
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
            if (os == .linux and !bypass and w.prefill == null) {
                _ = linux.fadvise(w.file.handle, @intCast(pos), @intCast(n), linux.POSIX_FADV.DONTNEED);
            }
            pos += n;
        }
    }
}

// Bytes are borrowed until release. Section ids and offsets follow the
// same fixed schedule as produce(), including the short last tile group.
pub fn take(w: *Weights, id: usize, offset: usize) ![]const u8 {
    const s = L.parts[id];
    if (w.isMapped(id)) return w.mapping.?.memory[s.start + offset .. s.end()];
    const slot = &w.slots[w.index % 2];
    const n = @min(s.len - offset, w.chunk(s));
    const waiting = if (w.wait_ns != null) Io.Timestamp.now(w.io, .awake) else undefined;
    if (w.reader != null) {
        slot.ready.waitUncancelable(w.io);
        slot.ready.reset();
        if (slot.err) |err| return err;
    } else try L.readAt(w.io, w.file, s.start + offset, slot.bytes[0..n]);
    if (w.wait_ns) |*ns| ns.* += @intCast(@max(0, waiting.untilNow(w.io, .awake).toNanoseconds()));
    w.read_bytes += n;
    return slot.bytes[0..n];
}

pub fn release(w: *Weights, id: usize) void {
    if (w.reader == null or w.isMapped(id)) return;
    w.slots[w.index % 2].free.set(w.io);
    w.index += 1;
}

test "unavailable native mapping does not copy the file" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "small", .{ .read = true });
    defer file.close(io);
    var native: Io.Threaded = .init_single_threaded;
    native.disable_memory_mapping = true;
    try std.testing.expect(try map(native.io(), file, scan_bytes) == null);
}

test "page-ins between target scans do not shrink the mapping" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128 };
    w.passes = 2;
    w.page_ins = 100;
    w.target_end = 123;
    try std.testing.expectEqual(23, w.targetFaults(123 + 85_622));
    // Lock setup can move the baseline past the end of prefill.
    try std.testing.expectEqual(0, w.targetFaults(100_000));
    w.target_end = null;
    try std.testing.expectEqual(7, w.targetFaults(100_007));
}

test "M3 page-ins shrink a thrashing scan but keep a stable partial mapping" {
    const full = 13_673_177_600;
    const partial = 12247 << 20;
    try std.testing.expectEqual(full, adjusted(full, 0, 0));
    try std.testing.expectEqual(full, adjusted(full, full / 64, 0));
    const lost = full / 32;
    try std.testing.expectEqual(full - lost - 2 * slab, adjusted(full, lost, 0));
    try std.testing.expectEqual(partial, adjusted(partial, 0, 19129 * 16384 / 16));
    const reduced = adjusted(full, 0, 13_352_791 * 16384 / 16);
    try std.testing.expect(reduced < full and reduced >= partial);
    try std.testing.expect(adjusted(full, full / 3, 0) <= full * 2 / 3);
}

test "recover expands a prefix mapping to the full scan when the file limit allows" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "expand", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const cold = scan_bytes - (5 << 30);
    var w = try init(arena.allocator(), io, file, 128, cold, false);
    defer w.deinit();
    if (w.mapping == null) return error.SkipZigTest;
    try std.testing.expect(!w.hot_head and w.outputs == 0 and !w.isMapped(L.last + 1));
    try std.testing.expect(w.mapped < scan_bytes);
    const fixed = 64 << 20;
    const need = scan_bytes + fixed + 2 * slab;
    var plan = host.Plan{ .available = fixed, .budget = fixed, .file_limit = need - 1 };
    w.recover(plan, fixed);
    try std.testing.expect(w.mapped < scan_bytes);
    plan.file_limit = need;
    w.recover(plan, fixed);
    try std.testing.expectEqual(scan_bytes, w.mapped);
    try std.testing.expect(w.isMapped(L.last + 1));
    const shared = w.lockRanges(true);
    try std.testing.expectEqual(head.len, shared[0].len);
    for (shared[3..]) |range| try std.testing.expectEqual(0, range.len);
}

test "eviction invalidates an optimistic full scan until the real budget recovers" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "draft", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, file, 128, scan_bytes, true);
    defer w.deinit();
    if (w.mapping == null) return error.SkipZigTest;

    const fixed = 1692 << 20;
    const full = scan_bytes + fixed;
    const need = full + 2 * slab;
    var plan = host.Plan{ .available = full, .budget = full - 1, .file_limit = need };
    try std.testing.expect(!w.canWire(plan, fixed));
    plan.budget = full;
    try std.testing.expect(w.canWire(plan, fixed));
    try w.shrink(arena.allocator(), scan_bytes - (900 << 20));
    const partial = w.mapped;
    plan.budget = partial + fixed + 2 * slab - 1;
    try std.testing.expect(!w.canWire(plan, fixed));
    plan.budget = need - 1;
    w.recover(plan, fixed);
    try std.testing.expectEqual(partial, w.mapped);
    plan.budget = need;
    w.recover(plan, fixed);
    try std.testing.expectEqual(scan_bytes, w.mapped);
}

test "partial recovery needs both memory and lock allowance" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128, .draft = true };
    w.restore = scan_bytes;
    w.split(3 << 30);
    const old = w.mapped;
    const fixed = 2 << 30;
    const budget = 7 << 30;
    var plan = host.Plan{ .available = budget, .budget = budget, .file_limit = budget };
    w.locks.limit = 8 << 20;
    w.recover(plan, fixed);
    try std.testing.expectEqual(old, w.mapped);
    w.locks.limit = budget;
    plan.file_limit = 0;
    w.recover(plan, fixed);
    try std.testing.expectEqual(old, w.mapped);
    plan.file_limit = budget;
    w.recover(plan, fixed);
    try std.testing.expect(w.mapped > old and w.mapped + fixed + 2 * slab <= budget);
    try std.testing.expect(w.hot_head and w.restore == scan_bytes);
}

test "a quiet draft can restore part of the scan after unlocking" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128, .draft = true };
    w.restore = scan_bytes;
    w.evicted = true;
    w.split(8148 << 20);
    w.passes = 2;
    const old = w.mapped;
    const fixed = 1692 << 20;
    const cost = fixed + 2 * slab;
    for (0..3) |_| try std.testing.expect(!w.probe(0));
    // The target was quiet, but the assistant paged.
    w.target_end = 0;
    try std.testing.expect(!w.probe(100_000));
    try std.testing.expectEqual(0, w.targetFaults(100_000));
    for (0..3) |_| try std.testing.expect(!w.probe(100_000));
    try std.testing.expect(w.probe(100_000));
    var plan = host.Plan{ .available = scan_bytes, .budget = scan_bytes, .file_limit = 0 };
    w.growPartial(plan, fixed);
    try std.testing.expectEqual(old, w.mapped);
    plan.file_limit = old + cost + down.len - 1;
    w.growPartial(plan, fixed);
    try std.testing.expectEqual(old, w.mapped);
    plan.file_limit = scan_bytes;
    w.growPartial(plan, fixed);
    try std.testing.expect(w.mapped > old and w.mapped <= old + old / 16);
    try std.testing.expect(!w.probe(100_000));
    try std.testing.expectEqual(0, w.targetFaults(200_000));
    plan.budget = w.mapped + cost + 2 * down.len;
    w.growPartial(plan, fixed);
    try std.testing.expect(w.mapped + cost <= plan.budget);
}

test "a near-fit scan can recover once without reallocating the reader" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "near", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const cold = scan_bytes - (787 << 20);
    var w = try init(arena.allocator(), io, file, 128, cold, false);
    defer w.deinit();
    if (w.mapping == null) return error.SkipZigTest;
    const before = w.mapped;
    const fixed = 64 << 20;
    const need = scan_bytes + fixed + 2 * slab;
    var plan = host.Plan{ .available = need, .budget = need };
    w.recover(plan, fixed);
    try std.testing.expectEqual(before, w.mapped);
    plan.file_limit = need;
    w.recover(plan, fixed + 1);
    try std.testing.expectEqual(before, w.mapped);
    w.recover(plan, fixed);
    try std.testing.expectEqual(scan_bytes, w.mapped);
    try std.testing.expect(w.isMapped(L.last + 1) and w.outputs == 0);
    try w.streaming(std.testing.failing_allocator);
    w.split(cold);
    w.recover(plan, fixed);
    try std.testing.expectEqual(before, w.mapped);
}

test "a second eviction can recover after quiet serial or draft passes" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "retry", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const need = scan_bytes + 2 * slab;
    for ([_]bool{ false, true }) |draft| {
        var w = try init(a, io, file, 128, scan_bytes, draft);
        defer w.deinit();
        if (w.mapping == null) return error.SkipZigTest;
        var plan = host.Plan{ .available = need, .budget = need, .file_limit = need };
        try w.shrink(a, scan_bytes - (536 << 20));
        w.recover(plan, 0);
        try std.testing.expectEqual(scan_bytes, w.mapped);
        try w.shrink(std.testing.failing_allocator, 11122 << 20);
        const low = w.mapped;
        try std.testing.expect(low <= 11122 << 20 and low + output.len > 11122 << 20);
        try std.testing.expect(w.isMapped(L.last + 1) and w.ffns > 0);
        for (0..L.layers) |l| {
            const id = L.base(l);
            for ([_]usize{ 1, 2, 3, 4, 6, 7 }) |part| try std.testing.expect(w.isMapped(id + part));
        }
        w.passes = 2;
        for (0..3) |_| try std.testing.expect(!w.probe(0));
        try std.testing.expect(w.probe(0));
        plan.budget = low + 2 * slab + 2 * down.len;
        w.recover(plan, 0);
        try std.testing.expectEqual(low, w.mapped);
        w.growPartial(plan, 0);
        try std.testing.expect(w.mapped > low and w.mapped + 2 * slab <= plan.budget);
        plan.budget = need;
        w.recover(plan, 0);
        try std.testing.expectEqual(scan_bytes, w.mapped);
    }
}

test "near capacity spreads the shortfall over standalone outputs" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128 };
    for (0..L.layers + 1) |n| {
        const budget = scan_bytes - n * output.len;
        w.split(budget);
        const padding = if (n == 0) 0 else head.start - L.parts[L.last].end();
        try std.testing.expectEqual(budget - padding, w.mapped);
        var count: usize = 0;
        for (1..L.parts.len) |id| {
            if (w.isMapped(id)) continue;
            try std.testing.expectEqual(L.Kind.output, L.parts[id].kind);
            count += 1;
        }
        try std.testing.expectEqual(n, count);
    }
    for ([_]usize{ 0, 6400 << 20, 12306 << 20, scan_bytes - 1, scan_bytes + 1 }) |budget| {
        w.split(budget);
        try std.testing.expect(w.mapped <= budget);
        if (budget == 12306 << 20) try std.testing.expect(budget - w.mapped < output.len);
        var streamed: usize = 0;
        for (1..L.parts.len) |id| {
            if (!w.isMapped(id)) streamed += L.parts[id].len;
        }
        try std.testing.expect(streamed + w.mapped <= scan_bytes);
        try std.testing.expect(scan_bytes - streamed - w.mapped < L.parts.len * L.page);
    }
}

test "draft shortfalls keep the head and QKV mapped and stream down before SwiGLU" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128, .draft = true };
    const limit = L.layers * (output.len + 3 * down.len);
    for (0..3 * L.layers + 1) |n| {
        const gap = L.layers * output.len + n * down.len;
        w.split(scan_bytes - gap);
        try std.testing.expectEqual(n, w.ffns);
        try std.testing.expectEqual(L.last + 1, w.cold);
        try std.testing.expect(w.isMapped(L.last + 1));
        var streamed: usize = 0;
        for (1..L.parts.len) |id| {
            if (w.isMapped(id)) continue;
            const s = L.parts[id];
            switch (s.kind) {
                .output, .down => {},
                .swish => try std.testing.expect(n > L.layers),
                .up => try std.testing.expect(n > 2 * L.layers),
                else => return error.UnexpectedStream,
            }
            streamed += s.len;
        }
        try std.testing.expectEqual(gap, streamed);
    }
    for ([_]usize{ 8148, 9297, 10117, 11697, 10939, 11177, 11921 }) |mib| {
        const budget = mib << 20;
        w.split(budget);
        try std.testing.expect(w.mapped <= budget and budget - w.mapped < output.len + L.page);
        try std.testing.expect(w.ffns != 0 and w.cold == L.last + 1);
    }
    w.split(scan_bytes - limit - 1);
    try std.testing.expect(w.ffns == 0 and w.outputs == 0 and w.hot_head);
    w.split(scan_bytes);
    try std.testing.expect(w.ffns == 0 and w.cold == L.parts.len);
}

test "interleaved reads follow the same order as the layer loop" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "sparse", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, file, 128, scan_bytes - 3 * output.len, false);
    defer w.deinit();
    if (w.mapping == null) return error.SkipZigTest;
    for (0..L.layers) |l| try file.writePositionalAll(io, &.{@intCast(l)}, L.parts[L.base(l) + 5].start);
    for ([_]bool{ false, true }) |dual| {
        w.read_bytes = 0;
        if (dual) w.launch(L.base(0) + 5, L.last + 1, true) else try w.start(1, true);
        defer w.stop();
        try std.testing.expectEqual(dual, w.second != null);
        for (0..L.layers) |l| {
            const id = L.base(l) + 5;
            var off: usize = 0;
            while (off < output.len) {
                const bytes = try w.take(id, off);
                if (off == 0) try std.testing.expectEqual(l, bytes[0]);
                off += bytes.len;
                w.release(id);
            }
        }
        try std.testing.expectEqual(3 * output.len, w.read_bytes);
    }
}

test "one map covers embeddings and the draft head while cold layers stream" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "sparse", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, head.end());
    try file.writePositionalAll(io, "head", head.start);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var mapped = try init(a, io, file, 128, head.len, true);
    defer mapped.deinit();
    if (mapped.mapping == null) return error.SkipZigTest;
    try std.testing.expectEqual(1, mapped.cold);
    try std.testing.expectEqual(head.len, mapped.mapped);
    try std.testing.expectEqualStrings("head", (try mapped.take(L.last + 1, 0))[0..4]);
    var stream = try init(a, io, file, 128, 0, false);
    defer stream.deinit();
    var x: [L.h]f32 = undefined;
    var y: [L.h]f32 = undefined;
    const groups = L.h / 256;
    const rows = L.tileRows(L.vocab, 128);
    const params: [groups]q4.Param = @splat(.{ .scale = 0.5, .offset = -1 });
    for ([_]u32{ 0, 63, 64, L.vocab - 1 }) |id| {
        const tile = L.page + id / rows * rows * groups * 132;
        const row = id % rows;
        try file.writePositionalAll(io, &.{0x59}, tile + row * groups * 128);
        try file.writePositionalAll(io, std.mem.asBytes(&params), tile + rows * groups * 128 + row * groups * 4);
        try mapped.embed(id, &x);
        try stream.embed(id, &y);
        try std.testing.expectEqualSlices(f32, &x, &y);
        try std.testing.expectEqual(4, x[0]);
    }
    try std.testing.expectError(error.InvalidToken, mapped.embed(L.vocab, &x));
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
        for ([_]bool{ false, true }) |dual| {
            if (dual) w.launch(id, id + 1, true) else try w.start(id, false);
            try std.testing.expectEqual(dual, w.second != null);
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
}

test "a buffered first scan pays for both slots and restores the mapping on early stop" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "sparse", .{ .read = true });
    defer f.close(io);
    try f.setLength(io, head.end());
    try f.writePositionalAll(io, "norm", begin);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, f, 128, scan_bytes, false);
    defer w.deinit();
    if (w.mapping == null) return error.SkipZigTest;
    const fixed = 8 << 20;
    w.automatic = .{ .allocator = arena.allocator(), .fixed = fixed };
    // A cached down projection leaves the first pass on the mapped path.
    const off = std.mem.alignBackward(usize, down.start + down.len / 2, std.heap.pageSize());
    try f.writePositionalAll(io, "x", off);
    try w.startPass(1, false, 0);
    w.bufferPrefill(false);
    try std.testing.expect(w.prefill == null and w.reader == null and w.isMapped(1));
    w.endTarget();

    const need = fixed + 2 * slab;
    var plan = host.Plan{ .available = need, .budget = need - 1, .file_limit = need + scan_bytes };
    w.startBuffered(false, plan);
    try std.testing.expect(w.prefill == null and w.reader == null and w.isMapped(1));
    plan.budget = need;
    plan.file_limit -= 1;
    w.startBuffered(false, plan);
    try std.testing.expect(w.prefill == null and w.reader == null and w.isMapped(1));
    plan.file_limit += 1;
    w.startBuffered(false, plan);
    try std.testing.expect(w.reader != null and w.second == null and !w.isMapped(1));
    try std.testing.expectEqualStrings("norm", (try w.take(1, 0))[0..4]);
    w.release(1);
    w.endTarget();
    try std.testing.expect(w.reader == null and w.prefill == null and w.direct == null);
    for (w.slots) |slot| try std.testing.expectEqual(0, slot.bytes.len);
    try std.testing.expect(w.cold == L.parts.len and w.mapped == scan_bytes and w.low == scan_bytes);
    try std.testing.expectEqualStrings("norm", (try w.take(1, 0))[0..4]);
    try std.testing.expectEqual(L.parts[1].len, w.read_bytes);
}

test "a failed buffered read releases both slots before returning to mapped access" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "short", .{ .read = true });
    defer f.close(io);
    var w: Weights = .{ .io = io, .file = f, .packed_rows = 128 };
    defer w.deinit();
    w.split(scan_bytes);
    w.automatic = .{ .allocator = std.testing.allocator, .fixed = 0 };
    const room = scan_bytes + 2 * slab;
    w.startBuffered(true, .{ .available = room, .budget = room, .file_limit = room });
    try std.testing.expect(w.reader != null);
    try std.testing.expectError(error.ShortRead, w.take(1, 0));
    w.stop();
    w.endTarget();
    try std.testing.expect(w.prefill == null and w.reader == null and w.cold == L.parts.len);
    for (w.slots) |slot| try std.testing.expectEqual(0, slot.bytes.len);
}

test "a streamed prompt without logits skips the final query and gate" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "sparse", .{ .read = true });
    defer file.close(io);
    try file.setLength(io, L.parts[kv_end - 1].end());
    for (0..3) |i| try file.writePositionalAll(io, &.{@intCast(i)}, L.parts[final_query + i].start);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, file, 128, 0, false);
    defer w.deinit();
    try w.start(final_query, false);
    defer w.stop();
    for (final_query + 1..kv_end) |id| {
        const bytes = try w.take(id, 0);
        try std.testing.expectEqual(id - final_query, bytes[0]);
        w.release(id);
    }
    try std.testing.expectEqual(L.parts[final_query + 1].len + L.parts[final_query + 2].len, w.read_bytes);
}

test "a second reader must win in both orders at the same width and mapping" {
    var w: Weights = .{ .io = std.testing.io, .file = undefined, .packed_rows = 128 };
    const t = &w.trials[0];
    for ([_]u64{ 100, 84, 85, 100 }, [_]bool{ false, true, true, false }) |ns, dual| {
        try std.testing.expectEqual(dual, t.dual);
        t.record(ns);
    }
    try std.testing.expect(t.dual and t.count == 4);
    try std.testing.expectEqual(0, w.trials[1].count);
    w.split(scan_bytes);
    try std.testing.expect(!t.dual and t.count == 0);
    try w.startPass(1, true, 1);
    try std.testing.expect(w.reader == null and w.second == null and w.sample == null);
    w.endTarget();
    for ([_][4]u64{
        .{ 100, 75, 101, 100 },
        .{ 100, 97, 80, 100 },
        .{ 100, 100, 100, 100 },
        .{ 100, 110, 110, 100 },
    }) |times| {
        var test_trial: ReaderTrial = .{};
        for (times) |ns| test_trial.record(ns);
        try std.testing.expect(!test_trial.dual);
    }
}

test "a failed second slot cancels both readers and discards the timing" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "short", .{ .read = true });
    defer f.close(io);
    try f.setLength(io, L.parts[1].end());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var w = try init(arena.allocator(), io, f, 128, 0, false);
    defer w.deinit();
    w.trials[0].record(100);
    try w.startPass(1, true, 1);
    try std.testing.expect(w.second != null and w.sample != null);
    _ = try w.take(1, 0);
    w.release(1);
    try std.testing.expectError(error.ShortRead, w.take(2, 0));
    w.stop();
    w.endTarget();
    try std.testing.expect(w.reader == null and w.second == null and w.trials[0].count == 1);
    try w.start(1, false);
    try std.testing.expect(w.second == null and w.sample == null);
    _ = try w.take(1, 0);
    w.release(1);
}
