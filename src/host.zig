const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const linux = std.os.linux;
const mac = builtin.os.tag == .macos;
const is_linux = builtin.os.tag == .linux;
pub const max_workers = 128;
pub const any: u16 = 65535;

pub const Usage = struct {
    faults: usize,
    user_us: u64,
    system_us: u64,

    fn micros(t: anytype) u64 {
        return @intCast(t.sec * std.time.us_per_s + t.usec);
    }

    pub fn read() ?Usage {
        if (!is_linux and !mac) return null;
        const os = if (is_linux) linux else std.c;
        var u: os.rusage = undefined;
        if (os.getrusage(os.rusage.SELF, &u) != 0) return null;
        return .{ .faults = @intCast(@max(0, u.majflt)), .user_us = micros(u.utime), .system_us = micros(u.stime) };
    }
};

// Process major faults. Darwin includes page-ins from mapped weights.
pub fn pageIns() usize {
    return if (Usage.read()) |u| u.faults else 0;
}

fn totalRam() usize {
    return std.process.totalSystemMemory() catch 0;
}

fn sys(name: [*:0]const u8) usize {
    var value: u64 = 0;
    var len: usize = 8;
    if (std.c.sysctlbyname(name, &value, &len, null, 0) != 0) return 0;
    return value;
}

fn read(io: Io, path: []const u8, buf: []u8) []const u8 {
    return Io.Dir.cwd().readFile(io, path, buf) catch "";
}

fn number(s: []const u8) usize {
    var it = std.mem.tokenizeAny(u8, s, " \t\r\nKM,");
    return std.fmt.parseInt(usize, it.next() orelse return 0, 10) catch 0;
}

fn mem(io: Io, field: []const u8) usize {
    var buf: [8192]u8 = undefined;
    const info = read(io, "/proc/meminfo", &buf);
    const start = std.mem.find(u8, info, field) orelse return 0;
    return number(info[start + field.len ..]) * 1024;
}

// prefix works on older Darwin releases as well as newer, longer structs.
const VM = extern struct {
    free: u32,
    active: u32,
    inactive: u32,
    wired: u32,
    counters: [9]u64,
    purgeable: u32,
    speculative: u32,
    compression: [4]u64,
    compressor: u32,
    throttled: u32,
    external: u32,
    internal: u32,
    uncompressed: u64,

    extern "c" fn host_statistics64(port: c_uint, flavor: c_int, out: *VM, count: *c_uint) c_int;

    fn readHost() ?VM {
        const port = std.c.mach_host_self();
        if (port == 0) return null;
        defer _ = std.c.mach_port_deallocate(std.c.mach_task_self(), port);
        var stats: VM = undefined;
        const words = @sizeOf(VM) / @sizeOf(c_int);
        var count: c_uint = words;
        if (host_statistics64(port, 4, &stats, &count) != 0 or count != words) return null;
        return stats;
    }

    fn available(v: VM, total: usize, page: usize) usize {
        const free: usize = v.free -| v.speculative;
        const reclaim = free + v.external + v.purgeable;
        const locked = @as(usize, v.wired) + v.compressor;
        return @min(reclaim * page, total -| locked * page);
    }

    // Account for our file pages as if they were still pageable.
    fn credit(v: *VM, pages: usize) void {
        const own = @min(v.wired, pages);
        v.wired -= own;
        v.external += own;
    }
};

pub const Plan = struct {
    available: usize,
    budget: usize,
    file_limit: usize = 0,

    // Grow only a read-only mapping that eliminates all streaming. The
    // KV and draft must still fit the original budget.
    pub fn fits(p: Plan, fixed: usize, full: usize) bool {
        return fixed <= p.budget and full <= p.file_limit;
    }

    pub fn withWeights(p: Plan, fixed: usize, weights: usize) usize {
        const full = fixed + weights;
        if (p.fits(fixed, full)) return @max(full, p.budget);
        return p.budget;
    }
};

fn macPlan(stats: ?VM, total: usize, page: usize, normal: bool) Plan {
    const avail = if (stats) |v| v.available(total, page) else total * 2 / 3;
    const reserve = std.math.clamp(avail / 16, 512 << 20, 2 << 30);
    var plan = Plan{ .available = avail, .budget = avail -| reserve };
    // A snapshot can miss room for file cache growth. Only try a larger
    // mapping when at least half the working set fits the usual budget.
    if (stats) |v| if (normal) {
        const locked = (@as(usize, v.wired) + v.compressor) * page;
        plan.file_limit = @min(total * 2 / 3, total -| locked -| reserve, 2 * plan.budget);
    };
    return plan;
}

test "Darwin can map the full M3 scan without raising the KV budget" {
    const page = 16384;
    const gib = 1 << 30;
    const weights = 13_673_177_600;
    const kv = 512 * (39 * 1024 + 13 * 320);
    var vm = std.mem.zeroes(VM);
    vm.wired = 3 * gib / page;
    vm.compressor = 338812;
    // Reproduce a cold cache and the observed 12,903,505,920-byte budget.
    for ([_]u32{ 7800 * 64, 840072 }, [_]usize{ 7288 << 20, 12_903_505_920 }) |pages, old| {
        vm.external = pages;
        const plan = macPlan(vm, 24 * gib, page, true);
        try std.testing.expectEqual(old, plan.budget);
        try std.testing.expectEqual(weights + kv, plan.withWeights(kv, weights));
        try std.testing.expectEqual(old, macPlan(vm, 24 * gib, page, false).withWeights(kv, weights));
        try std.testing.expectEqual(old, plan.withWeights(old + 1, 1));
    }
    vm.external = 7800 * 64;
    for ([_]usize{ 16, 24 }) |gb| {
        if (gb == 24) vm.wired = 8 * gib / page;
        const plan = macPlan(vm, gb * gib, page, true);
        try std.testing.expectEqual(plan.budget, plan.withWeights(kv, weights));
    }
}

test "locking our file cache does not reduce the next Darwin budget" {
    const page = 16384;
    const total = 24 << 30;
    var vm = std.mem.zeroes(VM);
    vm.wired = (3 << 30) / page;
    vm.external = (15 << 30) / page;
    const before = macPlan(vm, total, page, true);
    const pages = (12 << 30) / page;
    vm.wired += pages;
    vm.external -= pages;
    vm.credit(pages);
    try std.testing.expectEqual(before, macPlan(vm, total, page, true));
    try std.testing.expectEqual(0, macPlan(vm, total, page, false).file_limit);
}

pub fn normalPressure() bool {
    // Darwin exports the dispatch flag NOTE_MEMORYSTATUS_PRESSURE_NORMAL (1).
    // Missing sysctls return zero and retain the conservative plan.
    return !mac or sys("kern.memorystatus_vm_pressure_level") == 1;
}

pub fn memory(io: Io) Plan {
    return includingLocked(io, 0);
}

pub fn includingLocked(io: Io, locked: usize) Plan {
    if (mac) {
        const page = std.heap.pageSize();
        var stats = VM.readHost();
        if (stats) |*v| v.credit(locked / page);
        return macPlan(stats, totalRam(), page, normalPressure());
    }
    if (!is_linux) {
        const total = totalRam();
        const budget = total * 2 / 3;
        return .{ .available = total, .budget = budget };
    }
    const free = mem(io, "MemAvailable:") + locked;
    var buf: [64]u8 = undefined;
    const limit = number(read(io, "/sys/fs/cgroup/memory.max", &buf));
    var avail = free;
    if (limit != 0) {
        // The cgroup charge includes clean, reclaimable weight pages.
        const used = number(read(io, "/sys/fs/cgroup/memory.current", &buf));
        var stats: [4096]u8 = undefined;
        const s = read(io, "/sys/fs/cgroup/memory.stat", &stats);
        const key = "inactive_file ";
        const cache = if (std.mem.find(u8, s, key)) |i| number(s[i + key.len ..]) else 0;
        avail = @min(free, limit -| (used -| cache -| locked));
    }
    return .{
        .available = avail,
        .budget = avail -| @max(512 << 20, avail / 5),
        .file_limit = avail -| @max(512 << 20, avail / 16),
    };
}

fn cpuValue(io: Io, id: usize, comptime path: []const u8) usize {
    var buf: [128]u8 = undefined;
    var line: [64]u8 = undefined;
    const s = read(io, std.fmt.bufPrint(&buf, "/sys/devices/system/cpu/cpu{d}/" ++ path, .{id}) catch unreachable, &line);
    if (comptime std.mem.startsWith(u8, path, "topology")) {
        var it = std.mem.tokenizeAny(u8, s, "-,\n");
        return std.fmt.parseInt(usize, it.next() orelse return id, 10) catch id;
    }
    return number(s);
}

pub const Host = struct {
    ram: usize = 0,
    page: usize,
    l1: usize = 0,
    l2: usize = 0,
    l3: usize = 0,
    cores: [max_workers]u16 = @splat(any),
    performance: usize = 0,
    efficiency: usize = 0,
    smt: usize = 0,
    allowed: linux.cpu_set_t = @splat(0),
    reader: u16 = any,
    model: u64 = 0,

    pub fn threads(h: *const Host) usize {
        return @min(h.cores.len, h.performance + h.efficiency + h.smt);
    }

    pub fn readerCore(h: *const Host, workers: usize) u16 {
        if (workers >= h.threads()) return any;
        if (h.efficiency != 0 and workers < h.performance + h.efficiency) return h.reader;
        return h.cores[workers];
    }

    pub fn unpin(h: *const Host) bool {
        if (!is_linux or h.cores[0] == any) return false;
        linux.sched_setaffinity(0, &h.allowed) catch return false;
        return true;
    }

    pub fn probe(io: Io) Host {
        var h: Host = .{ .page = std.heap.pageSize(), .ram = totalRam() };
        if (mac) {
            h.performance = @min(max_workers, sys("hw.perflevel0.physicalcpu"));
            h.efficiency = sys("hw.perflevel1.physicalcpu");
            h.l1 = @max(sys("hw.l1dcachesize"), sys("hw.perflevel0.l1dcachesize"));
            h.l2 = @max(sys("hw.l2cachesize"), sys("hw.perflevel0.l2cachesize"));
            h.l3 = sys("hw.l3cachesize");
            h.model = sys("hw.cpufamily");
        } else if (is_linux) {
            var buf: [8192]u8 = undefined;
            const cpuinfo = read(io, "/proc/cpuinfo", &buf);
            if (std.mem.find(u8, cpuinfo, "model name")) |i| h.model = std.hash.Wyhash.hash(0, std.mem.sliceTo(cpuinfo[i..], '\n'));
            if (h.ram == 0) h.ram = mem(io, "MemTotal:");
            const limit = number(read(io, "/sys/fs/cgroup/memory.max", buf[0..64]));
            if (limit != 0) h.ram = @min(limit, h.ram);
            if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &h.allowed) == 0) {
                var capacity: [@bitSizeOf(linux.cpu_set_t)]usize = @splat(0);
                var seen: std.StaticBitSet(capacity.len) = .empty;
                var siblings: [max_workers]u16 = undefined;
                var peak: usize = 0;
                for (&capacity, 0..) |*cap, id| {
                    if (((h.allowed[id / 64] >> @intCast(id % 64)) & 1) == 0) continue;
                    // The first listed sibling can be outside our cpuset.
                    const first = cpuValue(io, id, "topology/thread_siblings_list");
                    if (first < id and seen.isSet(first)) {
                        if (h.smt < siblings.len) {
                            siblings[h.smt] = @intCast(id);
                            h.smt += 1;
                        }
                        continue;
                    }
                    seen.set(@min(first, id));
                    cap.* = cpuValue(io, id, "cpu_capacity");
                    if (cap.* == 0) cap.* = cpuValue(io, id, "cpufreq/cpuinfo_max_freq");
                    cap.* = @max(1, cap.*);
                    peak = @max(peak, cap.*);
                }
                // Keep the faster cores first, then let the tuner try the
                // rest. Retain the last slow core for I/O when it is spare.
                for (capacity, 0..) |cap, id| {
                    if (cap == 0) continue;
                    if (cap * 10 < peak * 9) {
                        h.efficiency += 1;
                        h.reader = @intCast(id);
                    } else if (h.performance < max_workers) {
                        h.cores[h.performance] = @intCast(id);
                        h.performance += 1;
                    }
                }
                var next = h.performance;
                for (capacity, 0..) |cap, id| {
                    if (next == max_workers) break;
                    if (cap != 0 and cap * 10 < peak * 9) {
                        h.cores[next] = @intCast(id);
                        next += 1;
                    }
                }
                h.smt = @min(h.smt, max_workers - next);
                @memcpy(h.cores[next..][0..h.smt], siblings[0..h.smt]);
            }
            const id = h.cores[0];
            h.l1 = cpuValue(io, id, "cache/index0/size") * 1024;
            h.l2 = cpuValue(io, id, "cache/index2/size") * 1024;
            h.l3 = cpuValue(io, id, "cache/index3/size") * 1024;
            if (h.l2 == 0) if (std.mem.find(u8, cpuinfo, "cache size")) |i| {
                if (std.mem.findScalar(u8, cpuinfo[i..], ':')) |j| h.l2 = number(cpuinfo[i + j + 1 ..]) * 1024;
            };
        }
        if (h.performance == 0) h.performance = @min(max_workers, std.Thread.getCpuCount() catch 1);
        return h;
    }

    pub fn fingerprint(h: *const Host) u64 {
        var hash = std.hash.Wyhash.init(8);
        hash.update(builtin.cpu.model.name);
        hash.update(@tagName(builtin.cpu.arch));
        hash.update(@tagName(builtin.os.tag));
        hash.update(std.mem.asBytes(&builtin.cpu.features));
        inline for (@typeInfo(Host).@"struct".field_names) |field| hash.update(std.mem.asBytes(&@field(h, field)));
        return hash.final();
    }
};

pub fn place(core: u16, reader: bool) void {
    if (mac) {
        _ = std.c.pthread_set_qos_class_self_np(if (reader) .UTILITY else .USER_INITIATED, 0);
    } else if (is_linux and core != any) {
        var mask: linux.cpu_set_t = @splat(0);
        mask[core / 64] = @as(usize, 1) << @intCast(core % 64);
        linux.sched_setaffinity(0, &mask) catch {};
    }
}

test "Darwin VM counts include speculative files once and honor low memory" {
    try std.testing.expectEqual(152, @sizeOf(VM));
    try std.testing.expectEqual(136, @offsetOf(VM, "external"));
    const gib = 1 << 30;
    for ([_]usize{ 4096, 16384 }) |page| {
        const pages: u32 = @intCast(gib / page);
        var v = std.mem.zeroes(VM);
        v.free = 7 * pages;
        v.speculative = pages;
        v.external = 9 * pages;
        v.purgeable = pages;
        v.inactive = 8 * pages;
        const p = macPlan(v, 24 * gib, page, true);
        try std.testing.expectEqual(16 * gib, p.available);
        try std.testing.expectEqual(15 * gib, p.budget);
        v.wired = 6 * pages;
        v.compressor = 4 * pages;
        try std.testing.expectEqual(14 * gib, macPlan(v, 24 * gib, page, true).available);
        v = std.mem.zeroes(VM);
        v.inactive = 12 * pages;
        v.free = pages / 4;
        try std.testing.expectEqual(0, macPlan(v, 24 * gib, page, true).budget);
        try std.testing.expectEqual(15 * gib, macPlan(null, 24 * gib, page, true).budget);
    }
}
