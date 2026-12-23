const std = @import("std");
const Io = std.Io;
const Host = @import("host.zig").Host;
const Pool = @import("pool.zig");
const q4 = @import("q4.zig");
const A = @import("attention.zig");
const Mode = Pool.Mode;
const Workload = enum { balanced, decode, draft, prefill };

const Pick = extern struct {
    rows: u8,
    bytes: u8,
    workers: u8,
    mode: Mode,
    heads: u8 = 4,
    transpose: u8 = 0,
    prefill: u8 = 32,

    fn valid(p: Pick, h: *const Host) bool {
        if (p.prefill != 32 and p.prefill != 64 and p.prefill != 128) return false;
        if (p.heads != 4 and p.heads != 8 or p.transpose > 1) return false;
        if (!std.math.isPowerOfTwo(p.rows) or p.rows < 8 or p.rows > 128) return false;
        if (p.bytes != 16 and p.bytes != 32 and p.bytes != 64) return false;
        if (p.bytes > q4.width or p.workers == 0 or p.workers > h.performance) return false;
        return switch (p.mode) {
            .planar => true,
            .stripe2, .stripe4 => p.rows >= 16,
            .half4 => p.rows >= 16 and p.bytes < 64,
            .stripe8 => p.rows >= 16 and p.bytes == 64,
            _ => false,
        };
    }
};
const hdim = 6656;
const fdim = 19968;
const size = fdim * hdim / 256 * 132;
const projection = 4096 * hdim / 256 * 132;

fn median(times: []i64) i64 {
    std.mem.sort(i64, times, {}, std.sort.asc(i64));
    return times[times.len / 2];
}

const Trial = struct {
    pick: Pick = undefined,
    us: i64 = std.math.maxInt(i64),
    fn consider(t: *Trial, p: Pick, us: i64) void {
        if (us < t.us) t.* = .{ .pick = p, .us = us };
    }
};

// The first round rotates through distinct gate panels. The finalists see
// a fused gate/up, a down projection and an attention output projection.
const Fixture = struct {
    data: []u8,
    x: []q4.Input,
    y: []f32,
    z: []f32,
    batches: []const u8,

    fn init(a: std.mem.Allocator, batches: []const u8) !Fixture {
        const data = try a.alignedAlloc(u8, .@"64", 3 * size + projection);
        for (data, 0..) |*b, i| b.* = @intCast(1 + (i * 37) % 57);
        const batch = 128;
        const x = try a.alloc(q4.Input, batch);
        for (x, 0..) |*v, i| {
            const q: i8 = @intCast(i % 31 + 1);
            v.q = @splat(q);
            v.sums = @splat(@as(f32, @floatFromInt(q)) * 256);
            v.scale = 0.005;
        }
        const len = @as(usize, batch) * fdim;
        return .{ .data = data, .x = x, .y = try a.alloc(f32, len), .z = try a.alloc(f32, len), .batches = batches };
    }

    fn measure(f: Fixture, pool: *Pool, p: Pick, full: bool) i64 {
        inline for (.{ 16, 32, 64 }) |n| {
            if (n > q4.width or (n == 16 and q4.width > 16)) continue;
            inline for (.{ Mode.planar, Mode.stripe2, Mode.stripe4, Mode.half4, Mode.stripe8 }) |mode| {
                if ((mode == .half4 and n == 64) or (mode == .stripe8 and n != 64)) continue;
                if (p.bytes == n and p.mode == mode) {
                    const r: usize = p.rows;
                    const tile: ?usize = if (mode == .planar) r else null;
                    var gate = Pool.matrix(hdim, n, mode, r, tile, f.data[0..size], f.x, f.y, fdim);
                    var up = Pool.matrix(hdim, n, mode, r, tile, f.data[size .. 2 * size], f.x, f.z, fdim);
                    var down = Pool.matrix(fdim, n, mode, r, tile, f.data[2 * size .. 3 * size], f.x, f.y, hdim);
                    var out = Pool.matrix(4096, n, mode, r, tile, f.data[3 * size ..], f.x, f.y, hdim);
                    if (full) gate.up = &up;
                    var times: [5]i64 = undefined;
                    const reps: usize = if (full) 5 else 3;
                    for (0..reps + 1) |i| {
                        const start = Io.Timestamp.now(pool.io, .awake);
                        for (f.batches, 0..) |batch, b| {
                            gate.x = f.x[0..batch];
                            if (full) {
                                up.x = gate.x;
                                down.x = gate.x;
                                out.x = gate.x;
                            } else gate.data = f.data[(i + b) % 3 * size ..][0..size];
                            pool.run(gate);
                            if (full) {
                                pool.run(down);
                                pool.run(out);
                            }
                            std.mem.doNotOptimizeAway(f.y[16]);
                        }
                        if (i != 0) times[i - 1] = start.untilNow(pool.io, .awake).toMicroseconds();
                    }
                    return median(times[0..reps]);
                }
            }
        }
        unreachable;
    }
};

fn search(init: std.process.Init, h: *const Host, batches: []const u8) !Pick {
    const a = init.arena.allocator();
    const f = try Fixture.init(a, batches);
    var winners: [9]Trial = @splat(.{});
    var last: usize = 0;
    @import("host.zig").place(h.cores[0], false);
    for ([_]usize{ 1, (h.performance + 1) / 2, (h.performance * 3 + 3) / 4, h.performance }, 0..) |threads, id| {
        if (threads == last) continue;
        last = threads;
        var pool: Pool = .{ .io = init.io };
        try pool.start(h.cores[0..threads]);
        defer pool.stop();
        for ([_]u8{ 16, 32, 64 }) |n| {
            if (n > q4.width or (n == 16 and q4.width > 16)) continue;
            for ([_]u8{ 8, 16, 32, 64, 128 }) |r| {
                for ([_]Mode{ .planar, .stripe2, .stripe4, .half4, .stripe8 }, 0..) |mode, m| {
                    const p = Pick{ .rows = r, .bytes = n, .workers = @intCast(threads), .mode = mode };
                    if (!p.valid(h)) continue;
                    if (std.mem.max(u8, batches) < 8 and mode == .stripe8 or std.mem.max(u8, batches) < 4 and (mode == .half4 or mode == .stripe2)) continue;
                    const us = f.measure(&pool, p, false);
                    winners[id].consider(p, us);
                    winners[4 + m].consider(p, us);
                }
            }
        }
    }

    var best: Trial = .{};
    retry: for (&winners, 0..) |t, i| {
        if (t.us == std.math.maxInt(i64)) continue;
        const p = t.pick;
        for (winners[0..i]) |other| if (other.us != std.math.maxInt(i64) and std.meta.eql(other.pick, p)) continue :retry;
        var pool: Pool = .{ .io = init.io };
        try pool.start(h.cores[0..p.workers]);
        defer pool.stop();
        const us = f.measure(&pool, p, true);
        best.consider(p, us);
    }
    var pool: Pool = .{ .io = init.io };
    try pool.start(h.cores[0..best.pick.workers]);
    defer pool.stop();
    var prompt = f;
    var fastest: i64 = std.math.maxInt(i64);
    for ([_]u8{ 32, 64, 128 }) |b| {
        var schedule: [4]u8 = @splat(b);
        prompt.batches = schedule[0 .. 128 / b];
        const us = prompt.measure(&pool, best.pick, true);
        if (us < fastest) {
            fastest = us;
            best.pick.prefill = b;
        }
    }
    try attention(a, &pool, &best.pick, batches);
    return best.pick;
}

fn attention(a: std.mem.Allocator, pool: *Pool, pick: *Pick, batches: []const u8) !void {
    const local = try a.alloc(A.Local, 544);
    const global = try a.alloc(A.Global, 1568);
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    for (local) |*entry| for (&entry.k, &entry.v) |*k, *v| {
        k.* = @truncate(@as(u32, @bitCast(rand.float(f32) * 2 - 1)) >> 16);
        v.* = @truncate(@as(u32, @bitCast(rand.float(f32) * 2 - 1)) >> 16);
    };
    for (global) |*entry| {
        var kv: A.KV = undefined;
        for (&kv) |*x| x.* = rand.float(f32) * 2 - 1;
        entry.* = A.Global.init(&kv, &kv);
    }
    const input = try a.alloc(A.Query, 32);
    const q = try a.alloc(A.Query, 32);
    for (input) |*row| for (row) |*x| {
        x.* = rand.float(f32) * 2 - 1;
    };
    var best: i64 = std.math.maxInt(i64);
    inline for (.{ 4, 8 }) |heads| inline for (.{ false, true }) |transpose| {
        var times: [5]i64 = undefined;
        for (0..6) |i| {
            const start = Io.Timestamp.now(pool.io, .awake);
            for (batches) |b| {
                const x = q[0..b];
                const gate = input[0..b];
                @memcpy(x, gate);
                A.sweep(heads, transpose, pool, A.Local, local, 512, x, gate, &.{});
                @memcpy(x, gate);
                A.sweep(heads, transpose, pool, A.Global, global, 1536, x, gate, &.{});
                std.mem.doNotOptimizeAway(x[0][16]);
            }
            if (i != 0) times[i - 1] = start.untilNow(pool.io, .awake).toMicroseconds();
        }
        const us = median(&times);
        if (us < best) {
            best = us;
            pick.heads = heads;
            pick.transpose = @intFromBool(transpose);
        }
    };
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 5) return error.MissingWorkload;
    for (args[5..]) |arg| if (!std.mem.eql(u8, arg, "--retune")) return error.UnknownOption;
    const h = Host.probe(init.io);
    const profile = std.meta.stringToEnum(Workload, args[3]) orelse return error.UnknownWorkload;
    const verify = try std.fmt.parseInt(u8, args[4], 10);
    if (verify < 2 or verify > 16) return error.InvalidVerifyWidth;
    const batches: []const u8 = switch (profile) {
        .balanced => &.{ 1, 1, 1, 4, 8 },
        .decode => &.{ 1, 1, 1 },
        .draft => &.{ verify, verify - 1 },
        .prefill => &.{32},
    };
    const key = std.hash.Wyhash.hash(h.fingerprint(), batches);
    const path = try std.fmt.allocPrint(a, "{s}/muze-{x}", .{ args[2], key });
    const cwd = Io.Dir.cwd();
    const pick = blk: {
        var buf: [@sizeOf(Pick) + 1]u8 = undefined;
        const bytes = cwd.readFile(init.io, path, &buf) catch "";
        if (args.len == 5 and bytes.len == @sizeOf(Pick)) {
            const p = std.mem.bytesToValue(Pick, bytes);
            if (p.valid(&h)) break :blk p;
        }
        std.debug.print("Tuning {s}, {d} performance + {d} efficiency cores, {d} MiB RAM\n", .{ @import("builtin").cpu.model.name, h.performance, h.efficiency, h.ram >> 20 });
        std.debug.print("Workload {s}, batch sizes {any}\n", .{ @tagName(profile), batches });
        const p = try search(init, &h, batches);
        var tmp = try cwd.createFileAtomic(init.io, path, .{ .replace = true });
        defer tmp.deinit(init.io);
        try tmp.file.writeStreamingAll(init.io, std.mem.asBytes(&p));
        try tmp.replace(init.io);
        break :blk p;
    };
    const stripes = pick.mode != .planar;
    std.debug.print("Selected {s} (MUSE15Q{d})  {d} workers  {d} rows  {d} B  prefill {d}  {d} heads{s}\n", .{ @tagName(pick.mode), @as(u8, @intFromBool(stripes)) + 1, pick.workers, pick.rows, pick.bytes, pick.prefill, pick.heads, if (pick.transpose == 1) " transposed" else "" });
    const reader = if (h.reader == @import("host.zig").any and pick.workers < h.performance) h.cores[pick.workers] else h.reader;
    // Some guests hide sysfs caches. /proc can supply only one cache size.
    const estimate = if (h.l1 == 0 and h.l3 == 0) 8 << 20 else @max(h.l2 * 2, h.l3 / 4);
    const slab = std.mem.alignForward(usize, std.math.clamp(estimate, 2 << 20, 16 << 20), h.page);
    const mode: Mode = if (stripes) pick.mode else if (pick.bytes == 64) .stripe4 else .stripe2;
    var w: Io.Writer.Allocating = .init(a);
    try w.writer.print(
        \\// Generated by zig build. Fingerprint {x}
        \\pub const page = {d};
        \\pub const ram = {d};
        \\pub const l1 = {d};
        \\pub const l2 = {d};
        \\pub const l3 = {d};
        \\pub const slab = {d};
        \\pub const rows = {d};
        \\pub const stripes = {};
        \\pub const mode = .{s};
        \\pub const heads = {d};
        \\pub const transpose = {};
        \\pub const prefill = {d};
        \\pub const bytes = {d};
        \\pub const reader = {d};
        \\pub const cores = [_]u16{{
    , .{ key, h.page, h.ram, h.l1, h.l2, h.l3, slab, pick.rows, stripes, @tagName(mode), pick.heads, pick.transpose != 0, pick.prefill, pick.bytes, reader });
    for (h.cores[0..pick.workers]) |id| try w.writer.print("{d},", .{id});
    try w.writer.writeAll("};\n");
    try cwd.writeFile(init.io, .{ .sub_path = args[1], .data = w.written() });
}
