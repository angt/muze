//! Native build only. Measure each BF16 shape on its actual proposal team.
const std = @import("std");
const Io = std.Io;
const Pool = @import("pool.zig");
const Schedule = @import("schedule.zig");
const Draft = @import("draft.zig");
const host = @import("host.zig");
const tune = @import("tune");
const h = 6656;
const Masks = [2]u32;
const stock: Masks = .{ 0, 0 };

// Run both orders in each block. A 2% win on the geometric mean
// must repeat across blocks, with a majority in each order too.
const Race = struct {
    const blocks = 10;
    const required = 8;
    wins: [2]usize = .{ 0, 0 },
    paired: usize = 0,

    fn add(r: *Race, times: [2][2]u64) void {
        for (times) |ns| if (ns[0] == 0 or ns[1] == 0) return;
        var ratio: f64 = 1;
        for (times, &r.wins) |ns, *count| {
            if (ns[1] < ns[0]) count.* += 1;
            ratio *= @as(f64, @floatFromInt(ns[1])) / @as(f64, @floatFromInt(ns[0]));
        }
        if (ratio < 0.98 * 0.98) r.paired += 1;
    }

    fn faster(r: Race) bool {
        return r.paired >= required and @min(r.wins[0], r.wins[1]) > blocks / 2;
    }
};

const copies = 3;
const Batch = struct {
    weights: []const [h]u16,
    src: []const [h]f32,
    x: [][h]f32,
    out: [2][]f32,

    // Visit three distinct matrices before changing kernels. Restore
    // the inputs because linearWith rounds activations in place.
    fn run(b: Batch, pool: *Pool, comptime rows: usize, n: usize, start: usize, arm: usize, slot: usize) u64 {
        const out: [*][rows]f32 = @ptrCast(b.out[slot].ptr);
        @memcpy(b.x[0 .. n * copies], b.src[0 .. n * copies]);
        const begin = Io.Timestamp.now(pool.io, .awake);
        for (0..copies) |m| {
            const offset = (start + m) % copies * 1664;
            Draft.linearWith(pool, b.weights[offset..][0..rows], b.x[m * n ..][0..n], out[m * n ..][0..n], n, arm == 1);
        }
        return @intCast(begin.untilNow(pool.io, .awake).toNanoseconds());
    }

    fn sample(b: Batch, pool: *Pool, comptime rows: usize, n: usize, sweep: usize, race: *Race) !void {
        const left = Race.blocks + 1 - sweep;
        if (race.faster() or race.paired + left < Race.required) return;
        const start = sweep + n;
        var times: [2][2]u64 = undefined;
        const pf = host.pageIns();
        for (0..2) |pass| {
            const first = (start + pass) % 2;
            for (0..2) |k| {
                const arm = first ^ k;
                // Give each kernel both destinations per block. Flip the first
                // destination every two sweeps, independently of kernel order.
                const slot = k ^ ((sweep / 2) % 2);
                times[first][arm] = b.run(pool, rows, n, start, arm, slot);
            }
            const len = n * rows * copies;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(b.out[0][0..len]), std.mem.sliceAsBytes(b.out[1][0..len]))) return error.DraftProjectionMismatch;
        }
        if (sweep != 0 and pf == host.pageIns()) race.add(times);
    }
};

fn measure(a: std.mem.Allocator, io: Io) !Masks {
    const weights = try a.alloc([h]u16, copies * 1664);
    const x = try a.alloc([h]f32, copies * 16);
    const src = try a.alloc([h]f32, x.len);
    const y = try a.alloc(f32, copies * 16 * 1664);
    const ref = try a.alloc(f32, y.len);
    var gen = std.Random.DefaultPrng.init(0x15bf);
    const rng = gen.random();
    for (weights) |*row| for (row) |*v| {
        const bits = 0x3c00 | (rng.int(u16) & 0x83ff);
        v.* = if (@import("builtin").cpu.arch.endian() == .little) bits else @byteSwap(bits);
    };
    for (src) |*row| for (row) |*v| {
        v.* = rng.float(f32) - 0.5;
    };
    const batch = Batch{ .weights = weights, .src = src, .x = x, .out = .{ ref, y } };
    var pool: Pool = .{ .io = io };
    try Schedule.start(&pool, tune);
    defer pool.stop();
    var races: [2][17]Race = @splat(@splat(.{}));
    for (0..Race.blocks + 1) |s| {
        for (0..15) |i| {
            const width = 2 + (i + s * 7) % 15;
            pool.use(Schedule.teamSize(tune, width));
            // The transition runs with the proposal team on one fewer input.
            try batch.sample(&pool, 1664, width, s, &races[0][width]);
            try batch.sample(&pool, 256, width - 1, s, &races[1][width - 1]);
        }
    }
    var masks = stock;
    for (&masks, &races) |*mask, *row| {
        for (row, 0..) |r, n| if (r.faster()) {
            mask.* |= @as(u32, 1) << @intCast(n);
        };
    }
    return masks;
}

fn cached(io: Io, path: []const u8) ?Masks {
    var buf: [17]u8 = undefined;
    const bytes = Io.Dir.cwd().readFile(io, path, &buf) catch return null;
    if (bytes.len != 16) return null;
    const data = std.mem.bytesToValue([4]u32, bytes[0..16]);
    if (data[0] != ~data[2] or data[1] != ~data[3]) return null;
    if (data[0] & ~@as(u32, 0x1fffc) != 0 or data[1] & ~@as(u32, 0xfffe) != 0) return null;
    return data[0..2].*;
}

fn save(io: Io, path: []const u8, masks: Masks) !void {
    var tmp = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer tmp.deinit(io);
    const data = [4]u32{ masks[0], masks[1], ~masks[0], ~masks[1] };
    try tmp.file.writeStreamingAll(io, std.mem.asBytes(&data));
    try tmp.replace(io);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const machine = host.Host.probe(io);
    var key = std.hash.Wyhash.init(machine.fingerprint() ^ tune.plan_id.?);
    key.update(@import("builtin").zig_version_string);
    inline for (.{ "draft_probe.zig", "draft.zig", "pool.zig", "schedule.zig", "q4.zig" }) |name| key.update(@embedFile(name));
    const path = try std.fmt.allocPrint(a, "{s}/muze-bf16-v1-{x}", .{ args[2], key.final() });
    var source: enum { measured, cached, blocked } = .measured;
    const masks = blk: {
        if (!std.mem.eql(u8, args[4], "retune")) {
            if (cached(io, path)) |value| {
                source = .cached;
                break :blk value;
            }
        }
        if (std.mem.eql(u8, args[4], "frozen")) {
            source = .blocked;
            break :blk stock;
        }
        const value = try measure(a, io);
        try save(io, path, value);
        break :blk value;
    };
    std.debug.print("DFlash BF16 {s}  tiled masks  conv {x}  transition {x}\n", .{ @tagName(source), masks[0], masks[1] });
    const base = try Io.Dir.cwd().readFileAlloc(io, args[3], a, .limited(1024 * 1024));
    const config = try std.fmt.allocPrint(a, "{s}\npub const draft_tiles = [2]u32{{ 0x{x}, 0x{x} }};\n", .{ base, masks[0], masks[1] });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = config });
}

test "BF16 selection requires wins in both orders and tolerates a stall" {
    const fast = [2][2]u64{ .{ 100, 90 }, .{ 100, 90 } };
    var race = Race{};
    for (0..7) |_| race.add(fast);
    try std.testing.expect(!race.faster());
    race.add(.{ .{ 100, 3000 }, .{ 100, 90 } });
    race.add(fast);
    try std.testing.expect(race.faster());
    race = .{};
    for (0..Race.blocks) |_| race.add(.{ .{ 100, 70 }, .{ 100, 110 } });
    try std.testing.expect(!race.faster());
    race = .{};
    for (0..Race.blocks) |_| race.add(.{ .{ 100, 99 }, .{ 100, 99 } });
    try std.testing.expect(!race.faster());
}
