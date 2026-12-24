const std = @import("std");
const Io = std.Io;
const host = @import("host.zig");
const Host = host.Host;
const Predictor = @import("predictor.zig");
const Sampler = @import("sampler.zig");
const Pool = @import("pool.zig");
const q4 = @import("q4.zig");
const A = @import("attention.zig");
const Mode = Pool.Mode;
const modes = std.enums.values(Mode);
const widths = [_]u8{ 16, 32, 64 };

const Pick = extern struct {
    rows: u8,
    bytes: u8,
    workers: u8,
    mode: Mode,
    prefetch: u8 = 0,
    heads: u8 = 4,
    transpose: u8 = 0,

    fn valid(p: Pick, h: *const Host) bool {
        if (std.mem.findScalar(u8, p.mode.prefetches(), p.prefetch) == null) return false;
        if (p.heads != 4 and p.heads != 8 or p.transpose > 1) return false;
        if (p.workers == 0 or p.workers > h.threads()) return false;
        if (!std.math.isPowerOfTwo(p.rows) or p.rows < 8 or p.rows > 128) return false;
        if (p.bytes != 16 and p.bytes != 32 and p.bytes != 64) return false;
        if (p.bytes > q4.width or (p.bytes == 16 and q4.width > 16)) return false;
        return (p.mode == .planar or p.rows >= 16) and p.mode.supports(p.bytes);
    }

    fn emit(p: Pick, w: *Io.Writer, name: []const u8) !void {
        // Keep a stripe kernel for an existing Q2 file if the build picked Q1.
        const mode: Mode = if (p.mode != .planar) p.mode else if (p.bytes == 64) .stripe4 else .stripe2;
        try w.print("pub const {s}: Phase = .{{ .workers = {d}, .rows = {d}, .bytes = {d}, .mode = \"{s}\", .heads = {d}, .transpose = {} }};\n", .{ name, p.workers, p.rows, p.bytes, @tagName(mode), p.heads, p.transpose != 0 });
        std.debug.print("{s}  {s}  {d} workers  {d} rows  {d} B  {d} heads{s}\n", .{ name, @tagName(p.mode), p.workers, p.rows, p.bytes, p.heads, if (p.transpose == 1) " transposed" else "" });
    }
};

const batches = [_]u16{ 32, 64, 128, 256, 512 };
const max_batch = batches[batches.len - 1];

const Plan = extern struct {
    decode: Pick,
    prompt: Pick,
    cutoff: u8 = 2,
    pin: u8 = 1,
    batch: u16 = 32,
    verify_us: [2][2]u32 = .{ .{ 1, 1 }, .{ 1, 1 } },

    fn valid(p: Plan, h: *const Host) bool {
        return p.decode.valid(h) and p.prompt.valid(h) and p.prompt.prefetch == 0 and
            (p.decode.mode == .planar) == (p.prompt.mode == .planar) and
            p.verify_us[0][0] != 0 and p.verify_us[0][1] != 0 and
            p.verify_us[1][0] != 0 and p.verify_us[1][1] != 0 and
            p.cutoff >= 2 and p.cutoff <= 17 and p.pin <= 1 and
            std.mem.findScalar(u16, &batches, p.batch) != null;
    }
};

const hdim = 6656;
const fdim = 19968;
const size = fdim * hdim / 256 * 132;
const projection = 4096 * hdim / 256 * 132;

fn median(times: []i64) i64 {
    std.mem.sort(i64, times, {}, std.sort.asc(i64));
    return @divTrunc(times[(times.len - 1) / 2] + times[times.len / 2], 2);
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
    packed_rows: ?u8 = null,
    batches: []const u16 = &.{},
    verify: ?*const Verify = null,

    fn init(a: std.mem.Allocator) !Fixture {
        const data = try a.alignedAlloc(u8, .@"64", 3 * size + projection);
        for (data, 0..) |*b, i| b.* = @intCast(1 + (i * 37) % 57);
        const x = try a.alloc(q4.Input, max_batch);
        for (x, 0..) |*v, i| {
            const q: i8 = @intCast(i % 31 + 1);
            v.q = @splat(q);
            v.sums = @splat(@as(f32, @floatFromInt(q)) * 256);
            v.scale = 0.005;
        }
        const len = @as(usize, max_batch) * fdim;
        return .{ .data = data, .x = x, .y = try a.alloc(f32, len), .z = try a.alloc(f32, len) };
    }

    fn measure(f: Fixture, pool: *Pool, p: Pick, full: bool) i64 {
        inline for (widths) |n| {
            if (n > q4.width or (n == 16 and q4.width > 16)) continue;
            inline for (modes) |mode| {
                if (comptime !mode.supports(n)) continue;
                inline for (comptime mode.prefetches()) |ahead| if (p.bytes == n and p.mode == mode and p.prefetch == ahead) {
                    const r: usize = p.rows;
                    const tile: ?usize = if (mode == .planar) f.packed_rows orelse r else null;
                    var gate = Pool.matrix(hdim, n, mode, ahead, r, tile, f.data[0..size], f.x, f.y, fdim);
                    var up = Pool.matrix(hdim, n, mode, ahead, r, tile, f.data[size .. 2 * size], f.x, f.z, fdim);
                    var down = Pool.matrix(fdim, n, mode, ahead, r, tile, f.data[2 * size .. 3 * size], f.x, f.y, hdim);
                    var out = Pool.matrix(4096, n, mode, ahead, r, tile, f.data[3 * size ..], f.x, f.y, hdim);
                    if (full) gate.up = &up;
                    var times: [5]i64 = undefined;
                    const reps: usize = if (full and f.batches[0] * f.batches.len < max_batch) 5 else 3;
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
                                if (f.verify) |v| v.finish(pool, p, gate, b);
                            }
                            std.mem.doNotOptimizeAway(f.y[16]);
                        }
                        if (i != 0) times[i - 1] = start.untilNow(pool.io, .awake).toMicroseconds();
                    }
                    return median(times[0..reps]);
                };
            }
        }
        unreachable;
    }
};

// Screen both phases against both physical layouts. One contender per
// worker count and kernel advances to the full FFN / output benchmark.
fn race(io: Io, h: *const Host, fixture: Fixture, prompt: bool, packed_rows: ?u8) ![2]Trial {
    const limit = h.threads();
    const physical = limit - h.smt;
    const counts = [_]usize{
        1,
        (h.performance + 1) / 2,
        (h.performance * 3 + 3) / 4,
        h.performance,
        (h.performance + physical + 1) / 2,
        physical,
        (physical + limit + 1) / 2,
        limit,
    };
    var winners: [2][host.max_workers + modes.len]Trial = @splat(@splat(.{}));
    var f = fixture;
    f.packed_rows = packed_rows;
    f.batches = if (prompt) &.{16} else &.{ 1, 1, 1 };
    for (1..limit + 1) |threads| {
        // Try every count on laptops. Bound the search on large servers.
        if (limit > 12 and std.mem.findScalar(usize, &counts, threads) == null) continue;
        var pool: Pool = .{ .io = io };
        try pool.start(h.cores[0..threads]);
        defer pool.stop();
        for (modes, 0..) |mode, m| {
            switch (mode) {
                .planar, .stripe2 => {},
                .masked, .ahead => if (prompt) continue,
                else => if (!prompt) continue,
            }
            const group = &winners[@intFromBool(mode != .planar)];
            for (widths) |n| {
                for ([_]u8{ 8, 16, 32, 64, 128 }) |rows| {
                    const p = Pick{ .rows = rows, .bytes = n, .workers = @intCast(threads), .mode = mode, .prefetch = mode.prefetches()[0] };
                    if (!p.valid(h)) continue;
                    const us = f.measure(&pool, p, false);
                    group[threads - 1].consider(p, us);
                    group[host.max_workers + m].consider(p, us);
                }
            }
        }
    }

    if (prompt) f.batches = &.{32};
    var best: [2]Trial = @splat(.{});
    for (&winners, &best) |*group, *b| {
        retry: for (group, 0..) |t, i| {
            if (t.us == std.math.maxInt(i64)) continue;
            for (group[0..i]) |other| if (other.us != std.math.maxInt(i64) and std.meta.eql(other.pick, t.pick)) continue :retry;
            var pool: Pool = .{ .io = io };
            try pool.start(h.cores[0..t.pick.workers]);
            defer pool.stop();
            b.consider(t.pick, f.measure(&pool, t.pick, true));
        }
    }
    if (!prompt) best[1] = try tunePrefetch(io, h, f, best[1].pick);
    return best;
}

// Refine just the striped decode finalist. Run in both orders to
// balance clock drift while keeping the dot product and tiling fixed.
fn tunePrefetch(io: Io, h: *const Host, f: Fixture, pick: Pick) !Trial {
    var pool: Pool = .{ .io = io };
    try pool.start(h.cores[0..pick.workers]);
    defer pool.stop();
    const count = q4.distances.len;
    var times: [count]i64 = undefined;
    var best: Trial = .{};
    for (0..2 * count) |i| {
        const j = @min(i, 2 * count - 1 - i);
        var p = pick;
        p.prefetch = q4.distances[j];
        if (p.mode != .masked) p.mode = if (p.prefetch == 0) .stripe2 else .ahead;
        const us = f.measure(&pool, p, true);
        if (i < count) {
            times[j] = us;
        } else {
            const avg = @divTrunc(times[j] + us, 2);
            std.debug.print("  prefetch {d}  {d} us\n", .{ p.prefetch, avg });
            best.consider(p, avg);
        }
    }
    return best;
}

// Find one crossover for the entire range of speculative widths. Minimize
// total time on both sides, so a noisy win at one width cannot force a switch.
fn crossover(fixture: Fixture, pool: *Pool, plan: Plan) u8 {
    var f = fixture;
    var delta: i64 = 0;
    var best: i64 = 0;
    var cutoff: u8 = 2;
    for (2..17) |n| {
        f.batches = &.{@intCast(n)};
        pool.use(plan.decode.workers);
        delta += f.measure(pool, plan.decode, true);
        pool.use(plan.prompt.workers);
        delta -= f.measure(pool, plan.prompt, true);
        if (delta < best) {
            best = delta;
            cutoff = @intCast(n + 1);
        }
    }
    return cutoff;
}

// Compare the same 512 tokens for every schedule. Recheck the short
// prompt winner against the full P-core, physical and SMT groups.
fn tunePrompt(io: Io, h: *const Host, fixture: Fixture, plan: *Plan) !void {
    var f = fixture;
    const counts = [_]usize{ plan.prompt.workers, h.performance, h.threads() - h.smt, h.threads() };
    var best: i64 = std.math.maxInt(i64);
    for (counts, 0..) |workers, i| {
        if (std.mem.findScalar(usize, counts[0..i], workers) != null) continue;
        var pool: Pool = .{ .io = io };
        try pool.start(h.cores[0..workers]);
        defer pool.stop();
        var pick = plan.prompt;
        pick.workers = @intCast(workers);
        for (batches) |b| {
            const schedule: [max_batch / batches[0]]u16 = @splat(b);
            f.batches = schedule[0 .. max_batch / b];
            const us = f.measure(&pool, pick, true);
            if (us < best) {
                best = us;
                plan.prompt = pick;
                plan.batch = b;
            }
        }
    }
}

// One caller serves both phases. Score its affinity at the pp512/tg128 ratio.
fn cost(fixture: Fixture, pool: *Pool, plan: Plan) i64 {
    var f = fixture;
    pool.use(plan.decode.workers);
    f.batches = &.{ 1, 1, 1 };
    const decode = f.measure(pool, plan.decode, true);
    pool.use(plan.prompt.workers);
    f.batches = &.{plan.batch};
    return decode * plan.batch + 12 * f.measure(pool, plan.prompt, true);
}

// Cost of one vs two outputs with the selected kernels. Four layers
// preserve the model's three local attention calls per global call.
const Verify = struct {
    pos: usize,
    local: []A.Local,
    global: []A.Global,
    top: []Sampler.Top,

    fn finish(v: *const Verify, pool: *Pool, pick: Pick, job: Pool.Job, layer: usize) void {
        const n = job.x.len;
        // Reuse the gate kernel for Q/K/V/gate and about 1/52 of the head.
        var j = job;
        j.up = null;
        const rows = 2 * (4096 + 256);
        j.data = job.data[0 .. rows * hdim / 256 * 132];
        j.count = rows / j.block;
        pool.run(j);

        const pos = v.pos;
        const gate: [2]A.Query = @splat(@splat(1));
        var q = gate;
        inline for (.{ 4, 8 }) |heads| inline for (.{ false, true }) |transpose| {
            if (pick.heads == heads and pick.transpose == @intFromBool(transpose)) {
                if (layer == 3)
                    A.sweep(heads, transpose, pool, A.Global, v.global[0 .. pos + n], pos, q[0..n], gate[0..n], &.{})
                else
                    A.sweep(heads, transpose, pool, A.Local, v.local, pos, q[0..n], gate[0..n], &.{});
            }
        };

        const tops = v.top[0 .. n * pick.workers];
        for (tops) |*top| top.* = .{ .limit = Sampler.k };
        j.data = job.data[j.data.len..][0..projection];
        j.packed_rows = @min(64, j.packed_rows);
        j.block = @max(j.block, j.packed_rows);
        j.count = 4096 / j.block;
        j.head = .{ .partial = tops, .first = 0, .dump = null };
        pool.run(j);
    }
};

fn tuneLookup(a: std.mem.Allocator, fixture: Fixture, pool: *Pool, plan: Plan) ![2][2]u32 {
    var f = fixture;
    var check = Verify{
        .pos = 0,
        .local = try a.alloc(A.Local, 2048 + 2),
        .global = try a.alloc(A.Global, Predictor.contexts[1] + 2),
        .top = try a.alloc(Sampler.Top, @as(usize, 2) * @max(plan.decode.workers, plan.prompt.workers)),
    };
    @memset(std.mem.sliceAsBytes(check.local), 0x3e);
    @memset(std.mem.sliceAsBytes(check.global), 0x30);
    var result: [2][2]u32 = undefined;
    f.verify = &check;
    for (Predictor.contexts, &result) |pos, *us| {
        check.pos = pos;
        // Alternate the order to balance clock drift. Discard outliers
        // independently so one slow sample can't enable costly guesses.
        var times: [2][6]i64 = undefined;
        for (0..times[0].len) |i| {
            for (0..2) |j| {
                const index = j ^ (i & 1);
                const n: u16 = @intCast(index + 1);
                const pick = if (n < plan.cutoff) plan.decode else plan.prompt;
                pool.use(pick.workers);
                const batch: [4]u16 = @splat(n);
                f.batches = &batch;
                times[index][i] = f.measure(pool, pick, true);
            }
        }
        // The model has thirteen groups of four layers.
        for (&times, us) |*samples, *t| t.* = std.math.lossyCast(u32, @max(1, median(samples)) * 13);
    }
    return result;
}

fn search(init: std.process.Init, h: *const Host) !Plan {
    const a = init.arena.allocator();
    var f = try Fixture.init(a);
    host.place(h.cores[0], false);
    const decode = try race(init.io, h, f, false, null);
    const prompt = try race(init.io, h, f, true, decode[0].pick.rows);
    // Eight triples of decode and three 32-token prompts preserve the
    // tg128 / pp512 ratio when choosing a shared weight layout.
    const which = @intFromBool(8 * decode[1].us + 3 * prompt[1].us < 8 * decode[0].us + 3 * prompt[0].us);
    var plan = Plan{ .decode = decode[which].pick, .prompt = prompt[which].pick };
    f.packed_rows = plan.decode.rows;
    try tunePrompt(init.io, h, f, &plan);
    const d = plan.decode.workers;
    const p = plan.prompt.workers;
    var pool: Pool = .{ .io = init.io };
    try pool.startSplit(h.cores[0..@max(d, p)], @min(d, p));
    defer pool.stop();
    plan.cutoff = crossover(f, &pool, plan);
    pool.use(p);
    try attention(a, &pool, &plan.prompt, 16);
    pool.use(d);
    try attention(a, &pool, &plan.decode, 1);
    if (h.cores[0] != host.any and @max(d, p) > 1) {
        const pinned = cost(f, &pool, plan);
        if (h.unpin()) {
            const free = cost(f, &pool, plan) + cost(f, &pool, plan);
            host.place(h.cores[0], false);
            plan.pin = @intFromBool(pinned + cost(f, &pool, plan) <= free);
        }
    }
    if (plan.pin == 0) _ = h.unpin();
    plan.verify_us = try tuneLookup(a, f, &pool, plan);
    return plan;
}

fn attention(a: std.mem.Allocator, pool: *Pool, pick: *Pick, b: usize) !void {
    const local = try a.alloc(A.Local, 544);
    defer a.free(local);
    const global = try a.alloc(A.Global, 1568);
    defer a.free(global);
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
    const input = try a.alloc(A.Query, b);
    defer a.free(input);
    const q = try a.alloc(A.Query, b);
    defer a.free(q);
    for (input) |*row| for (row) |*x| {
        x.* = rand.float(f32) * 2 - 1;
    };
    var best: i64 = std.math.maxInt(i64);
    inline for (.{ 4, 8 }) |heads| inline for (.{ false, true }) |transpose| {
        var times: [5]i64 = undefined;
        for (0..6) |i| {
            const start = Io.Timestamp.now(pool.io, .awake);
            @memcpy(q, input);
            A.sweep(heads, transpose, pool, A.Local, local, 512, q, input, &.{});
            @memcpy(q, input);
            A.sweep(heads, transpose, pool, A.Global, global, 1536, q, input, &.{});
            std.mem.doNotOptimizeAway(q[0][16]);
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
    if (args.len < 3) return error.MissingPath;
    for (args[3..]) |arg| if (!std.mem.eql(u8, arg, "--retune")) return error.UnknownOption;
    const h = Host.probe(init.io);
    var hash = std.hash.Wyhash.init(h.fingerprint());
    hash.update(@import("builtin").zig_version_string);
    inline for (.{ "tune.zig", "host.zig", "pool.zig", "q4.zig", "attention.zig", "sampler.zig", "predictor.zig" }) |name|
        hash.update(@embedFile(name));
    const key = hash.final();
    const path = try std.fmt.allocPrint(a, "{s}/muze-{x}", .{ args[2], key });
    const cwd = Io.Dir.cwd();
    const plan = blk: {
        var buf: [@sizeOf(Plan) + 1]u8 = undefined;
        const bytes = cwd.readFile(init.io, path, &buf) catch "";
        if (args.len == 3 and bytes.len == @sizeOf(Plan)) {
            const p = std.mem.bytesToValue(Plan, bytes);
            if (p.valid(&h)) break :blk p;
        }
        std.debug.print("Tuning {s}, {d} performance + {d} efficiency cores, {d} SMT siblings, {d} MiB RAM\n", .{ @import("builtin").cpu.model.name, h.performance, h.efficiency, h.smt, h.ram >> 20 });
        const p = try search(init, &h);
        var tmp = try cwd.createFileAtomic(init.io, path, .{ .replace = true });
        defer tmp.deinit(init.io);
        try tmp.file.writeStreamingAll(init.io, std.mem.asBytes(&p));
        try tmp.replace(init.io);
        break :blk p;
    };
    const stripes = plan.decode.mode != .planar;
    const workers = @max(plan.decode.workers, plan.prompt.workers);
    const reader = h.readerCore(workers);
    const estimate = if (h.l1 == 0 and h.l3 == 0) 8 << 20 else @max(h.l2 * 2, h.l3 / 4);
    const slab = std.mem.alignForward(usize, std.math.clamp(estimate, 2 << 20, 16 << 20), h.page);
    var w: Io.Writer.Allocating = .init(a);
    try w.writer.print(
        \\// Generated by zig build. Fingerprint {x}
        \\pub const page = {d};
        \\pub const ram = {d};
        \\pub const l1 = {d};
        \\pub const l2 = {d};
        \\pub const l3 = {d};
        \\pub const slab = {d};
        \\pub const stripes = {};
        \\pub const prefetch = {d};
        \\pub const verify_us = [2][2]u32{{ .{{ {d}, {d} }}, .{{ {d}, {d} }} }};
        \\pub const cutoff = {d};
        \\pub const prefill = {d};
        \\pub const reader = {d};
        \\pub const cores = [_]u16{{
    , .{ key, h.page, h.ram, h.l1, h.l2, h.l3, slab, stripes, plan.decode.prefetch, plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1], plan.cutoff, plan.batch, reader });
    for (h.cores[0..workers], 0..) |id, i| try w.writer.print("{d},", .{if (i == 0 and plan.pin == 0) host.any else id});
    try w.writer.writeAll("};\n");
    try w.writer.writeAll(
        \\pub const Phase = struct { workers: usize, rows: usize, bytes: usize, mode: []const u8, heads: usize, transpose: bool };
        \\pub fn phase(n: usize) Phase { return if (n < cutoff) decode else prompt; }
        \\
    );
    const affinity = if (h.cores[0] == host.any) "" else if (plan.pin == 1) "  main pinned" else "  main unpinned";
    std.debug.print("MUSE15Q{d}  prefill {d}  switch at {d} tokens  prefetch {d}{s}\n", .{ @as(u8, @intFromBool(stripes)) + 1, plan.batch, plan.cutoff, plan.decode.prefetch, affinity });
    std.debug.print("lookup  single/pair {d}/{d} us at 256, {d}/{d} us at 32K\n", .{ plan.verify_us[0][0], plan.verify_us[0][1], plan.verify_us[1][0], plan.verify_us[1][1] });
    try plan.decode.emit(&w.writer, "decode");
    try plan.prompt.emit(&w.writer, "prompt");
    try cwd.writeFile(init.io, .{ .sub_path = args[1], .data = w.written() });
}

test "cached phases may differ but must use one weight layout" {
    const h: Host = .{ .performance = 4, .page = 4096 };
    var p = Plan{
        .decode = .{ .rows = 32, .bytes = q4.width, .workers = 2, .mode = .stripe2 },
        .prompt = .{ .rows = 128, .bytes = q4.width, .workers = 4, .mode = .stripe4, .heads = 8, .transpose = 1 },
    };
    try std.testing.expect(p.valid(&h));
    p.decode.mode = .ahead;
    try std.testing.expect(!p.valid(&h));
    p.decode.prefetch = 8;
    try std.testing.expect(p.valid(&h));
    p.decode.prefetch = 3;
    try std.testing.expect(!p.valid(&h));
    p.decode.prefetch = 0;
    p.decode.mode = .stripe2;
    p.prompt.mode = .planar;
    try std.testing.expect(!p.valid(&h));
    p.decode.mode = .planar;
    try std.testing.expect(p.valid(&h));
    p.prompt.workers = 5;
    try std.testing.expect(!p.valid(&h));
    p.prompt.workers = 1;
    p.cutoff = 1;
    try std.testing.expect(!p.valid(&h));
    p.cutoff = 17;
    try std.testing.expect(p.valid(&h));
}

test "cached plans respect SMT capacity and full prompt schedules" {
    var h = Host{ .page = 4096, .performance = 2, .smt = 2 };
    h.cores[0..4].* = .{ 0, 2, 1, 3 };
    try std.testing.expectEqual(2, h.readerCore(1));
    try std.testing.expectEqual(1, h.readerCore(2));
    try std.testing.expectEqual(host.any, h.readerCore(4));
    const pick = Pick{ .rows = 32, .bytes = q4.width, .workers = 4, .mode = .stripe4 };
    var p = Plan{ .decode = pick, .prompt = pick, .pin = 0 };
    for (batches) |b| {
        p.batch = b;
        try std.testing.expect(p.valid(&h));
    }
    p.batch = 384;
    try std.testing.expect(!p.valid(&h));
    p.batch = 512;
    p.pin = 2;
    try std.testing.expect(!p.valid(&h));
    p.pin = 1;
    h.smt = 0;
    try std.testing.expect(!p.valid(&h));
}
