// Fixed-work target inference. All token IDs are inputs, including EOS.
const std = @import("std");
const Io = std.Io;
const Engine = @import("engine.zig");
const Weights = @import("weights.zig");
const host = @import("host.zig");
const mac = @import("builtin").os.tag == .macos;
const L = @import("layout.zig");
const tune = @import("tune");
const Bench = @This();

pub const usage =
    \\muze bench [TEST ...] [options]
    \\
    \\  ppN           Process N prompt tokens, projecting the final position
    \\  tgN           Decode N tokens one at a time, starting with empty KV
    \\
    \\  --runs N      Measured runs per test after warmup (default 1)
    \\  --csv         Write one CSV row per test
    \\  --model FILE  Local pack, created if absent (default muze.bin)
    \\  --ram MiB     Override the memory budget (0 streams all weights)
    \\
    \\Defaults to pp512 tg128. Fixed input IDs, no sampling or EOS stop.
    \\Try 'muze bench pp128 pp512 tg128 --runs 5'.
    \\
;

const Kind = enum { pp, tg };
const Case = struct { kind: Kind, count: usize };

model: []const u8 = "muze.bin",
ram: ?usize = null,
runs: usize = 1,
csv: bool = false,
cases: []const Case = &.{ .{ .kind = .pp, .count = 512 }, .{ .kind = .tg, .count = 128 } },

pub fn parse(a: std.mem.Allocator, args: []const [:0]const u8) !Bench {
    var b: Bench = .{};
    const cases = try a.alloc(Case, args.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.startsWith(u8, arg, "-")) {
            if (std.mem.eql(u8, arg, "--csv")) {
                b.csv = true;
                continue;
            }
            const Opt = enum { @"--model", @"--ram", @"--runs" };
            const key = std.meta.stringToEnum(Opt, arg) orelse return error.UnknownOption;
            i += 1;
            if (i == args.len or std.mem.startsWith(u8, args[i], "--")) return error.MissingValue;
            const value = args[i];
            switch (key) {
                .@"--model" => b.model = value,
                .@"--ram" => b.ram = @as(usize, try std.fmt.parseInt(u32, value, 10)) << 20,
                .@"--runs" => {
                    b.runs = try std.fmt.parseInt(u16, value, 10);
                    if (b.runs == 0) return error.InvalidRuns;
                },
            }
            continue;
        }
        if (arg.len < 3) return error.InvalidTest;
        const kind = std.meta.stringToEnum(Kind, arg[0..2]) orelse return error.InvalidTest;
        for (arg[2..]) |c| if (!std.ascii.isDigit(c)) return error.InvalidTest;
        const count = try std.fmt.parseInt(usize, arg[2..], 10);
        if (count == 0 or count > L.limit) return error.BadTokenCount;
        cases[n] = .{ .kind = kind, .count = count };
        n += 1;
    }
    if (n != 0) b.cases = cases[0..n];
    return b;
}

fn tokens(ids: []u32) void {
    var gen = std.Random.DefaultPrng.init(0);
    ids[0] = @import("tokenizer.zig").bos;
    for (ids[1..]) |*id| id.* = gen.random().uintLessThan(u32, L.vocab);
}

fn execute(e: anytype, kind: Kind, ids: []const u32, logits: *[L.vocab]f32) !void {
    var off: usize = 0;
    while (off < ids.len) {
        const width = if (kind == .tg) 1 else e.batch;
        const end = @min(ids.len, off + width);
        const project = kind == .tg or end == ids.len;
        try e.forward(ids[off..end], if (project) .{ .logits = logits } else .none);
        if (project) std.mem.doNotOptimizeAway(logits);
        off = end;
    }
}

const Stats = struct {
    runs: usize = 0,
    ms: f64 = 0,
    rate: f64 = 0,
    m2: f64 = 0,
    fn add(s: *Stats, n: usize, elapsed: i96) void {
        const ns: f64 = @floatFromInt(@max(1, elapsed));
        const rate = @as(f64, @floatFromInt(n)) * 1e9 / ns;
        s.runs += 1;
        const runs: f64 = @floatFromInt(s.runs);
        s.ms += (ns / 1e6 - s.ms) / runs;
        const delta = rate - s.rate;
        s.rate += delta / runs;
        s.m2 += delta * (rate - s.rate);
    }
    fn sd(s: Stats) f64 {
        return if (s.runs == 1) 0 else @sqrt(s.m2 / @as(f64, @floatFromInt(s.runs - 1)));
    }
};

pub fn run(b: Bench, a: std.mem.Allocator, io: Io, file: Io.File, head: L.Header) !void {
    const plan = if (!mac and b.ram == null) host.memory(io) else null;
    const logits = try a.create([L.vocab]f32);
    const cpu = @import("builtin").cpu.model.name;
    var buf: [1024]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &buf);
    const w = &stdout.interface;
    if (b.csv) {
        try w.writeAll("test,runs,ms,tok_s,sd_tok_s,workers,batch,mapped_bytes,streamed_bytes,kv_read_bytes,cpu,pack,rows,vector_bytes,budget_bytes,mode,heads,transpose\n");
    } else {
        try w.print("Muse Glimmer 1.5 30B INT4   {s}   {d}/{d} workers (decode/prefill)   {s}", .{ cpu, tune.decode.workers, tune.prompt.workers, &head.magic });
        if (tune.plan_id) |id| try w.print("   plan {x}", .{id});
        try w.writeAll("\n\n");
        try w.writeAll("test        runs         ms       tok/s        sd    mapped MiB    stream MiB\n");
    }
    try w.flush();
    const tty = !b.csv and try Io.File.stderr().isTty(io) and try Io.File.stdout().isTty(io);
    for (b.cases) |case| {
        var label: [12]u8 = undefined;
        const name = try std.fmt.bufPrint(&label, "{s}{d}", .{ @tagName(case.kind), case.count });
        if (tty) std.debug.print("{s}   warming up...\r", .{name});
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const ids = try alloc.alloc(u32, case.count);
        tokens(ids);
        const ram = b.ram orelse Engine.autoBudget(plan orelse host.memory(io), ids.len, 0);
        var e: Engine = undefined;
        try e.init(alloc, io, file, head, if (case.kind == .pp) ids.len else 1, ids.len, ram, 0, false);
        defer e.deinit();
        if (b.ram == null) e.weights.automatic = .{ .allocator = alloc, .fixed = Engine.kvBytes(ids.len) };
        const planned = e.weights.mapped;
        const cold = e.weights.cold < L.parts.len;
        if (cold and b.ram == null and !b.csv) {
            const need = std.mem.alignForward(usize, Weights.scan_bytes + Engine.kvBytes(ids.len), 1 << 20);
            std.debug.print("{s}  streaming weights  auto budget {d} MiB  full mapping needs {d} MiB\n", .{ name, ram >> 20, need >> 20 });
        }
        const warm = if (case.kind == .pp) ids else ids[0..1];
        const initial = host.pageIns();
        try execute(&e, case.kind, warm, logits);
        // Give decode another untimed pass if it had to load the mapping.
        if (mac and case.kind == .tg and !cold and host.pageIns() > initial) {
            e.pos = 0;
            try execute(&e, case.kind, warm, logits);
        }
        const ready = host.pageIns();
        var stats: Stats = .{};
        e.weights.read_bytes = 0;
        for (0..b.runs) |r| {
            if (tty) std.debug.print("{s}   run {d}/{d}         \r", .{ name, r + 1, b.runs });
            e.pos = 0;
            e.cache.spill_read = 0;
            const start = Io.Timestamp.now(io, .awake);
            try execute(&e, case.kind, ids, logits);
            stats.add(ids.len, start.untilNow(io, .awake).toNanoseconds());
        }
        const faults = host.pageIns() -| ready;
        if (faults != 0) {
            const sustained = @as(f64, @floatFromInt(ids.len)) * 1000 / stats.ms;
            std.debug.print("{s}  {d} {s} during measured runs  {d:.2} tok/s sustained\n", .{ name, faults, if (mac) "page-ins" else "major faults", sustained });
        }
        const mapped = e.weights.mapped;
        e.weights.report(planned, name);
        const streamed = e.weights.read_bytes / b.runs;
        if (b.csv) {
            const phase = tune.phase(e.batch);
            const mode = if (head.stripes()) phase.mode else "planar";
            try w.print("{s},{d},{d:.3},{d:.6},{d:.6},{d},{d},{d},{d},{d},{s},{s},{d},{d},{d},{s},{d},{}\n", .{
                name,          b.runs,      stats.ms,        stats.rate,  stats.sd(),
                phase.workers, e.batch,     mapped,          streamed,    e.cache.spill_read,
                cpu,           &head.magic, phase.rows,      phase.bytes, ram,
                mode,          phase.heads, phase.transpose,
            });
        } else {
            try w.print("{s:<10} {d:5} {d:10.1} {d:11.2} {d:9.2} {d:13} {d:13}\n", .{ name, b.runs, stats.ms, stats.rate, stats.sd(), mapped >> 20, streamed >> 20 });
        }
        try w.flush();
    }
}

test "the default and custom schedules accept only benchmark options" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b = try parse(a, &.{});
    try std.testing.expectEqual(1, b.runs);
    try std.testing.expectEqual(2, b.cases.len);
    try std.testing.expectEqual(Case{ .kind = .pp, .count = 512 }, b.cases[0]);
    try std.testing.expectEqual(Case{ .kind = .tg, .count = 128 }, b.cases[1]);
    const c = try parse(a, &.{ "tg1", "--csv", "--runs", "5", "pp513", "--model", "file", "--ram", "0" });
    try std.testing.expect(c.csv);
    try std.testing.expectEqual(5, c.runs);
    try std.testing.expectEqual(0, c.ram.?);
    try std.testing.expectEqualStrings("file", c.model);
    try std.testing.expectEqual(Case{ .kind = .tg, .count = 1 }, c.cases[0]);
    try std.testing.expectEqual(Case{ .kind = .pp, .count = 513 }, c.cases[1]);
    for ([_][:0]const u8{ "--lookup", "--seed", "--greedy", "--logits", "--draft", "-n", "--raw" }) |arg|
        try std.testing.expectError(error.UnknownOption, parse(a, &.{arg}));
    for ([_][:0]const u8{ "pp", "pp+2", "tg-2", "tg2a", "ab3", "hello" }) |arg|
        try std.testing.expectError(error.InvalidTest, parse(a, &.{arg}));
    try std.testing.expectError(error.BadTokenCount, parse(a, &.{"pp0"}));
    try std.testing.expectError(error.BadTokenCount, parse(a, &.{"tg1048577"}));
    try std.testing.expectError(error.InvalidRuns, parse(a, &.{ "--runs", "0" }));
    try std.testing.expectError(error.MissingValue, parse(a, &.{"--model"}));
    try std.testing.expectError(error.MissingValue, parse(a, &.{ "--model", "--csv" }));
}

test "fixed token stream, causal chunking and projections ignore stop tokens" {
    const T = @import("tokenizer.zig");
    const Trace = struct {
        batch: usize = 128,
        widen: bool = false,
        calls: usize = 0,
        heads: usize = 0,
        first_head: usize = 0,
        pos: usize = 0,
        last: usize = 0,
        source: []const u32,
        fn forward(t: *@This(), input: []const u32, output: Engine.Output) !void {
            try std.testing.expectEqualSlices(u32, t.source[t.pos..][0..input.len], input);
            t.calls += 1;
            t.pos += input.len;
            if (t.widen) t.batch = 512;
            t.last = input.len;
            switch (output) {
                .none => {},
                .rank => return error.UnexpectedSampling,
                .logits => {
                    if (t.heads == 0) t.first_head = t.pos;
                    t.heads += 1;
                },
            }
        }
    };
    const logits = try std.testing.allocator.create([L.vocab]f32);
    defer std.testing.allocator.destroy(logits);
    var ids: [513]u32 = undefined;
    tokens(&ids);
    var copy: [128]u32 = undefined;
    tokens(&copy);
    try std.testing.expectEqual(T.bos, ids[0]);
    try std.testing.expectEqualSlices(u32, &copy, ids[0..128]);
    for (ids) |id| try std.testing.expect(id < L.vocab);
    ids[1] = T.eos;
    ids[2] = T.eot;
    var pp = Trace{ .source = &ids };
    try execute(&pp, .pp, &ids, logits);
    try std.testing.expectEqual(513, pp.pos);
    try std.testing.expectEqual(5, pp.calls);
    try std.testing.expectEqual(1, pp.heads);
    try std.testing.expectEqual(513, pp.first_head);
    try std.testing.expectEqual(1, pp.last);
    var cold = Trace{ .source = &ids, .batch = 64, .widen = true };
    try execute(&cold, .pp, ids[0..512], logits);
    try std.testing.expectEqual(2, cold.calls);
    try std.testing.expectEqual(448, cold.last);
    try std.testing.expectEqual(1, cold.heads);
    var tg = Trace{ .source = &ids };
    try execute(&tg, .tg, ids[0..128], logits);
    try std.testing.expectEqual(128, tg.pos);
    try std.testing.expectEqual(128, tg.calls);
    try std.testing.expectEqual(128, tg.heads);
    try std.testing.expectEqual(1, tg.first_head);
}

test "average per-run throughput and sample standard deviation" {
    var s: Stats = .{};
    s.add(128, 1_000_000_000);
    try std.testing.expectEqual(0, s.sd());
    s.add(128, 2_000_000_000);
    try std.testing.expectEqual(96, s.rate);
    try std.testing.expectEqual(1500, s.ms);
    try std.testing.expectApproxEqAbs(@as(f64, @sqrt(2048.0)), s.sd(), 1e-10);
}
