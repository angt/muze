const std = @import("std");
const Io = std.Io;
const builtin = @import("builtin");
const L = @import("layout.zig");
const tune = @import("tune");
const Schedule = @import("schedule.zig");
const Tuner = @import("tune.zig");
const Engine = @import("engine.zig");
const host = @import("host.zig");
const Micro = @import("micro.zig");
const Pool = @import("pool.zig");
const Bench = @This();
const Str = []const u8;

pub const usage = std.fmt.comptimePrint(
    \\muze bench [CASE ...] [--runs N] [--json]
    \\muze bench chat [--prompt TEXT] [-n N] [--seed N] [--ram MiB] [--model FILE]
    \\muze bench --compare FILE [--model FILE]
    \\
    \\Offline by default. Name kernels or run the standard suite.
    \\  read   128 MiB parallel scan       quant    64 FFN input vectors
    \\  qkv    Q/K/V and attention gate    out      attention output
    \\  gate   fused gate + up + SwiGLU    down     FFN output
    \\  layer  eight projections           pair     same layer for two positions
    \\  head   rank 19,968 vocabulary rows local    local attention at 2K
    \\  global global attention at 32K     prefill  gate for 512 tokens in tuned batches
    \\  local256 and global256 run the same attention at 256 tokens
    \\  Optional cases for 2 and 16 queries at 2K local and 32K global
    \\    local_pair  global_pair  local_prompt  global_prompt
    \\
    \\Chat uses a local model. Run 'muze download' first.
    \\Use --lookup 0|2 to override auto lookup. Defaults to seed 42 and 16 tokens.
    \\Use 'muze check' to verify generation.
    \\
    \\--runs N        Repeat kernels (default {d}) or sessions (default 1)
    \\--json          Write a report including the prompt and sampled IDs for chat
    \\--compare FILE  Replay a saved report and verify outputs
    \\
, .{@import("paired.zig").count});

pub const check_usage =
    \\muze check [--prompt TEXT] [-n N] [--seed N] [--ram MiB] [--model FILE]
    \\muze check --compare FILE [--model FILE]
    \\
    \\Compare first logits for split and whole prompts, then token IDs and text
    \\for serial and paired generation. Run 'muze download' first.
    \\
    \\-n N            Maximum new tokens (minimum 3, default 16)
    \\--prompt TEXT   Use a custom prompt
    \\--seed N        Sampling seed (default 42)
    \\--ram MiB       Memory budget (default auto)
    \\--model FILE    Local model (default muze.bin)
    \\--runs N        Repeat both checks (default 1)
    \\--json          Write a report including the prompt and sampled IDs
    \\--compare FILE  Replay a saved check and verify outputs
    \\
;

const Mode = enum { micro, chat, check };
const all = std.enums.values(Micro.Case)[0..@backingInt(Micro.Case.local_pair)];
const Settings = struct {
    mode: Mode,
    cases: []const Micro.Case,
    runs: u8,
    prompt: Str = "Return a JSON array with three objects for Paris, London and Rome. Give each a city and country key. Return only JSON.",
    count: usize = 16,
    seed: u64 = 42,
    ram: ?usize = null,
    lookup: ?usize = null,

    fn validate(s: Settings) !void {
        if (s.runs == 0) return error.InvalidRuns;
        if (s.count == 0 or s.count > L.limit) return error.BadTokenCount;
        if (s.lookup) |n| if (s.mode != .chat or (n != 0 and n != 2)) return error.InvalidLookup;
        if (s.mode == .check and s.count < 3) return error.CheckNeedsThreeTokens;
        if ((s.mode == .micro) != (s.cases.len != 0)) return error.InvalidCase;
        for (s.cases, 0..) |name, i| {
            if (std.mem.findScalar(Micro.Case, s.cases[0..i], name) != null) return error.DuplicateCase;
        }
    }

    fn sessions(s: Settings) usize {
        return switch (s.mode) {
            .micro => 0,
            .chat => s.runs,
            .check => @as(usize, s.runs) * 2,
        };
    }
};

settings: Settings,
model: Str = "muze.bin",
json: bool = false,
compare: ?Str = null,

pub fn parse(a: std.mem.Allocator, args: []const [:0]const u8) !Bench {
    var b = Bench{ .settings = .{ .mode = .micro, .cases = all, .runs = @import("paired.zig").count } };
    const s = &b.settings;
    var i: usize = 0;
    if (args.len > 0) s.mode = std.meta.stringToEnum(Mode, args[0]) orelse .micro;
    if (s.mode != .micro) {
        s.cases = &.{};
        s.runs = 1;
        i = 1;
    }
    const cases = try a.alloc(Micro.Case, args.len);
    var n: usize = 0;
    var configured = s.mode == .chat;
    var model = false;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!std.mem.startsWith(u8, arg, "-")) {
            cases[n] = std.meta.stringToEnum(Micro.Case, arg) orelse return error.InvalidCase;
            n += 1;
            configured = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            b.json = true;
            continue;
        }
        const Key = enum { @"--runs", @"--compare", @"--model", @"--ram", @"--prompt", @"--seed", @"--lookup", @"-n" };
        const key = std.meta.stringToEnum(Key, arg) orelse return error.UnknownOption;
        i += 1;
        if (i == args.len or std.mem.startsWith(u8, args[i], "--")) return error.MissingValue;
        const value = args[i];
        if (key == .@"--compare") {
            if (b.compare != null) return error.DuplicateOption;
            b.compare = value;
            continue;
        }
        if (key == .@"--model") {
            model = true;
            b.model = value;
            continue;
        }
        configured = true;
        if (s.mode == .micro and key != .@"--runs") return error.ModelOption;
        switch (key) {
            .@"--runs" => s.runs = try std.fmt.parseInt(u8, value, 10),
            .@"--ram" => s.ram = @as(usize, try std.fmt.parseInt(u32, value, 10)) << 20,
            .@"--prompt" => s.prompt = value,
            .@"--seed" => s.seed = try std.fmt.parseInt(u64, value, 10),
            .@"--lookup" => s.lookup = try std.fmt.parseInt(usize, value, 10),
            .@"-n" => s.count = try L.tokenCount(value),
            else => unreachable,
        }
    }
    if (b.compare != null and (configured or b.json)) return error.CompareReplaysSettings;
    if (b.compare == null and model and s.mode == .micro) return error.ModelOption;
    if (n != 0) s.cases = cases[0..n];
    try s.validate();
    return b;
}

const Phase = struct {
    ns: u64 = 0,
    passes: usize = 0,
    start: usize = 0,
    low: usize = 0,
    end: usize = 0,
    streamed: usize = 0,
    wait_ns: u64 = 0,
    kv_read: usize = 0,
    faults: usize = 0,

    fn begin(p: *Phase, e: *Engine) void {
        const w = &e.weights;
        p.start = w.mapped;
        w.low = w.mapped;
        p.faults = host.pageIns();
        p.streamed = w.read_bytes;
        p.kv_read = e.cache.spill_read;
        w.wait_ns = 0;
    }

    fn finish(p: *Phase, e: *Engine, start: Io.Timestamp) void {
        const w = &e.weights;
        p.ns = @intCast(@max(1, start.untilNow(w.io, .awake).toNanoseconds()));
        p.low = w.low;
        p.end = w.mapped;
        p.faults = host.pageIns() -| p.faults;
        p.wait_ns = w.wait_ns.?;
        p.streamed = w.read_bytes - p.streamed;
        p.kv_read = e.cache.spill_read - p.kv_read;
    }

    fn storage(p: Phase) bool {
        return p.faults != 0 or p.streamed != 0 or p.kv_read != 0 or p.start != p.low or p.start != p.end;
    }
};

const Session = struct {
    lookup: ?usize,
    prompt_tokens: usize = 0,
    prompt: Phase = .{},
    decode: Phase = .{},
    budget: usize = 0,
    batch: usize = 0,
    final_batch: usize = 0,
    accepted: usize = 0,
    proposed: usize = 0,
    ids: []const u32 = &.{},
    stopped: bool = false,
    text_hash: u64 = 0,
    logits_hash: ?u64 = null,

    fn verify(s: Session, other: Session) !void {
        if (s.logits_hash != other.logits_hash) return error.LogitsChanged;
        if (s.prompt_tokens != other.prompt_tokens) return error.PromptChanged;
        for (0..@min(s.ids.len, other.ids.len)) |i| {
            if (s.ids[i] != other.ids[i]) {
                std.log.err("draw {d} expected ID {d}, got {d}", .{ i + 1, other.ids[i], s.ids[i] });
                return error.TokenChanged;
            }
        }
        if (s.ids.len != other.ids.len or s.stopped != other.stopped) return error.LengthChanged;
        if (s.text_hash != other.text_hash) return error.TextChanged;
    }
};

// The CLI and bench share the entire sampler, speculation and KV loop.
pub const Trace = struct {
    result: *Session,
    ids: []u32,
    check: bool,
    start_time: Io.Timestamp = undefined,
    logits: ?[]f32 = null,

    pub fn start(t: *Trace, e: *Engine, tokens: usize, budget: usize) void {
        const s = t.result;
        s.prompt_tokens = tokens;
        s.budget = budget;
        s.batch = e.batch;
        s.prompt.begin(e);
        t.start_time = Io.Timestamp.now(e.pool.io, .awake);
    }

    pub fn draw(t: *Trace, e: *Engine, id: u32, piece: ?Str) void {
        const s = t.result;
        if (s.ids.len == 0) {
            s.prompt.finish(e, t.start_time);
            s.final_batch = e.batch;
            s.decode.begin(e);
            t.start_time = Io.Timestamp.now(e.pool.io, .awake);
        }
        t.ids[s.ids.len] = id;
        s.ids = t.ids[0 .. s.ids.len + 1];
        if (piece) |text| s.text_hash = std.hash.Wyhash.hash(s.text_hash, text) else s.stopped = true;
    }

    pub fn finish(t: *Trace, e: *Engine, dump: ?[]f32, passes: usize, accepted: usize, proposed: usize) !void {
        const s = t.result;
        s.decode.finish(e, t.start_time);
        s.decode.passes = passes;
        s.accepted = accepted;
        s.proposed = proposed;
        if (dump) |scores| {
            for (scores) |v| if (!std.math.isFinite(v)) return error.NonFiniteOutput;
            const bytes = std.mem.sliceAsBytes(scores);
            s.logits_hash = std.hash.Wyhash.hash(0, bytes);
            if (s.lookup == 0) {
                @memcpy(t.logits.?, scores);
            } else if (!std.mem.eql(u8, bytes, std.mem.sliceAsBytes(t.logits.?))) return error.LogitsChanged;
        }
    }
};

const Report = struct {
    version: u8,
    arch: Str = @tagName(builtin.cpu.arch),
    os: Str = @tagName(builtin.os.tag),
    zig: Str = builtin.zig_version_string,
    cpu: Str = builtin.cpu.model.name,
    host_id: u64,
    executable: ?u64 = null,
    ram_bytes: usize = tune.ram,
    page_bytes: usize = L.page,
    slab_bytes: usize = tune.slab,
    cores: []const u16 = &tune.cores,
    reader: u16 = tune.reader,
    verify_us: [2][2]u32 = tune.verify_us,
    plan: ?u64 = tune.plan_id,
    prefetch: usize = tune.prefetch,
    cutoff: usize = tune.cutoff,
    prefill: usize = tune.prefill,
    decode: tune.Phase = tune.decode,
    pair: tune.Phase = tune.pair,
    prompt: tune.Phase = tune.prompt,
    pack: Str = &L.pack_magic,
    revision: ?Str = null,
    tile_rows: usize = L.rows,
    settings: Settings,
    kernels: []const Micro.Result = &.{},
    sessions: []const Session = &.{},

    fn load(a: std.mem.Allocator, io: Io, path: Str, machine: u64) !Report {
        const data = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
        return parseReport(a, data, machine);
    }

    fn parseReport(a: std.mem.Allocator, data: Str, machine: u64) !Report {
        const r = try std.json.parseFromSliceLeaky(Report, a, data, .{});
        if (r.version != 1 or machine != r.host_id or !std.mem.eql(u8, r.cpu, builtin.cpu.model.name))
            return error.IncompatibleReport;
        try r.settings.validate();
        if (r.kernels.len != r.settings.cases.len or r.sessions.len != r.settings.sessions()) return error.InvalidReport;
        for (r.kernels, r.settings.cases) |k, name| {
            if (k.name != name or k.ns.len != r.settings.runs) return error.InvalidReport;
            for (k.ns) |ns| if (ns == 0) return error.InvalidReport;
        }
        for (r.sessions, 0..) |s, i| {
            const lookup = if (r.settings.mode == .check) @as(?usize, if (i % 2 == 0) 0 else 2) else r.settings.lookup;
            if (s.lookup != lookup or s.ids.len == 0 or s.ids.len > r.settings.count or
                s.prompt.ns == 0 or s.decode.ns == 0) return error.InvalidReport;
        }
        return r;
    }
};

// Two different executables can intentionally have the same frozen plan.
fn executableId(io: Io) ?u64 {
    const file = std.process.openExecutable(io, .{}) catch return null;
    defer file.close(io);
    var hash = std.hash.Wyhash.init(0);
    var offset: u64 = 0;
    var buf: [16384]u8 = undefined;
    while (true) {
        const n = file.readPositionalAll(io, &buf, offset) catch return null;
        hash.update(buf[0..n]);
        if (n < buf.len) return hash.final();
        offset += n;
    }
}

fn number(n: anytype) f64 {
    return @floatFromInt(n);
}

// Equal-tail median intervals for two separate samples. Budget 5% over
// both endpoints, both builds and every selected case. This assumes
// independent, stationary runs. Saved reports are not paired trials.
fn trim(n: usize, cases: usize) ?usize {
    var mass = @exp2(-number(n));
    var tail: f64 = 0;
    var rank: ?usize = null;
    for (0..n / 2) |k| {
        tail += mass;
        if (tail * 4 * number(cases) > 0.05) break;
        rank = k;
        mass *= number(n - k) / number(k + 1);
    }
    return rank;
}

const Stats = struct {
    mid: f64,
    spread: f64,
    lo: f64,
    hi: f64,

    fn from(times: []const u64, rank: ?usize) Stats {
        // Keep the original order in JSON to expose drift and stalls.
        var buf: [std.math.maxInt(u8)]u64 = undefined;
        const n = times.len;
        const ns = buf[0..n];
        @memcpy(ns, times);
        std.mem.sort(u64, ns, {}, std.sort.asc(u64));
        const mid = (number(ns[(n - 1) / 2]) + number(ns[n / 2])) / 2;
        const k = rank orelse 0;
        return .{
            .mid = mid,
            .spread = number(ns[n * 3 / 4] - ns[n / 4]) * 100 / mid,
            .lo = number(ns[k]),
            .hi = number(ns[n - 1 - k]),
        };
    }
};

fn header(w: *Io.Writer, r: Report, base: ?Report) !void {
    try w.print("{s}   {s}   plan {x}   prefetch {d}   switch {d}   batch {d}\n", .{
        r.cpu, r.pack, r.plan orelse 0, r.prefetch, r.cutoff, r.prefill,
    });
    try w.writeAll(Tuner.phase_header);
    inline for (.{ "decode", "pair", "prompt" }) |name| {
        const p = @field(r, name);
        const mode = if (std.mem.eql(u8, r.pack, "MUSE15Q1")) "planar" else p.mode;
        try w.print(Tuner.phase_row, .{
            name,
            mode,
            Schedule.Kernel.configured(@field(tune, name), 0).isa(std.mem.eql(u8, name, "pair")),
            p.workers,
            p.rows,
            p.bytes,
            p.heads,
            if (p.transpose) "T" else "",
            p.global.heads,
            if (p.global.transpose) "T" else "",
            p.long.heads,
            if (p.long.transpose) "T" else "",
        });
        const profile = comptime Schedule.Profile.from(@field(tune, name));
        try profile.print(w);
    }
    if (base) |old| {
        if (r.executable != null and r.executable == old.executable)
            try w.writeAll("Same binary. Deltas measure run-to-run variation.\n");
        if (r.plan != old.plan)
            try w.print("Plan changed from {x}. Results include tuning changes.\n", .{old.plan orelse 0});
    }
    if (!std.mem.eql(u8, r.pack, &L.pack_magic)) try w.print("Pack layout differs from the {s} build.\n", .{&L.pack_magic});
    try w.flush();
}

fn delta(w: *Io.Writer, old: f64, new: f64) !void {
    const change = 100 * (old / new - 1);
    var buf: [32]u8 = undefined;
    const value = std.fmt.bufPrint(&buf, "{s}{d:.2}%", .{ if (change >= 0) "+" else "", change }) catch unreachable;
    try w.print("{s:>9}", .{value});
}

fn kernels(a: std.mem.Allocator, io: Io, r: *Report, base: ?Report, w: ?*Io.Writer) !void {
    var pool: Pool = .{ .io = io };
    try Schedule.start(&pool, tune);
    defer pool.stop();
    host.place(tune.cores[0], false);
    const results = try a.alloc(Micro.Result, r.settings.cases.len);
    const rank = trim(r.settings.runs, results.len);
    if (w) |out| {
        try out.print("\nOffline kernels   {d} samples after warmup   GB/s uses input payload\n", .{r.settings.runs});
        try out.writeAll("case           batch   median us    IQR %     GB/s    faults");
        if (base != null) try out.writeAll("      speed  median bounds");
        try out.writeByte('\n');
    }
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    for (r.settings.cases, results, 0..) |name, *k, i| {
        _ = arena.reset(.free_all);
        const ns = try a.alloc(u64, r.settings.runs);
        k.* = try Micro.run(arena.allocator(), &pool, name, ns);
        if (w) |out| {
            const now = Stats.from(ns, rank);
            try out.print("{s:<13}  {d:5}  {d:10.2}  {d:7.1}  {d:7.2}  {d:8}", .{
                @tagName(name), k.batch, now.mid / 1000, now.spread, number(k.payload_bytes) / now.mid, k.faults,
            });
            if (base) |old| {
                const prev = old.kernels[i];
                if (prev.hash != k.hash) {
                    try out.writeAll("    output changed\n");
                    try out.flush();
                    return error.OutputChanged;
                }
                const was = Stats.from(prev.ns, rank);
                try out.writeAll("  ");
                try delta(out, was.mid, now.mid);
                if (prev.faults != 0 or k.faults != 0) {
                    try out.writeAll("  paging");
                } else if (rank == null) {
                    try out.writeAll("  too few samples");
                } else {
                    try out.writeAll("  [");
                    try delta(out, was.lo, now.hi);
                    try out.writeAll(",");
                    try delta(out, was.hi, now.lo);
                    try out.writeAll(" ]");
                    if (was.lo <= now.hi and now.lo <= was.hi) try out.writeAll("  uncertain");
                }
            }
            try out.writeByte('\n');
            try out.flush();
        }
    }
    r.kernels = results;
}

fn show(w: *Io.Writer, s: Session, old: ?Session) !void {
    const draws = s.ids.len - 1;
    const rate = number(draws) * 1e9 / number(s.decode.ns);
    const lookup = if (s.lookup == null) "auto" else if (s.lookup == 0) "off" else "pair";
    try w.print("\nlookup {s:<4}   {d} prompt tokens   batch {d} -> {d}   budget {d} MiB\n", .{
        lookup, s.prompt_tokens, s.batch, s.final_batch, s.budget >> 20,
    });
    try w.print("First draw {d:.1} ms   {d:.2} prompt tok/s   ", .{ number(s.prompt.ns) / 1e6, number(s.prompt_tokens) * 1e9 / number(s.prompt.ns) });
    if (draws == 0) {
        try w.writeAll("No decode draws\n");
    } else {
        try w.print("Decode {d:.2} tok/s   {d} draws   {d}/{d} accepted{s}\n", .{
            rate, draws, s.accepted, s.proposed, if (s.stopped) "   stopped" else "",
        });
    }
    try w.writeAll("phase   passes         ms  mapped MiB start/low/end   read MiB   wait ms    KV MiB    faults\n");
    inline for (.{ "prompt", "decode" }) |name| {
        const p = @field(s, name);
        try w.print("{s:<6}  {d:6}  {d:9.1}  {d:8}/{d:7}/{d:7}  {d:9.1}  {d:8.1}  {d:8.1}  {d:8}\n", .{
            name,                         p.passes,                number(p.ns) / 1e6,          p.start >> 20, p.low >> 20, p.end >> 20,
            number(p.streamed) / 1048576, number(p.wait_ns) / 1e6, number(p.kv_read) / 1048576, p.faults,
        });
    }
    try w.print("Output {x}", .{s.text_hash});
    if (s.logits_hash) |hash| try w.print("   logits {x}", .{hash});
    if (old) |prev| {
        try w.writeAll("   prompt ");
        try delta(w, number(prev.prompt.ns), number(s.prompt.ns));
        if (draws > 0) {
            try w.writeAll("   decode ");
            try delta(w, number(prev.decode.ns), number(s.decode.ns));
        }
        if (s.prompt.storage() or prev.prompt.storage() or s.decode.storage() or prev.decode.storage()) {
            try w.writeAll("   includes I/O or paging");
            if (s.decode.wait_ns != 0 or prev.decode.wait_ns != 0) {
                try w.print("\nDecode weight wait {d:.1} -> {d:.1} ms", .{
                    number(prev.decode.wait_ns) / 1e6, number(s.decode.wait_ns) / 1e6,
                });
            }
        }
        if (s.batch != prev.batch or s.final_batch != prev.final_batch) try w.writeAll("   batch changed");
    }
    try w.writeByte('\n');
    try w.flush();
}

fn pooled(rows: []const Session) f64 {
    var tokens: usize = 0;
    var ns: f64 = 0;
    for (rows) |s| {
        tokens += s.ids.len - 1;
        ns += number(s.decode.ns);
    }
    return number(tokens) * 1e9 / ns;
}

fn chat(a: std.mem.Allocator, io: Io, r: *Report, model: Str, base: ?Report, w: ?*Io.Writer, comptime generate: anytype) !void {
    const file = Io.Dir.cwd().openFile(io, model, .{}) catch |err| {
        if (err == error.FileNotFound) std.log.err("missing local pack '{s}', run 'muze download' first", .{model});
        return err;
    };
    defer file.close(io);
    const head = try L.Header.read(io, file);
    r.pack = try a.dupe(u8, &head.magic);
    r.revision = try a.dupe(u8, &head.revision);
    r.tile_rows = head.tile_rows;
    if (base) |old| {
        if (old.revision == null or !std.mem.eql(u8, old.revision.?, r.revision.?) or
            !std.mem.eql(u8, old.pack, r.pack) or old.tile_rows != r.tile_rows) return error.DifferentPack;
    }
    if (w) |out| try header(out, r.*, base);
    const s = r.settings;
    const check = s.mode == .check;
    const reference = if (check) try a.alloc(f32, L.vocab) else null;
    const results = try a.alloc(Session, s.sessions());
    const machine = host.Host.probe(io);
    for (results, 0..) |*row, i| {
        defer _ = machine.unpin();
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const lookup = if (check) @as(?usize, if (i % 2 == 0) 0 else 2) else s.lookup;
        row.* = .{ .lookup = lookup };
        var trace = Trace{ .result = row, .ids = try a.alloc(u32, s.count), .check = check, .logits = reference };
        try generate(arena.allocator(), io, file, head, .{
            .text = s.prompt,
            .ram = s.ram,
            .seed = s.seed,
            .count = s.count,
            .lookup = lookup,
        }, null, &trace);
        if (i != 0) try row.verify(results[0]);
        const prev = if (base) |old| old.sessions[i] else null;
        if (prev) |p| try row.verify(p);
        if (w) |out| try show(out, row.*, prev);
    }
    if (w) |out| {
        if (check) {
            try out.writeAll("First logits, IDs and text match.\n");
            if (results[1].proposed == 0) try out.writeAll("Stopped before a pair could be tried.\n");
        } else if (s.runs > 1) {
            try out.print("\nSustained decode across {d} sessions   {d:.2} tok/s\n", .{ s.runs, pooled(results) });
        }
    }
    r.sessions = results;
}

pub fn run(b: Bench, a: std.mem.Allocator, io: Io, comptime generate: anytype) !void {
    const h = host.Host.probe(io);
    const machine = h.fingerprint();
    const base = if (b.compare) |path| try Report.load(a, io, path, machine) else null;
    const settings = if (base) |old| old.settings else b.settings;
    if (b.settings.mode == .check and settings.mode != .check) return error.ExpectedCheckReport;
    var report = Report{ .version = 1, .host_id = machine, .settings = settings };
    if (b.json or base != null) report.executable = executableId(io);
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &buf);
    const w = if (b.json) null else &stdout.interface;
    if (settings.mode == .micro) {
        if (base) |old| if (!std.mem.eql(u8, old.pack, report.pack)) return error.DifferentPack;
        if (w) |out| try header(out, report, base);
        try kernels(a, io, &report, base, w);
    } else try chat(a, io, &report, b.model, base, w, generate);
    if (b.json) {
        try std.json.Stringify.value(report, .{ .emit_nonportable_numbers_as_strings = true }, &stdout.interface);
        try stdout.interface.writeByte('\n');
    }
    try stdout.interface.flush();
}

test "bench is offline by default and separates chat from kernel options" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b = try parse(a, &.{});
    try std.testing.expectEqual(Mode.micro, b.settings.mode);
    try std.testing.expectEqualSlices(Micro.Case, all, b.settings.cases);
    const k = try parse(a, &.{ "layer", "--runs", "3", "pair", "--json" });
    try std.testing.expect(k.json and k.settings.runs == 3);
    try std.testing.expectEqualSlices(Micro.Case, &.{ .layer, .pair }, k.settings.cases);
    const c = try parse(a, &.{ "chat", "--ram", "0", "-n", "32K", "--lookup", "0" });
    try std.testing.expect(c.settings.seed == 42 and c.settings.count == 32768);
    try std.testing.expect(c.settings.ram == 0 and c.settings.lookup == 0);
    try std.testing.expectError(error.InvalidCase, parse(a, &.{"pp512"}));
    try std.testing.expectError(error.InvalidCase, parse(a, &.{ "chat", "gate" }));
    try std.testing.expectError(error.InvalidLookup, parse(a, &.{ "chat", "--lookup", "1" }));
    try std.testing.expectError(error.ModelOption, parse(a, &.{ "--model", "file" }));
    try std.testing.expectError(error.InvalidRuns, parse(a, &.{ "--runs", "0" }));
    try std.testing.expectError(error.DuplicateCase, parse(a, &.{ "gate", "gate" }));
    try std.testing.expectError(error.MissingValue, parse(a, &.{"--compare"}));
    try std.testing.expectError(error.CompareReplaysSettings, parse(a, &.{ "read", "--compare", "x" }));
    try std.testing.expectError(error.CheckNeedsThreeTokens, parse(a, &.{ "check", "-n", "2" }));
    const check = try parse(a, &.{ "check", "--runs", "2", "--json" });
    try std.testing.expect(check.json and check.settings.sessions() == 4);
    const replay = try parse(a, &.{ "check", "--compare", "saved.json" });
    try std.testing.expectEqualStrings("saved.json", replay.compare.?);
    try std.testing.expectError(error.CompareReplaysSettings, parse(a, &.{ "check", "-n", "4", "--compare", "x" }));
    try std.testing.expectError(error.InvalidLookup, parse(a, &.{ "check", "--lookup", "0" }));
}

test "bench bounds widen with more comparisons and samples stay ordered in the report" {
    try std.testing.expect(trim(1, 1) == null and trim(6, 1) == null);
    try std.testing.expectEqual(0, trim(7, 1).?);
    try std.testing.expectEqual(2, trim(19, 12).?);
    try std.testing.expect(trim(19, 1).? > trim(19, 12).?);
    const values = [_]u64{ 50, 1, 7, 9 };
    const stats = Stats.from(&values, 1);
    try std.testing.expectEqual(8, stats.mid);
    try std.testing.expectEqual(7, stats.lo);
    try std.testing.expectEqual(9, stats.hi);
    try std.testing.expectEqual(50, values[0]);
}

test "bench compares decisions including stop and pools by elapsed time" {
    var b = Session{ .ids = &.{ 4, 2, 1 }, .lookup = null, .decode = .{ .ns = 1_000_000_000 } };
    const a = b;
    b.decode.ns *= 3;
    b.lookup = 2;
    b.proposed = 1;
    try b.verify(a);
    try std.testing.expectEqual(1, pooled(&.{ a, b }));
    b.stopped = true;
    try std.testing.expectError(error.LengthChanged, b.verify(a));
    b.stopped = false;
    b.text_hash += 1;
    try std.testing.expectError(error.TextChanged, b.verify(a));
    b.logits_hash = 42;
    try std.testing.expectError(error.LogitsChanged, b.verify(a));
    try std.testing.expect(!(Phase{}).storage());
    try std.testing.expect((Phase{ .start = 10, .low = 9, .end = 10 }).storage());
    try std.testing.expect((Phase{ .faults = 1 }).storage());
}

test "bench reports round trip and reject changed hosts and empty samples" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ns = [_]u64{42};
    const settings = (try parse(a, &.{ "gate", "--runs", "1" })).settings;
    const r = Report{ .version = 1, .host_id = std.math.maxInt(u64), .settings = settings, .kernels = &.{.{
        .name = .gate,
        .ns = &ns,
        .payload_bytes = 999,
        .batch = 1,
        .faults = 0,
        .hash = std.math.maxInt(u64),
    }} };
    const data = try std.json.Stringify.valueAlloc(a, r, .{ .emit_nonportable_numbers_as_strings = true });
    const round = try Report.parseReport(a, data, r.host_id);
    try std.testing.expectEqualDeep(r, round);
    try std.testing.expectError(error.IncompatibleReport, Report.parseReport(a, data, 0));
    ns[0] = 0;
    const invalid = try std.json.Stringify.valueAlloc(a, r, .{});
    try std.testing.expectError(error.InvalidReport, Report.parseReport(a, invalid, r.host_id));
}
