const std = @import("std");
const Io = std.Io;
const builtin = @import("builtin");
const L = @import("layout.zig");
const tune = @import("tune");
const Schedule = @import("schedule.zig");
const Spec = @import("predictor.zig").Spec;
const Tuner = @import("tune.zig");
const Engine = @import("engine.zig");
const Profile = @import("profile.zig");
const Draft = @import("draft.zig");
const host = @import("host.zig");
const Micro = @import("micro.zig");
const Pool = @import("pool.zig");
const Bench = @This();
const Str = []const u8;

pub const usage = std.fmt.comptimePrint(
    \\muze bench [CASE ...] [--runs N] [--json | --save FILE]
    \\muze bench chat [--prompt TEXT] [-n N] [--seed N | --greedy] [--ram MiB] [--model FILE]
    \\muze bench --compare FILE [--model FILE]
    \\
    \\Offline by default. Name kernels or run the standard suite.
    \\  read   128 MiB parallel scan       quant    64 FFN input vectors
    \\  qkv    Q/K/V and attention gate    out      attention output
    \\  gate   fused gate + up + SwiGLU    down     FFN output
    \\  layer  eight projections           pair     same layer for two positions
    \\  head   rank 19,968 vocabulary rows local    local attention at 2K
    \\  global global attention at 32K     prefill  gate for 512 tokens in tuned batches
    \\  topk   202,048 scores on one core  sample   128 top-p draws from top-64 lists
    \\  local256 and global256 run the same attention at 256 tokens
    \\  Optional cases for 2 and 16 queries at 2K local and 32K global
    \\    local_pair  global_pair  local_prompt  global_prompt
    \\  verify4  verify5  verify6  verify7  verify8  verify12  verify16   layer projections at each width
    \\  pass1 .. pass16   52 layers + full top-64 head at 256 tokens, one reused layer
    \\  draft_head   full draft head for --draft 4
    \\  draft_conv  draft_conv8   one BF16 convolution projection at width 4 or 8
    \\  draft_local256  draft_local   one draft attention layer at 256 and 2K, width 4
    \\
    \\Chat uses a local model. Run 'muze download' first.
    \\Use --lookup N to override auto lookup (0 off, 2 pair, 3..16 repeat text).
    \\Chat defaults to seed 42 and 16 tokens.
    \\Use --draft N for DFlash-2 with a local assistant. Use 'muze check' to verify generation.
    \\Use --profile to break down decode time per target pass.
    \\
    \\--runs N        Repeat kernels (default {d}) or sessions (default 1)
    \\--save FILE     Show results and save a new report for --compare
    \\--json          Print the report as JSON. Chat reports include the prompt and IDs.
    \\--compare FILE  Replay a saved report and verify outputs
    \\
, .{@import("paired.zig").count});

pub const check_usage =
    \\muze check [--prompt TEXT] [-n N] [--seed N | --greedy] [--ram MiB] [--model FILE]
    \\muze check --compare FILE [--model FILE]
    \\
    \\Compare first logits for split and whole prompts, then token IDs and text
    \\for serial and speculative generation. Run 'muze download' first.
    \\
    \\--draft N       Check DFlash-2 with a local assistant (2..16 tokens)
    \\--lookup 2      Try matching history first with --draft
    \\--profile       Break down decode time per target pass
    \\
    \\-n N            Maximum new tokens (minimum 3, default 16)
    \\--prompt TEXT   Use a custom prompt
    \\--seed N        Sampling seed (default 42)
    \\--greedy        Always take the highest score
    \\--ram MiB       Memory budget (default auto)
    \\--model FILE    Local model (default muze.bin)
    \\--runs N        Repeat both checks (default 1)
    \\--save FILE     Show results and save a new report for --compare
    \\--json          Print the report as JSON, including the prompt and sampled IDs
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
    seed: ?u64 = null,
    ram: ?usize = null,
    lookup: ?usize = null,
    draft: usize = 0,
    profile: bool = false,
    // Older reports may include a draft vocabulary limit. Only replay full runs.
    shortlist: ?usize = null,

    fn validate(s: Settings) !void {
        if (s.runs == 0) return error.InvalidRuns;
        if (s.count == 0 or s.count > L.limit) return error.BadTokenCount;
        if (s.draft != 0 and (s.mode == .micro or s.draft < 2 or s.draft > 16)) return error.BadBlockSize;
        if ((s.shortlist orelse 0) != 0) return error.IncompatibleReport;
        if (s.lookup) |n| {
            const combined = s.mode == .check and s.draft != 0 and n == 2;
            if (!combined and (s.mode != .chat or n == 1 or n > Spec.max_width)) return error.InvalidLookup;
        }
        if (s.mode == .check and s.count < 3) return error.CheckNeedsThreeTokens;
        if ((s.mode == .micro) != (s.cases.len != 0)) return error.InvalidCase;
        for (s.cases, 0..) |name, i| {
            if (std.mem.findScalar(Micro.Case, s.cases[0..i], name) != null) return error.DuplicateCase;
        }
    }

    fn session(s: Settings, i: usize) Session {
        if (s.mode == .check) {
            if (i % 2 == 0) return .{ .lookup = 0 };
            // Still exercise speculation when this build has no calibration.
            if (s.draft == 0 and tune.verify_us[0][0] == 0) return .{ .lookup = 2 };
        }
        return .{ .lookup = s.lookup, .draft = s.draft };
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
save: ?Str = null,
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
    var greedy = false;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!std.mem.startsWith(u8, arg, "-")) {
            cases[n] = std.meta.stringToEnum(Micro.Case, arg) orelse return error.InvalidCase;
            n += 1;
            configured = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--profile")) {
            s.profile = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--greedy")) {
            if (s.mode == .micro) return error.ModelOption;
            greedy = true;
            configured = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            b.json = true;
            continue;
        }
        const Key = enum { @"--runs", @"--save", @"--compare", @"--model", @"--ram", @"--prompt", @"--seed", @"--lookup", @"--draft", @"-n" };
        const key = std.meta.stringToEnum(Key, arg) orelse return error.UnknownOption;
        i += 1;
        if (i == args.len or std.mem.startsWith(u8, args[i], "--")) return error.MissingValue;
        const value = args[i];
        if (key == .@"--compare" or key == .@"--save") {
            const path = if (key == .@"--save") &b.save else &b.compare;
            if (path.* != null) return error.DuplicateOption;
            path.* = value;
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
            .@"--draft" => {
                s.draft = try std.fmt.parseInt(usize, value, 10);
                if (s.draft == 0) return error.BadBlockSize;
            },
            .@"--lookup" => s.lookup = try std.fmt.parseInt(usize, value, 10),
            .@"-n" => s.count = try L.tokenCount(value),
            else => unreachable,
        }
    }
    if (greedy and s.seed != null) return error.ConflictingSamplingOptions;
    if (!greedy and s.seed == null) s.seed = 42;
    if (b.save != null and (b.json or b.compare != null)) return error.ConflictingReportOptions;
    if (b.compare != null and (configured or b.json)) return error.CompareReplaysSettings;
    if (b.compare == null and (model or s.profile) and s.mode == .micro) return error.ModelOption;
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
    locked: usize = 0,
    draft_locked: usize = 0,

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
        p.locked = w.locks.bytes;
        p.draft_locked = w.locks.draftBytes();
        p.faults = host.pageIns() -| p.faults;
        p.wait_ns = w.wait_ns.?;
        p.streamed = w.read_bytes - p.streamed;
        p.kv_read = e.cache.spill_read - p.kv_read;
    }

    fn storage(p: Phase) bool {
        return p.faults != 0 or p.streamed != 0 or p.kv_read != 0 or p.start != p.low or p.start != p.end;
    }
};

// A pass with explicit weight or KV reads can also fault. Count it once.
const Target = struct {
    const Group = struct {
        count: usize = 0,
        ns: u64 = 0,
        max_ns: u64 = 0,
        user_us: u64 = 0,
        system_us: u64 = 0,
        faults: usize = 0,
    };

    quiet: Group = .{},
    paging: Group = .{},
    reads: Group = .{},

    fn add(t: *Target, ns: u64, read: bool, before: host.Usage, after: host.Usage) void {
        const faults = after.faults -| before.faults;
        const g = if (read) &t.reads else if (faults != 0) &t.paging else &t.quiet;
        g.count += 1;
        g.ns += ns;
        g.max_ns = @max(g.max_ns, ns);
        g.user_us += after.user_us -| before.user_us;
        g.system_us += after.system_us -| before.system_us;
        g.faults += faults;
    }

    fn show(t: Target, w: *Io.Writer) !void {
        if (t.quiet.count + t.paging.count + t.reads.count == 0) return;
        try w.writeAll("Target passes    count   mean ms    max ms  CPU/wall    sys %    faults\n");
        for ([_]Group{ t.quiet, t.paging, t.reads }, [_]Str{ "no page-ins", "page-ins", "explicit reads" }) |g, name| {
            if (g.count == 0) continue;
            const cpu = number(g.user_us + g.system_us);
            try w.print("{s:<14}  {d:6}  {d:8.2}  {d:8.2}  {d:8.2}  {d:7.1}  {d:8}\n", .{
                name,                               g.count,                                  number(g.ns) / number(g.count) / 1e6, number(g.max_ns) / 1e6,
                cpu * 1000 / number(@max(1, g.ns)), 100 * number(g.system_us) / @max(1, cpu), g.faults,
            });
        }
    }
};

const Session = struct {
    lookup: ?usize,
    draft: usize = 0,
    branches: usize = 0,
    side_paths: usize = 0,
    draft_ns: u64 = 0,
    draft_head_ns: u64 = 0,
    target_head_ns: u64 = 0,
    record_ns: u64 = 0,
    verify_ns: u64 = 0,
    target: Target = .{},
    // Index n - 1 counts target passes at width n. Older reports omit this.
    passes_by_width: ?[Spec.max_width]usize = null,
    profile: ?Profile = null,
    lock_ns: u64 = 0,
    lock_peak: usize = 0,
    lock_reason: ?Str = null,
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
    usage: ?host.Usage = null,
    read_bytes: usize = 0,

    pub fn start(t: *Trace, e: *Engine, tokens: usize, budget: usize) void {
        const s = t.result;
        s.passes_by_width = @splat(0);
        s.prompt_tokens = tokens;
        s.budget = budget;
        s.batch = e.batch;
        s.prompt.begin(e);
        t.start_time = Io.Timestamp.now(e.pool.io, .awake);
    }

    pub fn begin(t: *Trace, e: *Engine, comptime part: Profile.Part, n: usize) Io.Timestamp {
        const s = t.result;
        switch (part) {
            .target => {
                s.passes_by_width.?[n - 1] += 1;
                e.head_ns = &s.target_head_ns;
                t.read_bytes = e.weights.read_bytes + e.cache.spill_read;
                t.usage = host.Usage.read();
            },
            .draft => e.head_ns = &s.draft_head_ns,
            .record => {},
        }
        const since = Io.Timestamp.now(e.pool.io, .awake);
        if (s.profile) |*p| {
            e.timer = p.begin(part, since, e.weights.wait_ns.?);
            if (part == .target and n == s.draft) p.full_passes += 1;
        }
        return since;
    }

    pub fn end(t: *Trace, e: *Engine, comptime part: Profile.Part, since: Io.Timestamp) Io.Duration {
        const now = Io.Timestamp.now(e.pool.io, .awake);
        const elapsed = since.durationTo(now);
        const ns: u64 = @intCast(elapsed.toNanoseconds());
        if (e.timer) |*timer| {
            timer.lap(.setup, now, e.weights.wait_ns.?);
            e.timer = null;
        }
        switch (part) {
            .target => {
                t.result.verify_ns += ns;
                const before = t.usage orelse return elapsed;
                const after = host.Usage.read() orelse return elapsed;
                t.result.target.add(ns, e.weights.read_bytes + e.cache.spill_read != t.read_bytes, before, after);
            },
            .draft => t.result.draft_ns += ns,
            .record => t.result.record_ns += ns,
        }
        return elapsed;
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
        if (s.profile) |*p| p.loop_ns = s.decode.ns - s.verify_ns - s.draft_ns - s.record_ns;
        s.lock_peak = e.weights.locks.peak;
        s.lock_reason = e.weights.locks.reason;
        s.decode.passes = passes;
        s.accepted = accepted;
        s.proposed = proposed;
        if (dump) |scores| {
            for (scores) |v| if (!std.math.isFinite(v)) return error.NonFiniteOutput;
            const bytes = std.mem.sliceAsBytes(scores);
            s.logits_hash = std.hash.Wyhash.hash(0, bytes);
            if (s.lookup == 0 and s.draft == 0) {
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
    spec_us: ?@TypeOf(tune.spec_us) = null,
    verify: []const Schedule.Kernel = &.{},
    down5_rows: u8 = tune.down5_rows,
    plan: ?u64 = tune.plan_id,
    prefetch: usize = tune.prefetch,
    spins: u32 = Pool.default_spins,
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

    fn write(r: *const Report, out: *Io.Writer) !void {
        try std.json.Stringify.value(r.*, .{ .emit_nonportable_numbers_as_strings = true }, out);
        try out.writeByte('\n');
        try out.flush();
    }

    fn load(a: std.mem.Allocator, io: Io, path: Str, machine: u64) !Report {
        const data = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
        return parseReport(a, data, machine, path);
    }

    fn parseReport(a: std.mem.Allocator, data: Str, machine: u64, path: ?Str) !Report {
        const json = std.mem.cutPrefix(u8, data, "\xef\xbb\xbf") orelse data;
        var scanner = std.json.Scanner.initCompleteInput(a, json);
        defer scanner.deinit();
        var pos: std.json.Diagnostics = .{};
        scanner.enableDiagnostics(&pos);
        const r = std.json.parseFromTokenSourceLeaky(Report, a, &scanner, .{}) catch |err| {
            if (path) |name| if (err != error.OutOfMemory) {
                std.log.err("cannot read '{s}' at line {d}, column {d}. Use --save FILE to create a single benchmark report.", .{
                    name, pos.getLine(), pos.getColumn(),
                });
            };
            return err;
        };
        if (r.version != 1 or machine != r.host_id or !std.mem.eql(u8, r.cpu, builtin.cpu.model.name))
            return error.IncompatibleReport;
        try r.settings.validate();
        if (r.kernels.len != r.settings.cases.len or r.sessions.len != r.settings.sessions()) return error.InvalidReport;
        for (r.kernels, r.settings.cases) |k, name| {
            if (k.name != name or k.ns.len != r.settings.runs) return error.InvalidReport;
            for (k.ns) |ns| if (ns == 0) return error.InvalidReport;
        }
        for (r.sessions, 0..) |s, i| {
            const expected = r.settings.session(i);
            // Earlier checks forced pairs for the second session.
            const plain = r.settings.mode == .check and r.settings.draft == 0 and i % 2 == 1;
            const valid_lookup = if (plain) s.lookup == null or s.lookup == 2 else s.lookup == expected.lookup;
            if (!valid_lookup or s.draft != expected.draft or s.ids.len == 0 or s.ids.len > r.settings.count or
                s.prompt.ns == 0 or s.decode.ns == 0) return error.InvalidReport;
            if (s.passes_by_width) |counts| {
                var left = s.decode.passes;
                for (counts) |n| left = std.math.sub(usize, left, n) catch return error.InvalidReport;
                if (left != 0) return error.InvalidReport;
            }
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
    try w.print("{s}   {s}   plan {x}   prefetch {d}   switch {d}   batch {d}   spins {d}\n", .{
        r.cpu, r.pack, r.plan orelse 0, r.prefetch, r.cutoff, r.prefill, r.spins,
    });
    if (r.spec_us) |costs| {
        if (costs[0] != 0) {
            try w.writeAll("Lookup us by width");
            for (Spec.widths, costs) |n, us| try w.print("  {d}={d}", .{ n, us });
            try w.writeByte('\n');
        } else try w.writeAll("No lookup width estimates\n");
    }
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
    for (Schedule.widths, r.verify) |n, job| {
        if (job.workers != 0) try w.print(Tuner.verify_row, .{ n, @tagName(job.mode), job.isa(false), job.workers, job.rows, job.dot.bytes() });
        if (n == 5 and r.down5_rows != 0) try w.print("verify5 down    {d} rows\n", .{r.down5_rows});
    }
    if (base) |old| {
        if (r.settings.profile != old.settings.profile)
            try w.writeAll("Only the replay is profiled. Deltas include timing overhead.\n")
        else if (r.executable != null and r.executable == old.executable)
            try w.writeAll("Same binary. Deltas measure run-to-run variation.\n");
        if (r.plan != old.plan)
            try w.print("Plan changed from {x}. Results include tuning changes.\n", .{old.plan orelse 0});
    }
    if (r.settings.seed == null) try w.writeAll("\nGreedy decoding\n");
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

fn profileRow(w: *Io.Writer, name: Str, s: *const Session, target: u64, draft: u64, record: u64, bytes: usize) !void {
    const ns = target + draft + record;
    if (ns == 0) return;
    const unit = number(s.decode.passes) * 1e6;
    try w.print("{s:<18}{d:10.2}{d:10.2}{d:10.2}{d:10.2}{d:7.1}%", .{
        name, number(target) / unit, number(draft) / unit, number(record) / unit, number(ns) / unit, 100 * number(ns) / number(s.decode.ns),
    });
    if (bytes != 0 and target != 0)
        try w.print("{d:13.2}", .{number(bytes) * number(s.decode.passes) / number(target)});
    try w.writeByte('\n');
}

fn showProfile(w: *Io.Writer, s: *const Session, p: *const Profile) !void {
    const passes = s.decode.passes;
    if (passes == 0) return;
    try w.writeAll("Decode profile   ms per target pass");
    if (s.draft != 0) try w.print("   {d}/{d} at width {d}", .{ p.full_passes, passes, s.draft });
    if (s.decode.storage()) try w.writeAll("   includes I/O or paging");
    try w.writeAll("\nstage                 target     draft    record     total   share  target GB/s\n");
    // Count each packed target matrix once per pass, regardless of width.
    const payload = comptime blk: {
        var bytes = std.enums.EnumFieldStruct(Profile.Stage, usize, 0){};
        for (L.parts) |part| switch (part.kind) {
            .query, .key, .value, .gate => bytes.qkv += part.len,
            .output => bytes.out += part.len,
            .swish, .up => bytes.ffn += part.len,
            .down => bytes.down += part.len,
            .head => bytes.head += part.len,
            .embed, .norm, .final => {},
        };
        break :blk bytes;
    };
    const labels = std.enums.EnumFieldStruct(Profile.Stage, Str, null){
        .embed = "Embed + RoPE",
        .norm = "Norm + residual",
        .quant = "Quantize",
        .qkv = "QKV + gate",
        .local = "Local attn + KV",
        .global = "Global attn + KV",
        .out = "Attention out",
        .ffn = "Gate/up + SwiGLU",
        .down = "Down",
        .features = "Features",
        .conv_proj = "Conv projection",
        .conv = "Convolution",
        .transition = "Transition",
        .head = "Vocab + rank",
        .rerank = "Rerank",
        .setup = "Pass setup/exit",
        .wait = "Weight wait",
    };
    inline for (std.enums.values(Profile.Stage)) |stage| {
        const key = @tagName(stage);
        try profileRow(w, @field(labels, key), s, @field(p.target, key), @field(p.draft, key), @field(p.record, key), @field(payload, key));
    }
    const unit = number(passes) * 1e6;
    try w.print("{s:<48}{d:10.2}{d:7.1}%\n", .{ "Draw + loop", number(p.loop_ns) / unit, 100 * number(p.loop_ns) / number(s.decode.ns) });
    try w.print("{s:<18}{d:10.2}{d:10.2}{d:10.2}{d:10.2}  100.0%\n", .{
        "Total", number(s.verify_ns) / unit, number(s.draft_ns) / unit, number(s.record_ns) / unit, number(s.decode.ns) / unit,
    });
    try w.writeAll("Target GB/s uses packed weights. Stage times exclude explicit weight waits.\n");
    const budget = 1e3 / 20 * number(s.ids.len - 1) / number(passes);
    const gap = number(s.decode.ns) / unit - budget;
    try w.print("20 tok/s at this acceptance   {d:.2} ms/pass budget   {d:.2} ms/pass {s}\n", .{
        budget, @abs(gap), if (gap > 0) "to save" else "to spare",
    });
}

fn showWidths(w: *Io.Writer, label: Str, counts: [Spec.max_width]usize) !void {
    try w.writeAll(label);
    for (counts, 1..) |count, n| {
        if (count != 0) try w.print("  {d}x{d}", .{ n, count });
    }
    try w.writeByte('\n');
}

fn show(w: *Io.Writer, s: Session, old: ?Session) !void {
    const draws = s.ids.len - 1;
    const rate = number(draws) * 1e9 / number(s.decode.ns);
    if (s.draft != 0) try w.print("\ndraft {d:<2}", .{s.draft});
    if (s.draft == 0 or (s.lookup orelse 0) != 0) {
        try w.writeAll(if (s.draft == 0) "\nlookup " else " + lookup ");
        if (s.lookup) |n| switch (n) {
            0 => try w.writeAll("off"),
            2 => try w.writeAll("pair"),
            else => try w.print("{d}", .{n}),
        } else try w.writeAll("auto");
    }
    try w.print("   {d} prompt tokens   batch {d} -> {d}   budget {d} MiB\n", .{
        s.prompt_tokens, s.batch, s.final_batch, s.budget >> 20,
    });
    try w.print("First draw {d:.1} ms   {d:.2} prompt tok/s   ", .{ number(s.prompt.ns) / 1e6, number(s.prompt_tokens) * 1e9 / number(s.prompt.ns) });
    if (draws == 0) {
        try w.writeAll("No decode draws\n");
    } else {
        try w.print("Decode {d:.2} tok/s   {d} draws   {d}/{d} accepted{s}\n", .{
            rate, draws, s.accepted, s.proposed, if (s.stopped) "   stopped" else "",
        });
    }
    if (s.draft != 0 and s.decode.passes != 0) {
        const passes = number(s.decode.passes);
        const unit = 1e6 * passes;
        try w.print("Per pass   {d:.2} draws   {d:.2} ms total   {d:.2} draft   {d:.2} record   {d:.2} target\n", .{
            number(draws) / passes,     number(s.decode.ns) / unit, number(s.draft_ns) / unit,
            number(s.record_ns) / unit, number(s.verify_ns) / unit,
        });
        if (s.branches != 0) try w.print("Tree   {d} branched passes   {d} side paths committed\n", .{ s.branches, s.side_paths });
        if (s.profile == null) try w.print("Head per pass   {d:.2} ms draft   {d:.2} ms target\n", .{
            number(s.draft_head_ns) / unit, number(s.target_head_ns) / unit,
        });
    }
    if (s.profile) |*p| try showProfile(w, &s, p);
    try s.target.show(w);
    if (s.lock_ns != 0 or s.lock_reason != null or s.lock_peak != 0) {
        try w.print("Locked MiB at decode start/end   target {d}/{d}   draft {d}/{d}   setup {d:.1} ms\n", .{
            (s.prompt.locked -| s.prompt.draft_locked) >> 20, (s.decode.locked -| s.decode.draft_locked) >> 20,
            s.prompt.draft_locked >> 20,                      s.decode.draft_locked >> 20,
            number(s.lock_ns) / 1e6,
        });
        if (s.lock_reason) |reason| try w.print("Locking stopped   {s}   peak {d:.1} MiB\n", .{
            reason, number(s.lock_peak) / 1048576,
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
    if (s.passes_by_width) |counts| {
        if (old) |prev| if (prev.passes_by_width) |before| {
            if (!std.mem.eql(usize, &counts, &before)) try showWidths(w, "Previous width x passes", before);
        };
        if (s.decode.passes != 0) try showWidths(w, "Target width x passes  ", counts);
    }
    try w.print("Output {x}", .{s.text_hash});
    if (s.logits_hash) |hash| try w.print("   logits {x}", .{hash});
    if (old) |prev| {
        try w.writeAll("   prompt ");
        try delta(w, number(prev.prompt.ns), number(s.prompt.ns));
        if (draws > 0) {
            try w.writeAll("   decode ");
            try delta(w, number(prev.decode.ns), number(s.decode.ns));
            if (s.draft != 0 or prev.decode.passes != s.decode.passes)
                try w.print("   {d} -> {d} passes", .{ prev.decode.passes, s.decode.passes });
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
    var assistant: ?Draft = if (s.draft != 0) try @import("hub.zig").assistant(a, io, model, null) else null;
    defer if (assistant) |*d| d.map.destroy(io);
    const reference = if (check) try a.alloc(f32, L.vocab) else null;
    const results = try a.alloc(Session, s.sessions());
    const machine = host.Host.probe(io);
    for (results, 0..) |*row, i| {
        defer _ = machine.unpin();
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        row.* = s.session(i);
        if (s.profile) row.profile = .{};
        const draft = if (row.draft == 0) null else &assistant.?;
        var trace = Trace{ .result = row, .ids = try a.alloc(u32, s.count), .check = check, .logits = reference };
        try generate(arena.allocator(), io, file, head, .{
            .text = s.prompt,
            .ram = s.ram,
            .seed = s.seed,
            .greedy = s.seed == null,
            .count = s.count,
            .lookup = row.lookup,
            .width = @max(1, row.draft),
        }, draft, &trace);
        if (i != 0) try row.verify(results[0]);
        const prev = if (base) |old| old.sessions[i] else null;
        if (prev) |p| try row.verify(p);
        if (w) |out| try show(out, row.*, prev);
    }
    if (w) |out| {
        if (check) {
            try out.writeAll("First logits, IDs and text match.\n");
            if (results[1].proposed == 0) try out.writeAll("No speculative tokens were proposed in the first check.\n");
        } else if (s.runs > 1) {
            try out.print("\nSustained decode across {d} sessions   {d:.2} tok/s\n", .{ s.runs, pooled(results) });
        }
    }
    r.sessions = results;
}

fn newReport(dir: Io.Dir, io: Io, path: Str) !Io.File.Atomic {
    // Fail before a long run. Atomic.link also checks at publication.
    if (dir.access(io, path, .{ .follow_symlinks = false })) {
        return error.PathAlreadyExists;
    } else |err| if (err != error.FileNotFound) return err;
    return dir.createFileAtomic(io, path, .{});
}

pub fn run(b: Bench, a: std.mem.Allocator, io: Io, comptime generate: anytype) !void {
    const h = host.Host.probe(io);
    const machine = h.fingerprint();
    const base = if (b.compare) |path| try Report.load(a, io, path, machine) else null;
    var settings = if (base) |old| old.settings else b.settings;
    settings.profile = settings.profile or b.settings.profile;
    if (settings.profile and settings.mode == .micro) return error.ModelOption;
    if (b.settings.mode == .check and settings.mode != .check) return error.ExpectedCheckReport;
    var report = Report{ .version = 1, .host_id = machine, .settings = settings, .spins = tune.spins, .verify = comptime &Schedule.verification(tune) };
    report.spec_us = tune.spec_us;
    var file = if (b.save) |path| try newReport(.cwd(), io, path) else null;
    defer if (file) |*f| f.deinit(io);
    if (b.json or file != null or base != null) report.executable = executableId(io);
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    const w = if (b.json) null else &stdout.interface;
    if (settings.mode == .micro) {
        if (base) |old| if (!std.mem.eql(u8, old.pack, report.pack)) return error.DifferentPack;
        if (w) |out| try header(out, report, base);
        try kernels(a, io, &report, base, w);
    } else try chat(a, io, &report, b.model, base, w, generate);
    if (b.json) return report.write(&stdout.interface);
    try stdout.interface.flush();
    if (file) |*f| {
        var out = f.file.writer(io, &buf);
        try report.write(&out.interface);
        try f.link(io);
    }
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
    try std.testing.expect((try parse(a, &.{ "chat", "--greedy" })).settings.seed == null);
    try std.testing.expect((try parse(a, &.{ "check", "--greedy" })).settings.seed == null);
    try std.testing.expectError(error.ConflictingSamplingOptions, parse(a, &.{ "chat", "--seed", "42", "--greedy" }));
    try std.testing.expectError(error.ConflictingSamplingOptions, parse(a, &.{ "check", "--greedy", "--seed", "7" }));
    try std.testing.expectError(error.ModelOption, parse(a, &.{"--greedy"}));
    try std.testing.expectError(error.ModelOption, parse(a, &.{ "verify4", "--profile" }));
    try std.testing.expect((try parse(a, &.{ "--compare", "chat.json", "--profile" })).settings.profile);
    try std.testing.expect((try parse(a, &.{ "check", "--profile" })).settings.profile);
    try std.testing.expectError(error.InvalidCase, parse(a, &.{"pp512"}));
    try std.testing.expectError(error.InvalidCase, parse(a, &.{ "chat", "gate" }));
    try std.testing.expectError(error.InvalidLookup, parse(a, &.{ "chat", "--lookup", "1" }));
    try std.testing.expectError(error.ModelOption, parse(a, &.{ "--model", "file" }));
    try std.testing.expectError(error.InvalidRuns, parse(a, &.{ "--runs", "0" }));
    try std.testing.expectError(error.DuplicateCase, parse(a, &.{ "gate", "gate" }));
    try std.testing.expectError(error.MissingValue, parse(a, &.{"--compare"}));
    try std.testing.expectError(error.CompareReplaysSettings, parse(a, &.{ "read", "--compare", "x" }));
    try std.testing.expectError(error.CheckNeedsThreeTokens, parse(a, &.{ "check", "-n", "2" }));
    const draft = try parse(a, &.{ "check", "--draft", "8", "--lookup", "2" });
    try std.testing.expect(draft.settings.session(0).lookup == 0 and draft.settings.session(0).draft == 0);
    try std.testing.expect(draft.settings.session(1).lookup == 2 and draft.settings.session(1).draft == 8);
    const plain = try parse(a, &.{ "check", "-n", "8" });
    try std.testing.expect(plain.settings.session(0).lookup == 0);
    try std.testing.expectEqual(if (tune.verify_us[0][0] == 0) @as(?usize, 2) else null, plain.settings.session(1).lookup);
    try std.testing.expectError(error.BadBlockSize, parse(a, &.{ "chat", "--draft", "17" }));
    try std.testing.expectError(error.BadBlockSize, parse(a, &.{ "check", "--draft", "0" }));
    try std.testing.expectError(error.ModelOption, parse(a, &.{ "--draft", "8" }));
    const check = try parse(a, &.{ "check", "--runs", "2", "--json" });
    try std.testing.expect(check.json and check.settings.sessions() == 4);
    var legacy = draft.settings;
    legacy.shortlist = 0;
    try legacy.validate();
    legacy.shortlist = 32768;
    try std.testing.expectError(error.IncompatibleReport, legacy.validate());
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

test "target passes count measured work once, even when streaming and paging overlap" {
    var t: Target = .{};
    const start: host.Usage = .{ .faults = 12, .user_us = 100, .system_us = 10 };
    var end: host.Usage = .{ .faults = 12, .user_us = 140, .system_us = 15 };
    t.add(20_000, false, start, end);
    t.add(10_000, false, start, end);
    end.faults += 4;
    t.add(35_000, false, start, end);
    t.add(40_000, true, start, end);
    try std.testing.expectEqual(2, t.quiet.count);
    try std.testing.expectEqual(30_000, t.quiet.ns);
    try std.testing.expectEqual(20_000, t.quiet.max_ns);
    try std.testing.expectEqual(80, t.quiet.user_us);
    try std.testing.expectEqual(10, t.quiet.system_us);
    try std.testing.expectEqual(1, t.paging.count);
    try std.testing.expectEqual(4, t.paging.faults);
    try std.testing.expectEqual(1, t.reads.count);
    try std.testing.expectEqual(4, t.reads.faults);
}

test "profile budget excludes the prompt draw and uses actual passes" {
    var buf: [2048]u8 = undefined;
    var w = Io.Writer.fixed(&buf);
    var s = Session{ .lookup = null, .draft = 4, .ids = &.{1} };
    const p = Profile{ .full_passes = 1, .target = .{ .ffn = 300_000_000 } };
    try showProfile(&w, &s, &p);
    try std.testing.expectEqual(0, w.buffered().len);
    s.ids = &.{ 1, 2, 3, 4, 5, 6 };
    s.verify_ns = p.target.ffn;
    s.decode = .{ .ns = s.verify_ns, .passes = 2 };
    try showProfile(&w, &s, &p);
    try std.testing.expect(std.mem.find(u8, w.buffered(), "1/2 at width 4") != null);
    try std.testing.expect(std.mem.find(u8, w.buffered(), "125.00 ms/pass budget   25.00 ms/pass to save") != null);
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
    const round = try Report.parseReport(a, data, r.host_id, null);
    try std.testing.expectEqualDeep(r, round);
    try std.testing.expectError(error.IncompatibleReport, Report.parseReport(a, data, 0, null));
    ns[0] = 0;
    const invalid = try std.json.Stringify.valueAlloc(a, r, .{});
    try std.testing.expectError(error.InvalidReport, Report.parseReport(a, invalid, r.host_id, null));
}

test "bench covers all pass widths and saves actual target counts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const passes = try parse(a, &.{ "pass13", "pass14", "pass15", "pass16" });
    try std.testing.expectEqualSlices(Micro.Case, &.{ .pass13, .pass14, .pass15, .pass16 }, passes.settings.cases);
    try std.testing.expectError(error.InvalidCase, parse(a, &.{"pass17"}));
    try std.testing.expectError(error.InvalidLookup, parse(a, &.{ "chat", "--lookup", "17" }));
    try std.testing.expectError(error.InvalidLookup, parse(a, &.{ "check", "--draft", "4", "--lookup", "3" }));
    const settings = (try parse(a, &.{ "chat", "--lookup", "16", "-n", "32" })).settings;
    var row = settings.session(0);
    const ids: [18]u32 = @splat(1);
    row.ids = &ids;
    row.prompt.ns = 1;
    row.decode = .{ .ns = 1, .passes = 2 };
    row.proposed = 15;
    var r = Report{ .version = 1, .host_id = 42, .settings = settings, .sessions = (&row)[0..1] };
    const legacy = try std.json.Stringify.valueAlloc(a, r, .{ .emit_null_optional_fields = false });
    const old = try Report.parseReport(a, legacy, 42, null);
    try std.testing.expect(old.spec_us == null and old.sessions[0].passes_by_width == null);
    row.passes_by_width = @splat(0);
    row.passes_by_width.?[0] = 1;
    row.passes_by_width.?[15] = 1;
    r.spec_us = .{ 100, 105, 120, 204, 387 };
    const data = try std.json.Stringify.valueAlloc(a, r, .{});
    try std.testing.expectEqualDeep(r, try Report.parseReport(a, data, 42, null));
    row.passes_by_width.?[15] = 2;
    const invalid = try std.json.Stringify.valueAlloc(a, r, .{});
    try std.testing.expectError(error.InvalidReport, Report.parseReport(a, invalid, 42, null));
}

test "plain check reports accept pairs and auto but require a serial baseline" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const settings = (try parse(a, &.{"check"})).settings;
    const row = Session{ .lookup = 0, .ids = &.{1}, .prompt = .{ .ns = 1 }, .decode = .{ .ns = 1 } };
    var rows = [_]Session{ row, row };
    const r = Report{ .version = 1, .host_id = 42, .settings = settings, .sessions = &rows };
    for ([_]?usize{ 2, null }) |mode| {
        rows[1].lookup = mode;
        _ = try Report.parseReport(a, try std.json.Stringify.valueAlloc(a, r, .{}), 42, null);
    }
    rows[0].lookup = 2;
    try std.testing.expectError(error.InvalidReport, Report.parseReport(a, try std.json.Stringify.valueAlloc(a, r, .{}), 42, null));
}

test "save a draft baseline across buffer boundaries without overwriting a report" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b = try parse(a, &.{ "chat", "--greedy", "--draft", "4", "-n", "128", "--profile", "--save", "full.json" });
    const path = b.save.?;
    const ids: [128]u32 = @splat(19627);
    var session = b.settings.session(0);
    session.ids = &ids;
    session.prompt.ns = 1;
    session.decode.ns = 2;
    session.profile = .{ .draft = .{ .head = 1 }, .target = .{ .ffn = 1 } };
    const r = Report{ .version = 1, .host_id = 42, .settings = b.settings, .sessions = &.{session} };
    var f = try newReport(dir.dir, io, path);
    defer f.deinit(io);
    var buf: [128]u8 = undefined;
    var out = f.file.writer(io, &buf);
    try r.write(&out.interface);
    try std.testing.expectError(error.FileNotFound, dir.dir.access(io, path, .{}));
    try f.link(io);
    try std.testing.expectError(error.PathAlreadyExists, newReport(dir.dir, io, path));
    const data = try dir.dir.readFileAlloc(io, path, a, .limited(64 << 10));
    try std.testing.expectEqualDeep(r, try Report.parseReport(a, data, 42, null));
    try std.testing.expectError(error.SyntaxError, Report.parseReport(a, "apple_m3 MUSE15Q2", 42, null));
    try std.testing.expectError(error.SyntaxError, Report.parseReport(a, try std.mem.concat(a, u8, &.{ data, data }), 42, null));
    try std.testing.expectError(error.UnexpectedEndOfInput, Report.parseReport(a, data[0 .. data.len / 2], 42, null));
    try std.testing.expectError(error.ConflictingReportOptions, parse(a, &.{ "--save", "a", "--json" }));
    try std.testing.expectError(error.ConflictingReportOptions, parse(a, &.{ "--compare", "a", "--save", "b" }));
}
