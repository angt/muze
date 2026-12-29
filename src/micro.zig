// Fixed Muse shapes. Construct inputs, touch memory and check results
// outside the timed interval. No pack, tokenizer or network is involved.
const std = @import("std");
const Io = std.Io;
const L = @import("layout.zig");
const tune = @import("tune");
const Tuner = @import("tune.zig");
const Block = @import("block.zig");
const Schedule = @import("schedule.zig");
const Draft = @import("draft.zig");
const Engine = @import("engine.zig");
const Pool = @import("pool.zig");
const A = @import("attention.zig");
const q4 = @import("q4.zig");
const Sampler = @import("sampler.zig");
const host = @import("host.zig");
const Micro = @This();

pub const Case = enum {
    read,
    quant,
    qkv,
    out,
    gate,
    down,
    head,
    local256,
    global256,
    local,
    global,
    layer,
    pair,
    prefill,
    topk,
    sample,
    local_pair,
    global_pair,
    local_prompt,
    global_prompt,
    verify4,
    verify5,
    verify6,
    verify7,
    verify8,
    verify12,
    verify16,
    draft_head,
    draft_local256,
    draft_local,
    draft_conv8,
    draft_conv,
    pass1,
    pass2,
    pass3,
    pass4,
    pass5,
    pass6,
    pass7,
    pass8,
    pass9,
    pass10,
    pass11,
    pass12,
    pass13,
    pass14,
    pass15,
    pass16,
};

pool: *Pool,
a: std.mem.Allocator,
random: std.Random,
bytes: usize = 0,

pub const Result = struct {
    name: Case,
    batch: usize,
    payload_bytes: usize,
    ns: []u64,
    faults: usize,
    hash: u64,
};

fn measure(m: *Micro, name: Case, batch: usize, times: []u64, task: anytype) !Result {
    const io = m.pool.io;
    try task.run();
    const hash = try task.digest();
    const before = host.pageIns();
    for (times) |*ns| {
        const start = Io.Timestamp.now(io, .awake);
        try task.run();
        const elapsed = start.untilNow(io, .awake).toNanoseconds();
        if (elapsed <= 0) return error.InvalidClock;
        ns.* = @intCast(elapsed);
        if (try task.digest() != hash) return error.UnstableOutput;
    }
    return .{ .name = name, .batch = batch, .payload_bytes = m.bytes, .ns = times, .hash = hash, .faults = host.pageIns() -| before };
}

fn floats(random: std.Random, values: []f32) void {
    for (values) |*v| v.* = @as(f32, @floatFromInt(random.int(i16))) / 32768;
}

fn digestValues(values: []const f32) !u64 {
    for (values) |v| if (!std.math.isFinite(v)) return error.NonFiniteOutput;
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(values));
}

const Read = struct {
    pool: *Pool,
    job: Pool.Job,
    const chunk = 64 << 10;

    fn scan(j: *const Pool.Job, i: usize) void {
        const V = @Vector(q4.width / 4, u32);
        const vectors: *const [chunk / q4.width]V = @ptrCast(@alignCast(j.data.ptr + i * chunk));
        var acc: [4]V = @splat(@splat(0));
        for (0..vectors.len / acc.len) |n| {
            inline for (&acc, 0..) |*x, k| x.* ^= vectors[acc.len * n + k];
        }
        j.out[i] = @bitCast(@reduce(.Xor, (acc[0] ^ acc[1]) ^ (acc[2] ^ acc[3])));
    }

    fn run(t: Read) !void {
        t.pool.run(t.job);
    }

    fn digest(t: Read) !u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(t.job.out));
    }
};

const TopK = struct {
    scores: [][64]f32,
    top: Sampler.Top = undefined,

    fn run(t: *TopK) !void {
        t.top = .{ .limit = Sampler.k };
        for (t.scores, 0..) |*row, i| t.top.feed(i * row.len, row);
        try t.top.sort();
    }

    fn digest(t: *const TopK) !u64 {
        return std.hash.Wyhash.hash(0, std.mem.asBytes(&t.top.items));
    }
};

const Sample = struct {
    lists: [128][Sampler.k]Sampler.Entry = undefined,
    ids: [128]u32 = undefined,

    fn run(t: *Sample) !void {
        const sampler = Sampler{ .seed = 42 };
        for (&t.lists, &t.ids, 0..) |*list, *id, pos| id.* = sampler.pick(pos, list).id;
    }

    fn digest(t: *const Sample) !u64 {
        return std.hash.Wyhash.hash(0, std.mem.asBytes(&t.ids));
    }
};

const Quant = struct {
    src: []const Engine.Ffn,
    dst: []q4.Input,

    fn run(t: Quant) !void {
        for (t.src, t.dst) |*v, *x| x.quantize(v);
    }

    fn digest(t: Quant) !u64 {
        var h = std.hash.Wyhash.init(0);
        for (t.dst) |*x| {
            h.update(std.mem.asBytes(&x.q));
            h.update(std.mem.asBytes(&x.sums));
            h.update(std.mem.asBytes(&x.scale));
        }
        return h.final();
    }
};

fn attention(comptime T: type, count: usize, n: usize, m: *Micro, name: Case, times: []u64) !Result {
    const Sweep = struct {
        pool: *Pool,
        items: []T,
        input: []A.Query,
        gate: []A.Query,
        q: []A.Query,

        fn run(t: *@This()) !void {
            @memcpy(t.q, t.input);
            if (t.q.len == 2) return t.apply(tune.pair);
            if (t.q.len < tune.cutoff) t.apply(tune.decode) else t.apply(tune.prompt);
        }

        fn apply(t: *@This(), comptime phase: tune.Phase) void {
            const previous = A.useTeam(t.pool, phase, T == A.Local, t.items.len);
            defer t.pool.use(previous);
            const pos = t.items.len - t.q.len;
            if (T == A.Local) return A.sweep(phase.heads, phase.transpose, t.pool, T, t.items, pos, t.q, t.gate, &.{});
            if (t.items.len > L.window)
                return A.sweep(phase.long.heads, phase.long.transpose, t.pool, T, t.items, pos, t.q, t.gate, &.{});
            A.sweep(phase.global.heads, phase.global.transpose, t.pool, T, t.items, pos, t.q, t.gate, &.{});
        }

        fn digest(t: *const @This()) !u64 {
            return digestValues(Engine.flat(t.q));
        }
    };
    const items = try m.a.alloc(T, count);
    var task = Sweep{
        .pool = m.pool,
        .items = items,
        .input = try m.a.alloc(A.Query, n),
        .gate = try m.a.alloc(A.Query, n),
        .q = try m.a.alloc(A.Query, n),
    };
    floats(m.random, Engine.flat(task.input));
    floats(m.random, Engine.flat(task.gate));
    for (items) |*v| {
        var k: A.KV = undefined;
        var val: A.KV = undefined;
        floats(m.random, &k);
        floats(m.random, &val);
        if (T == A.Global) {
            v.* = A.Global.init(&k, &val);
        } else for (&v.k, &v.v, k, val) |*key, *value, x, y| {
            key.* = @truncate(@as(u32, @bitCast(x)) >> 16);
            value.* = @truncate(@as(u32, @bitCast(y)) >> 16);
        }
    }
    m.bytes = std.mem.sliceAsBytes(items).len;
    return m.measure(name, n, times, &task);
}

const DraftConv = struct {
    const rows = 4 * (L.h / 16);
    pool: *Pool,
    weights: []const [L.h]u16,
    input: []Engine.State,
    out: [][rows]f32,

    fn run(t: DraftConv) !void {
        Draft.linear(t.pool, t.weights, t.input, t.out, t.input.len);
    }

    fn digest(t: DraftConv) !u64 {
        return digestValues(Engine.flat(t.out));
    }
};

const DraftAttention = struct {
    pool: *Pool,
    input: []const A.Query,
    sweep: Draft.Sweep,

    fn run(t: *DraftAttention) !void {
        @memcpy(t.sweep.q, t.input);
        t.sweep.run(t.pool);
    }

    fn digest(t: *const DraftAttention) !u64 {
        return digestValues(Engine.flat(t.sweep.q));
    }
};

// Synthesize finite, signed weights in the actual file layout.
fn matrix(m: *Micro, comptime id: usize, rows: usize, x: []const q4.Input, out: []f32) !Pool.Job {
    const s = L.parts[id];
    const len = rows * (s.k / 256 * 132);
    const data = try m.a.alignedAlloc(u8, .@"64", len);
    m.bytes += len;
    q4.synthetic(m.random, data, s.k, if (L.striped) null else L.tileRows(s.n, L.rows));
    return Engine.projection(s.k, s, data, x, out, L.striped, L.rows);
}

const Projection = struct {
    pool: *Pool,
    jobs: [8]Pool.Job = undefined,
    first: usize,
    end: usize,
    inputs: []q4.Input,
    out: []f32,
    top: []Sampler.Top = &.{},

    fn run(t: *Projection) !void {
        if (t.top.len != 0) {
            const n = t.inputs.len;
            for (t.top) |*top| top.* = .{ .limit = if (n == 1) Sampler.k else 16 };
            t.pool.run(t.jobs[0]);
            for (0..n) |b| _ = try Engine.mergeRow(t.top, n, b);
            if (n == 1) try t.top[0].sort();
            return;
        }
        if (t.first == 0) t.pool.runMany(t.jobs[0..4]);
        if (t.first <= 4 and t.end > 4) t.pool.run(t.jobs[4]);
        if (t.first <= 5 and t.end > 5) {
            var gate = t.jobs[5];
            var up = t.jobs[6];
            gate.up = &up;
            var i: usize = 0;
            while (i < t.inputs.len) : (i += gate.x.len) {
                gate.x = t.inputs[i..][0..gate.x.len];
                up.x = gate.x;
                gate.out = t.jobs[5].out[i * L.f ..];
                up.out = t.jobs[6].out[i * L.f ..];
                t.pool.run(gate);
            }
        }
        if (t.end == 8) t.pool.run(t.jobs[7]);
    }

    fn digest(t: *const Projection) !u64 {
        if (t.top.len == 0) return digestValues(t.out);
        var h = std.hash.Wyhash.init(0);
        for (t.top[0..t.inputs.len]) |*top| {
            // DFlash consumes the unsorted 16. Canonicalize only for hashing.
            if (t.inputs.len != 1) try top.sort();
            const items = top.items[0..top.len];
            for (items) |e| if (!std.math.isFinite(e.raw)) return error.NonFiniteOutput;
            h.update(std.mem.sliceAsBytes(items));
        }
        return h.final();
    }
};

// Reuse a single physical layer, with independent KV for each logical layer.
// The full vocabulary is projected once, with target top-k at every position.
const Pass = struct {
    const pos = 256;
    pool: *Pool,
    layer: Tuner.Layer,
    block: Block,
    cache: A,
    input: []Engine.State,

    fn init(m: *Micro, n: usize) !Pass {
        const b = try Block.init(m.a, n);
        b.norms.* = @splat(@splat(1));
        for (b.rope, pos..) |*r, i| r.* = A.Rope.init(i);
        var cache = try A.init(m.a, m.pool.io, pos + n, A.globalBytes(pos + n));
        cache.pool = m.pool;
        Tuner.fillHistory(&cache);

        var layer: Tuner.Layer = undefined;
        const out = .{ b.q, b.k, b.v, b.gate, b.temp, b.swish, b.up, b.temp };
        inline for (&layer.jobs, out, 0..) |*j, y, i| {
            const id = comptime L.base(0) + 1 + i;
            j.* = try m.matrix(id, L.parts[id].n, b.inputs, Engine.flat(y));
        }
        m.bytes *= L.layers;
        layer.head = try m.matrix(L.last + 1, L.vocab, b.inputs, &.{});
        layer.tops = try m.a.alloc(Sampler.Top, Engine.headWorkers(n) * n);
        const input = try m.a.alloc(Engine.State, n);
        floats(m.random, Engine.flat(input));
        for (input) |*x| A.norm(x, null, 1e-5, 1);
        return .{ .pool = m.pool, .layer = layer, .block = b, .cache = cache, .input = input };
    }

    pub fn use(t: *Pass, n: usize) void {
        t.pool.use(Schedule.teamSize(tune, n));
    }

    pub fn project(t: *Pass, comptime stage: Schedule.Stage, _: usize, _: usize) !void {
        t.layer.run(t.pool, stage);
    }

    pub fn attend(t: *Pass, l: usize, batch: usize, n: usize) !void {
        std.debug.assert(batch == n);
        t.layer.run(t.pool, .qkv);
        const b = &t.block;
        try t.cache.applyBatch(l, pos, b.rope, b.q, b.k, b.v, b.gate);
    }

    fn run(t: *Pass) !void {
        const n = t.input.len;
        @memcpy(t.block.x, t.input);
        for (0..L.layers) |l| try t.block.run(t.pool, t, l, n, n);
        t.block.finish(n);
        t.layer.run(t.pool, .head);
    }

    fn digest(t: *Pass) !u64 {
        return t.layer.digest(.head);
    }
};

pub fn run(a: std.mem.Allocator, pool: *Pool, name: Case, times: []u64) !Result {
    // Each case has an independent stream, including when run alone.
    var gen = std.Random.DefaultPrng.init(42);
    var m = Micro{ .a = a, .pool = pool, .random = gen.random() };
    if (@backingInt(name) >= @backingInt(Case.pass1) and @backingInt(name) <= @backingInt(Case.pass16)) {
        const n: usize = @backingInt(name) - @backingInt(Case.pass1) + 1;
        var pass = try Pass.init(&m, n);
        defer pass.cache.deinit();
        pass.use(n);
        return m.measure(name, n, times, &pass);
    }
    const batch = switch (name) {
        .pair, .local_pair, .global_pair => 2,
        .draft_head => 3, // --draft 4 proposes three tokens
        .verify4, .draft_local256, .draft_local, .draft_conv => 4,
        .verify5 => 5,
        .verify6 => 6,
        .verify7 => 7,
        .verify8, .draft_conv8 => 8,
        .verify12 => 12,
        .verify16, .local_prompt, .global_prompt => 16,
        .prefill => tune.prefill,
        else => @as(usize, 1),
    };
    pool.use(Schedule.teamSize(tune, batch));
    switch (name) {
        .read => {
            m.bytes = 128 << 20;
            const data = try a.alignedAlloc(u8, .@"64", m.bytes);
            m.random.bytes(data);
            const n = data.len / Read.chunk;
            const job = Pool.Job{ .count = n, .kernel = Read.scan, .data = data, .out = try a.alloc(f32, n), .stride = 1 };
            return m.measure(name, 1, times, Read{ .pool = pool, .job = job });
        },
        .topk => {
            var task = TopK{ .scores = try a.alloc([64]f32, L.vocab / 64) };
            floats(m.random, Engine.flat(task.scores));
            m.bytes = std.mem.sliceAsBytes(task.scores).len;
            return m.measure(name, 1, times, &task);
        },
        .sample => {
            var task: Sample = .{};
            for (&task.lists, 0..) |*list, i| {
                for (list, 0..) |*e, j| {
                    e.id = @intCast(i * Sampler.k + j);
                    e.raw = 80 - m.random.float(f32) * @as(f32, @floatFromInt(i));
                }
                std.mem.sortUnstable(Sampler.Entry, list, {}, Sampler.Entry.better);
            }
            m.bytes = @sizeOf(@TypeOf(task.lists));
            return m.measure(name, task.lists.len, times, &task);
        },
        .quant => {
            const src = try a.alloc(Engine.Ffn, 64);
            floats(m.random, Engine.flat(src));
            m.bytes = std.mem.sliceAsBytes(src).len;
            return m.measure(name, 1, times, Quant{ .src = src, .dst = try a.alloc(q4.Input, src.len) });
        },
        .draft_conv, .draft_conv8 => {
            const weights = try a.alloc([L.h]u16, DraftConv.rows);
            for (weights) |*w| for (w) |*v| {
                v.* = std.mem.nativeToLittle(u16, 0x3f00 + @as(u16, m.random.int(u8)));
            };
            const input = try a.alloc(Engine.State, batch);
            floats(m.random, Engine.flat(input));
            m.bytes = std.mem.sliceAsBytes(weights).len;
            return m.measure(name, batch, times, DraftConv{
                .pool = pool,
                .input = input,
                .weights = weights,
                .out = try a.alloc([DraftConv.rows]f32, batch),
            });
        },
        .draft_local256, .draft_local => {
            const pos = if (name == .draft_local256) @as(usize, 256) else L.window;
            const history = try Draft.History.init(a, L.window);
            const input = try a.alloc(A.Query, batch);
            const keys = try a.alloc(Draft.KV, batch);
            const values = try a.alloc(Draft.KV, batch);
            const rope = try a.alloc(A.Rope, batch);
            const weights: [128]u16 = @splat(std.mem.nativeToLittle(u16, 0x3f80));
            for (0..pos) |i| {
                var k: Draft.KV = undefined;
                var v: Draft.KV = undefined;
                floats(m.random, &k);
                floats(m.random, &v);
                history.put(i, &k, &v);
            }
            floats(m.random, Engine.flat(input));
            floats(m.random, Engine.flat(keys));
            floats(m.random, Engine.flat(values));
            for (rope, pos..) |*r, i| r.* = A.Rope.init(i);
            var task = DraftAttention{ .pool = pool, .input = input, .sweep = .{
                .q = try a.alloc(A.Query, batch),
                .rope = rope,
                .weights = &weights,
                .history = history,
                .pos = pos,
                .keys = keys,
                .values = values,
            } };
            m.bytes = (pos + batch) * 2 * @sizeOf(Draft.KV);
            return m.measure(name, batch, times, &task);
        },
        .local256 => return attention(A.Local, 256, batch, &m, name, times),
        .global256 => return attention(A.Global, 256, batch, &m, name, times),
        .local, .local_pair, .local_prompt => return attention(A.Local, L.window, batch, &m, name, times),
        .global, .global_pair, .global_prompt => return attention(A.Global, 32768, batch, &m, name, times),
        else => {},
    }
    const n = if (name == .prefill) L.max_prefill else batch;
    const inputs = try a.alloc(q4.Input, n);
    for (inputs) |*x| {
        var values: Engine.Ffn = undefined;
        floats(m.random, &values);
        x.quantize(&values);
    }
    const x = inputs[0..batch];
    // Measure the eight projections in file order using fixed inputs.
    // A pair shares precisely the same synthetic weights as a single.
    gen = std.Random.DefaultPrng.init(43);
    const first, const end = switch (name) {
        .qkv => [2]usize{ 0, 4 },
        .out => [2]usize{ 4, 5 },
        .gate, .prefill => [2]usize{ 5, 7 },
        .down => [2]usize{ 7, 8 },
        .layer, .pair, .verify4, .verify5, .verify6, .verify7, .verify8, .verify12, .verify16 => [2]usize{ 0, 8 },
        .head, .draft_head => [2]usize{ 0, 0 },
        else => unreachable,
    };
    const base = comptime L.base(0) + 1;
    var size: usize = 0;
    for (L.parts[base + first .. base + end]) |s| size += s.n;
    const out = try a.alloc(f32, n * size);
    var t = Projection{ .pool = pool, .inputs = inputs, .out = out, .first = first, .end = end };
    var off: usize = 0;
    inline for (0..8) |i| {
        if (first <= i and i < end) {
            const len = n * L.parts[base + i].n;
            t.jobs[i] = try m.matrix(base + i, L.parts[base + i].n, x, out[off..][0..len]);
            off += len;
        }
    }
    if (end == 0) {
        t.top = try a.alloc(Sampler.Top, Engine.headWorkers(n) * n);
        t.jobs[0] = try m.matrix(L.last + 1, if (name == .head) L.f else L.vocab, x, out);
        t.jobs[0].head = .{ .partial = t.top, .first = 0, .dump = null };
    }
    m.bytes *= n / batch;
    return m.measure(name, batch, times, &t);
}

test "parallel read observes each word once" {
    var data: [Read.chunk]u8 align(64) = @splat(0);
    data[0] = 3;
    data[data.len - 4] = 7;
    var out: [1]f32 = undefined;
    Read.scan(&.{ .count = 1, .data = &data, .kernel = Read.scan, .stride = 1, .out = &out }, 0);
    try std.testing.expectEqual(std.mem.nativeToLittle(u32, 4), @as(u32, @bitCast(out[0])));
}

test "kernel digest rejects non-finite projections" {
    try std.testing.expectError(error.NonFiniteOutput, digestValues(&.{std.math.inf(f32)}));
    try std.testing.expectError(error.NonFiniteOutput, digestValues(&.{std.math.nan(f32)}));
}
