const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
const L = @import("layout.zig");
const q4 = @import("q4.zig");
const Pool = @import("pool.zig");
const Cache = @This();
const Tree = @import("tree.zig");
const Vec = @Vector(16, f32);
const Head = [L.d]f32;
pub const Query = [L.q]f32;
pub const KV = [L.kv]f32;

fn Pair(comptime n: usize) type {
    return struct { k: [n]f32, v: [n]f32 };
}
pub const Local = struct {
    k: [L.kv]u16,
    v: [L.kv]u16,

    inline fn unpack(item: *const Local, base: usize, p: *Pair(L.d)) void {
        inline for (0..L.d / 16) |i| {
            const j = i * 16;
            const k: @Vector(16, u32) = @as(@Vector(16, u16), item.k[base + j ..][0..16].*);
            const v: @Vector(16, u32) = @as(@Vector(16, u16), item.v[base + j ..][0..16].*);
            p.k[j..][0..16].* = @bitCast(k << @splat(16));
            p.v[j..][0..16].* = @bitCast(v << @splat(16));
        }
    }
};

pub fn fromBf(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}
fn bf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

const Group = extern struct {
    data: [16]u8,
    scale: f16,
    offset: f16,

    fn put(dst: *Group, src: *const [32]f32) void {
        const a: @Vector(32, f32) = src.*;
        const low = @reduce(.Min, a);
        const high = @reduce(.Max, a);
        const span = if (high > low) high - low else @abs(high);
        dst.scale = @floatCast(@max(0x1p-24, span / 15));
        dst.offset = @floatCast(low / @as(f32, dst.scale));
        for (&dst.data, 0..) |*b, i| b.* = dst.code(src[i]) | (dst.code(src[i + 16]) << 4);
    }

    fn code(g: *const Group, x: f32) u8 {
        return @intFromFloat(@max(0, @min(15, q4.rne(x / g.scale - g.offset))));
    }

    fn get(g: *const Group, dst: *[32]f32) void {
        const w: @Vector(16, u8) = g.data;
        const lo: Vec = @floatFromInt(w & @as(@Vector(16, u8), @splat(15)));
        const hi: Vec = @floatFromInt(w >> @splat(4));
        const ofs: Vec = @splat(g.offset);
        const scale: Vec = @splat(g.scale);
        dst[0..16].* = (lo + ofs) * scale;
        dst[16..32].* = (hi + ofs) * scale;
    }
};
pub const Global = extern struct {
    k: [8]Group,
    v: [8]Group,
    pub fn init(k: *const KV, v: *const KV) Global {
        var g: Global = undefined;
        for (0..8) |i| {
            g.k[i].put(k[i * 32 ..][0..32]);
            g.v[i].put(v[i * 32 ..][0..32]);
        }
        return g;
    }
    inline fn unpack(g: *const Global, base: usize, p: anytype) void {
        inline for (0..p.k.len / 32) |i| {
            g.k[base / 32 + i].get(p.k[i * 32 ..][0..32]);
            g.v[base / 32 + i].get(p.v[i * 32 ..][0..32]);
        }
    }
};

pub fn factor(x: []const f32, eps: f32, scale: f32) f32 {
    var sum: Vec = @splat(0);
    for (0..x.len / 16) |i| {
        const v: Vec = x[i * 16 ..][0..16].*;
        sum = @mulAdd(Vec, v, v, sum);
    }
    return scale / @sqrt(@reduce(.Add, sum) / @as(f32, @floatFromInt(x.len)) + eps);
}

pub fn norm(x: []f32, weights: ?[]const f32, eps: f32, scale: f32) void {
    const r = factor(x, eps, scale);
    if (weights) |w| {
        for (x, w) |*v, s| v.* = v.* * r * s;
    } else for (x) |*v| {
        v.* *= r;
    }
}

pub const Rope = struct {
    cos: [64]f32,
    sin: [64]f32,
    const frequencies = blk: {
        @setEvalBranchQuota(50000);
        var f: [64]f64 = undefined;
        for (&f, 0..) |*x, j| x.* = std.math.pow(f64, 500000, -@as(f64, @floatFromInt(j)) / 64);
        break :blk f;
    };
    pub fn init(pos: usize) Rope {
        var r: Rope = undefined;
        for (frequencies, 0..) |freq, j| {
            const angle = freq * @as(f64, @floatFromInt(pos));
            r.cos[j] = @floatCast(@cos(angle));
            r.sin[j] = @floatCast(@sin(angle));
        }
        return r;
    }
    pub fn apply(r: *const Rope, x: *Head) void {
        for (0..64) |i| {
            const a = x[i];
            const b = x[i + 64];
            x[i] = a * r.cos[i] - b * r.sin[i];
            x[i + 64] = b * r.cos[i] + a * r.sin[i];
        }
    }
};

// Each query head has an independent online softmax in position order.
pub const Attention = Heads(32);

pub fn Heads(comptime heads: usize) type {
    return struct {
        const Q = [heads * L.d]f32;
        const scale = 1.0 / @sqrt(@as(f32, L.d));
        result: Q = @splat(0),
        high: [heads]f32 = @splat(-std.math.inf(f32)),
        mass: [heads]f32 = @splat(0),

        // Keep the same call boundary whether one or both KV layouts use add.
        pub noinline fn add(s: *@This(), q: *const Q, p: anytype) void {
            s.update(dotQ(q, p), &p.v);
        }

        inline fn products(q: *const Head, k: *const Head) Vec {
            var dot: Vec = @splat(0);
            inline for (0..8) |j| {
                dot = @mulAdd(Vec, q[j * 16 ..][0..16].*, k[j * 16 ..][0..16].*, dot);
            }
            return dot;
        }

        inline fn dotQ(q: *const Q, p: anytype) V {
            var scores: [heads]f32 = undefined;
            inline for (0..heads) |h| {
                const a = h * L.d;
                const b = h / (q.len / p.k.len) * L.d;
                const dot = products(q[a..][0..L.d], p.k[b..][0..L.d]);
                scores[h] = @reduce(.Add, dot) * scale;
            }
            return scores;
        }

        const Four = @Vector(4, f32);
        // A lane per key lets the four sums advance in dotQ's order.
        fn dot4(q: *const Head, pairs: *const [4]Pair(L.d)) Four {
            var dots: [4]Vec = undefined;
            inline for (pairs, &dots) |*p, *d| d.* = products(q, &p.k);
            var sum: Four = @splat(0);
            inline for (0..16) |c| {
                sum += @as(Four, .{ dots[0][c], dots[1][c], dots[2][c], dots[3][c] });
            }
            return sum * @as(Four, @splat(scale));
        }

        fn dot4Q(q: *const Q, pairs: *const [4]Pair(L.d)) [4]V {
            var scores: [4]V = undefined;
            // Keep one head live at a time when Vec spans several registers.
            const mode = if (q4.width < @sizeOf(Vec)) .never_inline else .always_inline;
            inline for (0..heads) |h| {
                const dots = @call(mode, dot4, .{ q[h * L.d ..][0..L.d], pairs });
                inline for (&scores, 0..) |*score, i| score.*[h] = dots[i];
            }
            return scores;
        }

        const V = @Vector(heads, f32);
        const Transpose = [L.d]V;
        fn across(s: *@This(), qt: *const Transpose, p: *const Pair(L.d)) void {
            s.update(dotT(qt, p), &p.v);
        }

        inline fn dotT(qt: *const Transpose, p: *const Pair(L.d)) V {
            var sums: [16]V = @splat(@splat(0));
            for (0..8) |g| {
                inline for (0..16) |c| {
                    const d = g * 16 + c;
                    sums[c] = @mulAdd(V, qt[d], @splat(p.k[d]), sums[c]);
                }
            }
            var sum: V = @splat(0);
            inline for (sums) |partial| sum += partial;
            return sum * @as(V, @splat(scale));
        }

        // Reuse each transposed query load for all four keys. Two lanes
        // at a time bound the number of live accumulators.
        fn dot4T(q: *const Transpose, pairs: *const [4]Pair(L.d)) [4]V {
            const lanes = 2;
            var scores: [4]V = @splat(@splat(0));
            for (0..16 / lanes) |i| {
                var partial: [4][lanes]V = @splat(@splat(@splat(0)));
                for (0..8) |g| {
                    inline for (0..lanes) |c| {
                        const d = g * 16 + i * lanes + c;
                        inline for (&partial, pairs) |*dots, *p|
                            dots[c] = @mulAdd(V, q[d], @splat(p.k[d]), dots[c]);
                    }
                }
                inline for (&scores, partial) |*score, dots| {
                    inline for (dots) |dot| score.* += dot;
                }
            }
            inline for (&scores) |*score| score.* *= @as(V, @splat(scale));
            return scores;
        }

        // Softmax only needs nonpositive inputs. Clamp the tail (including
        // the initial -inf) to keep 2^n * exp(r) in the normal f32 range.
        inline fn expV(x: V) V {
            const U = @Vector(heads, u32);
            const c = @max(x, @as(V, @splat(-80)));
            // As in q4.rne, the bias rounds x / ln(2) to an integer n.
            // Its low bits also give us n for the exponent adjustment.
            const bias: V = @splat(0x1.8p23);
            const rounded = @mulAdd(V, c, @splat(std.math.log2e), bias);
            const r = @mulAdd(V, rounded - bias, @splat(-std.math.ln2), c);
            // Degree-6 Taylor series for exp(r) on [-ln(2)/2, ln(2)/2].
            var p: V = @splat(1.0 / 720.0);
            inline for (.{ 120.0, 24.0, 6.0, 2.0, 1.0, 1.0 }) |factorial| {
                p = @mulAdd(V, r, p, @splat(1.0 / factorial));
            }
            const bits: U = @bitCast(p);
            const n: U = @bitCast(rounded);
            return @bitCast(bits +% (n << @splat(23)));
        }

        inline fn update(s: *@This(), score: V, values: anytype) void {
            const high: V = s.high;
            if (@reduce(.Or, score > high)) {
                const next = @max(high, score);
                s.high = next;
                s.accumulate(values, expV(score - next), expV(high - next));
            } else {
                s.accumulate(values, expV(score - high), @splat(1));
            }
        }

        inline fn accumulate(s: *@This(), values: anytype, weight: V, corr: V) void {
            s.mass = s.mass * corr + weight;
            const per_kv = s.result.len / values.len;
            inline for (0..heads) |h| {
                const a = h * L.d;
                const b = h / per_kv * L.d;
                inline for (0..8) |j| {
                    const out = s.result[a + j * 16 ..][0..16];
                    const prev: Vec = out.*;
                    const v: Vec = values[b + j * 16 ..][0..16].*;
                    out.* = @mulAdd(Vec, @splat(weight[h]), v, prev * @as(Vec, @splat(corr[h])));
                }
            }
        }

        // With a stable maximum, keep each output vector in registers for
        // four successive FMAs. A new maximum needs the usual ordered rescaling.
        noinline fn add4(s: *@This(), comptime transpose: bool, q: anytype, pairs: *const [4]Pair(L.d)) void {
            const high: V = s.high;
            const scores = if (transpose) dot4T(q, pairs) else dot4Q(q, pairs);
            var peak = high;
            inline for (scores) |score| peak = @max(peak, score);
            if (@reduce(.Or, peak > high)) {
                for (pairs, scores) |*p, score| s.update(score, &p.v);
                return;
            }

            var weights: [4]V = undefined;
            inline for (scores, &weights) |score, *w| {
                w.* = expV(score - high);
                s.mass = @as(V, s.mass) + w.*;
            }
            inline for (0..heads) |h| {
                inline for (0..8) |j| {
                    const out = s.result[h * L.d + j * 16 ..][0..16];
                    var acc: Vec = out.*;
                    inline for (pairs, weights) |*p, w| {
                        acc = @mulAdd(Vec, @splat(w[h]), p.v[j * 16 ..][0..16].*, acc);
                    }
                    out.* = acc;
                }
            }
        }

        fn finish(s: *const @This(), q: *Q, gate: *const Q) void {
            const n = Pool.gate_lanes;
            for (0..q.len / n) |j| {
                const i = j * n;
                const val: @Vector(n, f32) = s.result[i..][0..n].*;
                const mass: @Vector(n, f32) = @splat(s.mass[i / L.d]);
                q[i..][0..n].* = val / mass / Pool.gateDenominator(gate[i..][0..n].*);
            }
        }
    };
}
pool: ?*Pool = null,
tree: ?Tree = null,
local: []Local,
global: []Global,
spill: ?Io.File = null,
scratch: []Global = &.{},
states: []Attention = &.{},
spill_read: usize = 0,
capacity: usize,
io: Io,

pub fn localBytes(cap: usize) usize {
    const slots: usize = @min(cap, L.window + 15);
    return 39 * slots * @sizeOf(Local);
}
pub fn globalBytes(cap: usize) usize {
    return 13 * cap * @sizeOf(Global);
}

pub fn init(a: std.mem.Allocator, io: Io, cap: usize, budget: usize) !Cache {
    const keep = @min(cap, budget / globalBytes(1));
    var cache: Cache = .{
        .io = io,
        .capacity = cap,
        .local = try a.alloc(Local, localBytes(cap) / @sizeOf(Local)),
        .global = try a.alloc(Global, 13 * keep),
    };
    if (keep < cap) {
        cache.scratch = try a.alloc(Global, 1024);
        cache.states = try a.alloc(Attention, @min(L.max_prefill, cap));
        var random: u64 = undefined;
        io.random(std.mem.asBytes(&random));
        var buf: [48]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, ".muze-kv-{x}", .{random});
        const f = try Io.Dir.cwd().createFile(io, path, .{
            .read = true,
            .exclusive = true,
            .permissions = if (@hasDecl(Io.File.Permissions, "fromMode")) .fromMode(0o600) else .default_file,
        });
        errdefer f.close(io);
        try Io.Dir.cwd().deleteFile(io, path);
        cache.spill = f;
    }
    return cache;
}
pub fn deinit(c: *Cache) void {
    if (c.spill) |file| file.close(c.io);
}

// Fall back to the ordinary chain before touching spilled KV.
pub fn isResident(c: *const Cache, end: usize) bool {
    return end <= c.global.len / 13;
}

pub fn move(c: *Cache, src: usize, dst: usize) void {
    std.debug.assert(dst < src and c.isResident(src + 1));
    const ring = c.local.len / 39;
    for (0..39) |l| c.local[l * ring + dst % ring] = c.local[l * ring + src % ring];
    const keep = c.global.len / 13;
    for (0..13) |l| c.global[l * keep + dst] = c.global[l * keep + src];
}

// A job owns a disjoint group of query heads. Decode each KV head once
// for up to four positions, preserving each query's original time order.
pub fn sweep(comptime heads: usize, comptime transpose: bool, pool: ?*Pool, comptime T: type, items: []const T, pos: usize, q: []Query, gate: []const Query, saved: []Heads(heads)) void {
    sweepRows(heads, transpose, pool, T, items, pos, q, gate, saved, null);
}

fn sweepRows(comptime heads: usize, comptime transpose: bool, pool: ?*Pool, comptime T: type, items: []const T, pos: usize, q: []Query, gate: []const Query, saved: []Heads(heads), tree: ?*const Tree) void {
    const groups = 32 / heads;
    const Span = struct {
        tree: ?*const Tree,
        kv: []const T,
        saved: []Heads(heads),

        fn run(j: *const Pool.Job, i: usize) void {
            const span: *const @This() = @ptrCast(@alignCast(j.data.ptr));
            const kv = span.kv;
            const n = heads * L.d;
            const tile = i / groups * 4;
            const size = @min(4, j.out.len / L.q - tile);
            const first = tile * L.q + (i % groups) * n;
            const base = (i % groups) / (groups / 2) * L.d;
            const start = j.block + tile;
            const rows = j.out.len / L.q;
            const first_all = if (span.tree != null) j.block + rows else start + 1;
            const oldest = if (T == Local) first_all -| L.window else 0;
            const end = if (span.tree != null) j.block else if (T == Local) start + size else @min(start + size, kv.len);
            var scratch: [4]Heads(heads) = undefined;
            const offset = tile * groups + (i % groups) * size;
            const state = if (span.saved.len == 0) scratch[0..size] else span.saved[offset..][0..size];
            if (span.saved.len == 0) @memset(state, .{});
            var qt: [4]Heads(heads).Transpose = undefined;
            if (transpose) for (qt[0..size], 0..) |*m, b| {
                for (0..L.d) |d| {
                    inline for (0..heads) |h| m[d][h] = j.out[first + b * L.q + h * L.d + d];
                }
            };
            // Only the first few local keys can expire on one path but not another.
            if (T == Local) if (span.tree) |paths| {
                for (j.block + 1 -| L.window..oldest) |t| {
                    var p: Pair(L.d) = undefined;
                    kv[t % kv.len].unpack(base, &p);
                    for (0..size) |b| {
                        if (t + L.window <= j.block + paths.depth(tile + b)) continue;
                        if (transpose) state[b].across(&qt[b], &p) else state[b].add(j.out[first + b * L.q ..][0..n], &p);
                    }
                }
            };
            var index: usize = if (T == Local) oldest % kv.len else oldest;
            // Only batch contiguous keys visible to every query in this tile.
            const shared_start = if (T == Local) start + size -| L.window else 0;
            const shared_end = @min(start + 1, end);
            var t: usize = oldest;
            while (t < end) {
                if (t >= shared_start and t + 4 <= shared_end and index + 4 <= kv.len) {
                    var pairs: [4]Pair(L.d) = undefined;
                    for (&pairs, 0..) |*p, k| kv[index + k].unpack(base, p);
                    for (state, 0..) |*a, b| {
                        const query = if (transpose) &qt[b] else j.out[first + b * L.q ..][0..n];
                        a.add4(transpose, query, &pairs);
                    }
                    t += 4;
                    index += 4;
                    if (T == Local and index == kv.len) index = 0;
                    continue;
                }

                var p: Pair(L.d) = undefined;
                kv[index].unpack(base, &p);
                index += 1;
                if (T == Local and index == kv.len) index = 0;
                const lo = t -| start;
                const hi = if (T == Local) @min(size, t + L.window - start) else size;
                for (lo..hi) |b| {
                    if (transpose) state[b].across(&qt[b], &p) else state[b].add(j.out[first + b * L.q ..][0..n], &p);
                }
                t += 1;
            }
            // The common history above needs no mask. Only fresh rows can be siblings.
            if (span.tree) |paths| {
                for (0..tile + size) |key| {
                    var p: Pair(L.d) = undefined;
                    kv[if (T == Local) (j.block + key) % kv.len else j.block + key].unpack(base, &p);
                    for (0..size) |b| {
                        if (!paths.sees(tile + b, key)) continue;
                        if (transpose) state[b].across(&qt[b], &p) else state[b].add(j.out[first + b * L.q ..][0..n], &p);
                    }
                }
            }
            if (j.vectors.len != 0) for (state, 0..) |*a, b| {
                const off = first + b * L.q;
                a.finish(j.out[off..][0..n], j.vectors[off..][0..n]);
            };
        }
    };
    const span = Span{ .kv = items, .saved = saved, .tree = tree };
    const job: Pool.Job = .{
        .data = std.mem.asBytes(&span),
        .block = pos,
        .vectors = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(gate)),
        .out = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(q)),
        .stride = L.q,
        .count = (q.len + 3) / 4 * groups,
        .kernel = Span.run,
    };
    if (pool != null and (pos + q.len) * q.len >= 32) return pool.?.run(job);
    for (0..job.count) |i| Span.run(&job, i);
}

fn prepare(query: ?*Query, k: *KV, rope: ?*const Rope) void {
    if (query) |q| for (0..32) |i| {
        const head = q[i * L.d ..][0..L.d];
        norm(head, null, 1e-5, 3.87);
        if (rope) |r| r.apply(head);
    };
    for (0..2) |i| {
        const head = k[i * L.d ..][0..L.d];
        norm(head, null, 1e-5, 1);
        if (rope) |r| r.apply(head);
    }
}

pub fn prepareBatch(c: *Cache, layer: usize, rope: []const Rope, q: []Query, k: []KV) void {
    const local = L.local(layer);
    const Batch = struct {
        q: []Query,
        k: []KV,
        rope: ?[]const Rope,

        fn run(b: @This(), i: usize) void {
            const skip = b.k.len - b.q.len;
            prepare(if (i < skip) null else &b.q[i - skip], &b.k[i], if (b.rope) |r| &r[i] else null);
        }
    };
    Pool.tokens(c.pool, k.len, Batch{ .q = q, .k = k, .rope = if (local) rope else null }, Batch.run);
}

pub fn applyBatch(c: *Cache, layer: usize, pos: usize, rope: []const Rope, q: []Query, k: []KV, v: []const KV, gate: []const Query) !void {
    // A shorter query slice covers the suffix of this final global batch.
    std.debug.assert(q.len == k.len or (layer + 1 == L.layers and c.tree == null and q.len < k.len));
    c.prepareBatch(layer, rope, q, k);
    if (q.len == 2) return c.attend(tune.pair, layer, pos, q, k, v, gate);
    if (q.len < tune.cutoff) return c.attend(tune.decode, layer, pos, q, k, v, gate);
    return c.attend(tune.prompt, layer, pos, q, k, v, gate);
}

pub fn useTeam(pool: ?*Pool, comptime phase: tune.Phase, local: bool, len: usize) usize {
    const p = pool orelse return 0;
    const previous = p.active + 1;
    if (@hasField(tune.Phase, "teams")) {
        const workers = phase.teams[if (local) @as(usize, 0) else if (len > L.window) @as(usize, 2) else 1];
        if (workers != 0 and workers <= p.running + 1) p.use(workers);
    }
    return previous;
}

fn attend(c: *Cache, comptime phase: tune.Phase, layer: usize, pos: usize, q: []Query, k: []const KV, v: []const KV, gate: []const Query) !void {
    const previous = useTeam(c.pool, phase, L.local(layer), pos + k.len);
    defer if (c.pool) |p| p.use(previous);
    if (L.local(layer)) return c.attendLocal(phase.heads, phase.transpose, layer, pos, q, k, v, gate);
    if (pos + k.len > L.window)
        return c.attendGlobal(phase.long, layer, pos, q, k, v, gate);
    return c.attendGlobal(phase.global, layer, pos, q, k, v, gate);
}

pub fn attendLocal(c: *Cache, comptime heads: usize, comptime transpose: bool, layer: usize, pos: usize, q: []Query, k: []const KV, v: []const KV, gate: []const Query) void {
    const size = c.local.len / 39;
    const ring = c.local[(layer - layer / 4) * size ..][0..size];
    var start: usize = 0;
    while (start < q.len) : (start += 16) {
        const end = @min(start + 16, q.len);
        for (k[start..end], v[start..end], pos + start..) |*key, *value, t| {
            const dst = &ring[t % size];
            for (key, value, &dst.k, &dst.v) |a, b, *x, *y| {
                x.* = bf(a);
                y.* = bf(b);
            }
        }
        sweepRows(heads, transpose, c.pool, Local, ring, pos + start, q[start..end], gate[start..end], &.{}, if (c.tree) |*t| t else null);
    }
}

pub fn attendGlobal(c: *Cache, comptime p: anytype, layer: usize, pos: usize, q: []Query, k: []const KV, v: []const KV, gate: []const Query) !void {
    const keep = c.global.len / 13;
    if (pos + k.len > keep) return c.spilled(p, layer, pos, q, k, v, gate);
    const memory = c.global[(layer / 4) * keep ..][0 .. pos + k.len];
    for (memory[pos..], k, v) |*dst, *key, *value| dst.* = Global.init(key, value);
    if (q.len == 0) return;
    sweepRows(p.heads, p.transpose, c.pool, Global, memory, memory.len - q.len, q, gate, &.{}, if (c.tree) |*t| t else null);
}

// Read the prefix once per block. All queries see the old history. Each
// new entry contributes only to its own query and the queries after it.
fn spilled(c: *Cache, comptime phase: anytype, layer: usize, pos: usize, q: []Query, k: []const KV, v: []const KV, gate: []const Query) !void {
    const keep = c.global.len / 13;
    const memory = c.global[(layer / 4) * keep ..][0..keep];
    const file = c.spill.?;
    const start = (layer / 4) * (c.capacity - keep) * @sizeOf(Global);
    // All groupings use exactly one full set of 32 heads per query.
    const states = std.mem.bytesAsSlice(Heads(phase.heads), std.mem.sliceAsBytes(c.states[0..q.len]));
    std.debug.assert(states.len == q.len * (32 / phase.heads));
    @memset(states, .{});
    const prefix = memory[0..@min(keep, pos)];
    if (q.len != 0 and prefix.len != 0) sweep(phase.heads, phase.transpose, c.pool, Global, prefix, prefix.len, q, &.{}, states);
    var off: usize = 0;
    const old = pos -| keep;
    while (q.len != 0 and off < old) {
        const chunk = c.scratch[0..@min(c.scratch.len, old - off)];
        try L.readAt(c.io, file, start + off * @sizeOf(Global), std.mem.sliceAsBytes(chunk));
        c.spill_read += chunk.len * @sizeOf(Global);
        sweep(phase.heads, phase.transpose, c.pool, Global, chunk, chunk.len, q, &.{}, states);
        off += chunk.len;
    }
    // Include all fresh keys in the same sweep before spilling any of them.
    const fresh = c.scratch[0..k.len];
    for (fresh, k, v) |*g, *key, *value| g.* = Global.init(key, value);
    if (q.len != 0) sweep(phase.heads, phase.transpose, c.pool, Global, fresh, k.len - q.len, q, gate, states);
    const resident = keep -| pos;
    if (resident != 0) @memcpy(memory[pos..], fresh[0..resident]);
    try file.writePositionalAll(c.io, std.mem.sliceAsBytes(fresh[resident..]), start + old * @sizeOf(Global));
}

pub fn apply(c: *Cache, layer: usize, pos: usize, rope: *const Rope, q: *Query, k: *KV, v: *const KV, gate: *const Query) !void {
    return c.applyBatch(layer, pos, @as(*const [1]Rope, rope), @as(*[1]Query, q), @as(*[1]KV, k), @as(*const [1]KV, v), @as(*const [1]Query, gate));
}

test "softmax weights match scalar exp over the clamped range" {
    for (0..4096) |i| {
        var x: [4]f32 = undefined;
        for (&x, 0..) |*v, j| v.* = -80 * @as(f32, @floatFromInt(i * 4 + j)) / 16383;
        const weights: [4]f32 = Heads(4).expV(x);
        for (x, weights) |v, w| try std.testing.expectApproxEqRel(@exp(@as(f64, v)), w, 1e-6);
    }
}

test "online softmax matches direct softmax when only some maxima change" {
    const scores = [_][4]f32{
        .{ 0, -2, 1, -3 },
        .{ 2, -2, 0, 4 },
        .{ 1, -3, -1, 0 },
    };
    var state: Heads(4) = .{};
    var sum: [4]f64 = @splat(0);
    var mass: [4]f64 = @splat(0);
    for (scores, 0..) |row, i| {
        const v: f32 = @floatFromInt(i + 1);
        state.update(row, &@as(Head, @splat(v)));
        for (row, 0..) |score, h| {
            const w = @exp(@as(f64, score));
            sum[h] += w * v;
            mass[h] += w;
        }
    }
    for (0..4) |h| {
        const got = state.result[h * L.d] / state.mass[h];
        try std.testing.expectApproxEqRel(sum[h] / mass[h], got, 1e-6);
    }
}

test "four-key scores match each single key in both query layouts" {
    var prng = std.Random.DefaultPrng.init(1234);
    const rand = prng.random();
    inline for (.{ 2, 4, 8 }) |heads| {
        const H = Heads(heads);
        var q: H.Q = undefined;
        var qt: H.Transpose = undefined;
        var pairs: [4]Pair(L.d) = undefined;
        for (0..32) |_| {
            for (&q) |*x| x.* = rand.float(f32) * 2 - 1;
            for (&qt, 0..) |*row, d| {
                inline for (0..heads) |h| row.*[h] = q[h * L.d + d];
            }
            for (&pairs) |*p| {
                for (&p.k) |*x| x.* = rand.float(f32) * 2 - 1;
            }
            const a = H.dot4Q(&q, &pairs);
            const b = H.dot4T(&qt, &pairs);
            for (&pairs, a, b) |*p, x, y| {
                try std.testing.expectEqual(H.dotQ(&q, p), x);
                try std.testing.expectEqual(H.dotT(&qt, p), y);
            }
        }
    }
}

test "four keys preserve ordered updates with changing and stable maxima" {
    var q: [4 * L.d]f32 = @splat(0);
    for (0..4) |h| q[h * L.d + h] = 1;
    var pairs: [4]Pair(L.d) = undefined;
    for (&pairs, 0..) |*p, i| {
        p.k = @splat(-1);
        p.k[i] = @floatFromInt(i + 1);
        for (&p.v, 0..) |*v, j| v.* = @as(f32, @floatFromInt(i * L.d + j)) - 231;
    }
    var single: Heads(4) = .{};
    var grouped: Heads(4) = .{};
    // Each head sets a record on its own key, then ties it on the second pass.
    for (0..2) |_| {
        for (&pairs) |*p| single.add(&q, p);
        grouped.add4(false, &q, &pairs);
        try std.testing.expectEqualDeep(single, grouped);
    }
}

test "fractional KV groups, constant inputs and GQA" {
    try std.testing.expectEqual(320, @sizeOf(Global));
    var q: Query = @splat(1);
    var k: KV = @splat(0);
    var v: KV = @splat(-2);
    @memset(v[L.d..], 4);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var c = try init(arena.allocator(), std.testing.io, 1, globalBytes(1));
    defer c.deinit();
    try c.apply(3, 0, &Rope.init(0), &q, &k, &v, &@as(Query, @splat(0)));
    try std.testing.expectApproxEqAbs(@as(f32, -1), q[2047], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2), q[2048], 0.001);
}

test "global spill and memory yield identical attention, including replay" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var memory = try init(a, std.testing.io, 5, globalBytes(5));
    defer memory.deinit();
    var mixed = try init(a, std.testing.io, 5, globalBytes(2));
    defer mixed.deinit();
    for ([_]usize{ 0, 1, 2, 3, 2, 3, 4 }, 0..) |pos, i| {
        var q: Query = @splat(1);
        q[0] = 0;
        var copy = q;
        var k: KV = @splat(-1);
        k[0] = @floatFromInt(i);
        var other = k;
        const v: KV = @splat(@floatFromInt(i));
        const g: Query = @splat(0.25);
        const r = Rope.init(pos);
        try memory.apply(51, pos, &r, &q, &k, &v, &g);
        try mixed.apply(51, pos, &r, &copy, &other, &v, &g);
        try std.testing.expectEqualSlices(f32, &q, &copy);
    }
}

test "rejected 16-token draft preserves the sliding window at ring wrap" {
    const cap = L.window + 16;
    try std.testing.expectEqual(39 * 2063 * 1024, localBytes(cap));
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var c = try init(arena.allocator(), std.testing.io, cap, globalBytes(cap));
    defer c.deinit();
    @memset(c.local[0 .. c.local.len / 39], std.mem.zeroes(Local));
    c.local[15].v[0] = bf(4096);
    var q: Query = @splat(0);
    var k: KV = @splat(0);
    const v: KV = @splat(0);
    const gate: Query = @splat(0);
    for ([_]usize{ L.window + 15, L.window + 1 }) |pos| {
        q = @splat(0);
        try c.apply(0, pos, &Rope.init(pos), &q, &k, &v, &gate);
    }
    try std.testing.expectEqual(@as(f32, 1), q[0]);
}

test "parallel heads match serial KV through ring wrap and at the global cutoff" {
    const cap = L.window + 16;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var c = try init(arena.allocator(), std.testing.io, cap, globalBytes(128));
    defer c.deinit();
    const keys: KV = blk: {
        var x: KV = undefined;
        for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
        break :blk x;
    };
    for (c.local[0 .. c.local.len / 39], 0..) |*p, t| for (&p.k, &p.v, 0..) |*x, *y, j| {
        x.* = bf(keys[(j + t) % L.kv]);
        y.* = bf(keys[(j + t * 3) % L.kv]);
    };
    for (c.global[0..128], 0..) |*g, i| {
        g.* = Global.init(&keys, &keys);
        g.v[i % 8].data[0] = @intCast(i);
    }
    const cores: [5]u16 = @splat(65535);
    for ([_]usize{ 2, 5 }) |workers| {
        var pool: Pool = .{ .io = std.testing.io };
        // A saved plan can request a smaller team during either sweep.
        try pool.startTeams(cores[0..workers], &.{ 2, 3, 4 });
        defer pool.stop();
        for ([_]usize{ 0, 0, 3, 3 }, [_]usize{ cap - 1, L.window + 1, 127, 128 }) |layer, pos| {
            const rope = Rope.init(pos);
            const gate: Query = @splat(0.5);
            var expected: Query = undefined;
            for (&expected, 0..) |*z, i| z.* = keys[i % L.kv];
            var got = expected;
            var a = keys;
            var b = keys;
            c.pool = null;
            try c.apply(layer, pos, &rope, &expected, &a, &keys, &gate);
            c.pool = &pool;
            try c.apply(layer, pos, &rope, &got, &b, &keys, &gate);
            try std.testing.expectEqualSlices(f32, &expected, &got);
        }
        c.pool = null;
    }
}

test "one spill scan per batch preserves causality and overwrites rejected suffixes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var whole = try init(a, std.testing.io, 16, globalBytes(16));
    defer whole.deinit();
    var part = try init(a, std.testing.io, 16, globalBytes(2));
    defer part.deinit();
    part.scratch = part.scratch[0..4];
    const q = try a.alloc(Query, 4);
    const gates = try a.alloc(Query, 4);
    const expected = try a.alloc(Query, 4);
    var ropes: [4]Rope = undefined;
    var keys: [4]KV = undefined;
    var values: [4]KV = undefined;
    for ([_]usize{ 0, 4, 8, 6, 10 }, 0..) |pos, step| {
        for (0..4) |i| {
            ropes[i] = Rope.init(pos + i);
            q[i] = @splat(1);
            gates[i] = @splat(0.25);
            keys[i] = @splat(1);
            keys[i][0] = @floatFromInt(i);
            values[i] = @splat(@floatFromInt(4 * step + i));
            var key = keys[i];
            expected[i] = q[i];
            try whole.apply(3, pos + i, &ropes[i], &expected[i], &key, &values[i], &gates[i]);
        }
        const before = part.spill_read;
        try part.applyBatch(3, pos, &ropes, q, &keys, &values, gates);
        try std.testing.expectEqual((pos -| 2) * @sizeOf(Global), part.spill_read - before);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(q));
    }
}

test "both SIMD directions and a partial query tile match ordered single-query attention" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(37);
    const rand = prng.random();
    var items: [73]Global = undefined;
    for (&items) |*item| {
        var k: KV = undefined;
        var v: KV = undefined;
        for (&k, &v) |*x, *y| {
            x.* = rand.float(f32) * 2 - 1;
            y.* = rand.float(f32) * 2 - 1;
        }
        item.* = Global.init(&k, &v);
    }
    const input = try a.alloc(Query, 9);
    defer a.free(input);
    const want = try a.alloc(Query, 9);
    defer a.free(want);
    const got = try a.alloc(Query, 9);
    defer a.free(got);
    for (input, want, 0..) |*x, *out, i| {
        for (x) |*v| v.* = rand.float(f32) * 2 - 1;
        var state: Attention = .{};
        for (items[0 .. 65 + i]) |*p| {
            var pair: Pair(L.kv) = undefined;
            p.unpack(0, &pair);
            state.add(x, &pair);
        }
        state.finish(out, x);
    }
    var pool: Pool = .{ .io = std.testing.io };
    try pool.start(&.{ 65535, 65535 });
    defer pool.stop();
    inline for (.{ 2, 4, 8 }) |heads| inline for (.{ false, true }) |transpose| {
        @memcpy(got, input);
        sweep(heads, transpose, &pool, Global, &items, 64, got, input, &.{});
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        const states = try a.alloc(Heads(heads), got.len * (32 / heads));
        defer a.free(states);
        @memset(states, .{});
        @memcpy(got, input);
        sweep(heads, transpose, &pool, Global, items[0..64], 64, got, &.{}, states);
        sweep(heads, transpose, &pool, Global, items[64..], 0, got, input, states);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}

test "global attention at 32K preserves ordered results through a chunk boundary" {
    const a = std.testing.allocator;
    const items = try a.alloc(Global, 32768);
    defer a.free(items);
    var gen = std.Random.DefaultPrng.init(123);
    const rand = gen.random();
    var q: [2]Query = undefined;
    for (&q) |*row| for (row) |*x| {
        x.* = rand.float(f32) - 0.5;
    };
    var k: KV = undefined;
    var v: KV = undefined;
    for (&k, &v) |*x, *y| {
        x.* = rand.float(f32) - 0.5;
        y.* = rand.float(f32) - 0.5;
    }
    @memset(items, Global.init(&k, &v));
    for (items) |*item| {
        item.k[2].data[0] = rand.int(u8);
        item.v[5].data[7] = rand.int(u8);
    }
    const gate = q;
    var want = q;
    sweep(4, false, null, Global, items, items.len - 2, &want, &gate, &.{});
    var states: [2 * 16]Heads(2) = @splat(.{});
    sweep(2, true, null, Global, items[0..L.window], L.window, &q, &.{}, &states);
    sweep(2, true, null, Global, items[L.window..], items.len - L.window - 2, &q, &gate, &states);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&q));
}

test "staging sixteen local positions preserves the entire first window and the next tile" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cap = L.window + 17;
    var c = try init(a, std.testing.io, cap, globalBytes(cap));
    defer c.deinit();
    @memset(c.local[0 .. c.local.len / 39], std.mem.zeroes(Local));
    c.local[1].v[0] = bf(4096);
    const q = try a.alloc(Query, 17);
    const gates = try a.alloc(Query, 17);
    @memset(q, @splat(0));
    @memset(gates, @splat(0));
    var k: [17]KV = @splat(@splat(0));
    var v: [17]KV = @splat(@splat(0));
    var r: [17]Rope = undefined;
    for (&r, 0..) |*rope, i| rope.* = Rope.init(L.window + i);
    v[15][0] = 8192;
    try c.applyBatch(0, L.window, &r, q, &k, &v, gates);
    for (q, 0..) |*row, i| try std.testing.expectEqual(@as(f32, if (i == 0) 1 else if (i >= 15) 2 else 0), row[0]);
}

test "tree attention matches each standalone path across the sliding window" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var gen = std.Random.DefaultPrng.init(37);
    const random = gen.random();
    const parents = [_]usize{ 0, 0, 0, 1, 2, 0, 4, 6, 2, 1, 9, 10, 5, 12, 8, 7 };
    var tree: Tree = .{};
    for (1..parents.len) |i| {
        tree.paths[i] = tree.paths[parents[i]] | (@as(u16, 1) << @intCast(i));
    }
    const input = try a.alloc(Query, parents.len);
    const gate = try a.alloc(Query, parents.len);
    const expected = try a.alloc(Query, parents.len);
    const got = try a.alloc(Query, parents.len);
    for (input, gate) |*q, *g| for (q, g) |*x, *y| {
        x.* = random.float(f32) - 0.5;
        y.* = random.float(f32) - 0.5;
    };
    inline for (.{ Local, Global }) |T| {
        const capacity = L.window + 32;
        const slots = if (T == Local) L.window + 15 else capacity;
        const cache = try a.alloc(T, slots);
        for (cache) |*p| {
            var k: KV = undefined;
            var v: KV = undefined;
            for (&k, &v) |*x, *y| {
                x.* = random.float(f32) - 0.5;
                y.* = random.float(f32) - 0.5;
            }
            if (T == Global) {
                p.* = Global.init(&k, &v);
            } else for (&p.k, &p.v, k, v) |*x, *y, kj, vj| {
                x.* = bf(kj);
                y.* = bf(vj);
            }
        }
        // A group of four must never cross from shared keys into sibling rows.
        // Build each reference path one key at a time without the batched sweep.
        for ([_]usize{ 0, 3, 4, 5, L.window - 2, L.window + 13, L.window + 16 }) |pos| {
            for (0..parents.len) |row| {
                var buf: [parents.len]usize = undefined;
                var at = buf.len;
                var p = row;
                while (true) : (p = parents[p]) {
                    at -= 1;
                    buf[at] = p;
                    if (p == 0) break;
                }
                const path = buf[at..];
                var state: Attention = .{};
                const first = if (T == Local) pos + path.len -| L.window else 0;
                for (first..pos + path.len) |i| {
                    const key = if (i < pos) i else pos + path[i - pos];
                    const item = &cache[key % slots];
                    var pair: Pair(L.kv) = undefined;
                    if (T == Global) {
                        item.unpack(0, &pair);
                    } else for (&pair.k, &pair.v, item.k, item.v) |*k, *v, x, y| {
                        k.* = fromBf(x);
                        v.* = fromBf(y);
                    }
                    state.add(&input[row], &pair);
                }
                state.finish(&expected[row], &gate[row]);
            }
            inline for (.{ true, false }) |transpose| {
                for ([_]usize{ 3, 5, 8, 12, 16 }) |n| {
                    @memcpy(got, input);
                    sweepRows(4, transpose, null, T, cache, pos, got[0..n], gate[0..n], &.{}, &tree);
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[0..n]), std.mem.sliceAsBytes(got[0..n]));
                }
            }
        }
    }
}

test "final queries see every prompt KV without rereading the fresh spill" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const len = 23;
    const layer = L.layers - 1;
    const expected = try a.alloc(Query, len);
    const gates = try a.alloc(Query, len);
    const q = try a.alloc(Query, len);
    var ropes: [len]Rope = undefined;
    var keys: [len]KV = undefined;
    var values: [len]KV = undefined;
    var gen = std.Random.DefaultPrng.init(52);
    for (0..len) |i| {
        ropes[i] = Rope.init(i);
        for (&q[i]) |*x| x.* = gen.random().float(f32) - 0.5;
        gates[i] = @splat(0.25);
        for (&keys[i], &values[i]) |*k, *v| {
            k.* = gen.random().float(f32) - 0.5;
            v.* = gen.random().float(f32);
        }
    }
    var whole = try init(a, std.testing.io, len, globalBytes(len));
    defer whole.deinit();
    var k = keys;
    @memcpy(expected, q);
    try whole.applyBatch(layer, 0, &ropes, expected, &k, &values, gates);
    const actual = try a.alloc(Query, len);
    for ([_]usize{ 0, 3, 12, 16, 20, len }) |keep| {
        var c = try init(a, std.testing.io, len, globalBytes(keep));
        defer c.deinit();
        k = keys;
        @memcpy(actual, q);
        for ([_]usize{ 0, 6 }) |i| {
            try c.applyBatch(layer, i, ropes[i..][0..6], actual[0..0], k[i..][0..6], values[i..][0..6], gates[0..0]);
        }
        try std.testing.expectEqual(0, c.spill_read);
        try c.applyBatch(layer, 12, ropes[12..20], actual[18..20], k[12..20], values[12..20], gates[18..20]);
        try std.testing.expectEqual((12 -| keep) * @sizeOf(Global), c.spill_read);
        try c.applyBatch(layer, 20, ropes[20..], actual[20..], k[20..], values[20..], gates[20..]);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[18..]), std.mem.sliceAsBytes(actual[18..]));
        var saved: [len]Global = undefined;
        @memcpy(saved[0..keep], c.global[layer / 4 * keep ..]);
        if (c.spill) |file| try L.readAt(c.io, file, layer / 4 * (len - keep) * @sizeOf(Global), std.mem.sliceAsBytes(saved[keep..]));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(whole.global[layer / 4 * len ..]), std.mem.asBytes(&saved));
    }
}
