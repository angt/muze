// One Muse transformer block. Storage and kernel selection belong to the
// caller. The dependencies, residuals and quantization points are fixed.
const std = @import("std");
const L = @import("layout.zig");
const Cache = @import("attention.zig");
const Pool = @import("pool.zig");
const q4 = @import("q4.zig");
const Block = @This();

pub const State = [L.h]f32;
pub const Ffn = [L.f]f32;
const Norms = [4]State;

x: []State,
temp: []State,
q: []Cache.Query,
k: []Cache.KV,
v: []Cache.KV,
gate: []Cache.Query,
swish: []Ffn,
up: []Ffn,
rope: []Cache.Rope,
inputs: []q4.Input,
norms: *Norms,

pub fn init(a: std.mem.Allocator, n: usize) !Block {
    return .{
        .x = try a.alloc(State, n),
        .temp = try a.alloc(State, n),
        .q = try a.alloc(Cache.Query, n),
        .gate = try a.alloc(Cache.Query, n),
        .k = try a.alloc(Cache.KV, n),
        .v = try a.alloc(Cache.KV, n),
        .up = try a.alloc(Ffn, n),
        .swish = try a.alloc(Ffn, n),
        .rope = try a.alloc(Cache.Rope, n),
        .inputs = try a.alloc(q4.Input, n),
        .norms = try a.create(Norms),
    };
}

pub fn flat(x: anytype) []f32 {
    return std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(x));
}

fn pre(e: *Block, b: usize, idx: usize) void {
    const V = @Vector(16, f32);
    const r: V = @splat(Cache.factor(&e.x[b], 1e-5, 1));
    var peak: V = @splat(0);
    for (0..L.h / 16) |i| {
        const j = i * 16;
        const x: V = e.x[b][j..][0..16].*;
        const w: V = e.norms[idx][j..][0..16].*;
        const v = x * r * w;
        e.temp[b][j..][0..16].* = v;
        peak = @max(peak, @abs(v));
    }
    e.inputs[b].fromPeak(&e.temp[b], @reduce(.Max, peak));
}

fn post(e: *Block, b: usize, idx: usize) void {
    const r = Cache.factor(&e.temp[b], 1e-8, 1);
    for (&e.x[b], &e.temp[b], &e.norms[idx]) |*x, y, w| x.* += y * r * w;
}

fn beforeAttention(e: *Block, b: usize) void {
    e.pre(b, 0);
}

fn afterAttention(e: *Block, b: usize) void {
    e.inputs[b].quantize(&e.q[b]);
}

fn beforeFfn(e: *Block, b: usize) void {
    e.post(b, 1);
    e.pre(b, 2);
}

fn afterGate(e: *Block, b: usize) void {
    e.inputs[b].quantize(&e.swish[b]);
}

fn afterFfn(e: *Block, b: usize) void {
    e.post(b, 3);
}

pub fn run(b: *Block, pool: *Pool, model: anytype, l: usize, batch: usize, outputs: usize) !void {
    var n = batch;
    Pool.tokens(pool, n, b, beforeAttention);
    try model.project(.qkv, l, n);
    try model.attend(l, n);

    // Every KV is now saved. Only the requested suffix needs logits.
    if (l + 1 == L.layers and outputs < n) {
        if (outputs == 0) return;
        @memmove(b.x[0..outputs], b.x[n - outputs .. n]);
        @memmove(b.q[0..outputs], b.q[n - outputs .. n]);
        n = outputs;
        model.use(n);
    }
    Pool.tokens(pool, n, b, afterAttention);
    try model.project(.out, l, n);
    Pool.tokens(pool, n, b, beforeFfn);
    try model.project(.ffn, l, n);
    Pool.tokens(pool, n, b, afterGate);
    try model.project(.down, l, n);
    Pool.tokens(pool, n, b, afterFfn);
}

pub fn finish(b: *Block, outputs: usize) void {
    for (b.x[0..outputs], 0..) |*x, i| {
        Cache.norm(x, &b.norms[0], 1e-5, 1);
        b.inputs[i].quantize(x);
    }
}

test "last layer saves every key before narrowing the residual and query" {
    const Probe = struct {
        block: *Block,
        count: usize = 0,

        fn use(p: *@This(), n: usize) void {
            p.count = n;
        }

        fn attend(p: *@This(), _: usize, n: usize) !void {
            try std.testing.expectEqual(3, n);
            for (p.block.q[0..n], 0..) |*q, i| q.* = @splat(@floatFromInt(i));
        }

        fn project(p: *@This(), comptime stage: @import("schedule.zig").Stage, _: usize, n: usize) !void {
            if (stage == .qkv) return;
            try std.testing.expectEqual(p.count, n);
            try std.testing.expectEqual(2, n);
            if (stage == .ffn) @memset(flat(p.block.swish), 0) else @memset(flat(p.block.temp), 0);
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var b = try init(arena.allocator(), 3);
    b.norms.* = @splat(@splat(1));
    for (b.x, 0..) |*x, i| x.* = @splat(@floatFromInt(i));
    var pool: Pool = .{ .io = std.testing.io };
    var p = Probe{ .block = &b };
    try b.run(&pool, &p, L.layers - 1, 3, 0);
    try std.testing.expectEqual(0, p.count);
    try b.run(&pool, &p, L.layers - 1, 3, 2);
    try std.testing.expectEqual(2, p.count);
    for (0..2) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)), b.x[i][0]);
        try std.testing.expectEqual(b.x[i][0], b.q[i][0]);
    }
}
