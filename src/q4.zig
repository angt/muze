// Fractional Q4, group 256. The two nibbles address columns j and j+128.
// This keeps both activation loads contiguous even without a byte shuffle.
const std = @import("std");
const cpu = @import("builtin").cpu;

pub const Param = extern struct { scale: f16, offset: f16 };
pub const Code = [128]u8;
pub const max_k = 19968;
pub const min_prefill = 32;
const Vec = @Vector(16, f32);
pub const Input = struct {
    q: [max_k]i8 align(64),
    sums: [max_k / 256]f32,
    scale: f32,

    pub fn quantize(self: *Input, x: []const f32) void {
        std.debug.assert(x.len % 256 == 0 and x.len <= max_k);
        var peak: Vec = @splat(0);
        for (0..x.len / 16) |i| {
            const v: Vec = x[i * 16 ..][0..16].*;
            peak = @max(peak, @abs(v));
        }
        self.fromPeak(x, @reduce(.Max, peak));
    }

    pub fn fromPeak(self: *Input, x: []const f32, peak: f32) void {
        const I = @Vector(16, i32);
        self.scale = half(@max(0x1p-24, peak / 127));
        const scale: Vec = @splat(self.scale);
        // All codes are small enough to round in the same FP32 binade.
        // The low mantissa bits then give the signed, ties-to-even result.
        const bias: Vec = @splat(0x1.8p23);
        for (0..x.len / 256) |g| {
            var sum: I = @splat(0);
            for (0..16) |j| {
                const i = g * 256 + j * 16;
                const v: Vec = x[i..][0..16].*;
                const rounded = @as(I, @bitCast(v / scale + bias)) - @as(I, @bitCast(bias));
                const code = @max(@as(I, @splat(-127)), @min(@as(I, @splat(127)), rounded));
                self.q[i..][0..16].* = @as(@Vector(16, i8), @intCast(code));
                sum += code;
            }
            self.sums[g] = @floatFromInt(@reduce(.Add, sum));
        }
    }
};

pub fn half(x: f32) f32 {
    return @as(f16, @floatCast(x));
}

// The round-to-nearest-even addition is exact for our small bounded codes.
pub fn rne(x: f32) f32 {
    @setFloatMode(.strict);
    const bias = std.math.copysign(@as(f32, 0x1.8p23), x);
    return (x + bias) - bias;
}

pub fn pack(src: *const Code) Code {
    var dst: Code = undefined;
    for (0..64) |j| {
        const a = src[j];
        const b = src[j + 64];
        dst[2 * j] = (a & 15) | (b << 4);
        dst[2 * j + 1] = (a >> 4) | (b & 0xf0);
    }
    return dst;
}

// The offline benchmark and build-time search use the same signed Q4 groups.
pub fn synthetic(random: std.Random, data: []align(2) u8, k: usize, rows: ?usize) void {
    const param: Param = .{ .scale = 0.00390625, .offset = -7.5 };
    if (rows == null) {
        for (std.mem.bytesAsSlice(Stripe, data)) |*g| {
            random.bytes(std.mem.asBytes(&g.codes));
            g.scale = @splat(param.scale);
            g.offset = @splat(param.offset);
        }
    } else {
        const codes = rows.? * (k / 256) * 128;
        const step = codes / 128 * 132;
        var off: usize = 0;
        while (off < data.len) : (off += step) {
            const tile = data[off..][0..step];
            random.bytes(tile[0..codes]);
            @memset(std.mem.bytesAsSlice(Param, @as([]align(2) u8, @alignCast(tile[codes..]))), param);
        }
    }
}

pub fn unpack(dst: *[256]f32, codes: *const Code, p: Param) void {
    for (codes, 0..) |v, j| {
        dst[j] = (@as(f32, @floatFromInt(v & 15)) + p.offset) * p.scale;
        dst[j + 128] = (@as(f32, @floatFromInt(v >> 4)) + p.offset) * p.scale;
    }
}

pub const i8mm = cpu.arch == .aarch64 and cpu.has(.aarch64, .i8mm);
pub const wide = cpu.arch == .x86_64 and cpu.has(.x86, .avx512vnni) and cpu.has(.x86, .avx512bw);
const vnni256 = cpu.arch == .x86_64 and (cpu.has(.x86, .avxvnni) or (wide and cpu.has(.x86, .avx512vl)));
const avx2 = cpu.arch == .x86_64 and cpu.has(.x86, .avx2);
pub const width = if (wide) 64 else if (avx2) 32 else 16;

// A 32-byte job can use either AVX2 or VNNI on the same host.
pub const Dot = enum(u8) {
    simd,
    sdot,
    avx2,
    vnni256,
    vnni512,
    _,

    pub fn available(d: Dot) bool {
        return switch (d) {
            .simd => true,
            .sdot => cpu.arch == .aarch64 and cpu.has(.aarch64, .dotprod),
            .avx2 => avx2,
            .vnni256 => vnni256,
            .vnni512 => wide,
            _ => false,
        };
    }

    pub fn bytes(d: Dot) usize {
        return switch (d) {
            .simd, .sdot => 16,
            .avx2, .vnni256 => 32,
            .vnni512 => 64,
            _ => unreachable,
        };
    }

    pub fn native(n: usize) Dot {
        return switch (n) {
            16 => if (Dot.sdot.available()) .sdot else .simd,
            32 => if (vnni256) .vnni256 else .avx2,
            64 => .vnni512,
            else => unreachable,
        };
    }

    pub fn supports(d: Dot, mode: Mode) bool {
        if (!d.available()) return false;
        if (mode.mmla()) return i8mm and d == .sdot;
        // A 512-bit dot already covers all 16 rows in tile5 and tile6.
        if (mode.fullStripe() and d == .vnni512) return false;
        if (mode.exactBatch() != null) return !mode.interleaved() or d == .sdot;
        // SDOT half8 is a verification override, never a phase default.
        if (mode == .half8) return d == .vnni256 or d == .sdot;
        if (!mode.supports(d.bytes())) return false;
        if (mode == .masked) return d == .vnni256 or d == .vnni512;
        if (mode == .mm4 or mode.mm8Tokens() != 0) return d == native(16);
        return true;
    }
};

// Fixed-width dot products for Zig's LLVM backend. These names are compiler
// intrinsics. No external object or runtime implementation is involved.
extern fn @"llvm.aarch64.neon.smmla.v4i32.v16i8"(@Vector(4, i32), @Vector(16, i8), @Vector(16, i8)) @Vector(4, i32);
extern fn @"llvm.aarch64.neon.sdot.v4i32.v16i8"(@Vector(4, i32), @Vector(16, i8), @Vector(16, i8)) @Vector(4, i32);

// Win64 passes wide vectors by pointer. LLVM intrinsics take them by value.
const x86_cc: std.lang.CallingConvention = if (std.lang.CallingConvention.c == .x86_64_win)
    .{ .x86_64_vectorcall = .{} }
else
    .c;
extern fn @"llvm.x86.avx512.vpdpbusd.256"(@Vector(8, i32), @Vector(32, u8), @Vector(32, i8)) callconv(x86_cc) @Vector(8, i32);
extern fn @"llvm.x86.avx512.vpdpbusd.512"(@Vector(16, i32), @Vector(64, u8), @Vector(64, i8)) callconv(x86_cc) @Vector(16, i32);
extern fn @"llvm.x86.avx2.pmadd.ub.sw"(@Vector(32, u8), @Vector(32, i8)) callconv(x86_cc) @Vector(16, i16);
extern fn @"llvm.x86.avx2.pmadd.wd"(@Vector(16, i16), @Vector(16, i16)) callconv(x86_cc) @Vector(8, i32);

inline fn madd(comptime path: Dot, comptime n: usize, acc: @Vector(n / 4, i32), a: @Vector(n, u8), b: @Vector(n, i8)) @Vector(n / 4, i32) {
    if (path == .vnni512) return @"llvm.x86.avx512.vpdpbusd.512"(acc, a, b);
    if (path == .vnni256) return @"llvm.x86.avx512.vpdpbusd.256"(acc, a, b);
    if (path == .sdot)
        return @"llvm.aarch64.neon.sdot.v4i32.v16i8"(acc, @bitCast(a), b);
    if (path == .avx2) {
        const pairs = @"llvm.x86.avx2.pmadd.ub.sw"(a, b);
        return acc + @"llvm.x86.avx2.pmadd.wd"(pairs, @splat(1));
    }
    const prod = @as(@Vector(n, i16), a) * @as(@Vector(n, i16), b);
    const pairs: @Vector(n / 2, i32) = @bitCast(prod);
    const partial = (pairs >> @splat(16)) + ((pairs << @splat(16)) >> @splat(16));
    const halves = std.simd.deinterlace(2, partial);
    return acc + halves[0] + halves[1];
}

pub inline fn dot(comptime path: Dot, code: *const Code, x: *const [256]i8) i32 {
    const n = comptime path.bytes();
    const V = @Vector(n / 4, i32);
    var lo: V = @splat(0);
    var hi: V = @splat(0);
    inline for (0..128 / n) |j| {
        const i = j * n;
        const w: @Vector(n, u8) = code[i..][0..n].*;
        lo = madd(path, n, lo, w & @as(@Vector(n, u8), @splat(15)), x[i..][0..n].*);
        hi = madd(path, n, hi, w >> @splat(4), x[i + 128 ..][0..n].*);
    }
    return @reduce(.Add, lo + hi);
}

// Distances in whole 2,112-byte Q2 groups. Zero disables prefetch.
pub const distances = [_]u8{ 0, 1, 2, 4, 8 };

pub const Mode = enum(u8) {
    planar,
    stripe2,
    stripe4,
    half4,
    stripe8,
    mm4,
    masked,
    ahead,
    mm8,
    mm8_16,
    mm8_32,
    mm8_128,
    half8,
    tile5,
    tile6,
    tile7,
    zip5,
    zip6,
    zip7,
    lane4,
    lane5,
    lane6,
    lane7,
    lane8,
    mmla4,
    mmla5,
    mmla6,
    mmla7,
    mmla8,
    full5,
    full6,
    tile8,
    _,

    // Verification only. Consume the entire batch in one stripe pass.
    pub fn exactBatch(mode: Mode) ?usize {
        return switch (mode) {
            .lane4, .mmla4 => 4,
            .tile5, .full5, .zip5, .lane5, .mmla5 => 5,
            .tile6, .full6, .zip6, .lane6, .mmla6 => 6,
            .tile7, .zip7, .lane7, .mmla7 => 7,
            .lane8, .mmla8, .tile8 => 8,
            else => null,
        };
    }

    pub fn fullStripe(mode: Mode) bool {
        return mode == .full5 or mode == .full6;
    }

    pub fn mmla(mode: Mode) bool {
        return switch (mode) {
            .mmla4, .mmla5, .mmla6, .mmla7, .mmla8 => true,
            else => false,
        };
    }

    // Number of consecutive Q2 words sharing one packed activation pair.
    pub fn words(mode: Mode) usize {
        if (mode.mmla()) return 2;
        return switch (mode) {
            .lane4, .lane5, .lane6, .lane7, .lane8 => 2,
            .zip5, .zip6, .zip7 => 4,
            // SDOT needs 20 or 24 accumulators for a full stripe. At six
            // tokens, pack two per vector to leave room for the weights.
            .full5 => if (Dot.sdot.available()) 2 else 0,
            .full6 => if (Dot.sdot.available()) 1 else 0,
            else => 0,
        };
    }

    pub fn interleaved(mode: Mode) bool {
        return mode.words() != 0;
    }

    // Tokens sharing an unpacked weight tile. Keep the original mm8 name
    // for the 64-token block so existing tuning files still work.
    pub fn mm8Tokens(mode: Mode) usize {
        return switch (mode) {
            .mm8_16 => 16,
            .mm8_32 => 32,
            .mm8 => 64,
            .mm8_128 => 128,
            else => 0,
        };
    }

    pub fn prefetches(mode: Mode) []const u8 {
        return switch (mode) {
            .ahead => distances[1..],
            .masked => &distances,
            else => distances[0..1],
        };
    }

    pub fn supports(mode: Mode, n: usize) bool {
        return switch (mode) {
            .planar, .stripe2, .stripe4, .ahead => true,
            .half4 => n < 64,
            .half8 => n == 32 and vnni256,
            .stripe8 => n == 64,
            .mm4 => i8mm and n == 16,
            .masked => (n == 32 and vnni256) or (n == 64 and wide),
            else => mode.mm8Tokens() != 0 and i8mm and n == 16,
        };
    }
};

// Q2. A group covers 16 output rows. Each word of four codes multiplies
// the same four activations, leaving one exact integer dot per SIMD lane.
pub const Stripe = extern struct {
    codes: [32][64]u8,
    scale: [16]f16,
    offset: [16]f16,

    pub fn put(s: *Stripe, lane: usize, code: *const Code, p: Param) void {
        for (&s.codes, 0..) |*word, j| word[lane * 4 ..][0..4].* = code[j * 4 ..][0..4].*;
        s.scale[lane] = p.scale;
        s.offset[lane] = p.offset;
    }

    pub fn get(s: *const Stripe, lane: usize, code: *Code, p: *Param) void {
        for (&s.codes, 0..) |*word, j| code[j * 4 ..][0..4].* = word[lane * 4 ..][0..4].*;
        p.* = .{ .scale = s.scale[lane], .offset = s.offset[lane] };
    }

    // Zip Q2 words into the two 8-byte rows that SMMLA expects. Keep
    // the same pack as SDOT and restore row order before correction.
    fn smallMM(comptime batch: usize, comptime mode: Mode, groups: []const Stripe, x: []const Input, codes: Codes(mode), out: []f32, stride: usize) void {
        const pairs = (batch + 1) / 2;
        const I = @Vector(4, i32);
        const V = @Vector(4, f32);
        const W = @Vector(4, u32);
        const B = @Vector(16, u8);
        for (0..2) |part| {
            const start = part * 8;
            var sums: [batch][2]V = @splat(@splat(@splat(0)));
            for (groups, 0..) |*group, g| {
                var acc: [pairs][4]I = @splat(@splat(@splat(0)));
                for (0..16) |i| {
                    inline for (0..2) |z| {
                        const off = start * 4 + z * 16;
                        const a: W = @bitCast(@as(B, group.codes[2 * i][off..][0..16].*));
                        const b: W = @bitCast(@as(B, group.codes[2 * i + 1][off..][0..16].*));
                        inline for (0..2) |j| {
                            const w: B = @bitCast(@shuffle(u32, a, b, if (j == 0) [_]i32{ 0, -1, 1, -2 } else [_]i32{ 2, -3, 3, -4 }));
                            inline for (0..pairs) |p| {
                                const dotp = &acc[p][2 * z + j];
                                inline for (0..2) |high| {
                                    const q = if (comptime mode.mmla())
                                        codes[((g * 16 + i) * pairs + p) * 32 + high * 16 ..][0..16].*
                                    else blk: {
                                        const k = g * 256 + high * 128 + i * 8;
                                        break :blk x[2 * p].q[k..][0..8].* ++ x[2 * p + 1].q[k..][0..8].*;
                                    };
                                    const v = if (high == 0) w & @as(B, @splat(15)) else w >> @splat(4);
                                    dotp.* = @"llvm.aarch64.neon.smmla.v4i32.v16i8"(dotp.*, q, @bitCast(v));
                                }
                            }
                        }
                    }
                }
                inline for (0..2) |z| {
                    const scale: V = @floatCast(@as(@Vector(4, f16), group.scale[start + z * 4 ..][0..4].*));
                    const offset: V = @floatCast(@as(@Vector(4, f16), group.offset[start + z * 4 ..][0..4].*));
                    inline for (0..batch) |b| {
                        const pair = &acc[b / 2];
                        const s = @shuffle(i32, pair[2 * z], pair[2 * z + 1], if (b % 2 == 0) [_]i32{ 0, 1, -1, -2 } else [_]i32{ 2, 3, -3, -4 });
                        const corrected = @mulAdd(V, offset, @splat(x[b].sums[g]), @floatFromInt(s));
                        sums[b][z] = @mulAdd(V, corrected, scale, sums[b][z]);
                    }
                }
            }
            inline for (0..batch) |b| {
                inline for (0..2) |z| out[b * stride + start + z * 4 ..][0..4].* = sums[b][z] * @as(V, @splat(x[b].scale));
            }
        }
    }

    // SMMLA consumes two contiguous rows of eight bytes per operand.
    // Keep eight rows in four pairs, in the order used by the inner loop.
    const Tile = [32][4]@Vector(16, i8);
    const F4 = @Vector(4, f32);
    const Panel8 = [4][4]F4;

    fn activations(tile: *Tile, x: []const Input, g: usize) void {
        inline for (0..4) |p| {
            for (0..16) |i| {
                const k = g * 256 + i * 16;
                const a: @Vector(2, u64) = @bitCast(@as(@Vector(16, i8), x[2 * p].q[k..][0..16].*));
                const b: @Vector(2, u64) = @bitCast(@as(@Vector(16, i8), x[2 * p + 1].q[k..][0..16].*));
                tile[2 * i][p] = @bitCast(@shuffle(u64, a, b, [_]i32{ 0, -1 }));
                tile[2 * i + 1][p] = @bitCast(@shuffle(u64, a, b, [_]i32{ 1, -2 }));
            }
        }
    }

    fn weights(group: *const Stripe, tile: *Tile, side: usize) void {
        const B = @Vector(16, u8);
        for (0..16) |i| {
            inline for (0..2) |z| {
                const off = side * 32 + z * 16;
                const a: @Vector(4, u32) = @bitCast(@as(B, group.codes[2 * i][off..][0..16].*));
                const b: @Vector(4, u32) = @bitCast(@as(B, group.codes[2 * i + 1][off..][0..16].*));
                inline for (0..2) |p| {
                    const w: B = @bitCast(@shuffle(u32, a, b, if (p == 0) [_]i32{ 0, -1, 1, -2 } else [_]i32{ 2, -3, 3, -4 }));
                    tile[i][2 * z + p] = @bitCast(w & @as(B, @splat(15)));
                    tile[i + 16][2 * z + p] = @bitCast(w >> @splat(4));
                }
            }
        }
    }

    fn dup(x: *const [4]f16, comptime lane: usize) F4 {
        const v: F4 = @floatCast(@as(@Vector(4, f16), x.*));
        return @shuffle(f32, v, undefined, [_]i32{ lane, lane + 1, lane, lane + 1 });
    }

    // Keep each 2x2 result in SMMLA order until the last group. Duplicate
    // the two row parameters and token sums to match those four lanes.
    fn mul8(x: *const Tile, w: *const Tile, group: *const Stripe, side: usize, sums: *const [8]f32, y: *Panel8) void {
        const I = @Vector(4, i32);
        var acc: [4][4]I = @splat(@splat(@splat(0)));
        for (x, w) |a, b| {
            inline for (0..4) |r| {
                inline for (0..4) |c| acc[r][c] = @"llvm.aarch64.neon.smmla.v4i32.v16i8"(acc[r][c], a[r], b[c]);
            }
        }
        inline for (0..4) |c| {
            const col = side * 8 + c / 2 * 4;
            const scale = dup(group.scale[col..][0..4], c % 2 * 2);
            const offset = dup(group.offset[col..][0..4], c % 2 * 2);
            inline for (0..4) |r| {
                const sum: F4 = .{ sums[2 * r], sums[2 * r], sums[2 * r + 1], sums[2 * r + 1] };
                const val = @mulAdd(F4, offset, sum, @floatFromInt(acc[r][c]));
                y[r][c] = @mulAdd(F4, val, scale, y[r][c]);
            }
        }
    }

    // A job covers at most 128 rows. Only the selected token block and
    // its partial sums occupy worker-local scratch.
    pub noinline fn mm8(comptime k: usize, comptime tokens: usize, groups: []const Stripe, inputs: []const Input, out: []f32, stride: usize) usize {
        const count = k / 256;
        const halves = groups.len / count * 2;
        var tiles: [tokens / 8]Tile = undefined;
        var partial: [128 / 8 * tiles.len]Panel8 = undefined;
        std.debug.assert(halves <= 128 / 8);
        var sums: [tiles.len][8]f32 = undefined;
        var b: usize = 0;
        while (b + 16 <= inputs.len) {
            const batch = tiles[0..@min(tiles.len, (inputs.len - b) / 8)];
            @memset(partial[0 .. batch.len * halves], @splat(@splat(@splat(0))));
            for (0..count) |g| {
                for (batch, 0..) |*tile, i| {
                    const x = inputs[b + 8 * i ..][0..8];
                    activations(tile, x, g);
                    for (&sums[i], x) |*s, *t| s.* = t.sums[g];
                }
                for (0..halves) |side| {
                    const group = &groups[side / 2 * count + g];
                    var w: Tile = undefined;
                    group.weights(&w, side % 2);
                    for (batch, 0..) |*tile, i| {
                        mul8(tile, &w, group, side % 2, &sums[i], &partial[side * batch.len + i]);
                    }
                }
            }
            for (0..halves) |side| {
                for (0..batch.len) |i| {
                    const block = &partial[side * batch.len + i];
                    inline for (0..8) |j| {
                        const t = b + 8 * i + j;
                        inline for (0..2) |z| {
                            const a = block[j / 2][2 * z];
                            const c = block[j / 2][2 * z + 1];
                            const d = @shuffle(f32, a, c, if (j % 2 == 0) [_]i32{ 0, 1, -1, -2 } else [_]i32{ 2, 3, -3, -4 });
                            out[t * stride + side * 8 + z * 4 ..][0..4].* = d * @as(F4, @splat(inputs[t].scale));
                        }
                    }
                }
            }
            b += batch.len * 8;
        }
        return b;
    }

    inline fn broadcast(comptime n: usize, x: *const [16]i8, comptime lane: usize) @Vector(n, i8) {
        const I = @Vector(n / 4, i32);
        const words: @Vector(4, i32) = @bitCast(@as(@Vector(16, i8), x.*));
        return @bitCast(@as(I, @splat(words[lane])));
    }

    fn Codes(comptime mode: Mode) type {
        return if (mode.interleaved()) [*]const i8 else void;
    }

    pub fn mul(groups: []const Stripe, comptime path: Dot, comptime batch: usize, comptime mode: Mode, comptime ahead: usize, x: []const Input, codes: Codes(mode), out: []f32, stride: usize) void {
        @setEvalBranchQuota(8192);
        if (comptime mode.mmla() or (mode == .mm4 and batch == 4) or (mode.mm8Tokens() != 0 and batch >= 4))
            return smallMM(batch, mode, groups, x, codes, out, stride);
        const half_tile = comptime mode == .half4 or mode == .half8 or
            (mode.exactBatch() != null and batch > 4 and path.bytes() < 64 and !mode.fullStripe());
        const rows = if (half_tile and batch >= 4) 8 else 16;
        inline for (0..16 / rows) |part| panel(groups, path, batch, rows, part * rows, mode, ahead, x, codes, out, stride);
    }

    inline fn panel(groups: []const Stripe, comptime path: Dot, comptime batch: usize, comptime rows: usize, comptime start: usize, comptime mode: Mode, comptime ahead: usize, x: []const Input, interleaved: Codes(mode), out: []f32, stride: usize) void {
        const n = comptime path.bytes();
        const blocks = rows * 4 / n;
        const lanes = n / 4;
        const I = @Vector(lanes, i32);
        const V = @Vector(lanes, f32);
        const W = @Vector(n, u8);
        const narrow = path == .avx2;
        // Unroll pairs to overlap independent sums without expanding the four-token kernel.
        const unroll = if (narrow and batch == 2) 8 else 1;
        const chains = if (narrow or batch * blocks > 4) 1 else if (batch * blocks == 1) 4 else 2;
        // VNNI accepts unsigned bytes. Leave high nibbles scaled by 16
        // until the final integer reduction. AVX2 pairs would saturate.
        const masked = mode == .masked and batch == 1 and !narrow;
        var sums: [batch][blocks]V = @splat(@splat(@splat(0)));
        for (groups, 0..) |*group, g| {
            var a: [batch][blocks][chains]I = @splat(@splat(@splat(@splat(0))));
            for (0..8 / unroll) |part| inline for (0..unroll) |index| {
                const i = part * unroll + index;
                // Four words contribute at most 16 * 15 * 128 = 30720 per i16 lane.
                var pairs: [batch][blocks]@Vector(16, i16) = @splat(@splat(@splat(0)));
                if (ahead != 0 and batch <= 2 and g + ahead < groups.len) {
                    const step = if (cpu.arch == .aarch64 and @import("builtin").os.tag == .macos) 2 else 1;
                    inline for (0..4 / step) |j| @prefetch(&groups[g + ahead].codes[4 * i + j * step], .{});
                }
                // Lanes 0,1 hold two low-nibble inputs, lanes 2,3 the high
                // ones. Pair adjacent words of one token or two tokens of one word.
                const words = comptime mode.words();
                if (words == 1 or words == 2) {
                    const tokens = 2 / words;
                    inline for (0..4) |j| {
                        const base = (g * 32 + i * 4 + j) / words * (batch / tokens);
                        inline for (0..blocks) |z| {
                            const w: W = group.codes[4 * i + j][start * 4 + z * n ..][0..n].*;
                            inline for (0..2) |high| {
                                const v = if (high == 1) w >> @splat(4) else w & @as(W, @splat(15));
                                inline for (0..batch) |b| {
                                    const q = interleaved[(base + b / tokens) * 16 ..][0..16];
                                    const lane = j % words + b % tokens;
                                    const acc = &a[b][z][0];
                                    acc.* = madd(path, n, acc.*, v, broadcast(n, q, lane + high * 2));
                                }
                            }
                        }
                    }
                    continue;
                }
                // Eight tokens by eight rows use 16 accumulators. Consume one
                // nibble at a time so only eight activation vectors stay live.
                if (path == .sdot and batch == 8) {
                    inline for (.{ 1, 0 }) |high| inline for (0..4) |j| {
                        inline for (0..blocks) |z| {
                            const w: W = group.codes[4 * i + j][start * 4 + z * n ..][0..n].*;
                            const codes = if (high == 1) w >> @splat(4) else w & @as(W, @splat(15));
                            inline for (0..batch) |b| {
                                const q = x[b].q[g * 256 + i * 16 + high * 128 ..];
                                const acc = &a[b][z][0];
                                acc.* = madd(path, n, acc.*, codes, broadcast(n, q[0..16], j));
                            }
                        }
                    };
                    continue;
                }
                inline for (0..4) |j| {
                    inline for (0..blocks) |z| {
                        const w: W = group.codes[4 * i + j][start * 4 + z * n ..][0..n].*;
                        const lo = w & @as(W, @splat(15));
                        const hi = if (masked) w & @as(W, @splat(0xf0)) else w >> @splat(4);
                        inline for (0..batch) |b| {
                            const zip = comptime mode.interleaved();
                            const q = if (zip) interleaved[((g * 8 + i) * batch + b) * 32 ..] else x[b].q[g * 256 + i * 16 ..].ptr;
                            const qlo = broadcast(n, q[0..16], j);
                            const qhi = broadcast(n, if (zip) q[16..32] else q[128..144], j);
                            if (narrow) {
                                pairs[b][z] += @"llvm.x86.avx2.pmadd.ub.sw"(lo, qlo);
                                pairs[b][z] += @"llvm.x86.avx2.pmadd.ub.sw"(hi, qhi);
                                continue;
                            }
                            const l = &a[b][z][2 * j % chains];
                            const h = &a[b][z][(2 * j + 1) % chains];
                            l.* = madd(path, n, l.*, lo, qlo);
                            h.* = madd(path, n, h.*, hi, qhi);
                        }
                    }
                }
                if (narrow) inline for (0..batch) |b| inline for (0..blocks) |z| {
                    a[b][z][0] += @"llvm.x86.avx2.pmadd.wd"(pairs[b][z], @splat(1));
                };
            };
            inline for (0..blocks) |z| {
                const scale: V = @floatCast(@as(@Vector(lanes, f16), group.scale[start + z * lanes ..][0..lanes].*));
                const offset: V = @floatCast(@as(@Vector(lanes, f16), group.offset[start + z * lanes ..][0..lanes].*));
                inline for (0..batch) |b| {
                    var s = a[b][z][0];
                    if (masked) {
                        var hi = a[b][z][1];
                        if (chains == 4) {
                            s += a[b][z][2];
                            hi += a[b][z][3];
                        }
                        s += hi >> @splat(4);
                    } else {
                        inline for (1..chains) |j| s += a[b][z][j];
                    }
                    const corrected = @mulAdd(V, offset, @splat(x[b].sums[g]), @floatFromInt(s));
                    sums[b][z] = @mulAdd(V, corrected, scale, sums[b][z]);
                }
            }
        }
        inline for (0..batch) |b| {
            inline for (0..blocks) |z| out[b * stride + start + z * lanes ..][0..lanes].* = sums[b][z] * @as(V, @splat(x[b].scale));
        }
    }
};

// The file tile holds a code plane followed by its per-group FP16 pairs.
// A job may cover part of a tile or several tiles after retuning the host.
pub fn Panel(comptime k: usize) type {
    return struct {
        codes: []const [k / 256]Code,
        params: []const [k / 256]Param,

        pub fn view(data: []const u8, rows: usize, first: usize, end: usize) @This() {
            const base = first & ~(rows - 1);
            const bytes = data[base * (k / 256 * 132) ..][0 .. rows * (k / 256 * 132)];
            const split = rows * (k / 256 * 128);
            const codes = std.mem.bytesAsSlice([k / 256]Code, bytes[0..split]);
            const params = std.mem.bytesAsSlice([k / 256]Param, @as([]align(2) const u8, @alignCast(bytes[split..])));
            const a = first - base;
            const b = @min(rows, end - base);
            return .{ .codes = codes[a..b], .params = params[a..b] };
        }

        pub fn mul(t: @This(), comptime path: Dot, comptime batch: usize, x: []const Input, out: []f32, stride: usize) void {
            for (t.codes, t.params, 0..) |*codes, *params, i| {
                var sums: [batch]f32 = @splat(0);
                for (codes, params, 0..) |*code, p, g| {
                    inline for (0..batch) |b| {
                        const d: f32 = @floatFromInt(dot(path, code, x[b].q[g * 256 ..][0..256]));
                        sums[b] = @mulAdd(f32, @mulAdd(f32, p.offset, x[b].sums[g], d), p.scale, sums[b]);
                    }
                }
                inline for (0..batch) |b| out[b * stride + i] = sums[b] * x[b].scale;
            }
        }
    };
}

test "packed codes and every compiled integer dot agree with scalar Q4" {
    var src: Code = undefined;
    var x: [256]i8 = undefined;
    var expected: i32 = 0;
    for (&src, 0..) |*b, i| b.* = @truncate(i * 37 + 45);
    for (&x, 0..) |*v, i| {
        v.* = @intCast(@as(i32, @intCast(i % 255)) - 127);
        const q = if (i % 2 == 0) src[i / 2] & 15 else src[i / 2] >> 4;
        expected += @as(i32, v.*) * q;
    }
    const codes = pack(&src);
    inline for (std.enums.values(Dot)) |path| if (comptime path.available()) try std.testing.expectEqual(expected, dot(path, &codes, &x));
    var f: [256]f32 = undefined;
    unpack(&f, &codes, .{ .offset = -7.25, .scale = 0.25 });
    for (f, 0..) |v, i| {
        const q = if (i % 2 == 0) src[i / 2] & 15 else src[i / 2] >> 4;
        try std.testing.expectEqual((@as(f32, @floatFromInt(q)) - 7.25) * 0.25, v);
    }
}

test "striped Q4 preserves every token at signed byte limits" {
    const group: Stripe = .{ .codes = @splat(@splat(0xff)), .scale = @splat(1), .offset = @splat(0) };
    const values = [_]i8{ -128, 127, -127, 1 };
    var x: [values.len]Input = undefined;
    for (&x, values) |*in, v| {
        @memset(in.q[0..256], v);
        in.sums[0] = @floatFromInt(256 * @as(i32, v));
        in.scale = 1;
    }
    inline for (1..x.len + 1) |batch| {
        inline for (std.enums.values(Dot)) |path| {
            if (comptime !path.available()) continue;
            var out: [batch * 16]f32 = @splat(0);
            Stripe.mul(&.{group}, path, batch, .stripe4, 0, x[0..batch], {}, &out, 16);
            for (x[0..batch], 0..) |*in, b| {
                for (out[b * 16 ..][0..16]) |v| try std.testing.expectEqual(15 * in.sums[0], v);
            }
        }
    }
}

test "RTNE ties and zero activations" {
    try std.testing.expectEqual(@as(f32, 2), rne(2.5));
    try std.testing.expectEqual(@as(f32, -4), rne(-3.5));
    var x: Input = undefined;
    x.quantize(&@as([256]f32, @splat(0)));
    try std.testing.expectEqual(@as(f32, 0x1p-24), x.scale);
    try std.testing.expectEqual(@as(f32, 0), x.sums[0]);
}

test "group correction, scale and four-position reuse match independent decode" {
    const T = extern struct { codes: [8][2]Code, params: [8][2]Param };
    var tile: T = undefined;
    var x: [4]Input = undefined;
    var batch: [32]f32 = undefined;
    for (&x, 0..) |*in, i| {
        var row: [512]f32 = undefined;
        for (&row, 0..) |*v, j| v.* = @as(f32, @floatFromInt((i + 1) * (j % 37))) - 17.5;
        in.quantize(&row);
    }
    for (&tile.codes, &tile.params, 0..) |*codes, *params, i| {
        codes[0] = @splat(@intCast(0x20 + i));
        codes[1] = @splat(@intCast(0xf0 + i));
        params.* = .{ .{ .scale = 0.25, .offset = -1.5 }, .{ .scale = 0.125, .offset = -6.25 } };
    }
    const panel = Panel(512).view(std.mem.asBytes(&tile), 8, 0, 8);
    panel.mul(comptime Dot.native(width), 4, &x, &batch, 8);
    for (&x, 0..) |*in, b| {
        var single: [8]f32 = undefined;
        panel.mul(comptime Dot.native(width), 1, in[0..1], &single, 8);
        try std.testing.expectEqualSlices(f32, &single, batch[b * 8 ..][0..8]);
        for (single, 0..) |v, i| {
            var sum: f32 = 0;
            for (0..512) |j| {
                const code = tile.codes[i][j / 256][j % 128];
                const w: f32 = @floatFromInt(if (j % 256 < 128) code & 15 else code >> 4);
                const p = tile.params[i][j / 256];
                sum += (w + p.offset) * p.scale * @as(f32, @floatFromInt(in.q[j]));
            }
            try std.testing.expectEqual(sum * in.scale, v);
        }
    }
}

test "SIMD quantization matches scalar ties, small scales and group sums" {
    var x: [512]f32 = undefined;
    var a: Input = undefined;
    for ([_]f32{ 1, 0x1p-24, 0.001, 12.625 }) |scale| {
        for (&x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 254)) - 126.5) * scale;
        x[0] = 127 * scale;
        a.quantize(&x);
        try std.testing.expectEqual(half(scale), a.scale);
        var sums: [2]i32 = @splat(0);
        for (x, 0..) |v, i| {
            const expected: i8 = @intFromFloat(@max(-127, @min(127, rne(v / a.scale))));
            try std.testing.expectEqual(expected, a.q[i]);
            sums[i / 256] += expected;
        }
        for (sums, 0..) |sum, i| try std.testing.expectEqual(@as(f32, @floatFromInt(sum)), a.sums[i]);
    }
}
