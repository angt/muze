// Safetensors shard order is BF16 norms, F16 metadata, U8 payloads.
// Retain only pending FP16 arrays. Layers 22 and 42 cross file boundaries.
const std = @import("std");
const Io = std.Io;
const L = @import("layout.zig");
const q4 = @import("q4.zig");
const Pack = @This();
const Str = []const u8;
const Field = struct {
    id: usize,
    kind: enum { norm, scale, offset, codes },
    norm: usize = 0,
    start: usize = 0,
    fn before(_: void, a: Field, b: Field) bool {
        return a.start < b.start;
    }
    fn len(f: Field) usize {
        const s = L.parts[f.id];
        return switch (f.kind) {
            .norm => L.h * 2,
            .scale, .offset => s.n * s.k / 128,
            .codes => s.n * s.k / 2,
        };
    }
};
const Meta = struct { scale: []f16 = &.{}, offset: []f16 = &.{} };
const max_tile = L.rows * L.f / 256 * 132;
io: Io,
file: Io.File,
a: std.mem.Allocator,
missing: std.StringHashMapUnmanaged(Field) = .empty,
meta: [L.parts.len]Meta = @splat(.{}),
input: []align(64) u8,
output: []align(64) u8,
writer: Io.Writer,
fields: [1463]Field = undefined,
left: []Field = &.{},
header_len: usize = 0,
state: enum { prefix, header, body } = .prefix,
pending: []u8 = &.{},
progress: usize = 0,
failure: ?anyerror = null,

pub fn init(a: std.mem.Allocator, io: Io, file: Io.File) !Pack {
    var p: Pack = .{
        .io = io,
        .file = file,
        .a = a,
        .input = try a.alignedAlloc(u8, .@"64", @max(256 * 1024, max_tile)),
        .output = try a.alignedAlloc(u8, .@"64", max_tile),
        .writer = .{ .buffer = &.{}, .vtable = &.{ .drain = drain } },
    };
    try p.matrix(0, L.text ++ "embed_tokens");
    for (0..L.layers) |l| {
        const id = L.base(l);
        const prefix = try std.fmt.allocPrint(a, L.text ++ "layers.{d}.", .{l});
        for (L.normalizers, 0..) |name, i| try p.missing.put(a, try std.fmt.allocPrint(a, "{s}{s}.weight", .{ prefix, name }), .{ .id = id, .kind = .norm, .norm = i });
        for (L.names, 1..) |name, i| try p.matrix(id + i, try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, name }));
    }
    try p.missing.put(a, L.text ++ "norm.weight", .{ .id = L.last, .kind = .norm });
    try p.matrix(L.last + 1, "lm_head");
    return p;
}

pub fn deinit(p: *Pack) void {
    for (&p.meta) |*m| release(m);
}

fn release(m: *Meta) void {
    std.heap.page_allocator.free(m.scale);
    std.heap.page_allocator.free(m.offset);
    m.* = .{};
}

fn matrix(p: *Pack, id: usize, name: Str) !void {
    inline for (.{ "packed", "scale", "offset" }, .{ .codes, .scale, .offset }) |suffix, kind| {
        try p.missing.put(p.a, try std.fmt.allocPrint(p.a, "{s}.weight_" ++ suffix, .{name}), .{ .kind = kind, .id = id });
    }
}

pub fn begin(p: *Pack) *Io.Writer {
    p.state = .prefix;
    p.pending = p.input[0..8];
    return &p.writer;
}

pub fn end(p: *Pack) !void {
    if (p.failure) |err| return err;
    if (p.state != .body or p.left.len != 0 or p.pending.len != 0) return error.TruncatedShard;
}

pub fn finish(p: *Pack, rev: Str, tokenizer_len: usize) !void {
    if (p.missing.count() != 0 or rev.len != 40 or tokenizer_len == 0 or tokenizer_len > L.max_tokenizer) return error.IncompleteCheckpoint;
    const h: L.Header = .{ .revision = rev[0..40].*, .tokenizer_len = tokenizer_len };
    if (try p.file.length(p.io) != L.tok_start + tokenizer_len) return error.InvalidTokenizer;
    try p.file.writePositionalAll(p.io, std.mem.asBytes(&h), 0);
    try p.file.sync(p.io);
}

fn parse(p: *Pack, json: Str) !void {
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const obj = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
    if (obj != .object) return error.MalformedHeader;
    var it = obj.object.iterator();
    var n: usize = 0;
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        var field = (p.missing.fetchRemove(entry.key_ptr.*) orelse return error.UnexpectedTensor).value;
        const desc = try std.json.parseFromValueLeaky(struct { dtype: Str, shape: []const usize, data_offsets: [2]usize }, a, entry.value_ptr.*, .{});
        const s = L.parts[field.id];
        const dtype: Str = switch (field.kind) {
            .norm => "BF16",
            .codes => "U8",
            else => "F16",
        };
        const shape: []const usize = switch (field.kind) {
            .norm => &.{L.h},
            .codes => &.{ s.n, s.k / 2 },
            else => &.{ s.n, s.k / 256 },
        };
        if (!std.mem.eql(u8, dtype, desc.dtype) or !std.mem.eql(usize, shape, desc.shape) or desc.data_offsets[1] -| desc.data_offsets[0] != field.len()) return error.UnexpectedShape;
        field.start = desc.data_offsets[0];
        p.fields[n] = field;
        n += 1;
    }
    p.left = p.fields[0..n];
    std.mem.sort(Field, p.left, {}, Field.before);
    var at: usize = 0;
    for (p.left) |field| {
        if (field.start != at) return error.BadOffsets;
        at += field.len();
    }
}

fn next(p: *Pack) !void {
    if (p.left.len == 0) return;
    const f = p.left[0];
    const m = &p.meta[f.id];
    const s = L.parts[f.id];
    p.pending = switch (f.kind) {
        .norm => p.input[0..f.len()],
        .scale, .offset => blk: {
            const data = try std.heap.page_allocator.alloc(f16, f.len() / 2);
            if (f.kind == .scale) m.scale = data else m.offset = data;
            break :blk std.mem.sliceAsBytes(data);
        },
        .codes => blk: {
            if (m.scale.len == 0 or m.offset.len == 0) return error.MissingQuantization;
            break :blk p.input[0 .. L.tileRows(s.n, L.rows) * s.k / 2];
        },
    };
}

fn advance(p: *Pack) !void {
    switch (p.state) {
        .prefix => {
            const len = std.mem.readInt(u64, p.input[0..8], .little);
            if (len == 0 or len > 256 * 1024) return error.BadHeaderSize;
            p.header_len = len;
            p.state = .header;
            p.pending = p.input[0..len];
            return;
        },
        .header => {
            try p.parse(p.input[0..p.header_len]);
            p.state = .body;
        },
        .body => {
            const f = p.left[0];
            const s = L.parts[f.id];
            // The local pack is native-endian. Safetensors metadata is LE.
            if (@import("builtin").cpu.arch.endian() == .big and f.kind != .codes) {
                const bytes = switch (f.kind) {
                    .norm => p.input[0..f.len()],
                    .scale => std.mem.sliceAsBytes(p.meta[f.id].scale),
                    .offset => std.mem.sliceAsBytes(p.meta[f.id].offset),
                    .codes => unreachable,
                };
                for (std.mem.bytesAsSlice(u16, bytes)) |*v| v.* = @byteSwap(v.*);
            }
            switch (f.kind) {
                .norm => try p.file.writePositionalAll(p.io, p.input[0..f.len()], s.start + f.norm * L.h * 2),
                .scale, .offset => {},
                .codes => {
                    const m = &p.meta[f.id];
                    const g = L.tileRows(s.n, L.rows) * s.k / 256;
                    const j = p.progress;
                    const src = std.mem.bytesAsSlice(q4.Code, p.input[0 .. g * 128]);
                    const dst = std.mem.bytesAsSlice(q4.Code, p.output[0 .. g * 128]);
                    const params = std.mem.bytesAsSlice(q4.Param, p.output[g * 128 ..][0 .. g * 4]);
                    for (src, dst, params, m.scale[j..][0..g], m.offset[j..][0..g]) |*from, *to, *pair, scale, offset| {
                        to.* = q4.pack(from);
                        pair.* = .{ .scale = scale, .offset = offset };
                    }
                    const striped = L.striped and s.kind != .embed;
                    if (striped) transpose(true, p.output[0 .. g * 132], p.input[0 .. g * 132], s.k, L.tileRows(s.n, L.rows));
                    const bytes = if (striped) p.input else p.output;
                    try p.file.writePositionalAll(p.io, bytes[0 .. g * 132], s.start + j * 132);
                    p.progress += g;
                    if (p.progress != m.scale.len) return p.next();
                    p.progress = 0;
                    release(m);
                },
            }
            p.left = p.left[1..];
        },
    }
    try p.next();
}

fn feed(p: *Pack, bytes: Str) !void {
    var remaining = bytes;
    while (remaining.len > 0) {
        if (p.pending.len == 0) return error.TrailingBytes;
        const n = @min(remaining.len, p.pending.len);
        @memcpy(p.pending[0..n], remaining[0..n]);
        p.pending = p.pending[n..];
        remaining = remaining[n..];
        if (p.pending.len == 0) {
            try p.advance();
        }
    }
}

fn drain(w: *Io.Writer, data: []const Str, splat: usize) Io.Writer.Error!usize {
    const p: *Pack = @fieldParentPtr("writer", w);
    for (data, 0..) |bytes, i| {
        const copies = if (i + 1 == data.len) splat else 1;
        for (0..copies) |_| p.feed(bytes) catch |err| {
            p.failure = err;
            return error.WriteFailed;
        };
    }
    return Io.Writer.countSplat(data, splat);
}

test "fragmented header and norm, duplicate key and incomplete checkpoint" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "test", .{ .read = true });
    defer f.close(io);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try init(arena.allocator(), io, f);
    defer p.deinit();
    const json =
        \\{"model.language_model.layers.0.input_layernorm.weight":{"dtype":"BF16","data_offsets":[0,13312],"shape":[6656]}}
    ;
    _ = p.begin();
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try p.feed(len[0..1]);
    try p.feed(len[1..]);
    for (json) |b| try p.feed(&.{b});
    try std.testing.expectError(error.TruncatedShard, p.end());
    const norm: [L.h * 2]u8 = @splat(71);
    var fragments = [_]Str{ norm[0..17], norm[17..18] };
    try p.writer.writeSplatAll(&fragments, norm.len - 17);
    try p.end();
    var dst: [L.h * 2]u8 = undefined;
    try L.readAt(io, f, L.parts[1].start, &dst);
    try std.testing.expectEqualSlices(u8, &norm, &dst);
    try std.testing.expectError(error.UnexpectedTensor, p.parse(json));
    try std.testing.expectError(error.IncompleteCheckpoint, p.finish("", 0));
    try std.testing.expectError(error.WriteFailed, p.writer.writeAll("extra"));
    try std.testing.expectError(error.TrailingBytes, p.end());
}
// Q1 and Q2 have the same section sizes. Move the original nibbles and
// FP16 pairs without dequantizing. Embeddings stay directly row-addressable.
pub fn transpose(comptime to_stripes: bool, planar: []align(2) u8, striped: []align(2) u8, k: usize, rows: usize) void {
    const groups = k / 256;
    const count = rows * groups;
    const blocks = std.mem.bytesAsSlice(q4.Stripe, striped);
    std.debug.assert(planar.len == striped.len and planar.len % (count * 132) == 0 and striped.len % @sizeOf(q4.Stripe) == 0);
    var first: usize = 0;
    while (first * groups * 132 < planar.len) : (first += rows) {
        const bytes = planar[first * groups * 132 ..][0 .. count * 132];
        const codes = std.mem.bytesAsSlice(q4.Code, bytes[0 .. count * 128]);
        const params = std.mem.bytesAsSlice(q4.Param, @as([]align(2) u8, @alignCast(bytes[count * 128 ..])));
        for (0..rows) |r| {
            const row = first + r;
            const lane = row % 16;
            for (0..groups) |g| {
                const b = &blocks[row / 16 * groups + g];
                const i = r * groups + g;
                if (to_stripes) b.put(lane, &codes[i], params[i]) else b.get(lane, &codes[i], &params[i]);
            }
        }
    }
}

pub fn repack(io: Io, path: Str) !void {
    const dir = Io.Dir.cwd();
    const src = try dir.openFile(io, path, .{});
    defer src.close(io);
    var header = try L.Header.read(io, src);
    if (header.stripes() == L.striped) return;
    std.debug.print("Repacking {s} to {s} locally\n", .{ &header.magic, &L.pack_magic });
    var tmp = try dir.createFileAtomic(io, path, .{ .replace = true });
    defer tmp.deinit(io);
    try convert(io, src, tmp.file, &header);
    try tmp.replace(io);
}

fn convert(io: Io, src: Io.File, dst: Io.File, header: *L.Header) !void {
    const a = std.heap.page_allocator;
    const buf = try a.alignedAlloc(u8, .@"64", 4 << 20);
    defer a.free(buf);
    const out = try a.alignedAlloc(u8, .@"64", buf.len);
    defer a.free(out);
    for (0..L.parts.len + 1) |id| {
        const s: L.Section = if (id == L.parts.len) .{ .kind = .final, .start = L.tok_start, .len = header.tokenizer_len } else L.parts[id];
        const rewrite = s.k != 0 and s.kind != .embed;
        const rows = L.tileRows(s.n, header.tile_rows);
        const unit = if (rewrite) @max(16, rows) * s.k / 256 * 132 else 1;
        const chunk = buf.len / unit * unit;
        var pos = s.start;
        while (pos < s.end()) {
            const n = @min(chunk, s.end() - pos);
            try L.readAt(io, src, pos, buf[0..n]);
            if (rewrite) {
                if (L.striped) transpose(true, buf[0..n], out[0..n], s.k, rows) else transpose(false, out[0..n], buf[0..n], s.k, rows);
            }
            try dst.writePositionalAll(io, if (rewrite) out[0..n] else buf[0..n], pos);
            pos += n;
        }
    }
    header.magic = L.pack_magic;
    try dst.writePositionalAll(io, std.mem.asBytes(header), 0);
    try dst.sync(io);
}

test "striped and planar kernels agree across a half-full final job" {
    @setEvalBranchQuota(4096);
    const Pool = @import("pool.zig");
    const a = std.testing.allocator;
    const k = 9 * 256; // Exercise the furthest hint and the unprefetched tail.
    const rows = 192;
    const size = rows * k / 256 * 132;
    const planar = try a.alignedAlloc(u8, .@"64", size);
    defer a.free(planar);
    const striped = try a.alignedAlloc(u8, .@"64", size);
    defer a.free(striped);
    const back = try a.alignedAlloc(u8, .@"64", size);
    defer a.free(back);
    // Two blocks of eight-token tiles and a seven-token tail on I8MM.
    const tokens = if (q4.i8mm) 128 + 8 + 7 else 15;
    const inputs = try a.alloc(q4.Input, tokens);
    defer a.free(inputs);
    for (inputs, 0..) |*x, b| {
        var row: [k]f32 = undefined;
        for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * (11 + b) + b) % 221)) - 125.25;
        x.quantize(&row);
    }
    var pool: Pool = .{ .io = std.testing.io };
    try pool.start(&.{ 65535, 65535 });
    defer pool.stop();
    var y: [rows * tokens]f32 = undefined;
    var z: [rows * tokens]f32 = undefined;
    for ([_]usize{ 8, 64 }) |tile| {
        for (planar, 0..) |*v, i| v.* = @truncate(i * 83 + i / 37);
        const groups = tile * (k / 256);
        for (0..rows / tile) |b| {
            const params = std.mem.bytesAsSlice(q4.Param, planar[b * groups * 132 + groups * 128 ..][0 .. groups * 4]);
            for (params, 0..) |*p, i| p.* = .{ .scale = @as(f16, @floatFromInt(i % 19 + 1)) / 123, .offset = -@as(f16, @floatFromInt(i % 43)) / 5 };
        }
        transpose(true, planar, striped, k, tile);
        transpose(false, back, striped, k, tile);
        try std.testing.expectEqualSlices(u8, planar, back);
        inline for (std.enums.values(q4.Dot)) |path| {
            inline for (std.enums.values(Pool.Mode)) |mode| {
                if (comptime mode == .planar or !path.supports(mode)) continue;
                const n = comptime mode.exactBatch() orelse tokens;
                inline for (comptime mode.prefetches()) |ahead| {
                    @memset(&z, std.math.nan(f32));
                    pool.run(Pool.matrix(k, path, mode, ahead, 32, tile, planar, inputs[0..n], &y, rows));
                    pool.run(Pool.matrix(k, path, mode, ahead, 128, null, striped, inputs[0..n], &z, rows));
                    try std.testing.expectEqualSlices(f32, y[0 .. n * rows], z[0 .. n * rows]);
                }
            }
        }
    }
}

test "ARM verification shares packed activations across fused gate and up" {
    if (comptime !q4.Dot.sdot.available()) return;
    const Pool = @import("pool.zig");
    const rows = 48;
    const size = rows * (L.h / 256) * 132;
    var rng = std.Random.DefaultPrng.init(42);
    var weights: [2 * size]u8 align(64) = undefined;
    q4.synthetic(rng.random(), &weights, L.h, null);
    const inputs = try std.testing.allocator.alloc(q4.Input, 8);
    defer std.testing.allocator.free(inputs);
    for (inputs) |*x| {
        var row: [L.h]f32 = undefined;
        for (&row) |*v| v.* = rng.random().float(f32) * 2 - 1;
        x.quantize(&row);
    }

    var pool: Pool = .{ .io = std.testing.io };
    var gate: [8 * rows]f32 = undefined;
    var up: [8 * rows]f32 = undefined;
    var expected: [8 * rows]f32 = undefined;
    pool.run(Pool.matrix(L.h, .sdot, .stripe4, 0, 32, null, weights[0..size], inputs, &expected, rows));
    pool.run(Pool.matrix(L.h, .sdot, .stripe4, 0, 32, null, weights[size..], inputs, &up, rows));
    Pool.swiglu(&expected, &up);
    inline for (std.enums.values(q4.Mode)) |mode| {
        if (comptime !mode.interleaved() or !q4.Dot.sdot.supports(mode)) continue;
        const n = comptime mode.exactBatch().?;
        @memset(&gate, std.math.nan(f32));
        @memset(&up, std.math.nan(f32));
        var job = Pool.matrix(L.h, .sdot, mode, 0, 32, null, weights[0..size], inputs[0..n], &gate, rows);
        const second = Pool.matrix(L.h, .sdot, mode, 0, 32, null, weights[size..], inputs[0..n], &up, rows);
        job.up = &second;
        pool.run(job);
        try std.testing.expectEqualSlices(f32, expected[0 .. n * rows], gate[0 .. n * rows]);
    }
}

test "fragmented Xet writes preserve all codes and FP16 pairs of a K projection" {
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const f = try dir.dir.createFile(io, "k", .{ .read = true });
    defer f.close(io);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p = try init(a, io, f);
    defer p.deinit();
    const key = L.text ++ "layers.0.self_attn.k_proj.weight_";
    const json =
        "{\"" ++ key ++ "offset\":{\"dtype\":\"F16\",\"shape\":[256,26],\"data_offsets\":[0,13312]}," ++
        "\"" ++ key ++ "scale\":{\"dtype\":\"F16\",\"shape\":[256,26],\"data_offsets\":[13312,26624]}," ++
        "\"" ++ key ++ "packed\":{\"dtype\":\"U8\",\"shape\":[256,3328],\"data_offsets\":[26624,878592]}}";
    const w = p.begin();
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try w.writeAll(&len);
    try w.writeAll(json);
    const count = L.kv * L.h / 256;
    const offsets = try a.alloc(f16, count);
    const scales = try a.alloc(f16, count);
    for (offsets, scales, 0..) |*z, *s, i| {
        z.* = -@as(f16, @floatFromInt(i % 43)) / 5;
        s.* = @as(f16, @floatFromInt(i % 29 + 1)) / 37;
    }
    for ([_][]f16{ offsets, scales }) |values| {
        const le = try a.dupe(f16, values);
        if (@import("builtin").cpu.arch.endian() == .big) {
            for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(le))) |*v| v.* = @byteSwap(v.*);
        }
        try w.writeAll(std.mem.sliceAsBytes(le));
    }
    const src = try a.alloc(q4.Code, count);
    for (std.mem.sliceAsBytes(src), 0..) |*v, i| v.* = @truncate(i * 83 + i / 37);
    var it = std.mem.window(u8, std.mem.sliceAsBytes(src), 7919, 7919);
    while (it.next()) |bytes| try w.writeAll(bytes);
    try p.end();
    const result = try a.alignedAlloc(u8, .@"64", count * 132);
    try L.readAt(io, f, L.parts[3].start, result);
    const data = if (!L.striped) result else blk: {
        const back = try a.alignedAlloc(u8, .@"64", result.len);
        transpose(false, back, result, L.h, L.rows);
        break :blk back;
    };
    const groups = L.rows * (L.h / 256);
    for (src, offsets, scales, 0..) |*code, z, s, i| {
        const base = (i / groups) * groups * 132;
        const pos = base + (i % groups) * 128;
        const pair = base + groups * 128 + (i % groups) * 4;
        try std.testing.expectEqualSlices(u8, &q4.pack(code), data[pos..][0..128]);
        try std.testing.expectEqual(q4.Param{ .offset = z, .scale = s }, std.mem.bytesToValue(q4.Param, data[pair..][0..4]));
    }
}

test "fused vocabulary selection and logit export match full rows with a short tail" {
    const Pool = @import("pool.zig");
    const Sampler = @import("sampler.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = 320;
    const batch = 16;
    const groups = L.h / 256;
    const bytes = rows * groups * 132;
    const planar = try a.alignedAlloc(u8, .@"64", bytes);
    const stripes = try a.alignedAlloc(u8, .@"64", bytes);
    const inputs = try a.alloc(q4.Input, batch);
    const full = try a.alloc(f32, rows * batch);
    const dump = try a.alloc(f32, rows);
    const partial = try a.alloc(Sampler.Top, 3 * batch);
    var r = std.Random.DefaultPrng.init(19);
    for (inputs) |*x| {
        var vec: [L.h]f32 = undefined;
        for (&vec) |*v| v.* = r.random().float(f32) * 2 - 1;
        x.quantize(&vec);
    }
    r.random().bytes(planar);
    const tile = 64 * groups;
    for (0..rows / 64) |i| {
        const p = std.mem.bytesAsSlice(q4.Param, planar[i * tile * 132 + tile * 128 ..][0 .. tile * 4]);
        for (p) |*v| v.* = .{ .offset = -7.25, .scale = 0.125 };
    }
    transpose(true, planar, stripes, L.h, 64);
    var pool: Pool = .{ .io = std.testing.io };
    try pool.start(&.{ 65535, 65535, 65535 });
    defer pool.stop();
    pool.run(Pool.matrix(L.h, comptime q4.Dot.native(q4.width), .stripe4, 0, 128, 64, planar, inputs, full, rows));
    for ([_]bool{ false, true }) |striped| {
        for (partial) |*top| top.* = .{ .limit = Sampler.k };
        @memset(dump, std.math.nan(f32));
        var job = Pool.matrix(L.h, comptime q4.Dot.native(q4.width), .stripe4, 0, 128, if (striped) null else 64, if (striped) stripes else planar, inputs, &.{}, rows);
        job.head = .{ .partial = partial, .first = 0, .dump = dump };
        pool.run(job);
        for (dump, full[0..rows]) |got, raw| try std.testing.expectEqual(Sampler.cap(raw), got);

        // The benchmark materializes the same softcapped logits without ranking.
        // Leave canaries on both sides to check the streamed short tail.
        var scores: [rows + 2]f32 = @splat(-99);
        job.out = scores[1..];
        job.x = inputs[0..1];
        job.head = null;
        job.softcap = true;
        pool.run(job);
        try std.testing.expectEqualSlices(f32, dump, scores[1..][0..rows]);
        try std.testing.expect(scores[0] == -99 and scores[rows + 1] == -99);
        for (partial[0..batch], 0..) |*top, b| {
            for (1..3) |w| top.merge(&partial[w * batch + b]);
            try top.sort();
            var ref: [rows]Sampler.Entry = undefined;
            for (&ref, 0..) |*v, i| v.* = .{ .id = @intCast(i), .raw = full[b * rows + i] };
            std.mem.sortUnstable(Sampler.Entry, &ref, {}, Sampler.Entry.better);
            try std.testing.expectEqualSlices(Sampler.Entry, ref[0..Sampler.k], &top.items);
        }
    }
}

test "short verification kernels match planar projections including tails" {
    const Pool = @import("pool.zig");
    const a = std.testing.allocator;
    const k = 512;
    const rows = 48;
    var planar: [rows * k / 256 * 132]u8 align(64) = undefined;
    var striped: @TypeOf(planar) align(64) = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    q4.synthetic(rng.random(), &planar, k, 16);
    transpose(true, &planar, &striped, k, 16);
    const inputs = try a.alloc(q4.Input, 32);
    defer a.free(inputs);
    for (inputs) |*x| {
        var row: [k]f32 = undefined;
        for (&row) |*v| v.* = rng.random().float(f32) * 2 - 1;
        x.quantize(&row);
    }
    var pool: Pool = .{ .io = std.testing.io };
    var y: [rows * 32]f32 = undefined;
    var z: [rows * 32]f32 = undefined;
    for ([_]usize{ 1, 2, 3, 4, 7, 8, 12, 15, 16, 24, 32 }) |n| {
        pool.run(Pool.matrix(k, q4.Dot.native(q4.width), .stripe2, 0, 32, 16, &planar, inputs[0..n], &y, rows));
        inline for (.{ q4.Mode.stripe4, .half8, .mm4, .mm8_16 }) |mode| {
            const path = comptime if (mode == .half8 and !q4.Dot.sdot.available()) q4.Dot.vnni256 else q4.Dot.native(16);
            if (comptime !path.supports(mode)) continue;
            @memset(&z, std.math.nan(f32));
            pool.run(Pool.matrix(k, path, mode, 0, 32, null, &striped, inputs[0..n], &z, rows));
            try std.testing.expectEqualSlices(f32, y[0 .. n * rows], z[0 .. n * rows]);
        }
    }
}
