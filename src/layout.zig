const std = @import("std");
const Io = std.Io;
const tune = @import("tune");
pub const h = 6656;
pub const f = 19968;
pub const d = 128;
pub const q = 32 * d;
pub const kv = 2 * d;
pub const vocab = 202048;
pub const layers = 52;
pub const max_prefill = 512;
pub const limit = 1 << 20;

pub fn tokenCount(value: []const u8) !usize {
    const k = std.ascii.endsWithIgnoreCase(value, "k");
    const digits = if (k) value[0 .. value.len - 1] else value;
    const n: usize = try std.fmt.parseInt(u32, digits, 10);
    return if (k) n * 1024 else n;
}

pub const window = 2048;
pub const rows = tune.decode.rows;
pub const striped = tune.stripes;
pub const pack_magic = if (striped) "MUSE15Q2".* else "MUSE15Q1".*;
pub const page = tune.page;
// The vocabulary has 3157 * 64 rows. All other matrices divide by 128.
pub fn tileRows(n: usize, packed_rows: usize) usize {
    return if (n == vocab) @min(packed_rows, 64) else packed_rows;
}
pub const text = "model.language_model.";
pub const normalizers = [_][]const u8{ "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm" };
pub const names = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
pub const Kind = enum { embed, norm, query, key, value, gate, output, swish, up, down, final, head };
pub const Section = struct {
    kind: Kind,
    start: usize,
    len: usize,
    n: usize = 0,
    k: usize = 0,
    pub fn tile(s: Section, packed_rows: usize) usize {
        return tileRows(s.n, packed_rows) * s.k / 256 * 132;
    }
    pub fn end(s: Section) usize {
        return s.start + s.len;
    }
};

pub fn local(layer: usize) bool {
    return layer % 4 != 3;
}
pub fn base(layer: usize) usize {
    return 1 + layer * 9;
}
pub const last = base(layers);
pub fn shape(kind: Kind) Section {
    const n: usize = switch (kind) {
        .embed, .head => vocab,
        .query, .gate => q,
        .key, .value => kv,
        .swish, .up => f,
        else => h,
    };
    const k: usize = switch (kind) {
        .output => q,
        .down => f,
        .norm, .final => 0,
        else => h,
    };
    const len: usize = switch (kind) {
        .norm => 4 * h * 2,
        .final => h * 2,
        else => n * k / 256 * 132,
    };
    return .{ .kind = kind, .start = 0, .len = len, .n = n, .k = k };
}

pub const parts = blk: {
    @setEvalBranchQuota(50000);
    var a: [last + 2]Section = undefined;
    var off: usize = page;
    for (&a, 0..) |*s, i| {
        const kind: Kind = if (i == 0) .embed else if (i == last) .final else if (i == last + 1) .head else @fromBackingInt(1 + (i - 1) % 9);
        s.* = shape(kind);
        s.start = off;
        off = std.mem.alignForward(usize, s.end(), page);
    }
    break :blk a;
};
pub const tok_start = std.mem.alignForward(usize, parts[last + 1].end(), page);
pub const max_tokenizer = 40 << 20;
pub const Header = extern struct {
    magic: [8]u8 = pack_magic,
    page_bytes: u32 = page,
    tile_rows: u32 = rows,
    revision: [40]u8,
    tokenizer_len: u64,

    pub fn stripes(head: Header) bool {
        return std.mem.eql(u8, &head.magic, "MUSE15Q2");
    }

    pub fn read(io: Io, file: Io.File) !Header {
        var head: Header = undefined;
        try readAt(io, file, 0, std.mem.asBytes(&head));
        if (!head.stripes() and !std.mem.eql(u8, &head.magic, "MUSE15Q1")) return error.InvalidPack;
        if (head.page_bytes != page) return error.IncompatiblePack;
        switch (head.tile_rows) {
            8, 16, 32, 64, 128 => {},
            else => return error.InvalidPack,
        }
        if (head.tokenizer_len == 0 or head.tokenizer_len > max_tokenizer or try file.length(io) != tok_start + head.tokenizer_len) return error.InvalidPack;
        return head;
    }
};
pub fn readAt(io: Io, file: Io.File, at: usize, buf: []u8) !void {
    if (try file.readPositionalAll(io, buf, at) != buf.len) return error.ShortRead;
}

test "all language weights, no duplicate padding or missing projection" {
    var total: usize = 0;
    for (parts, 0..) |s, i| {
        try std.testing.expectEqual(0, s.start % page);
        if (i > 0) try std.testing.expect(s.start >= parts[i - 1].end());
        if (s.k > 0) for ([_]usize{ 8, 16, 32, 64, 128 }) |r| {
            try std.testing.expectEqual(0, s.len % s.tile(r));
            try std.testing.expect(s.tile(r) <= tune.slab);
        };
        total += s.len;
    }
    try std.testing.expectEqual(5365367904 + 5325425088 + 3674087016 - 59488 - 79296 - 54888, total);
}
