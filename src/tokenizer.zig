const std = @import("std");
const L = @import("layout.zig");
const Str = []const u8;
const Allocator = std.mem.Allocator;
const Tokenizer = @This();
const normal = 200000;
pub const bos = 200000;
pub const eom = 200007;
pub const eot = 200008;
pub const eos = 200001;
pub const start = 200022;
pub const message = 200023;

pieces: []Str,
ranks: std.StringHashMapUnmanaged(u32) = .empty,

// Invert ByteLevel's printable-byte substitution.
const reverse = blk: {
    var map: [324]u8 = undefined;
    var n: usize = 256;
    for (0..256) |b| {
        if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or b >= 174) {
            map[b] = b;
        } else {
            map[n] = b;
            n += 1;
        }
    }
    break :blk map;
};

pub fn init(a: Allocator, json: Str) !Tokenizer {
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    const raw = try std.json.parseFromSliceLeaky(struct {
        model: struct { vocab: std.json.ArrayHashMap(u32), ignore_merges: bool },
        added_tokens: []const struct { id: u32, content: Str },
    }, scratch.allocator(), json, .{ .ignore_unknown_fields = true });
    if (!raw.model.ignore_merges or raw.model.vocab.map.count() != normal or raw.added_tokens.len != L.vocab - normal) return error.InvalidTokenizer;
    var t: Tokenizer = .{ .pieces = try a.alloc(Str, L.vocab) };
    @memset(t.pieces, "");
    try t.ranks.ensureTotalCapacity(a, normal);
    var it = raw.model.vocab.map.iterator();
    while (it.next()) |entry| {
        const id = entry.value_ptr.*;
        if (id >= normal or t.pieces[id].len != 0) return error.InvalidTokenizer;
        var chars = (try std.unicode.Utf8View.init(entry.key_ptr.*)).iterator();
        const bytes = try a.alloc(u8, entry.key_ptr.*.len);
        var n: usize = 0;
        while (chars.nextCodepoint()) |c| {
            if (c >= reverse.len) return error.InvalidTokenizer;
            bytes[n] = reverse[c];
            n += 1;
        }
        if (n == 0) return error.InvalidTokenizer;
        t.pieces[id] = bytes[0..n];
        t.ranks.putAssumeCapacity(t.pieces[id], id);
    }
    for (raw.added_tokens) |tok| {
        if (tok.id < normal or tok.id >= L.vocab or t.pieces[tok.id].len != 0) return error.InvalidTokenizer;
        t.pieces[tok.id] = try a.dupe(u8, tok.content);
    }
    return t;
}

const Class = enum { other, upper, lower, both, mark, digit, space };
const Char = struct {
    class: Class,
    next: usize,

    fn initial(c: Char) bool {
        return c.class == .upper or c.class == .both or c.class == .mark;
    }
    fn tail(c: Char) bool {
        return c.class == .lower or c.class == .both or c.class == .mark;
    }
    fn nonword(c: Char) bool {
        return c.class == .other or c.class == .space or c.class == .mark;
    }
};

fn at(s: Str, i: usize) Char {
    const b = s[i];
    if (b < 128) return .{ .next = i + 1, .class = switch (b) {
        'A'...'Z' => .upper,
        'a'...'z' => .lower,
        '0'...'9' => .digit,
        ' ', '\t'...'\r' => .space,
        else => .other,
    } };
    const n = std.unicode.utf8ByteSequenceLength(b) catch unreachable;
    const c = std.unicode.utf8Decode(s[i..][0..n]) catch unreachable;
    return .{ .class = wide(c), .next = i + n };
}

// Only prompt boundaries need character classes. Treat unrecognized
// scalars like uncased letters and always give BPE the original bytes.
fn wide(c: u21) Class {
    if (c < 256) return switch (c) {
        'À'...'Ö', 'Ø'...'Þ' => .upper,
        'µ', 'ß'...'ö', 'ø'...'ÿ' => .lower,
        'ª', 'º' => .both,
        '²', '³', '¹', '¼'...'¾' => .digit,
        0x85, 0xa0 => .space,
        else => .other,
    };
    return switch (c) {
        'Ÿ', 'Ơ', 'Ư', 'ẞ', 'Α'...'Ω', 'Ѐ'...'Я', 'Ａ'...'Ｚ' => .upper,
        'ơ', 'ư', 'ά'...'ώ', 'а'...'џ', 'ａ'...'ｚ' => .lower,
        'Ā'...'ķ', 'Ŋ'...'ŷ', 'Ạ'...'ỹ' => if (c & 1 == 0) .upper else .lower,
        'Ĺ'...'ň', 'Ź'...'ž' => if (c & 1 == 1) .upper else .lower,
        0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => .space,
        '٠'...'٩', '۰'...'۹', '๐'...'๙', '໐'...'໙', '၀'...'၉', '០'...'៩', '０'...'９' => .digit,
        '⁰', '⁴'...'⁹', '₀'...'₉', '⅐'...'↉', '①'...'⒛', '⓪'...'⓿' => .digit,
        0x900...0xd7f => switch (c & 127) {
            0...3, 0x3a...0x4d, 0x51...0x57, 0x62, 0x63 => .mark,
            0x4e, 0x4f => if (c == 'ৎ') .both else .mark,
            0x70, 0x71 => if (c == 0xa70 or c == 0xa71) .mark else .both,
            0x64, 0x65 => .other,
            0x66...0x6f => .digit,
            else => .both,
        },
        0x300...0x36f, 0x591...0x5bd, 0x64b...0x65f, 0x670, 0x7a6...0x7b0, 0xfe00...0xfe0f => .mark,
        0xe31, 0xe34...0xe3a, 0xe47...0xe4e, 0xeb1, 0xeb4...0xebc, 0xec8...0xecd => .mark,
        0xd81...0xd83, 0xdca, 0xdcf...0xddf, 0x102b...0x103e, 0x17b4...0x17d3, 0x17dd => .mark,
        0x2d2...0x2df, 0x5be, 0x5c0, 0x5c3, 0x5f3...0x5ff, 0x66a...0x66d => .other,
        0x384, 0x385, 0x589, 0x58a, '،', '؛', '؟', '۔', 0x6fd, 0x6fe => .other,
        0xe3b...0xe3f, 0xf0b...0xf14, 0x104a...0x104f, '፡'...'፨', 0x17d4...0x17d6, 0x17d8...0x17dc => .other,
        0x200b...0x2027, 0x202a...0x202e, 0x2030...0x205e, 0x2060...0x206f => .other,
        '⁺'...'⁾', '₊'...'₎', 0x20a0...0x20cf, '℃', '℉', '№', '™' => .other,
        0x2190...0x245f, 0x24b6...0x24e9, 0x2500...0x2bff, 0x1f000...0x1faff => .other,
        0x2e80...0x2fff, 0x3001...0x3004, 0x3008...0x3020, '・', 0x3300...0x33ff, 0xfeff, 0xfffd => .other,
        0xe000...0xf8ff, 0xf0000...0x10ffff => .other,
        '！'...'／', '：'...'＠', '［'...'｀', '｛'...'･' => .other,
        else => .both,
    };
}

fn word(s: Str, from: usize, first: bool) ?usize {
    var i = from;
    var shared: usize = 0;
    while (i < s.len) {
        const ch = at(s, i);
        if (!ch.initial()) break;
        if (ch.tail()) shared = ch.next;
        i = ch.next;
    }
    if (!first and i == from) return null;
    const pivot = i;
    while (i < s.len) {
        const ch = at(s, i);
        if (!ch.tail()) break;
        i = ch.next;
    }
    if (first and i == pivot) {
        if (shared == 0) return null;
        i = shared;
    }
    if (i < s.len and s[i] == '\'') {
        for ([_]Str{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" }) |suffix|
            if (std.ascii.startsWithIgnoreCase(s[i..], suffix)) return i + suffix.len;
    }
    return i;
}

// The ordered alternatives of this checkpoint's Split pre-tokenizer.
fn split(s: Str) usize {
    const c = at(s, 0);
    for ([_]bool{ true, false }) |first| {
        if (c.nonword() and s[0] != '\r' and s[0] != '\n') {
            if (word(s, c.next, first)) |n| return n;
        }
        if (word(s, 0, first)) |n| return n;
    }
    if (c.class == .digit) {
        var i = c.next;
        for (0..2) |_| {
            if (i == s.len or at(s, i).class != .digit) break;
            i = at(s, i).next;
        }
        return i;
    }
    const prefix: usize = @intFromBool(s[0] == ' ');
    var i = prefix;
    while (i < s.len) {
        const ch = at(s, i);
        if (!ch.nonword() or ch.class == .space) break;
        i = ch.next;
    }
    if (i != prefix) {
        while (i < s.len and (s[i] == '\r' or s[i] == '\n' or s[i] == '/')) i += 1;
        return i;
    }
    i = 0;
    var prev: usize = 0;
    var nl: usize = 0;
    while (i < s.len) {
        const ch = at(s, i);
        if (ch.class != .space) break;
        if (s[i] == '\r' or s[i] == '\n') nl = ch.next;
        prev = i;
        i = ch.next;
    }
    if (nl != 0) return nl;
    return if (i < s.len and prev != 0) prev else @max(i, c.next);
}

// Merges in tokenizer.json are grouped by resulting token ID, in order.
// Keep byte boundaries so lookups borrow the original text.
pub fn encode(t: *const Tokenizer, a: Allocator, s: Str, ids: *std.ArrayList(u32)) !void {
    if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
    var boundaries: std.ArrayList(usize) = .empty;
    defer boundaries.deinit(a);
    var rest = s;
    while (rest.len != 0) {
        const len = split(rest);
        const piece = rest[0..len];
        rest = rest[len..];
        if (t.ranks.get(piece)) |id| {
            try ids.append(a, id);
            continue;
        }
        try boundaries.resize(a, len + 1);
        for (boundaries.items, 0..) |*b, i| b.* = i;
        while (boundaries.items.len > 2) {
            const b = boundaries.items;
            var rank: u32 = normal;
            var best: usize = 0;
            for (1..b.len - 1) |i| {
                const r = t.ranks.get(piece[b[i - 1]..b[i + 1]]) orelse continue;
                if (r < rank) {
                    rank = r;
                    best = i;
                }
            }
            if (best == 0) break;
            _ = boundaries.orderedRemove(best);
        }
        const b = boundaries.items;
        for (1..b.len) |i| try ids.append(a, t.ranks.get(piece[b[i - 1]..b[i]]) orelse return error.InvalidTokenizer);
    }
}

pub fn prompt(t: *const Tokenizer, a: Allocator, text: Str, chat: bool) ![]const u32 {
    var ids: std.ArrayList(u32) = .empty;
    try ids.append(a, bos);
    if (!chat) {
        try t.encode(a, text, &ids);
        return ids.items;
    }
    try ids.append(a, start);
    try t.encode(a, "system", &ids);
    try ids.append(a, message);
    try t.encode(a,
        \\You are an open source large language model trained by Meta Superintelligence Labs
        \\
        \\Knowledge cutoff: 2026-02-28.
        \\
        \\Reasoning strength: 8.
        \\
        \\Use the appropriate recipient for each message:
        \\
        \\- "self": private reasoning and tool planning.
        \\- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        \\- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply before the work can continue.
        \\
        \\# Valid recipients: "self", "commentary", "user".
    , &ids);
    try ids.appendSlice(a, &.{ eot, start });
    try t.encode(a, "user", &ids);
    try ids.append(a, message);
    var escaped = text;
    inline for (.{ "<|", "<image>", "<video>" }, .{ "< |", "< image>", "< video>" }) |from, to| escaped = try std.mem.replaceOwned(u8, a, escaped, from, to);
    try t.encode(a, escaped, &ids);
    try ids.appendSlice(a, &.{ eot, start });
    try t.encode(a, "assistant to=user", &ids);
    try ids.append(a, message);
    return ids.items;
}

test "case transitions, apostrophes, number groups, Unicode and whitespace" {
    const pieces = [_]Str{ "Hello", ",", " I", "’ll", " split", " XMLHttp", "Request", " ", "123", "45", "\r\n", " été", " 世界" };
    const text = "Hello, I’ll split XMLHttpRequest 12345\r\n été 世界";
    var s: Str = text;
    for (pieces) |piece| {
        try std.testing.expectEqualStrings(piece, s[0..split(s)]);
        s = s[split(s)..];
    }
    try std.testing.expectEqual(0, s.len);
}

test "prompt boundaries for accented words, combining marks, symbols and digits" {
    const cases = [_][2]Str{
        .{ " œil", "Ouvert" },
        .{ "e\u{301}te\u{301}", "!" },
        .{ "ƯỜNG", "123" },
        .{ "👩‍💻", "Zig" },
        .{ "١٢٣", "٤٥" },
        .{ "①70", "9" },
        .{ "日本語", "。" },
        .{ ".(", "ৎস" },
        .{ "။\n", "abc" },
    };
    inline for (cases) |pair| try std.testing.expectEqual(pair[0].len, split(pair[0] ++ pair[1]));
}
