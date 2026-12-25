const std = @import("std");
const xet = @import("xet");
const Io = std.Io;
const Client = std.http.Client;
const Str = []const u8;
const L = @import("layout.zig");
const Pack = @import("pack.zig");
const Hub = @This();
const api = "https://huggingface.co/api/models/";
const repo = "meta-models/Muse-Glimmer-1.5-30B-INT4";

http: Client,
arena: std.heap.ArenaAllocator,
cert: ?Str,
cas: ?xet.Client = null,
expires: i64 = 0,

fn open(init: std.process.Init) !Hub {
    const io = try @import("proxy.zig").setup(init);
    var h: Hub = .{
        .http = .{ .io = io, .allocator = init.gpa },
        .arena = .init(std.heap.page_allocator),
        .cert = init.environ_map.get("SSL_CERT_FILE"),
    };
    errdefer h.deinit();
    try h.configure(&h.http);
    return h;
}

fn deinit(h: *Hub) void {
    if (h.cas) |*c| c.deinit();
    h.http.deinit();
    h.arena.deinit();
}

fn configure(h: *Hub, c: *Client) !void {
    if (h.cert) |path| {
        c.now = Io.Timestamp.now(c.io, .real);
        try c.ca_bundle.addCertsFromFilePath(c.allocator, c.io, c.now.?, .cwd(), path);
    }
}

fn get(h: *Hub, url: Str, comptime T: type) !T {
    const a = h.arena.allocator();
    var w = Io.Writer.fixed(try a.alloc(u8, 1024 * 1024));
    const r = try h.http.fetch(.{ .location = .{ .url = url }, .response_writer = &w, .keep_alive = false });
    if (r.status != .ok) {
        std.log.err("{s} returned {t}", .{ url, r.status });
        return error.HubRequestFailed;
    }
    return std.json.parseFromSliceLeaky(T, a, w.buffered(), .{ .ignore_unknown_fields = true });
}

// A Hub instance covers one revision. Keep Xet's connection pool and
// negotiated reconstruction version between files while the grant is fresh.
fn download(h: *Hub, url: Str, id: Str, out: *Io.Writer) !u64 {
    const io = h.http.io;
    if (h.cas == null or Io.Timestamp.now(io, .real).toSeconds() + 60 >= h.expires) {
        const auth = try h.get(url, struct { casUrl: Str, accessToken: Str, exp: i64 = 0 });
        if (h.cas) |*old| old.deinit();
        h.cas = null;
        h.cas = try xet.Client.init(h.http.allocator, io, auth.casUrl, auth.accessToken);
        try h.configure(&h.cas.?.http_client);
        h.expires = auth.exp;
        h.cas.?.prefetch_bytes = @min(256 << 20, @import("host.zig").memory(io).budget / 32);
    }
    return h.cas.?.download(try xet.hash.fromHex(id), out, .{ .window = 16 });
}

const Item = struct { path: Str, size: usize, xetHash: ?Str = null };

fn find(tree: []const Item, path: Str) !Item {
    for (tree) |it| if (std.mem.eql(u8, path, it.path) and it.xetHash != null) return it;
    return error.MissingXetObject;
}

pub fn update(start: std.process.Init, path: Str, old: ?L.Header) !void {
    var h = try open(start);
    defer h.deinit();
    const io = h.http.io;
    const sha = (try h.get(api ++ repo, struct { sha: Str })).sha;
    if (sha.len != 40 or std.mem.findNone(u8, sha, "0123456789abcdef") != null) return error.BadRevision;
    if (old) |head| if (std.mem.eql(u8, &head.revision, sha)) return;
    const a = h.arena.allocator();
    std.debug.print("Packing " ++ repo ++ " @ {s}\n", .{sha});
    const tree = try h.get(try std.fmt.allocPrint(a, api ++ repo ++ "/tree/{s}", .{sha}), []const Item);
    const url = try std.fmt.allocPrint(a, api ++ repo ++ "/xet-read-token/{s}", .{sha});
    var tmp = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .make_path = true });
    defer tmp.deinit(io);
    var p = try Pack.init(a, io, tmp.file);
    defer p.deinit();
    const tok = try find(tree, "tokenizer.json");
    if (tok.size == 0 or tok.size > L.max_tokenizer) return error.InvalidTokenizer;
    for (1..4) |i| {
        const name = try std.fmt.allocPrint(a, "model-0000{d}-of-00004.safetensors", .{i});
        const item = try find(tree, name);
        std.debug.print("  {s}  {d} MiB\n", .{ name, item.size >> 20 });
        const n = h.download(url, item.xetHash.?, p.begin()) catch |err| return p.failure orelse err;
        if (n != item.size) return error.TruncatedShard;
        try p.end();
    }
    // Stream the tokenizer straight into its final section using the idle tile.
    var w = tmp.file.writer(io, p.input);
    try w.seekTo(L.tok_start);
    if (try h.download(url, tok.xetHash.?, &w.interface) != tok.size) return error.InvalidTokenizer;
    try w.interface.flush();
    try p.finish(sha, tok.size);
    try tmp.replace(io);
}

// Existing raw checkpoints can be converted offline. Fresh downloads
// only keep the packed file once all ranges and the header are verified.
pub fn assistant(a: std.mem.Allocator, io: Io, model: Str, start: ?std.process.Init) !@import("draft.zig") {
    const Draft = @import("draft.zig");
    const dir = Io.Dir.cwd();
    const raw = try std.fmt.allocPrint(a, "{s}.assistant", .{model});
    const path = try std.fmt.allocPrint(a, "{s}.q2", .{raw});
    const file = dir.openFile(io, path, .{}) catch |err| blk: {
        if (err != error.FileNotFound) return err;
        if (dir.openFile(io, raw, .{})) |src| {
            defer src.close(io);
            try Draft.pack(io, src, path);
        } else |open_err| {
            if (open_err != error.FileNotFound) return open_err;
            const init = start orelse {
                std.log.err("missing '{s}', run muze --model '{s}' --draft 8 -n 1 'Hi' first", .{ path, model });
                return open_err;
            };
            try fetchAssistant(init, path);
        }
        break :blk try dir.openFile(io, path, .{});
    };
    defer file.close(io);
    return Draft.init(a, io, file);
}

fn fetchAssistant(start: std.process.Init, path: Str) !void {
    const dir = Io.Dir.cwd();
    var h = try open(start);
    defer h.deinit();
    const io = h.http.io;
    const url = api ++ repo ++ "-assistant/xet-read-token/1966a87abdb368b106ae19d1382667ecf6d0b928";
    const id = "e49f7b453f1a4cba818b340df1fb5599f6949debc079313dfd74bd64babda940";
    std.debug.print("Fetching DFlash-2 INT4\n", .{});
    const a = h.arena.allocator();
    var random: u64 = undefined;
    io.random(std.mem.asBytes(&random));
    const tmp = try std.fmt.allocPrint(a, "{s}.{x}", .{ path, random });
    const file = try dir.createFile(io, tmp, .{ .exclusive = true, .read = true });
    defer {
        file.close(io);
        dir.deleteFile(io, tmp) catch {};
    }
    var w = file.writer(io, try a.alloc(u8, 256 << 10));
    if (try h.download(url, id, &w.interface) != @import("draft.zig").size) return error.WrongAssistant;
    try w.interface.flush();
    try @import("draft.zig").pack(io, file, path);
}
