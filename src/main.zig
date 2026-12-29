const std = @import("std");
const Io = std.Io;
const L = @import("layout.zig");
const Tokenizer = @import("tokenizer.zig");
const Engine = @import("engine.zig");
const Bench = @import("bench.zig");
const Draft = @import("draft.zig");
const Sampler = @import("sampler.zig");
const Predictor = @import("predictor.zig");
const host = @import("host.zig");
const tune = @import("tune");
const hub = @import("hub.zig");
const Str = []const u8;

comptime {
    if (@bitSizeOf(usize) != 64) @compileError("muze requires a 64-bit target");
    @import("tune.zig").checkConfig(tune);
}

const usage =
    \\muze [options] PROMPT
    \\muze download
    \\muze bench [CASE ... | chat] [--help]
    \\muze check [--help]
    \\muze [--model FILE] --update | --repack
    \\
    \\  --model FILE  Local pack, created if absent (default muze.bin)
    \\  --update      Check the Hub and atomically replace an older pack
    \\  --repack      Convert an existing pack locally to the tuned layout
    \\  --ram MiB     Budget for mapped weights and global KV (default auto)
    \\  --draft N     Verify blocks of 2..16 tokens with DFlash-2 INT4
    \\  --lookup N    Override auto lookup (0 off, 2 always pair, 3..16 repeat text)
    \\  -n N          Maximum new tokens (default 32, 32K means 32768)
    \\  --seed N      Reproduce sampling (temperature 1, top-k 64, top-p 0.95)
    \\  --greedy      Always take the highest score instead of sampling
    \\  --raw         Continue raw text without the chat template
    \\  --verbose     Report the memory plan, seed and tokens on stderr
    \\  --logits FILE Save first next-token scores as little-endian f32
    \\
;

const Options = struct {
    file: Str = "muze.bin",
    update: bool = false,
    repack: bool = false,
    ram: ?usize = null,
    count: usize = 32,
    width: usize = 1,
    lookup: ?usize = null,
    seed: ?u64 = null,
    greedy: bool = false,
    raw: bool = false,
    verbose: bool = false,
    logits: ?Str = null,
    text: ?Str = null,

    fn lookupWidth(o: Options) usize {
        if (o.lookup) |width| return width;
        if (o.width > 1 or o.count < 3 or tune.verify_us[0][0] == 0) return 0;
        return 2;
    }

    fn parse(args: []const [:0]const u8) !Options {
        var o: Options = .{};
        if (args.len > 1 and std.mem.eql(u8, args[1], "download"))
            return if (args.len == 2) o else error.UnexpectedArgument;
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (std.mem.eql(u8, arg, "--")) {
                i += 1;
                break;
            }
            if (!std.mem.startsWith(u8, arg, "-")) break;
            const Opt = enum { @"--raw", @"--verbose", @"--update", @"--repack", @"--model", @"--logits", @"--ram", @"--draft", @"--lookup", @"--seed", @"--greedy", @"-n" };
            switch (std.meta.stringToEnum(Opt, arg) orelse return error.UnknownOption) {
                .@"--greedy" => o.greedy = true,
                .@"--raw" => o.raw = true,
                .@"--verbose" => o.verbose = true,
                .@"--update" => o.update = true,
                .@"--repack" => o.repack = true,
                else => |key| {
                    i += 1;
                    if (i == args.len) return error.MissingValue;
                    const value = args[i];
                    switch (key) {
                        .@"--model" => o.file = value,
                        .@"--logits" => o.logits = value,
                        .@"--seed" => o.seed = try std.fmt.parseInt(u64, value, 10),
                        .@"--ram" => o.ram = @as(usize, try std.fmt.parseInt(u32, value, 10)) << 20,
                        .@"-n" => o.count = try L.tokenCount(value),
                        .@"--draft", .@"--lookup" => {
                            const width = try std.fmt.parseInt(u8, value, 10);
                            if (width == 1 or width > 16 or (width == 0 and key == .@"--draft")) return error.BadBlockSize;
                            if (key == .@"--draft") o.width = width else o.lookup = width;
                        },
                        else => unreachable,
                    }
                },
            }
        }
        if (args.len > i + 1) return error.ExpectedOnePrompt;
        if (i < args.len) o.text = args[i];
        if (o.text == null and !o.update and !o.repack) return error.MissingPrompt;
        if (o.count == 0 or o.count > L.limit) return error.BadTokenCount;
        if (o.greedy and o.seed != null) return error.ConflictingSamplingOptions;
        return o;
    }
};

// Find the longest recent suffix, preferring the latest match. The
// search and extension are bounded even for a million-token prompt.
// block[0] is the last committed token. Overlap allows periodic text.
fn lookup(history: []const u32, block: []u32) usize {
    if (block.len < 2 or history.len < 3) return 1;
    const end = history.len;
    const limit = @min(16, end - 1);
    var best: usize = 1;
    var period: usize = 0;
    for (1..@min(end - 1, 16385)) |gap| {
        if (history[end - 1 - gap] != block[0]) continue;
        var len: usize = 1;
        while (len < limit and gap + len < end and history[end - gap - len - 1] == history[end - len - 1]) len += 1;
        if (len <= best) continue;
        best = len;
        period = gap;
        if (best == limit) break;
    }
    if (period == 0) return 1;
    const count = @min(block.len, 1 + best * 2);
    for (block[1..count], 0..) |*id, i| id.* = history[end - period + i % period];
    return count;
}

// After one substitution the remaining copy may still line up. Only
// extend a pair if it agrees, and score these guesses separately.
fn resumeCopy(spec: *Predictor.Spec, costs: @TypeOf(tune.spec_us), window: []u32, pair: usize, tail: []const u32) usize {
    if (tail.len == 0 or (pair == 2 and window[1] != tail[0])) return pair;
    @memmove(window[1..][0..tail.len], tail);
    return @max(pair, spec.select(costs, window[0 .. 1 + tail.len]));
}

fn current(io: Io, path: Str) !?L.Header {
    const f = Io.Dir.cwd().openFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer f.close(io);
    return try L.Header.read(io, f);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len == 1 or std.mem.eql(u8, args[1], "--help")) return Io.File.stdout().writeStreamingAll(io, usage);
    const bench = std.mem.eql(u8, args[1], "bench");
    if (bench or std.mem.eql(u8, args[1], "check")) {
        const sub = if (bench) args[2..] else args[1..];
        const check = sub.len != 0 and std.mem.eql(u8, sub[0], "check");
        const help = if (check) Bench.check_usage else Bench.usage;
        const options = if (check) sub[1..] else sub;
        if (options.len == 1 and std.mem.eql(u8, options[0], "--help")) return Io.File.stdout().writeStreamingAll(io, help);
        const b = Bench.parse(a, sub) catch |err| {
            std.debug.print("{s}", .{help});
            return err;
        };
        return b.run(a, io, generate);
    }
    const o = Options.parse(args) catch |err| {
        std.debug.print("{s}", .{usage});
        return err;
    };
    const old = current(io, o.file) catch |err| switch (err) {
        error.IncompatiblePack => if (o.update) null else return err,
        else => return err,
    };
    if (old == null and o.repack and !o.update) return error.FileNotFound;
    if (old == null or o.update) try hub.update(init, o.file, old);
    if (o.repack) try @import("pack.zig").repack(io, o.file);
    if (o.repack and !o.update and o.text == null) return;
    var draft: ?Draft = if (o.width > 1) try hub.assistant(a, io, o.file, init) else null;
    defer if (draft) |*d| d.map.destroy(io);
    if (o.text == null) return;
    const file = try Io.Dir.cwd().openFile(io, o.file, .{});
    defer file.close(io);
    const head = try L.Header.read(io, file);
    try generate(a, io, file, head, o, if (draft) |*d| d else null, null);
}

fn generate(a: std.mem.Allocator, io: Io, file: Io.File, head: L.Header, o: Options, draft: ?*Draft, trace: ?*Bench.Trace) !void {
    const t = blk: {
        const bytes = try std.heap.page_allocator.alloc(u8, head.tokenizer_len);
        defer std.heap.page_allocator.free(bytes);
        try L.readAt(io, file, L.tok_start, bytes);
        break :blk try Tokenizer.init(a, bytes);
    };
    const chat = !o.raw;
    const ids = try t.prompt(a, o.text.?, chat);
    if (ids.len + o.count - 1 > L.limit) return error.ContextExceeded;
    const capacity = ids.len + o.count - 1;
    const extra = if (draft) |d| try d.reset(a, capacity) else 0;
    const ram = o.ram orelse blk: {
        const plan = host.memory(io);
        const budget = Engine.autoBudget(plan, capacity, extra);
        if (o.verbose) std.debug.print("auto RAM  {d} MiB available  {d} MiB budget\n", .{ plan.available >> 20, budget >> 20 });
        break :blk budget;
    };
    var e: Engine = undefined;
    const width = o.lookupWidth();
    const predictor = if (width == 2 and draft == null) try a.create(Predictor) else null;
    if (predictor) |p| {
        p.* = .{ .space = t.ranks.get(" ") orelse return error.InvalidTokenizer };
        for (ids) |id| p.push(id);
    }
    const auto = o.lookup == null and predictor != null;
    const wide = auto and tune.spec_us[0] != 0;
    const lookup_limit = if (wide) Predictor.Spec.max_width else width;
    const history = if (wide or (width >= 2 and predictor == null)) try a.alloc(u32, capacity) else null;
    if (history) |h| @memcpy(h[0..ids.len], ids);
    try e.init(a, io, file, head, ids.len, capacity, ram -| extra, @max(o.width, lookup_limit), draft != null);
    defer e.deinit();
    if (o.ram == null) e.weights.automatic = .{ .allocator = a, .fixed = Engine.kvBytes(capacity) + extra };
    if (!o.greedy) e.sampler.seed = o.seed orelse blk: {
        var seed: u64 = undefined;
        io.random(std.mem.asBytes(&seed));
        break :blk seed;
    };
    const dump = if (o.logits != null or (trace != null and trace.?.check)) try std.heap.page_allocator.alloc(f32, L.vocab) else null;
    defer if (dump) |buffer| std.heap.page_allocator.free(buffer);
    e.dump = dump;
    const mapped = e.weights.mapped;
    if (o.verbose) {
        if (head.stripes() != L.striped) std.debug.print("use --repack to switch to the tuned {s} layout\n", .{&L.pack_magic});
        std.debug.print("{s}  {d}/{d} workers (decode/prefill)  {d} B x {d} rows (decode)  {s} pack  {d} MiB mapped  {d} MiB buffers\n", .{ &head.revision, tune.decode.workers, tune.prompt.workers, tune.decode.bytes, L.rows, &head.magic, mapped >> 20, if (e.weights.cold < L.parts.len) @as(usize, tune.slab * 2) >> 20 else 0 });
        std.debug.print("prompt {d} tokens\n", .{ids.len});
        if (e.sampler.seed) |seed| std.debug.print("temperature 1.0  top-k 64  top-p 0.95  seed {d}\n", .{seed});
    }
    if (trace) |b| b.start(&e, ids.len, ram);
    // The serial check also exercises the prompt/decode KV boundary.
    const split = trace != null and trace.?.check and o.lookup == 0;
    while (e.pos < ids.len) {
        const limit = if (split and e.pos + 1 < ids.len) ids.len - 1 else ids.len;
        const end = @min(limit, e.pos + e.batch);
        const block = ids[e.pos..end];
        try e.forward(block, if (end == ids.len) .{ .rank = 1 } else .none);
        if (trace) |b| b.result.prompt.passes += 1;
        if (draft) |d| d.recordPrompt(&e, block.len, ids.len);
    }
    if (o.count > 1 and e.weights.useLocks()) {
        const start = if (trace != null) Io.Timestamp.now(io, .awake) else undefined;
        e.weights.beginDecode(if (draft) |d| d.dense() else @splat(&.{}));
        if (trace) |b| b.result.lock_ns = @intCast(start.untilNow(io, .awake).toNanoseconds());
    }
    e.dump = null;
    if (o.logits) |path| {
        const out = try Io.Dir.cwd().createFile(io, path, .{ .exclusive = true });
        defer out.close(io);
        const scores = dump.?;
        if (@import("builtin").cpu.arch.endian() == .big) {
            for (std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(scores))) |*v| v.* = @byteSwap(v.*);
        }
        try out.writeStreamingAll(io, std.mem.sliceAsBytes(scores));
    }
    var block: [16]u32 = undefined;
    var pieces: [block.len]Str = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &.{});
    var n: usize = 0;
    var proposed: usize = 0;
    var accepted: usize = 0;
    var passes: usize = 0;
    var available: usize = 1;
    var spec: Predictor.Spec = .{};
    var retry: Predictor.Spec = .{};
    var copied: usize = 0;
    var timing: Predictor.Timing = .{};
    const reads = e.weights.read_bytes;
    const faults = if (o.verbose) host.pageIns() else 0;
    const decode_start = if (o.verbose) Io.Timestamp.now(io, .awake) else undefined;
    outer: while (true) {
        var carry: ?u32 = null;
        var tail: []const u32 = &.{};
        var row: usize = 0;
        for (0..available) |i| {
            const selected = try e.draw(available, row, n);
            const id = selected.id;
            const next: ?usize = if (e.cache.tree) |*tree|
                tree.child(row, block[0..available], id)
            else if (i + 1 < available and id == block[i + 1]) i + 1 else null;
            const matched = next != null;
            accepted += @intFromBool(matched);
            if (wide) {
                spec.observe(id, block[i + 1 .. available]);
                retry.observe(id, block[i + 1 .. available]);
            }
            if (o.verbose) std.debug.print("token {d}  logit {d:.4}\n", .{ id, Sampler.cap(selected.raw) });
            const stop = id == Tokenizer.eot or id == Tokenizer.eos or (chat and id == Tokenizer.eom);
            if (trace) |b| {
                b.draw(&e, id, if (stop) null else t.pieces[id]);
            } else {
                // Emit the committed prefix in one write before the next model pass.
                if (!stop) pieces[i] = t.pieces[id];
                if (stop or !matched or n + 1 == o.count)
                    try stdout.interface.writeVecAll(pieces[0..if (stop) i else i + 1]);
            }
            if (stop) break :outer;
            n += 1;
            if (n == o.count) break :outer;
            if (predictor) |p| p.push(id);
            if (history) |h| h[ids.len + n - 1] = id;
            if (!matched) {
                // Row one followed a rejected token. Its draw is only a
                // proposal for the same position in the next target pass.
                if (predictor != null and i + 1 < available and n + 1 < o.count) {
                    carry = (try e.draw(available, i + 1, n)).id;
                    if (i + 2 < copied) tail = block[i + 2 .. copied];
                }
                if (e.pos > ids.len) {
                    e.pos -= available - (i + 1);
                    if (draft) |d| {
                        const start = if (trace) |b| b.begin(&e, .record, i + 1) else undefined;
                        if (row != i) {
                            e.compact(e.pos - (i + 1), row);
                            if (trace) |b| b.result.side_paths += 1;
                        }
                        d.record(&e, i + 1);
                        if (trace) |b| _ = b.end(&e, .record, start);
                    }
                }
                block[0] = id;
                break;
            }
            row = next.?;
        }
        e.cache.tree = null;
        const left = o.count - n;
        const window = block[0..@min(lookup_limit, left)];
        const count = if (history) |h| lookup(h[0 .. ids.len + n], window) else 1;
        available = if (wide) spec.select(tune.spec_us, window[0..count]) else count;
        // Only a verified exact copy can seed a retry. A lookup miss
        // leaves the old tail intact, even if the pair rewrites slot 1.
        copied = if (wide and available > 1) count else 0;
        if (available == 1) {
            if (predictor) |p| available = p.propose(window, carry, if (auto) timing.price(tune.verify_us, e.pos) else null);
            if (count == 1) available = resumeCopy(&retry, tune.spec_us, window, available, tail);
        }
        if (available == 1 and left > 1 and draft != null) {
            available = @min(o.width, left);
            const start = if (trace) |b| b.begin(&e, .draft, available) else undefined;
            try draft.?.propose(&e, block[0..available], n);
            if (trace) |b| {
                if (e.cache.tree != null) b.result.branches += 1;
                _ = b.end(&e, .draft, start);
            }
        }
        proposed += available - 1;
        passes += 1;
        const start = if (trace) |b| b.begin(&e, .target, available) else if (auto) Io.Timestamp.now(io, .awake) else undefined;
        try e.forward(block[0..available], .{ .rank = available });
        if (auto or trace != null) {
            const elapsed = if (trace) |b| b.end(&e, .target, start) else start.untilNow(io, .awake);
            if (auto) timing.record(e.weights.mapped, available, elapsed.toMicroseconds());
        }
    }
    if (trace) |b| return b.finish(&e, dump, passes, accepted, proposed);
    try Io.File.stdout().writeStreamingAll(io, "\n");
    if (o.verbose) {
        // The first draw comes from prefill. Count the stop decision, if any.
        const draws = n - @intFromBool(n == o.count);
        const us = decode_start.untilNow(io, .awake).toMicroseconds();
        const rate = @as(f64, @floatFromInt(draws)) * 1e6 / @as(f64, @floatFromInt(@max(1, us)));
        std.debug.print("decode {d} draws in {d} us  {d:.3} tok/s  {d} MiB streamed  {d} page-ins  {d} passes\n", .{
            draws, us, rate, (e.weights.read_bytes - reads) >> 20, host.pageIns() -| faults, passes,
        });
        e.weights.report(mapped, "");
        if (e.weights.read_bytes != 0) std.debug.print("streamed {d} MiB\n", .{e.weights.read_bytes >> 20});
        if (proposed != 0 or predictor != null) {
            const method = if (draft != null) "draft" else "lookup";
            std.debug.print("{s} accepted {d}/{d}\n", .{ method, accepted, proposed });
        }
        if (e.cache.spill != null) std.debug.print("KV read {d} bytes\n", .{e.cache.spill_read});
    }
}

test {
    _ = Bench;
    _ = Tokenizer;
    _ = L;
    _ = Engine;
    _ = host;
    _ = Draft;
    _ = Sampler;
    _ = Predictor;
    _ = @import("attention.zig");
    _ = @import("q4.zig");
    _ = @import("pack.zig");
    _ = @import("weights.zig");
    _ = @import("locks.zig");
    _ = @import("tune.zig");
}

test "lookup matches prior text, overlaps periods and bounds speculative width" {
    var b: [16]u32 = undefined;
    b[0] = 2;
    try std.testing.expectEqual(1, lookup(&.{ 1, 2 }, &b));
    try std.testing.expectEqual(1, lookup(&.{ 1, 2, 0, 2 }, &b));
    try std.testing.expectEqual(4, lookup(&.{ 1, 2, 3, 4, 5, 1, 2 }, b[0..4]));
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4, 5 }, b[0..4]);
    try std.testing.expectEqual(7, lookup(&.{ 1, 2, 1, 2, 1, 2 }, b[0..7]));
    try std.testing.expectEqualSlices(u32, &.{ 2, 1, 2, 1, 2, 1, 2 }, b[0..7]);
    try std.testing.expectEqual(1, lookup(&.{ 2, 2, 2 }, b[0..1]));
    try std.testing.expectError(error.BadBlockSize, Options.parse(&.{ "muze", "--lookup", "17", "x" }));
}

test "resume an interrupted copy without displacing a conflicting pair" {
    const costs = [5]u32{ 100, 101, 105, 200, 400 };
    var s: Predictor.Spec = .{};
    var b = [_]u32{ 9, 8, 3, 4, 5, 6 };
    try std.testing.expectEqual(2, resumeCopy(&s, costs, b[0..5], 2, b[2..]));
    try std.testing.expectEqual(8, b[1]);
    try std.testing.expect(s.pending == null);
    b[1] = 3;
    try std.testing.expectEqual(4, resumeCopy(&s, costs, b[0..5], 2, b[2..]));
    try std.testing.expectEqualSlices(u32, &.{ 9, 3, 4, 5, 6 }, b[0..5]);
    s.observe(7, b[1..4]);
    try std.testing.expectEqual(1, s.trials);
    try std.testing.expectEqual(0, s.hits);
    try std.testing.expectEqual(1, resumeCopy(&s, costs, b[0..1], 1, &.{}));
    try std.testing.expectEqual(2, resumeCopy(&s, costs, b[0..2], 1, b[3..4]));
    try std.testing.expectEqual(5, b[1]);
}

test "continuation limits in tokens and multiples of 1024" {
    inline for (.{ "32768", "32k", "32K" }) |value| {
        const o = try Options.parse(&.{ "muze", "--lookup", "2", "-n", value, "x" });
        try std.testing.expectEqual(32768, o.count);
    }
    try std.testing.expectEqual(L.limit, (try Options.parse(&.{ "muze", "-n", "1024K", "x" })).count);
    inline for (.{ "0K", "1025k", "4294967295K" }) |value|
        try std.testing.expectError(error.BadTokenCount, Options.parse(&.{ "muze", "-n", value, "x" }));
    try std.testing.expectError(error.InvalidCharacter, Options.parse(&.{ "muze", "-n", "K", "x" }));
}

test "download prepares only the default pack" {
    const o = try Options.parse(&.{ "muze", "download" });
    try std.testing.expectEqualStrings("muze.bin", o.file);
    try std.testing.expect(o.text == null and !o.update and !o.repack);
    try std.testing.expectError(error.UnexpectedArgument, Options.parse(&.{ "muze", "download", "--update" }));
    try std.testing.expectError(error.UnexpectedArgument, Options.parse(&.{ "muze", "download", "--model", "file" }));
    try std.testing.expectEqualStrings("download", (try Options.parse(&.{ "muze", "--", "download" })).text.?);
}

test "CLI separates prompts and tuning from runtime flags" {
    const o = try Options.parse(&.{ "muze", "--ram", "0", "--draft", "4", "--", "-2" });
    try std.testing.expectEqualStrings("-2", o.text.?);
    try std.testing.expectEqual(@as(usize, 0), o.ram.?);
    try std.testing.expectEqual(@as(usize, 4), o.width);
    try std.testing.expectError(error.BadBlockSize, Options.parse(&.{ "muze", "--draft", "17", "x" }));
    try std.testing.expectError(error.MissingPrompt, Options.parse(&.{ "muze", "--verbose" }));
}

test "sampling defaults and seed parsing" {
    const o = try Options.parse(&.{ "muze", "text" });
    try std.testing.expect(!o.greedy and o.seed == null);
    try std.testing.expectEqual(@as(?u64, 0), (try Options.parse(&.{ "muze", "--seed", "0", "text" })).seed);
    try std.testing.expectError(error.ConflictingSamplingOptions, Options.parse(&.{ "muze", "--greedy", "--seed", "123", "text" }));
}

test "automatic lookup respects explicit widths, draft and short limits" {
    const auto = try Options.parse(&.{ "muze", "x" });
    try std.testing.expect(auto.lookup == null);
    try std.testing.expectEqual(if (tune.verify_us[0][0] == 0) @as(usize, 0) else 2, auto.lookupWidth());
    try std.testing.expectEqual(0, (try Options.parse(&.{ "muze", "--lookup", "0", "x" })).lookupWidth());
    try std.testing.expectEqual(0, (try Options.parse(&.{ "muze", "-n", "2", "x" })).lookupWidth());
    try std.testing.expectEqual(0, (try Options.parse(&.{ "muze", "--draft", "4", "x" })).lookupWidth());
    try std.testing.expectEqual(2, (try Options.parse(&.{ "muze", "--draft", "4", "--lookup", "2", "x" })).lookupWidth());
    try std.testing.expectEqual(16, (try Options.parse(&.{ "muze", "--lookup", "16", "x" })).lookupWidth());
    try std.testing.expectError(error.BadBlockSize, Options.parse(&.{ "muze", "--lookup", "1", "x" }));
    try std.testing.expectError(error.BadBlockSize, Options.parse(&.{ "muze", "--draft", "0", "x" }));
}
