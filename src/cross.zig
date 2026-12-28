// A cross build cannot benchmark the destination or pin its threads.
const std = @import("std");
pub const plan_id: ?u64 = null;
pub const page = std.heap.page_size_min;
pub const ram = 0;
pub const slab = 4 << 20;
pub const stripes = true;
pub const prefetch = 0;
pub const spins = 128;
pub const verify_us = [2][2]u32{ .{ 0, 0 }, .{ 0, 0 } };
pub const spec_us: [5]u32 = @splat(0);
pub const down5_rows = 0;
pub const cutoff = 2;
pub const prefill = 64;
pub const reader = 65535;
pub const cores: [4]u16 = @splat(reader);

pub const Heads = struct { heads: usize = 4, transpose: bool = false };
pub const Phase = struct { workers: usize = cores.len, rows: usize = 64, bytes: usize = 16, mode: []const u8, heads: usize = 4, transpose: bool = false, global: Heads = .{}, long: Heads = .{} };
pub const decode: Phase = .{ .mode = "stripe2" };
pub const prompt: Phase = .{ .mode = "stripe4" };
pub const pair = prompt;
pub fn phase(n: usize) Phase {
    return if (n < cutoff) decode else prompt;
}
