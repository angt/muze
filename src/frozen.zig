// The development build needs the cache reader, never the kernel search.
pub fn main(init: @import("std").process.Init) !void {
    try @import("tune.zig").configure(init, true);
}
