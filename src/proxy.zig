// Zig 0.17.1's HTTP CONNECT returns the plain connection. Tunnel below
// std.http so it still performs the normal end-to-end TLS handshake.
const std = @import("std");
const Io = std.Io;
const Host = Io.net.HostName;
const Ip = Io.net.IpAddress;
var base: Io = undefined;
var table: Io.VTable = undefined;
var proxy: *std.http.Client.Proxy = undefined;
var hosts: [64][Host.max_len]u8 = undefined;
var names: [64][]const u8 = undefined;
var count: u8 = 0;
var lock: Io.Mutex = .init;

pub fn setup(init: std.process.Init) !Io {
    var c: std.http.Client = .{ .io = init.io, .allocator = init.gpa };
    defer c.deinit();
    try c.initDefaultProxies(init.arena.allocator(), init.environ_map);
    proxy = c.https_proxy orelse return init.io;
    if (proxy.protocol != .plain or proxy.authorization != null) return error.UnsupportedProxy;
    base = init.io;
    table = base.vtable.*;
    table.netLookup = lookup;
    table.netConnectIp = connect;
    return .{ .vtable = &table, .userdata = base.userdata };
}

fn lookup(_: ?*anyopaque, host: Host, q: *Io.Queue(Host.LookupResult), o: Host.LookupOptions) Host.LookupError!void {
    defer q.close(base);
    lock.lockUncancelable(base);
    defer lock.unlock(base);
    const id = for (names[0..count], 0..) |name, i| {
        if (std.mem.eql(u8, name, host.bytes)) break @as(u8, @intCast(i));
    } else blk: {
        if (count == names.len) return error.UnknownHostName;
        const id = count;
        count += 1;
        @memcpy(hosts[id][0..host.bytes.len], host.bytes);
        names[id] = hosts[id][0..host.bytes.len];
        break :blk id;
    };
    q.putOneUncancelable(base, .{ .address = .{ .ip4 = .{ .bytes = .{ 0, 0, 0, id }, .port = o.port } } }) catch unreachable;
}

fn connect(_: ?*anyopaque, ip: *const Ip, opts: Ip.ConnectOptions) Ip.ConnectError!Io.net.Socket {
    if (ip.* != .ip4 or !std.mem.eql(u8, ip.ip4.bytes[0..3], &.{ 0, 0, 0 })) return error.ConnectionRefused;
    lock.lockUncancelable(base);
    const host = if (ip.ip4.bytes[3] < count) names[ip.ip4.bytes[3]] else "";
    lock.unlock(base);
    if (host.len == 0) return error.ConnectionRefused;
    const s = proxy.host.connect(base, proxy.port, opts) catch return error.ConnectionRefused;
    errdefer s.close(base);
    var buf: [4096]u8 = undefined;
    var w = s.writer(base, &buf);
    w.interface.print("CONNECT {s}:{d} HTTP/1.1\r\nHost: {s}:{d}\r\n\r\n", .{ host, ip.ip4.port, host, ip.ip4.port }) catch return error.ConnectionRefused;
    w.interface.flush() catch return error.ConnectionRefused;
    var n: usize = 0;
    while (n < buf.len) {
        var parts = [_][]u8{buf[n..]};
        const got = s.read(base, &parts) catch return error.ConnectionRefused;
        if (got == 0) break;
        n += got;
        if (std.mem.endsWith(u8, buf[0..n], "\r\n\r\n") and n >= 12 and std.mem.eql(u8, buf[9..12], "200")) return s.socket;
    }
    return error.ConnectionRefused;
}
