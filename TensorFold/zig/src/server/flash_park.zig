//! GET /admin/resident and POST /admin/park for the one flashnext process.
//! An empty TF_PARK_TOKEN serves the routes. A set token requires Authorization: Bearer.
const std = @import("std");
const http_body = @import("http_body.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const park = @import("engine_api").flash_park;

const Allocator = std.mem.Allocator;

fn token() []const u8 {
    const raw = std.c.getenv("TF_PARK_TOKEN") orelse "";
    return std.mem.span(raw);
}

fn authorized(conn: *Conn) bool {
    const expect = token();
    if (expect.len == 0) return true;
    const header = conn.header("authorization") orelse return false;
    const prefix = "Bearer ";
    if (!std.mem.startsWith(u8, header, prefix)) return false;
    return std.mem.eql(u8, header[prefix.len..], expect);
}

fn refuse(conn: *Conn) void {
    conn.sendJson(401, "{\"error\":{\"message\":\"unauthorized\"}}");
}

fn memAvailable(srv: *Server, a: Allocator) u64 {
    var file = std.Io.Dir.cwd().openFile(srv.io, "/proc/meminfo", .{}) catch return 0;
    defer file.close(srv.io);
    var buf: [4096]u8 = undefined;
    var reader = file.readerStreaming(srv.io, &buf);
    const text = reader.interface.allocRemaining(a, .limited(1 << 16)) catch return 0;
    defer a.free(text);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const prefix = "MemAvailable:";
        if (!std.mem.startsWith(u8, line, prefix)) continue;
        const rest = std.mem.trim(u8, line[prefix.len..], " \t");
        const kb = std.fmt.parseInt(u64, std.mem.trim(u8, rest[0 .. std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len], " \t"), 10) catch return 0;
        return kb * 1024;
    }
    return 0;
}

pub fn get(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!authorized(conn)) return refuse(conn);
    const ops = park.current() orelse {
        conn.sendJson(404, "{\"error\":{\"message\":\"unknown path /admin/resident\"}}");
        return;
    };
    const mask: u32 = if (ops.resident(ops.ctx)) 1 else 0;
    const body = std.fmt.allocPrint(a, "{{\"resident_mask\":{d},\"generating\":{d},\"lock\":false}}", .{ mask, srv.generating.load(.seq_cst) }) catch return;
    conn.sendJson(200, body);
}

pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!consume(conn, a)) return;
    if (!authorized(conn)) return refuse(conn);
    const ops = park.current() orelse {
        conn.sendJson(404, "{\"error\":{\"message\":\"unknown path /admin/park\"}}");
        return;
    };
    if (srv.generating.load(.seq_cst) != 0) {
        conn.sendJsonWith(503, "{\"ok\":false}", &.{.{ "Retry-After", "5" }});
        return;
    }
    ops.shed(ops.ctx) catch |err| {
        if (err == error.Busy) {
            conn.sendJsonWith(503, "{\"ok\":false}", &.{.{ "Retry-After", "5" }});
            return;
        }
        const body = std.fmt.allocPrint(a, "{{\"ok\":false,\"error\":\"{s}\"}}", .{@errorName(err)}) catch return;
        conn.sendJson(500, body);
        return;
    };
    const avail = memAvailable(srv, a);
    const body = std.fmt.allocPrint(a, "{{\"ok\":true,\"mask\":0,\"resident_mask\":0,\"mem_available\":{d}}}", .{avail}) catch return;
    conn.sendJson(200, body);
}

fn consume(conn: *Conn, a: Allocator) bool {
    const body = http_body.read(conn, a, http_body.limit) catch {
        conn.close = true;
        conn.sendError(a, 500, "out of memory", null) catch {};
        return false;
    };
    switch (body) {
        .ok => return true,
        .refused => |message| {
            conn.sendError(a, 400, message, null) catch {};
            return false;
        },
    }
}
