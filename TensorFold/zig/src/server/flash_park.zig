//! GET /admin/resident, POST /admin/park, and auto peer-park/unpark for the single flashnext process.
//! An empty TF_PARK_TOKEN serves the routes. A set token requires Authorization: Bearer.
const std = @import("std");
const http_body = @import("http_body.zig");
const cache_flush = @import("cache_flush.zig");
const stream = @import("benchmark_stream.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const park = @import("engine_api").flash_park;

const Allocator = std.mem.Allocator;

var wake_mutex: std.Io.Mutex = .init;

fn env(name: [*:0]const u8) []const u8 {
    const raw = std.c.getenv(name) orelse return "";
    return std.mem.span(raw);
}

fn token() []const u8 {
    return env("TF_PARK_TOKEN");
}

fn holderName() []const u8 {
    const h = env("TF_PARK_HOLDER");
    return if (h.len == 0) "qwen" else h;
}

fn autoLoad() bool {
    return !std.mem.eql(u8, env("TF_PARK_AUTO"), "0");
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

fn nodesBody(buf: []u8) ![]u8 {
    const raw_nodes = env("TF_PARK_NODES");
    const nodes_csv = if (raw_nodes.len == 0) "spark-sgta,spark-s0" else raw_nodes;
    var n: usize = 0;
    const head = "{\"nodes\":[";
    if (head.len > buf.len) return error.NoSpace;
    @memcpy(buf[0..head.len], head);
    n = head.len;
    var first = true;
    var parts = std.mem.splitScalar(u8, nodes_csv, ',');
    while (parts.next()) |part| {
        const item = std.mem.trim(u8, part, " \t");
        if (item.len == 0) continue;
        if (!first) {
            if (n + 1 > buf.len) return error.NoSpace;
            buf[n] = ',';
            n += 1;
        }
        first = false;
        if (n + item.len + 2 > buf.len) return error.NoSpace;
        buf[n] = '"';
        n += 1;
        @memcpy(buf[n..][0..item.len], item);
        n += item.len;
        buf[n] = '"';
        n += 1;
    }
    const tail = std.fmt.bufPrint(buf[n..], "],\"holder\":\"{s}\"}}", .{holderName()}) catch return error.NoSpace;
    return buf[0 .. n + tail.len];
}

fn postPeer(srv: *Server, a: Allocator, base: []const u8, body: []const u8) !void {
    var url_buf: [384]u8 = undefined;
    const url = std.fmt.bufPrint(&url_buf, "{s}/admin/park", .{std.mem.trimEnd(u8, base, "/")}) catch return error.BadPeer;
    var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = srv.io };
    defer client.deinit();
    const tok = token();
    var attempt: u8 = 0;
    while (attempt < 100) : (attempt += 1) {
        const got = stream.fetch(a, srv.io, &client, .{
            .method = .POST,
            .url = url,
            .body = body,
            .token = if (tok.len == 0) null else tok,
            .limit = 4096,
            .timeout_s = 1800,
        });
        if (got.failed == .network) {
            std.log.info("flash park: peer {s} is not up; leaving it", .{base});
            return;
        }
        if (got.status == 200) return;
        if (got.status == 409 or got.status == 503) {
            std.Io.sleep(srv.io, .fromMilliseconds(3000), .awake) catch {};
            continue;
        }
        std.log.warn("flash park: peer {s} returned {d}", .{ base, got.status });
        return error.PeerParkFailed;
    }
    return error.PeerBusy;
}

fn parkPeers(srv: *Server, a: Allocator) !void {
    const peers = env("TF_PARK_PEERS");
    if (peers.len == 0) return;
    var body_buf: [384]u8 = undefined;
    const body = try nodesBody(&body_buf);
    var parts = std.mem.splitScalar(u8, peers, ',');
    while (parts.next()) |part| {
        const base = std.mem.trim(u8, part, " \t");
        if (base.len == 0) continue;
        try postPeer(srv, a, base, body);
    }
}

/// Ensures weights are resident before serving a request, auto-parking peers first when configured.
pub fn prepare(srv: *Server, a: Allocator) !void {
    const ops = park.current() orelse return;
    if (ops.resident(ops.ctx)) return;
    wake_mutex.lockUncancelable(srv.io);
    defer wake_mutex.unlock(srv.io);
    if (ops.resident(ops.ctx)) return;
    if (!autoLoad()) return error.Parked;
    std.log.info("flash park: auto-loading weights (parking peers first)", .{});
    try parkPeers(srv, a);
    try ops.restore(ops.ctx);
}

pub fn writeMetrics(w: *std.Io.Writer) !void {
    const ops = park.current() orelse return;
    const is_res = ops.resident(ops.ctx);
    const parked: u32 = if (is_res) 0 else 1;
    const mask: u32 = if (is_res) 1 else 0;
    try w.print("# HELP tensorfold:parked 1 when model weights are parked (shed from GPU), 0 when resident.\n# TYPE tensorfold:parked gauge\ntensorfold:parked {d}\n# HELP tensorfold:resident_mask Bitmask of resident TP ranks (0 when parked).\n# TYPE tensorfold:resident_mask gauge\ntensorfold:resident_mask {d}\n", .{ parked, mask });
}

pub fn get(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!authorized(conn)) return refuse(conn);
    const ops = park.current() orelse {
        conn.sendJson(404, "{\"error\":{\"message\":\"unknown path /admin/resident\"}}");
        return;
    };
    const is_res = ops.resident(ops.ctx);
    const mask: u32 = if (is_res) 1 else 0;
    const body = std.fmt.allocPrint(a, "{{\"resident_mask\":{d},\"parked\":{s},\"generating\":{d},\"lock\":false}}", .{ mask, if (is_res) "false" else "true", srv.generating.load(.seq_cst) }) catch return;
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
    wake_mutex.lockUncancelable(srv.io);
    defer wake_mutex.unlock(srv.io);
    if (srv.generating.load(.seq_cst) != 0) {
        conn.sendJsonWith(503, "{\"ok\":false}", &.{.{ "Retry-After", "5" }});
        return;
    }
    // Release any kept prompt cache states (up to PROMPT_CACHE_GIB) before shedding weights.
    _ = cache_flush.answer(srv.gpa, srv.io, a, srv.engine, 30_000) catch {};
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
