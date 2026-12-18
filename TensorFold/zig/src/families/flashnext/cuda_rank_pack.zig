//! Pre-packed per-rank `.tfrank` GPU weight slab serializer and parallel O_DIRECT + pinned-ring loader
//! for Flash Next (Qwen4).
//!
//! Layout (`TFRANKF1`):
//!   [0 .. 128)                     Header (magic, version, kind, config_hash, payload_blake3, offsets)
//!   [meta_off .. meta_off+meta_len) Fixed extern struct metadata (EngineMeta or MtpMeta)
//!   [blobs_off .. +blob_count*16)  BlobDesc array (payload_off, byte_len) sorted by payload_off
//!   [data_off .. EOF)              4 KiB-aligned contiguous payload (each buffer 256 B aligned),
//!                                  padded to 4 KiB at EOF for 100% aligned 16 MiB O_DIRECT preads.
//!
//! Environment variables (registered in platform/environment.zig):
//!   TF_FLASHNEXT_RANK_PACK         Directory (reads/writes rank{r}of{w}.tfrank & mtp.tfrank) or .tfrank file
//!   TF_FLASHNEXT_RANK_PACK_WRITE   1 to save .tfrank atomically after a safetensors load (default 0)
//!   TF_FLASHNEXT_RANK_PACK_THREADS 1..32 parallel O_DIRECT reader threads (default 8)
//!   TF_FLASHNEXT_RANK_PACK_VERIFY  1 to verify BLAKE3 digest during load (default 0)

const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const cuda = @import("cuda");
const embed = @import("cuda_embed.zig");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const mixed = @import("cuda_mixed_experts.zig");
const routed = @import("cuda_modelopt_experts.zig");
const Heads = @import("cuda_heads.zig").Heads;
const mtp_load = @import("cuda_mtp_load.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Blake3 = std.crypto.hash.Blake3;

pub const magic: [8]u8 = "TFRANKF1".*;
pub const version: u32 = 1;
pub const page: usize = 4096;
pub const blob_align: u64 = 256;
pub const chunk_bytes: usize = 16 * 1024 * 1024; // 16 MiB (exact multiple of 4 KiB)
const ring_cap: usize = 8; // 8 x 16 MiB = 128 MiB bounded pinned host ring

pub const Kind = enum(u32) {
    engine = 1,
    mtp = 2,
};

pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = version,
    kind: u32,
    config_hash: [32]u8,
    payload_blake3: [32]u8,
    meta_off: u64,
    meta_len: u64,
    blobs_off: u64,
    blob_count: u64,
    data_off: u64,
    total_gpu_bytes: u64,
    data_file_bytes: u64,
};

pub const BlobDesc = extern struct {
    payload_off: u64,
    byte_len: u64,
};

const ProjMeta = extern struct {
    w_blob: u32,
    s_blob: u32,
    b_blob: u32,
    has_native: u8,
    native_mode: u8,
    codes_src: u8, // 0=zero, 1=w, 2=s, 3=b
    scales_src: u8, // 0=zero, 1=w, 2=s, 3=b
    n: u64,
    k: u64,
    codes_off: u64,
    scales_off: u64,
    native_scale: f32,
    native_act: f32,
    native_n: u32,
    native_k: u32,
    native_npad: u32,
    native_sk: u32,
};

const HcMeta = extern struct {
    scale_blob: u32,
    _pad: u32 = 0,
    down: ProjMeta,
    up: ProjMeta,
    n_down: u64,
    has_inj: u64,
};

const MixedMeta = extern struct {
    up_blob: u32,
    down_blob: u32,
    up_scale_blob: u32,
    down_scale_blob: u32,
    width: u64,
    dims: u64,
    count: u64,
    first: u64,
    format: u8,
    has_shared_gu: u8,
    split_shared: u8,
    _pad: [5]u8 = @splat(0),
    shared: [3]ProjMeta,
    shared_gu: ProjMeta,
    rank: u64,
    world: u64,
    shared_width: u64,
};

const LayerMeta = extern struct {
    attn_hc: HcMeta,
    mlp_hc: HcMeta,
    proj: ProjMeta,
    out: ProjMeta,
    router_blob: u32,
    cw_blob: u32,
    a_log_blob: u32,
    dt_blob: u32,
    norm_blob: u32,
    q_scale_blob: u32,
    k_scale_blob: u32,
    i_scale_blob: u32,
    ik_scale_blob: u32,
    nk_blob: u32,
    nq_blob: u32,
    nc_blob: u32,
    ple_cw_blob: u32,
    experts_up_blob: u32,
    experts_down_blob: u32,
    linear: u8,
    has_native_experts: u8,
    has_dense_cut: u8,
    _pad: u8 = 0,
    key: ProjMeta,
    val: ProjMeta,
    native_experts: MixedMeta,
    dense_cut_from: u64,
    dense_cut_to: u64,
    heads_nk: u32,
    heads_nv: u32,
    heads_q: u32,
    heads_kv: u32,
};

const EngineMeta = extern struct {
    eos: i64,
    n_layers: u32,
    rank: u32,
    world: u32,
    heads_nk: u32,
    heads_nv: u32,
    heads_q: u32,
    heads_kv: u32,
    table_w_blob: u32,
    table_s_blob: u32,
    table_b_blob: u32,
    table_dense: u8,
    _pad: [7]u8 = @splat(0),
    table_rows: u64,
    table_dims: u64,
    mixer: HcMeta,
    head_q: ProjMeta,
    layers: [wt.layers_n]LayerMeta,
};

const MtpMeta = extern struct {
    norm_e_blob: u32,
    norm_h_blob: u32,
    dense_head: u8,
    role: u8,
    _pad: [6]u8 = @splat(0),
    fc_e: ProjMeta,
    fc_h: ProjMeta,
    mixer: HcMeta,
    layer: LayerMeta,
    draft: ProjMeta,
};

pub const LoadedMtp = struct {
    norm_e: cuda.DeviceBuffer,
    norm_h: cuda.DeviceBuffer,
    fc_e: wt.Q4,
    fc_h: wt.Q4,
    mixer: wt.HcW,
    layer: load.Layer,
    draft: wt.Q4,
    dense_head: bool,
    role: mtp_load.Mode,
};

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn dupeZ(gpa: Allocator, s: []const u8) ![:0]u8 {
    const out = try gpa.allocSentinel(u8, s.len, 0);
    @memcpy(out, s);
    return out;
}

pub fn envPackDir() !?[]const u8 {
    return try sys.environment.path("TF_FLASHNEXT_RANK_PACK", sys.environment.Process.get(.{}, "TF_FLASHNEXT_RANK_PACK"));
}

pub fn envWriteEnabled() bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_RANK_PACK_WRITE", false) catch false;
}

fn envThreads() usize {
    const t = sys.environment.read(u32, "TF_FLASHNEXT_RANK_PACK_THREADS", 8) catch 8;
    return @max(@as(usize, 1), @min(@as(usize, 32), @as(usize, t)));
}

fn envVerify() bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_RANK_PACK_VERIFY", false) catch false;
}

fn resolveEnginePath(gpa: Allocator, base: []const u8, rank: usize, world: usize) ![]u8 {
    if (std.mem.endsWith(u8, base, ".tfrank")) return gpa.dupe(u8, base);
    var name_buf: [64]u8 = undefined;
    const fname = try std.fmt.bufPrint(&name_buf, "rank{d}of{d}.tfrank", .{ rank, world });
    return std.fs.path.join(gpa, &.{ base, fname });
}

fn resolveMtpPath(gpa: Allocator, base: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, base, ".tfrank")) {
        const stem = base[0 .. base.len - ".tfrank".len];
        return std.fmt.allocPrint(gpa, "{s}.mtp.tfrank", .{stem});
    }
    return std.fs.path.join(gpa, &.{ base, "mtp.tfrank" });
}

fn hashCheckpointFiles(h: *Blake3, gpa: Allocator, io: Io, model_dir: []const u8) !void {
    for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |fname| {
        const p = try std.fs.path.join(gpa, &.{ model_dir, fname });
        defer gpa.free(p);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, bytes.len, .little);
        h.update(fname);
        h.update(&len_le);
        h.update(bytes);
    }
}

fn hashFlag(h: *Blake3, name: []const u8, val: bool) void {
    h.update(name);
    h.update(&.{@intFromBool(val)});
}

fn hashU64(h: *Blake3, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}

fn envQmmfHalfBn() bool {
    const raw = std.c.getenv("TF_QMMF_HALF_BN") orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}

pub fn engineConfigHash(gpa: Allocator, io: Io, model_dir: []const u8, world: usize, rank: usize, widths: @import("cuda_widths.zig").Widths, norm_offset: f32) ![32]u8 {
    var h = Blake3.init(.{});
    h.update("TFRANKF1-ENGINE-V1");
    try hashCheckpointFiles(&h, gpa, io, model_dir);
    hashU64(&h, world);
    hashU64(&h, rank);
    hashU64(&h, widths.top_k);
    hashU64(&h, widths.shared);
    hashU64(&h, @as(u32, @bitCast(norm_offset)));
    const dense_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_DENSE_FP8", false) catch false;
    const hc_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_HC_FP8", dense_fp8) catch dense_fp8;
    const head_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_HEAD_FP8", false) catch false;
    const shard_head = sys.environment.read(bool, "TF_FLASHNEXT_SHARD_HEAD", false) catch false;
    const split_dense = sys.environment.read(bool, "TF_FLASHNEXT_SPLIT_DENSE", true) catch true;
    const moe_decode_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_MOE_DECODE_FP8", true) catch true;
    hashFlag(&h, "dense_fp8", dense_fp8);
    hashFlag(&h, "hc_fp8", hc_fp8);
    hashFlag(&h, "head_fp8", head_fp8);
    hashFlag(&h, "shard_head", shard_head);
    hashFlag(&h, "split_dense", split_dense);
    hashFlag(&h, "moe_decode_fp8", moe_decode_fp8);
    hashFlag(&h, "qmmf_half_bn", envQmmfHalfBn());
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn mtpConfigHash(gpa: Allocator, io: Io, model_dir: []const u8, widths: @import("cuda_widths.zig").Widths, role: mtp_load.Mode) ![32]u8 {
    var h = Blake3.init(.{});
    h.update("TFRANKF1-MTP-V1");
    try hashCheckpointFiles(&h, gpa, io, model_dir);
    hashU64(&h, widths.top_k);
    hashU64(&h, widths.shared);
    hashU64(&h, @intFromEnum(role));
    const dense_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_DENSE_FP8", false) catch false;
    const hc_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_HC_FP8", dense_fp8) catch dense_fp8;
    const moe_decode_fp8 = sys.environment.read(bool, "TF_FLASHNEXT_MOE_DECODE_FP8", true) catch true;
    hashFlag(&h, "dense_fp8", dense_fp8);
    hashFlag(&h, "hc_fp8", hc_fp8);
    hashFlag(&h, "moe_decode_fp8", moe_decode_fp8);
    hashFlag(&h, "qmmf_half_bn", envQmmfHalfBn());
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

// ---- Blob collector (serialization) --------------------------------------------------------------------------------

const BlobCollector = struct {
    gpa: Allocator,
    descs: std.ArrayList(BlobDesc) = .empty,
    srcs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    cursor: u64 = 0,
    total_gpu_bytes: u64 = 0,

    fn deinit(self: *BlobCollector) void {
        self.descs.deinit(self.gpa);
        self.srcs.deinit(self.gpa);
    }

    fn add(self: *BlobCollector, buf: cuda.DeviceBuffer) !u32 {
        const idx: u32 = @intCast(self.descs.items.len);
        if (buf.len == 0 or buf.ptr == 0) {
            try self.descs.append(self.gpa, .{ .payload_off = 0, .byte_len = 0 });
            try self.srcs.append(self.gpa, .{ .d = buf.d, .ptr = 0, .len = 0 });
            return idx;
        }
        const off = alignUp(self.cursor, blob_align);
        try self.descs.append(self.gpa, .{ .payload_off = off, .byte_len = buf.len });
        try self.srcs.append(self.gpa, buf);
        self.cursor = off + buf.len;
        self.total_gpu_bytes += buf.len;
        return idx;
    }

    fn ptrRef(p: wt.Q4, addr: u64) !struct { src: u8, off: u64 } {
        if (addr == 0) return .{ .src = 0, .off = 0 };
        if (p.w.len > 0 and addr >= p.w.ptr and addr < p.w.ptr + p.w.len)
            return .{ .src = 1, .off = addr - p.w.ptr };
        if (p.s.len > 0 and addr >= p.s.ptr and addr < p.s.ptr + p.s.len)
            return .{ .src = 2, .off = addr - p.s.ptr };
        if (p.b.len > 0 and addr >= p.b.ptr and addr < p.b.ptr + p.b.len)
            return .{ .src = 3, .off = addr - p.b.ptr };
        return error.UnsupportedPointerRef;
    }

    fn addProj(self: *BlobCollector, p: wt.Q4) !ProjMeta {
        const wb = try self.add(p.w);
        const sb = try self.add(p.s);
        const bb = try self.add(p.b);
        if (p.native) |nw| {
            const cr = try ptrRef(p, nw.codes);
            const sr = try ptrRef(p, nw.scales);
            return .{
                .w_blob = wb,
                .s_blob = sb,
                .b_blob = bb,
                .has_native = 1,
                .native_mode = @intFromEnum(nw.mode),
                .codes_src = cr.src,
                .scales_src = sr.src,
                .n = p.n,
                .k = p.k,
                .codes_off = cr.off,
                .scales_off = sr.off,
                .native_scale = nw.scale,
                .native_act = nw.act,
                .native_n = nw.n,
                .native_k = nw.k,
                .native_npad = nw.npad,
                .native_sk = nw.sk,
            };
        }
        return .{
            .w_blob = wb,
            .s_blob = sb,
            .b_blob = bb,
            .has_native = 0,
            .native_mode = 0,
            .codes_src = 0,
            .scales_src = 0,
            .n = p.n,
            .k = p.k,
            .codes_off = 0,
            .scales_off = 0,
            .native_scale = 1.0,
            .native_act = 0.0,
            .native_n = 0,
            .native_k = 0,
            .native_npad = 0,
            .native_sk = 0,
        };
    }

    fn addHc(self: *BlobCollector, hc: wt.HcW) !HcMeta {
        return .{
            .scale_blob = try self.add(hc.scale),
            .down = try self.addProj(hc.down),
            .up = try self.addProj(hc.up),
            .n_down = hc.n_down,
            .has_inj = hc.has_inj,
        };
    }

    fn addLayer(self: *BlobCollector, l: load.Layer) !LayerMeta {
        var mm: MixedMeta = std.mem.zeroes(MixedMeta);
        var has_ne: u8 = 0;
        if (l.native_experts) |ne| {
            if (ne.tfq3 != null or ne.tfq3_tables != null or ne.tfq4_tables != null or ne.tfq5 != null or ne.tfq5_tables != null)
                return error.UnsupportedTfqPack;
            has_ne = 1;
            mm.up_blob = try self.add(ne.experts.up);
            mm.down_blob = try self.add(ne.experts.down);
            mm.up_scale_blob = try self.add(ne.experts.up_scale);
            mm.down_scale_blob = try self.add(ne.experts.down_scale);
            mm.width = ne.experts.width;
            mm.dims = ne.experts.dims;
            mm.count = ne.experts.count;
            mm.first = ne.experts.first;
            mm.format = @intFromEnum(ne.experts.format);
            for (ne.shared, 0..) |sp, i| mm.shared[i] = try self.addProj(sp);
            if (ne.shared_gu) |gu| {
                mm.has_shared_gu = 1;
                mm.shared_gu = try self.addProj(gu);
            }
            mm.rank = ne.rank;
            mm.world = ne.world;
            mm.split_shared = @intFromBool(ne.split_shared);
            mm.shared_width = ne.shared_width;
        }
        return .{
            .attn_hc = try self.addHc(l.attn_hc),
            .mlp_hc = try self.addHc(l.mlp_hc),
            .proj = try self.addProj(l.proj),
            .out = try self.addProj(l.out),
            .router_blob = try self.add(l.router),
            .cw_blob = try self.add(l.cw),
            .a_log_blob = try self.add(l.a_log),
            .dt_blob = try self.add(l.dt),
            .norm_blob = try self.add(l.norm),
            .q_scale_blob = try self.add(l.q_scale),
            .k_scale_blob = try self.add(l.k_scale),
            .i_scale_blob = try self.add(l.i_scale),
            .ik_scale_blob = try self.add(l.ik_scale),
            .nk_blob = try self.add(l.nk),
            .nq_blob = try self.add(l.nq),
            .nc_blob = try self.add(l.nc),
            .ple_cw_blob = try self.add(l.ple_cw),
            .experts_up_blob = try self.add(l.experts_up),
            .experts_down_blob = try self.add(l.experts_down),
            .linear = @intFromBool(l.linear),
            .has_native_experts = has_ne,
            .has_dense_cut = @intFromBool(l.dense_cut != null),
            .key = try self.addProj(l.key),
            .val = try self.addProj(l.val),
            .native_experts = mm,
            .dense_cut_from = if (l.dense_cut) |c| c.from else 0,
            .dense_cut_to = if (l.dense_cut) |c| c.to else 0,
            .heads_nk = l.heads.nk,
            .heads_nv = l.heads.nv,
            .heads_q = l.heads.q,
            .heads_kv = l.heads.kv,
        };
    }
};

// ---- Reconstruction from loaded DeviceBuffers ----------------------------------------------------------------------

const BlobTake = struct {
    bufs: []cuda.DeviceBuffer,
    driver: *const cuda.Driver,

    fn take(self: *BlobTake, idx: u32) !cuda.DeviceBuffer {
        if (idx >= self.bufs.len) return error.BadRankPack;
        const b = self.bufs[idx];
        self.bufs[idx] = .{ .d = self.driver, .ptr = 0, .len = 0 };
        return b;
    }

    fn resolvePtr(p: wt.Q4, src: u8, off: u64) !u64 {
        return switch (src) {
            0 => 0,
            1 => if (off < p.w.len) p.w.ptr + off else error.BadRankPack,
            2 => if (off < p.s.len) p.s.ptr + off else error.BadRankPack,
            3 => if (off < p.b.len) p.b.ptr + off else error.BadRankPack,
            else => error.BadRankPack,
        };
    }

    fn takeProj(self: *BlobTake, m: ProjMeta) !wt.Q4 {
        var p: wt.Q4 = .{
            .w = try self.take(m.w_blob),
            .s = try self.take(m.s_blob),
            .b = try self.take(m.b_blob),
            .n = @intCast(m.n),
            .k = @intCast(m.k),
            .native = null,
        };
        if (m.has_native != 0) {
            const mode = std.enums.fromInt(cuda.qmmf.Mode, m.native_mode) orelse return error.BadRankPack;
            p.native = .{
                .mode = mode,
                .codes = try resolvePtr(p, m.codes_src, m.codes_off),
                .scales = try resolvePtr(p, m.scales_src, m.scales_off),
                .scale = m.native_scale,
                .n = m.native_n,
                .k = m.native_k,
                .npad = m.native_npad,
                .act = m.native_act,
                .sk = m.native_sk,
            };
        }
        return p;
    }

    fn takeHc(self: *BlobTake, m: HcMeta) !wt.HcW {
        return .{
            .scale = try self.take(m.scale_blob),
            .down = try self.takeProj(m.down),
            .up = try self.takeProj(m.up),
            .n_down = @intCast(m.n_down),
            .has_inj = @intCast(m.has_inj),
        };
    }

    fn takeLayer(self: *BlobTake, m: LayerMeta) !load.Layer {
        var ne: ?mixed.Owned = null;
        if (m.has_native_experts != 0) {
            const mm = m.native_experts;
            const fmt = std.enums.fromInt(cuda.experts.Format, mm.format) orelse return error.BadRankPack;
            var shared: [3]wt.Q4 = undefined;
            for (mm.shared, 0..) |sm, i| shared[i] = try self.takeProj(sm);
            const shared_gu: ?wt.Q4 = if (mm.has_shared_gu != 0) try self.takeProj(mm.shared_gu) else null;
            ne = .{
                .experts = .{
                    .up = try self.take(mm.up_blob),
                    .down = try self.take(mm.down_blob),
                    .up_scale = try self.take(mm.up_scale_blob),
                    .down_scale = try self.take(mm.down_scale_blob),
                    .width = @intCast(mm.width),
                    .dims = @intCast(mm.dims),
                    .count = @intCast(mm.count),
                    .first = @intCast(mm.first),
                    .format = fmt,
                },
                .shared = shared,
                .shared_gu = shared_gu,
                .rank = @intCast(mm.rank),
                .world = @intCast(mm.world),
                .split_shared = mm.split_shared != 0,
                .shared_width = @intCast(mm.shared_width),
            };
        }
        return .{
            .attn_hc = try self.takeHc(m.attn_hc),
            .mlp_hc = try self.takeHc(m.mlp_hc),
            .proj = try self.takeProj(m.proj),
            .out = try self.takeProj(m.out),
            .router = try self.take(m.router_blob),
            .linear = m.linear != 0,
            .cw = try self.take(m.cw_blob),
            .a_log = try self.take(m.a_log_blob),
            .dt = try self.take(m.dt_blob),
            .norm = try self.take(m.norm_blob),
            .q_scale = try self.take(m.q_scale_blob),
            .k_scale = try self.take(m.k_scale_blob),
            .i_scale = try self.take(m.i_scale_blob),
            .ik_scale = try self.take(m.ik_scale_blob),
            .key = try self.takeProj(m.key),
            .val = try self.takeProj(m.val),
            .nk = try self.take(m.nk_blob),
            .nq = try self.take(m.nq_blob),
            .nc = try self.take(m.nc_blob),
            .ple_cw = try self.take(m.ple_cw_blob),
            .experts_up = try self.take(m.experts_up_blob),
            .experts_down = try self.take(m.experts_down_blob),
            .native_experts = ne,
            .dense_cut = if (m.has_dense_cut != 0) .{ .from = @intCast(m.dense_cut_from), .to = @intCast(m.dense_cut_to) } else null,
            .heads = .{ .nk = m.heads_nk, .nv = m.heads_nv, .q = m.heads_q, .kv = m.heads_kv },
        };
    }
};

// ---- Low-level POSIX / O_DIRECT helpers ----------------------------------------------------------------------------

fn writeAllAt(fd: sys.c.fd_t, bytes: []const u8, offset: u64) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.pwrite(fd, bytes.ptr + done, bytes.len - done, @intCast(offset + done));
        if (n < 0) {
            if (sys.c.errno(n) == .INTR) continue;
            return error.WriteFailed;
        }
        if (n == 0) return error.WriteFailed;
        done += @intCast(n);
    }
}

fn readExactAt(fd: sys.c.fd_t, buf: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = sys.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n < 0) {
            if (sys.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        done += @intCast(n);
    }
}

fn clearDirect(fd: sys.c.fd_t) void {
    if (builtin.os.tag != .linux) return;
    const direct_bit: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .DIRECT = true })));
    const flags = std.c.fcntl(fd, std.c.F.GETFL);
    if (flags >= 0) _ = std.c.fcntl(fd, std.c.F.SETFL, flags & ~direct_bit);
}

fn readAlignedChunk(fd: sys.c.fd_t, direct_flag: *std.atomic.Value(bool), buf: []align(page) u8, file_offset: u64, len: usize) !void {
    if (len == 0) return;
    if (len > buf.len or file_offset % page != 0 or len % page != 0) return error.UnalignedDirectRead;
    var got: usize = 0;
    while (got < len) {
        const aligned = direct_flag.load(.monotonic);
        const at: usize = if (aligned) std.mem.alignBackward(usize, got, page) else got;
        const ask = len - at;
        const n = sys.c.pread(fd, buf.ptr + at, ask, @intCast(file_offset + at));
        if (n < 0) {
            const e = sys.c.errno(n);
            if (e == .INTR) continue;
            if (builtin.os.tag == .linux and e == .INVAL and aligned) {
                clearDirect(fd);
                direct_flag.store(false, .monotonic);
                continue;
            }
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        if (n > @as(isize, @intCast(ask))) return error.ReadFailed;
        const next = at + @as(usize, @intCast(n));
        if (next <= got) return error.EndOfFile;
        got = next;
    }
}

const DirectFile = struct {
    fd: sys.c.fd_t,
    direct: bool,

    fn openRead(path_z: [:0]const u8) !DirectFile {
        if (builtin.os.tag == .linux) {
            const o_dir: std.c.O = .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true };
            const fd = std.c.open(path_z.ptr, o_dir, @as(std.c.mode_t, 0));
            if (fd >= 0) return .{ .fd = fd, .direct = true };
        }
        const o_buf: std.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true };
        const fd = std.c.open(path_z.ptr, o_buf, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        return .{ .fd = fd, .direct = false };
    }

    fn close(self: *DirectFile) void {
        _ = std.c.close(self.fd);
    }
};

// ---- Atomic D2H writer (streams 16 MiB chunks, computes chunked BLAKE3) --------------------------------------------

fn writePackFile(
    gpa: Allocator,
    io: Io,
    driver: *const cuda.Driver,
    stream: *cuda.Stream,
    path: []const u8,
    kind: Kind,
    config_hash: [32]u8,
    meta_bytes: []const u8,
    col: *const BlobCollector,
) !void {
    const t0 = Io.Clock.awake.now(io).toNanoseconds();
    try stream.synchronize();

    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) Io.Dir.cwd().createDirPath(io, parent) catch {};
    }

    const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp.{d}", .{ path, std.c.getpid() });
    defer gpa.free(tmp_path);
    const tmp_z = try dupeZ(gpa, tmp_path);
    defer gpa.free(tmp_z);
    const dst_z = try dupeZ(gpa, path);
    defer gpa.free(dst_z);

    const o_wr: std.c.O = .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
    const fd = std.c.open(tmp_z.ptr, o_wr, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenWriteFailed;
    var ok = false;
    defer {
        _ = std.c.close(fd);
        if (!ok) _ = std.c.unlink(tmp_z.ptr);
    }

    const meta_off: u64 = @sizeOf(Header);
    const blobs_off: u64 = alignUp(meta_off + meta_bytes.len, 8);
    const blobs_bytes = std.mem.sliceAsBytes(col.descs.items);
    const data_off: u64 = alignUp(blobs_off + blobs_bytes.len, page);
    const data_file_bytes: u64 = alignUp(col.cursor, page);

    // Stream GPU buffers into a 16 MiB host staging buffer and flush full 16 MiB chunks to disk.
    const stage = try gpa.alloc(u8, chunk_bytes);
    defer gpa.free(stage);
    @memset(stage, 0);

    var hash_master = Blake3.init(.{});
    var chunk_off: u64 = 0; // payload offset of current stage window
    var chunk_len: usize = @intCast(@min(@as(u64, chunk_bytes), data_file_bytes));

    const flushChunk = struct {
        fn run(f: sys.c.fd_t, hm: *Blake3, buf: []u8, d_off: u64, c_off: u64, c_len: usize) !void {
            if (c_len == 0) return;
            var ch: [32]u8 = undefined;
            Blake3.hash(buf[0..c_len], &ch, .{});
            hm.update(&ch);
            try writeAllAt(f, buf[0..c_len], d_off + c_off);
            @memset(buf[0..c_len], 0);
        }
    }.run;

    for (col.descs.items, col.srcs.items) |desc, src| {
        if (desc.byte_len == 0) continue;
        var done: u64 = 0;
        while (done < desc.byte_len) {
            const p_pos = desc.payload_off + done;
            while (p_pos >= chunk_off + chunk_len) {
                try flushChunk(fd, &hash_master, stage, data_off, chunk_off, chunk_len);
                chunk_off += chunk_len;
                chunk_len = @intCast(@min(@as(u64, chunk_bytes), data_file_bytes - chunk_off));
            }
            const in_chunk: usize = @intCast(p_pos - chunk_off);
            const take: usize = @intCast(@min(desc.byte_len - done, @as(u64, chunk_len - in_chunk)));
            try driver.check(driver.api.cuMemcpyDtoH_v2(stage.ptr + in_chunk, src.ptr + done, take), "cuMemcpyDtoH");
            done += take;
        }
    }
    while (chunk_off < data_file_bytes) {
        try flushChunk(fd, &hash_master, stage, data_off, chunk_off, chunk_len);
        chunk_off += chunk_len;
        chunk_len = @intCast(@min(@as(u64, chunk_bytes), data_file_bytes - chunk_off));
    }

    var payload_blake3: [32]u8 = undefined;
    hash_master.final(&payload_blake3);

    const hdr: Header = .{
        .kind = @intFromEnum(kind),
        .config_hash = config_hash,
        .payload_blake3 = payload_blake3,
        .meta_off = meta_off,
        .meta_len = meta_bytes.len,
        .blobs_off = blobs_off,
        .blob_count = col.descs.items.len,
        .data_off = data_off,
        .total_gpu_bytes = col.total_gpu_bytes,
        .data_file_bytes = data_file_bytes,
    };
    try writeAllAt(fd, std.mem.asBytes(&hdr), 0);
    try writeAllAt(fd, meta_bytes, meta_off);
    try writeAllAt(fd, blobs_bytes, blobs_off);
    if (std.c.fsync(fd) != 0) return error.FsyncFailed;
    if (std.c.rename(tmp_z.ptr, dst_z.ptr) != 0) return error.RenameFailed;
    ok = true;

    const secs = @as(f64, @floatFromInt(Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    const gib = @as(f64, @floatFromInt(col.total_gpu_bytes)) / (1 << 30);
    std.log.info("flashnext rank-pack: wrote {s} ({d:.2} GiB, {d} buffers) in {d:.2} s ({d:.2} GiB/s)", .{
        path,
        gib,
        col.descs.items.len,
        secs,
        if (secs > 0) gib / secs else 0,
    });
}

// ---- Parallel O_DIRECT + 8-slot 16 MiB pinned-ring loader ----------------------------------------------------------

const ChunkSpan = struct {
    payload_off: u64,
    file_len: usize,
    first_blob: usize,
    end_blob: usize,
};

const SlotState = enum(u8) { free, reading, ready, copying };

const RingSlot = struct {
    host: cuda.HostBuffer = undefined,
    has_host: bool = false,
    event: cuda.Event = undefined,
    has_event: bool = false,
    state: SlotState = .free,
    chunk_idx: usize = 0,
};

fn loadBlobsParallel(
    gpa: Allocator,
    io: Io,
    driver: *const cuda.Driver,
    stream: *cuda.Stream,
    path: []const u8,
    hdr: Header,
    descs: []const BlobDesc,
    threads_req: usize,
    verify: bool,
) !struct { bufs: []cuda.DeviceBuffer, direct: bool } {
    const bufs = try gpa.alloc(cuda.DeviceBuffer, descs.len);
    var alloc_n: usize = 0;
    errdefer {
        for (bufs[0..alloc_n]) |*b| b.free();
        gpa.free(bufs);
    }
    for (descs, 0..) |d, i| {
        bufs[i] = if (d.byte_len == 0)
            .{ .d = driver, .ptr = 0, .len = 0 }
        else
            try cuda.DeviceBuffer.alloc(driver, @intCast(d.byte_len));
        alloc_n = i + 1;
    }

    if (hdr.data_file_bytes == 0) return .{ .bufs = bufs, .direct = false };

    const num_chunks: usize = @intCast((hdr.data_file_bytes + chunk_bytes - 1) / chunk_bytes);
    const spans = try gpa.alloc(ChunkSpan, num_chunks);
    defer gpa.free(spans);
    {
        var b_cursor: usize = 0;
        for (0..num_chunks) |ci| {
            const c_start: u64 = @as(u64, ci) * chunk_bytes;
            const c_len: usize = @intCast(@min(@as(u64, chunk_bytes), hdr.data_file_bytes - c_start));
            const c_end: u64 = c_start + c_len;
            while (b_cursor < descs.len and (descs[b_cursor].byte_len == 0 or descs[b_cursor].payload_off + descs[b_cursor].byte_len <= c_start)) {
                b_cursor += 1;
            }
            var b_end = b_cursor;
            while (b_end < descs.len) {
                if (descs[b_end].byte_len > 0 and descs[b_end].payload_off >= c_end) break;
                b_end += 1;
            }
            spans[ci] = .{
                .payload_off = c_start,
                .file_len = c_len,
                .first_blob = b_cursor,
                .end_blob = b_end,
            };
        }
    }

    const chunk_hashes: [][32]u8 = if (verify) try gpa.alloc([32]u8, num_chunks) else &.{};
    defer if (verify) gpa.free(chunk_hashes);

    const path_z = try dupeZ(gpa, path);
    defer gpa.free(path_z);
    var df = try DirectFile.openRead(path_z);
    defer df.close();
    var direct_flag = std.atomic.Value(bool).init(df.direct);

    const n_slots: usize = @min(ring_cap, num_chunks);
    var slots: [ring_cap]RingSlot = @splat(.{});
    defer {
        for (slots[0..n_slots]) |*sl| {
            if (sl.has_event) sl.event.deinit();
            if (sl.has_host) sl.host.free();
        }
    }
    for (slots[0..n_slots]) |*sl| {
        sl.host = try cuda.HostBuffer.alloc(driver, chunk_bytes);
        sl.has_host = true;
        sl.event = try cuda.Event.init(driver, false);
        sl.has_event = true;
    }

    const n_threads: usize = @max(@as(usize, 1), @min(threads_req, @min(n_slots, num_chunks)));

    const Shared = struct {
        io: Io,
        fd: sys.c.fd_t,
        data_off: u64,
        direct: *std.atomic.Value(bool),
        spans: []const ChunkSpan,
        slots: []RingSlot,
        verify: bool,
        chunk_hashes: [][32]u8,
        mutex: Io.Mutex = .init,
        cond_free: Io.Condition = .init,
        cond_ready: Io.Condition = .init,
        next_chunk: usize = 0,
        failed: u32 = 0,
    };

    var shared: Shared = .{
        .io = io,
        .fd = df.fd,
        .data_off = hdr.data_off,
        .direct = &direct_flag,
        .spans = spans,
        .slots = slots[0..n_slots],
        .verify = verify,
        .chunk_hashes = chunk_hashes,
    };

    const readerFn = struct {
        fn run(sh: *Shared) void {
            var bounce: ?[]align(page) u8 = null;
            defer if (bounce) |b| std.heap.page_allocator.free(b);

            while (true) {
                var si: usize = undefined;
                var ci: usize = undefined;

                sh.mutex.lockUncancelable(sh.io);
                while (true) {
                    if (sh.failed != 0 or sh.next_chunk >= sh.spans.len) {
                        sh.mutex.unlock(sh.io);
                        return;
                    }
                    var found: ?usize = null;
                    for (sh.slots, 0..) |sl, idx| {
                        if (sl.state == .free) {
                            found = idx;
                            break;
                        }
                    }
                    if (found) |idx| {
                        si = idx;
                        ci = sh.next_chunk;
                        sh.next_chunk += 1;
                        sh.slots[si].state = .reading;
                        sh.slots[si].chunk_idx = ci;
                        sh.mutex.unlock(sh.io);
                        break;
                    }
                    sh.cond_free.waitUncancelable(sh.io, &sh.mutex);
                }

                const sp = sh.spans[ci];
                const raw_ptr = sh.slots[si].host.bytes.ptr;
                const read_ok = blk: {
                    if ((@intFromPtr(raw_ptr) & (page - 1)) == 0) {
                        const aligned: [*]align(page) u8 = @ptrCast(@alignCast(raw_ptr));
                        readAlignedChunk(sh.fd, sh.direct, aligned[0..chunk_bytes], sh.data_off + sp.payload_off, sp.file_len) catch break :blk false;
                    } else {
                        if (bounce == null) {
                            bounce = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(page), chunk_bytes) catch break :blk false;
                        }
                        readAlignedChunk(sh.fd, sh.direct, bounce.?, sh.data_off + sp.payload_off, sp.file_len) catch break :blk false;
                        @memcpy(sh.slots[si].host.bytes[0..sp.file_len], bounce.?[0..sp.file_len]);
                    }
                    if (sh.verify) {
                        Blake3.hash(sh.slots[si].host.bytes[0..sp.file_len], &sh.chunk_hashes[ci], .{});
                    }
                    break :blk true;
                };

                sh.mutex.lockUncancelable(sh.io);
                if (!read_ok) {
                    sh.failed = 1;
                    sh.slots[si].state = .free;
                    sh.cond_free.broadcast(sh.io);
                    sh.cond_ready.broadcast(sh.io);
                    sh.mutex.unlock(sh.io);
                    return;
                }
                sh.slots[si].state = .ready;
                sh.cond_ready.signal(sh.io);
                sh.mutex.unlock(sh.io);
            }
        }
    }.run;

    var ths: [32]std.Thread = undefined;
    var spawned: usize = 0;
    errdefer {
        shared.mutex.lockUncancelable(io);
        shared.failed = 1;
        shared.cond_free.broadcast(io);
        shared.cond_ready.broadcast(io);
        shared.mutex.unlock(io);
        for (ths[0..spawned]) |t| t.join();
    }
    for (0..n_threads) |i| {
        ths[i] = try std.Thread.spawn(.{}, readerFn, .{&shared});
        spawned = i + 1;
    }

    var completed: usize = 0;
    var copy_err: ?anyerror = null;
    while (completed < num_chunks) {
        // Reclaim any completed copying slots without blocking first.
        var reclaimed = false;
        shared.mutex.lockUncancelable(io);
        for (slots[0..n_slots]) |*sl| {
            if (sl.state == .copying) {
                const q = driver.api.cuEventQuery(sl.event.handle);
                if (q == 0) {
                    sl.state = .free;
                    reclaimed = true;
                }
            }
        }
        if (reclaimed) shared.cond_free.broadcast(io);

        var ready_idx: ?usize = null;
        var oldest_copy_idx: ?usize = null;
        while (true) {
            if (shared.failed != 0) {
                shared.mutex.unlock(io);
                copy_err = error.ReadFailed;
                break;
            }
            for (slots[0..n_slots], 0..) |sl, idx| {
                if (sl.state == .ready) {
                    ready_idx = idx;
                    break;
                }
                if (sl.state == .copying and oldest_copy_idx == null) oldest_copy_idx = idx;
            }
            if (ready_idx != null) {
                shared.mutex.unlock(io);
                break;
            }
            if (oldest_copy_idx) |oi| {
                // Free a copying slot so readers aren't starved.
                shared.mutex.unlock(io);
                slots[oi].event.synchronize() catch |e| {
                    copy_err = e;
                    break;
                };
                shared.mutex.lockUncancelable(io);
                if (slots[oi].state == .copying) {
                    slots[oi].state = .free;
                    shared.cond_free.broadcast(io);
                }
                oldest_copy_idx = null;
                continue;
            }
            shared.cond_ready.waitUncancelable(io, &shared.mutex);
        }
        if (copy_err != null) break;

        const si = ready_idx.?;
        const ci = slots[si].chunk_idx;
        const sp = spans[ci];
        const c_start = sp.payload_off;
        const c_end = c_start + sp.file_len;
        const host_ptr = slots[si].host.bytes.ptr;

        for (sp.first_blob..sp.end_blob) |bi| {
            const b = descs[bi];
            if (b.byte_len == 0) continue;
            const lo = @max(c_start, b.payload_off);
            const hi = @min(c_end, b.payload_off + b.byte_len);
            if (hi <= lo) continue;
            const len: usize = @intCast(hi - lo);
            const dst_off = lo - b.payload_off;
            const src_off: usize = @intCast(lo - c_start);
            driver.check(driver.api.cuMemcpyHtoDAsync_v2(bufs[bi].ptr + dst_off, host_ptr + src_off, len, stream.handle), "cuMemcpyHtoDAsync") catch |e| {
                copy_err = e;
                break;
            };
        }
        if (copy_err != null) break;

        slots[si].event.record(stream.*) catch |e| {
            copy_err = e;
            break;
        };
        completed += 1;

        shared.mutex.lockUncancelable(io);
        slots[si].state = .copying;
        shared.mutex.unlock(io);
    }

    if (copy_err != null) {
        shared.mutex.lockUncancelable(io);
        shared.failed = 1;
        shared.cond_free.broadcast(io);
        shared.cond_ready.broadcast(io);
        shared.mutex.unlock(io);
    }
    for (ths[0..spawned]) |t| t.join();
    if (copy_err) |e| return e;

    try stream.synchronize();

    if (verify) {
        var hm = Blake3.init(.{});
        for (chunk_hashes) |ch| hm.update(&ch);
        var got: [32]u8 = undefined;
        hm.final(&got);
        if (!std.mem.eql(u8, &got, &hdr.payload_blake3)) return error.RankPackDigestMismatch;
    }

    return .{ .bufs = bufs, .direct = direct_flag.load(.monotonic) };
}

fn readHeaderAndMeta(
    gpa: Allocator,
    path: []const u8,
    want_kind: Kind,
    want_hash: [32]u8,
    want_meta_len: usize,
) !?struct { hdr: Header, meta: []u8, descs: []BlobDesc } {
    const path_z = try dupeZ(gpa, path);
    defer gpa.free(path_z);
    const o_rd: std.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true };
    const fd = std.c.open(path_z.ptr, o_rd, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);

    var hdr: Header = undefined;
    readExactAt(fd, std.mem.asBytes(&hdr), 0) catch return null;
    if (!std.mem.eql(u8, &hdr.magic, &magic)) return null;
    if (hdr.version != version or hdr.kind != @intFromEnum(want_kind)) return null;
    if (!std.mem.eql(u8, &hdr.config_hash, &want_hash)) {
        std.log.info("flashnext rank-pack: {s} config_hash mismatch (stale pack); will load from safetensors", .{path});
        return null;
    }
    if (hdr.meta_len != want_meta_len or hdr.blob_count == 0 or hdr.blob_count > 1_000_000) return null;

    const meta = try gpa.alloc(u8, @intCast(hdr.meta_len));
    errdefer gpa.free(meta);
    readExactAt(fd, meta, hdr.meta_off) catch return null;

    const descs = try gpa.alloc(BlobDesc, @intCast(hdr.blob_count));
    errdefer gpa.free(descs);
    readExactAt(fd, std.mem.sliceAsBytes(descs), hdr.blobs_off) catch return null;

    return .{ .hdr = hdr, .meta = meta, .descs = descs };
}

// ---- Public Engine & MTP entry points ------------------------------------------------------------------------------

pub fn tryLoadEngine(e: anytype) !bool {
    const base = (try envPackDir()) orelse return false;
    const gpa = e.gpa;
    const io = e.io;
    const path = try resolveEnginePath(gpa, base, e.rank_index, e.rank_world);
    defer gpa.free(path);

    const want_hash = try engineConfigHash(gpa, io, e.model_dir, e.rank_world, e.rank_index, e.widths, e.store.norm_offset);
    const parsed = (try readHeaderAndMeta(gpa, path, .engine, want_hash, @sizeOf(EngineMeta))) orelse return false;
    defer gpa.free(parsed.meta);
    defer gpa.free(parsed.descs);

    const meta: *align(1) const EngineMeta = std.mem.bytesAsValue(EngineMeta, parsed.meta[0..@sizeOf(EngineMeta)]);
    if (meta.n_layers != wt.layers_n or meta.rank != e.rank_index or meta.world != e.rank_world) return false;

    const t0 = Io.Clock.awake.now(io).toNanoseconds();
    const threads = envThreads();
    const verify = envVerify();
    const loaded = try loadBlobsParallel(gpa, io, e.driver, e.stream, path, parsed.hdr, parsed.descs, threads, verify);
    var take: BlobTake = .{ .bufs = loaded.bufs, .driver = e.driver };
    defer {
        for (take.bufs) |*b| b.free();
        gpa.free(take.bufs);
    }

    e.eos = meta.eos;
    e.heads = .{ .nk = meta.heads_nk, .nv = meta.heads_nv, .q = meta.heads_q, .kv = meta.heads_kv };
    e.table = .{
        .w = try take.take(meta.table_w_blob),
        .s = try take.take(meta.table_s_blob),
        .b = try take.take(meta.table_b_blob),
        .rows = @intCast(meta.table_rows),
        .dims = @intCast(meta.table_dims),
        .dense = meta.table_dense != 0,
    };
    errdefer e.table.deinit();
    e.mixer = try take.takeHc(meta.mixer);
    errdefer e.mixer.free();
    e.head_q = try take.takeProj(meta.head_q);
    errdefer e.head_q.free();
    e.pockets = .{};
    e.n_layers = 0;
    errdefer {
        for (e.layers[0..e.n_layers]) |*l| l.free(gpa);
        e.n_layers = 0;
    }
    for (0..wt.layers_n) |i| {
        e.layers[i] = try take.takeLayer(meta.layers[i]);
        e.n_layers = i + 1;
    }
    e.store.loaded();
    e.ngram = try @import("cuda_ple.zig").Ngram.init(gpa, io, e.model_dir);
    errdefer e.ngram.deinit();
    e.weights = true;

    const secs = @as(f64, @floatFromInt(Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    const gib = @as(f64, @floatFromInt(parsed.hdr.total_gpu_bytes)) / (1 << 30);
    std.log.info("flashnext load: rank-pack {s}: {d:.2} GiB in {d:.0} ms ({d:.2} GiB/s, {d} buffers, {d} threads, O_DIRECT={}, verify={})", .{
        path,
        gib,
        secs * 1000.0,
        if (secs > 0) gib / secs else 0,
        parsed.descs.len,
        threads,
        loaded.direct,
        verify,
    });
    return true;
}

pub fn saveEngine(e: anytype) !void {
    const base = (try envPackDir()) orelse return;
    if (!envWriteEnabled()) return;
    if (!e.weights or e.n_layers != wt.layers_n) return;
    if (e.pockets.mask() != 0) {
        std.log.info("flashnext rank-pack: Living Weights pockets present; skipping .tfrank save", .{});
        return;
    }

    const gpa = e.gpa;
    const io = e.io;
    const path = try resolveEnginePath(gpa, base, e.rank_index, e.rank_world);
    defer gpa.free(path);

    const cfg_hash = try engineConfigHash(gpa, io, e.model_dir, e.rank_world, e.rank_index, e.widths, e.store.norm_offset);

    var col: BlobCollector = .{ .gpa = gpa };
    defer col.deinit();

    var meta: EngineMeta = std.mem.zeroes(EngineMeta);
    meta.eos = e.eos;
    meta.n_layers = @intCast(e.n_layers);
    meta.rank = @intCast(e.rank_index);
    meta.world = @intCast(e.rank_world);
    meta.heads_nk = e.heads.nk;
    meta.heads_nv = e.heads.nv;
    meta.heads_q = e.heads.q;
    meta.heads_kv = e.heads.kv;
    meta.table_w_blob = try col.add(e.table.w);
    meta.table_s_blob = try col.add(e.table.s);
    meta.table_b_blob = try col.add(e.table.b);
    meta.table_dense = @intFromBool(e.table.dense);
    meta.table_rows = e.table.rows;
    meta.table_dims = e.table.dims;
    meta.mixer = try col.addHc(e.mixer);
    meta.head_q = try col.addProj(e.head_q);
    for (0..wt.layers_n) |i| {
        meta.layers[i] = try col.addLayer(e.layers[i]);
    }

    try writePackFile(gpa, io, e.driver, e.stream, path, .engine, cfg_hash, std.mem.asBytes(&meta), &col);
}

pub fn tryLoadMtp(
    gpa: Allocator,
    io: Io,
    driver: *const cuda.Driver,
    stream: *cuda.Stream,
    model_dir: []const u8,
    widths: @import("cuda_widths.zig").Widths,
    role: mtp_load.Mode,
) !?LoadedMtp {
    const base = (try envPackDir()) orelse return null;
    const path = try resolveMtpPath(gpa, base);
    defer gpa.free(path);

    const want_hash = try mtpConfigHash(gpa, io, model_dir, widths, role);
    const parsed = (try readHeaderAndMeta(gpa, path, .mtp, want_hash, @sizeOf(MtpMeta))) orelse return null;
    defer gpa.free(parsed.meta);
    defer gpa.free(parsed.descs);

    const meta: *align(1) const MtpMeta = std.mem.bytesAsValue(MtpMeta, parsed.meta[0..@sizeOf(MtpMeta)]);
    const got_role = std.enums.fromInt(mtp_load.Mode, meta.role) orelse return null;
    if (got_role != role) return null;

    const t0 = Io.Clock.awake.now(io).toNanoseconds();
    const threads = envThreads();
    const verify = envVerify();
    const loaded = try loadBlobsParallel(gpa, io, driver, stream, path, parsed.hdr, parsed.descs, threads, verify);
    var take: BlobTake = .{ .bufs = loaded.bufs, .driver = driver };
    defer {
        for (take.bufs) |*b| b.free();
        gpa.free(take.bufs);
    }

    var norm_e = try take.take(meta.norm_e_blob);
    errdefer norm_e.free();
    var norm_h = try take.take(meta.norm_h_blob);
    errdefer norm_h.free();
    var fc_e = try take.takeProj(meta.fc_e);
    errdefer fc_e.free();
    var fc_h = try take.takeProj(meta.fc_h);
    errdefer fc_h.free();
    var mixer = try take.takeHc(meta.mixer);
    errdefer mixer.free();
    var layer = try take.takeLayer(meta.layer);
    errdefer layer.free(gpa);
    var draft = try take.takeProj(meta.draft);
    errdefer draft.free();

    const secs = @as(f64, @floatFromInt(Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    const gib = @as(f64, @floatFromInt(parsed.hdr.total_gpu_bytes)) / (1 << 30);
    std.log.info("flashnext load: mtp rank-pack {s}: {d:.2} GiB in {d:.0} ms ({d:.2} GiB/s, O_DIRECT={})", .{
        path,
        gib,
        secs * 1000.0,
        if (secs > 0) gib / secs else 0,
        loaded.direct,
    });
    return .{
        .norm_e = norm_e,
        .norm_h = norm_h,
        .fc_e = fc_e,
        .fc_h = fc_h,
        .mixer = mixer,
        .layer = layer,
        .draft = draft,
        .dense_head = meta.dense_head != 0,
        .role = role,
    };
}

pub fn saveMtp(
    gpa: Allocator,
    io: Io,
    driver: *const cuda.Driver,
    stream: *cuda.Stream,
    model_dir: []const u8,
    widths: @import("cuda_widths.zig").Widths,
    role: mtp_load.Mode,
    dense_head: bool,
    norm_e: cuda.DeviceBuffer,
    norm_h: cuda.DeviceBuffer,
    fc_e: wt.Q4,
    fc_h: wt.Q4,
    mixer: wt.HcW,
    layer: load.Layer,
    draft: wt.Q4,
) !void {
    const base = (try envPackDir()) orelse return;
    if (!envWriteEnabled()) return;
    const path = try resolveMtpPath(gpa, base);
    defer gpa.free(path);

    const cfg_hash = try mtpConfigHash(gpa, io, model_dir, widths, role);
    var col: BlobCollector = .{ .gpa = gpa };
    defer col.deinit();

    const meta: MtpMeta = .{
        .norm_e_blob = try col.add(norm_e),
        .norm_h_blob = try col.add(norm_h),
        .dense_head = @intFromBool(dense_head),
        .role = @intFromEnum(role),
        .fc_e = try col.addProj(fc_e),
        .fc_h = try col.addProj(fc_h),
        .mixer = try col.addHc(mixer),
        .layer = try col.addLayer(layer),
        .draft = try col.addProj(draft),
    };

    try writePackFile(gpa, io, driver, stream, path, .mtp, cfg_hash, std.mem.asBytes(&meta), &col);
}
