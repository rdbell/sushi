//! External DFlash2 block-diffusion speculative drafter (`DFlash2DraftModel`) for Mistral 5 Nano.
//!
//! Matches the exact `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` contract:
//! - 5-layer Qwen3-style BF16 draft transformer (4× sliding_attention window=4096 + 1× full_attention no_rope)
//! - `n_heads=24`, `n_kv_heads=8`, `head_dim=128`, `hidden_size=3072`, `intermediate_size=12288`
//! - `block_size=16`, `mask_token_id=999`, `is_causal=false` (bidirectional within the 16-token block)
//! - `GroupedDynamicCausalConv` (`conv_kernel_size=4`, `conv_group_size=16`) wrapping attention and MLP sublayers
//! - `target_layer_ids=[0, 10, 19, 29, 39]`, `tap_mode="block_readout"` projected via `fc` (`[3072, 15360]`) + `hidden_norm`
//! - `CandidateSelector` (`selector_rank=256`, `selector_top_k=32`) low-rank bilinear pair scorer over target `lm_head` logits
//! - Exact 81-tensor BF16 safetensors schema (`921,720,064` parameters, `1,843,440,128` payload bytes)
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const st = @import("../safetensors.zig");
const log = @import("../log.zig");
const sampler = @import("../sampler.zig");
const spec = @import("../spec_commit.zig");
const expectError = @import("../test_expect.zig").expectError;
const mlp = @import("mistral5_mlp.zig");
const shortlist = @import("mistral5_shortlist.zig");
const msl = @import("msl.zig").dflash2;
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");

const Arr = api.Arr;
const Allocator = std.mem.Allocator;

pub const env_dir = "SUSHI_M5_DFLASH2_DIR";
pub const env_block = "SUSHI_M5_DFLASH2_BLOCK";
pub const env_full_lmhead = "SUSHI_M5_DFLASH2_FULL_LMHEAD";
pub const max_layers: usize = state.max_dflash2_layers;
pub const max_target_layers: usize = state.max_dflash2_targets;
pub const max_block_size: usize = 32;
pub const min_configured_block: u32 = 4;
pub const max_configured_block: u32 = @intCast(types.verify_max);
pub const max_selector_top_k: usize = 64;
pub const max_selector_gpu_rank: u32 = 512;
const kv_min_cap: usize = 1024;

/// Owned by `mistral5_forward.o` (and `host_tier` via `forward_host_policy_exports.zig`)
/// so `--dflash2 <dir>` has a single canonical storage slot with zero cross-unit duplication.
var cli_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
var cli_dir_len: usize = 0;

pub fn setConfiguredDir(path: []const u8) bool {
    if (path.len == 0 or path.len > cli_dir_buf.len) return false;
    @memcpy(cli_dir_buf[0..path.len], path);
    cli_dir_len = path.len;
    return true;
}

pub fn clearConfiguredDir() void {
    cli_dir_len = 0;
}

/// Active DFlash2 directory from `--dflash2 <dir>` (precedence) or `SUSHI_M5_DFLASH2_DIR`.
pub fn configuredDir() ?[]const u8 {
    if (cli_dir_len > 0) return cli_dir_buf[0..cli_dir_len];
    const env = std.c.getenv(env_dir) orelse return null;
    const span = std.mem.span(env);
    return if (span.len > 0) span else null;
}

/// Parses an explicit `SUSHI_M5_DFLASH2_BLOCK` override (`4..16`), clamping into `[4, verify_max]`.
pub fn parseBlockSize(raw: ?[]const u8) ?u32 {
    const s = std.mem.trim(u8, raw orelse return null, " \t\r\n");
    if (s.len == 0) return null;
    const v = std.fmt.parseInt(u32, s, 10) catch return null;
    if (v == 0) return null;
    return std.math.clamp(v, min_configured_block, max_configured_block);
}

/// Explicit `SUSHI_M5_DFLASH2_BLOCK` override if set in the environment, else `null`.
pub fn configuredBlockOverride() ?u32 {
    const raw = std.c.getenv(env_block) orelse return null;
    return parseBlockSize(std.mem.span(raw));
}

/// Effective DFlash2 verify block size (`1` anchor + `block - 1` drafts), defaulting to
/// `min(cfg_block, verify_max)` (= 16 for Nano DFlash2) and honoring `SUSHI_M5_DFLASH2_BLOCK=4..16`.
pub fn effectiveBlockSize(cfg_block: u32) u32 {
    const cap = @min(cfg_block, max_configured_block);
    if (cap < 2) return 2;
    if (configuredBlockOverride()) |ov| return @min(ov, cap);
    return cap;
}

/// When `SUSHI_M5_DFLASH2_FULL_LMHEAD=1`, bypasses the 2-bit H128 coarse shortlist and scores all
/// `vocab_size` logits via `m.lmHead` (still using GPU top-K + GPU CandidateSelector).
pub fn fullLmHeadEnabled() bool {
    const raw = std.c.getenv(env_full_lmhead) orelse return false;
    return @import("../io_util.zig").diagEnvValueOn(raw);
}

pub const LayerType = enum(u8) {
    sliding_attention,
    full_attention,

    pub fn parse(s: []const u8) !LayerType {
        if (std.mem.eql(u8, s, "sliding_attention")) return .sliding_attention;
        if (std.mem.eql(u8, s, "full_attention")) return .full_attention;
        return error.InvalidDFlash2Config;
    }
};

pub const TapMode = enum(u8) {
    block_readout,

    pub fn parse(s: []const u8) !TapMode {
        if (std.mem.eql(u8, s, "block_readout")) return .block_readout;
        return error.InvalidDFlash2Config;
    }
};

pub const Config = struct {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    draft_vocab_size: u32,
    num_target_layers: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    sliding_window: u32,
    use_sliding_window: bool,
    is_causal: bool,
    tie_word_embeddings: bool,
    attention_bias: bool,
    bos_token_id: u32 = 1,
    eos_token_id: u32 = 2,
    pad_token_id: u32 = 11,

    // `dflash_config` block
    block_size: u32,
    conv_group_size: u32,
    conv_kernel_size: u32,
    mask_token_id: u32,
    selector_rank: u32,
    selector_top_k: u32,
    tap_mode: TapMode,
    n_target_layers: u8,
    target_layer_ids: [max_target_layers]u16 = @splat(0),

    // Per-layer attention schedule
    layer_types: [max_layers]LayerType = @splat(.full_attention),
    no_rope: [max_layers]bool = @splat(false),

    pub fn targetLayerIds(self: *const Config) []const u16 {
        return self.target_layer_ids[0..self.n_target_layers];
    }

    pub fn layerTypeSlice(self: *const Config) []const LayerType {
        return self.layer_types[0..self.num_hidden_layers];
    }

    pub fn hasRope(self: *const Config, layer_idx: usize) bool {
        return layer_idx < self.num_hidden_layers and !self.no_rope[layer_idx];
    }

    pub fn isSliding(self: *const Config, layer_idx: usize) bool {
        return layer_idx < self.num_hidden_layers and self.use_sliding_window and self.layer_types[layer_idx] == .sliding_attention;
    }

    pub fn convGroups(self: *const Config) u32 {
        return self.hidden_size / self.conv_group_size;
    }

    /// `[2 * conv_kernel_size * conv_groups, hidden_size]` output dim (1536 for Nano DFlash2).
    pub fn kernelProjOutDim(self: *const Config) u32 {
        return 2 * self.conv_kernel_size * self.convGroups();
    }

    /// `fc.weight` input dim: `n_target_layers * hidden_size` (15360 for Nano DFlash2).
    pub fn fcInDim(self: *const Config) u32 {
        return @as(u32, self.n_target_layers) * self.hidden_size;
    }

    pub fn qDim(self: *const Config) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: *const Config) u32 {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn gqaFactor(self: *const Config) u32 {
        return self.num_attention_heads / self.num_key_value_heads;
    }

    /// Number of predicted future slots per block (`block_size - 1`, slot 0 is the anchor token).
    pub fn draftSlots(self: *const Config) usize {
        return self.block_size - 1;
    }

    /// Bitmask of target layers tapped by this drafter (bits `0, 10, 19, 29, 39` for Nano DFlash2).
    pub fn targetTapMask(self: *const Config) u64 {
        var mask: u64 = 0;
        for (self.targetLayerIds()) |lid| {
            if (lid < 64) mask |= (@as(u64, 1) << @as(u6, @intCast(lid)));
        }
        return mask;
    }

    /// Returns the tap slot index `0..n_target_layers-1` if target layer `layer_idx` is tapped, else null.
    pub fn targetTapIndex(self: *const Config, layer_idx: usize) ?usize {
        for (self.targetLayerIds(), 0..) |lid, ti| {
            if (lid == layer_idx) return ti;
        }
        return null;
    }

    /// Exact tensor count in `model.safetensors`: 6 global + 15 per layer (= 81 for 5 layers).
    pub fn expectedTensorCount(self: *const Config) usize {
        return 6 + 15 * @as(usize, self.num_hidden_layers);
    }

    pub fn validateAgainstTarget(self: *const Config, target_n_blocks: u32, target_dim: u32, target_vocab: u32) !void {
        if (self.num_target_layers != target_n_blocks) return error.DFlash2TargetMismatch;
        if (self.hidden_size != target_dim) return error.DFlash2TargetMismatch;
        if (self.vocab_size != target_vocab or self.draft_vocab_size != target_vocab) return error.DFlash2TargetMismatch;
        for (self.targetLayerIds()) |lid| {
            if (lid >= target_n_blocks) return error.DFlash2TargetMismatch;
        }
    }

    pub fn parseJson(allocator: Allocator, json_bytes: []const u8) !Config {
        const RopeParams = struct {
            rope_theta: ?f32 = null,
            rope_type: ?[]const u8 = null,
        };
        const DFlashSection = struct {
            block_size: u32,
            conv_group_size: u32,
            conv_kernel_size: u32,
            mask_token_id: u32,
            selector_rank: u32,
            selector_top_k: u32,
            tap_mode: []const u8,
            target_layer_ids: []const u32,
        };
        const Raw = struct {
            architectures: []const []const u8,
            dtype: ?[]const u8 = null,
            hidden_act: ?[]const u8 = null,
            hidden_size: u32,
            intermediate_size: u32,
            num_hidden_layers: u32,
            num_attention_heads: u32,
            num_key_value_heads: u32,
            head_dim: u32,
            vocab_size: u32,
            draft_vocab_size: ?u32 = null,
            num_target_layers: u32,
            rms_norm_eps: f32 = 1e-6,
            rope_theta: ?f32 = null,
            rope_parameters: ?RopeParams = null,
            sliding_window: u32 = 0,
            use_sliding_window: bool = false,
            is_causal: bool = false,
            tie_word_embeddings: bool = false,
            attention_bias: bool = false,
            bos_token_id: u32 = 1,
            eos_token_id: u32 = 2,
            pad_token_id: u32 = 11,
            layer_types: ?[]const []const u8 = null,
            no_rope_layers: ?[]const u32 = null,
            dflash_config: DFlashSection,
        };

        const parsed = std.json.parseFromSlice(Raw, allocator, json_bytes, .{ .ignore_unknown_fields = true }) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidDFlash2Config;
        defer parsed.deinit();
        const r = parsed.value;

        var arch_ok = false;
        for (r.architectures) |a| {
            if (std.mem.eql(u8, a, "DFlash2DraftModel")) {
                arch_ok = true;
                break;
            }
        }
        if (!arch_ok) return error.UnsupportedDFlash2Arch;
        if (r.dtype) |dt| if (!std.mem.eql(u8, dt, "bfloat16")) return error.UnsupportedDFlash2Dtype;
        if (r.hidden_act) |act| if (!std.mem.eql(u8, act, "silu")) return error.InvalidDFlash2Config;
        if (r.attention_bias or r.is_causal or r.tie_word_embeddings) return error.InvalidDFlash2Config;

        const theta = r.rope_theta orelse (if (r.rope_parameters) |rp| rp.rope_theta else null) orelse 10000.0;
        if (!(theta > 0) or !std.math.isFinite(theta)) return error.InvalidDFlash2Config;
        if (!(r.rms_norm_eps > 0) or !std.math.isFinite(r.rms_norm_eps)) return error.InvalidDFlash2Config;

        const draft_vocab = r.draft_vocab_size orelse r.vocab_size;
        if (r.hidden_size == 0 or r.intermediate_size == 0 or r.vocab_size == 0 or draft_vocab == 0) return error.InvalidDFlash2Config;
        if (r.num_hidden_layers == 0 or r.num_hidden_layers > max_layers) return error.InvalidDFlash2Config;
        if (r.num_attention_heads == 0 or r.num_key_value_heads == 0 or r.head_dim == 0) return error.InvalidDFlash2Config;
        if (r.num_attention_heads % r.num_key_value_heads != 0) return error.InvalidDFlash2Config;
        if (r.num_attention_heads * r.head_dim != r.hidden_size) return error.InvalidDFlash2Config;
        if (r.num_target_layers == 0 or r.num_target_layers > 64) return error.InvalidDFlash2Config;

        const dc = r.dflash_config;
        if (dc.block_size < 2 or dc.block_size > max_block_size) return error.InvalidDFlash2Config;
        if (dc.conv_group_size == 0 or r.hidden_size % dc.conv_group_size != 0) return error.InvalidDFlash2Config;
        if (dc.conv_kernel_size == 0 or dc.conv_kernel_size > dc.block_size) return error.InvalidDFlash2Config;
        if (dc.mask_token_id >= r.vocab_size) return error.InvalidDFlash2Config;
        if (dc.selector_rank == 0 or dc.selector_top_k == 0 or dc.selector_top_k > max_selector_top_k or dc.selector_top_k > draft_vocab)
            return error.InvalidDFlash2Config;
        if (dc.target_layer_ids.len == 0 or dc.target_layer_ids.len > max_target_layers) return error.InvalidDFlash2Config;

        var cfg: Config = .{
            .hidden_size = r.hidden_size,
            .intermediate_size = r.intermediate_size,
            .num_hidden_layers = r.num_hidden_layers,
            .num_attention_heads = r.num_attention_heads,
            .num_key_value_heads = r.num_key_value_heads,
            .head_dim = r.head_dim,
            .vocab_size = r.vocab_size,
            .draft_vocab_size = draft_vocab,
            .num_target_layers = r.num_target_layers,
            .rms_norm_eps = r.rms_norm_eps,
            .rope_theta = theta,
            .sliding_window = r.sliding_window,
            .use_sliding_window = r.use_sliding_window,
            .is_causal = r.is_causal,
            .tie_word_embeddings = r.tie_word_embeddings,
            .attention_bias = r.attention_bias,
            .bos_token_id = r.bos_token_id,
            .eos_token_id = r.eos_token_id,
            .pad_token_id = r.pad_token_id,
            .block_size = dc.block_size,
            .conv_group_size = dc.conv_group_size,
            .conv_kernel_size = dc.conv_kernel_size,
            .mask_token_id = dc.mask_token_id,
            .selector_rank = dc.selector_rank,
            .selector_top_k = dc.selector_top_k,
            .tap_mode = try TapMode.parse(dc.tap_mode),
            .n_target_layers = @intCast(dc.target_layer_ids.len),
        };

        var seen_targets: u64 = 0;
        for (dc.target_layer_ids, 0..) |lid, i| {
            if (lid >= r.num_target_layers) return error.InvalidDFlash2Config;
            const bit = @as(u64, 1) << @as(u6, @intCast(lid));
            if ((seen_targets & bit) != 0) return error.InvalidDFlash2Config;
            seen_targets |= bit;
            cfg.target_layer_ids[i] = @intCast(lid);
        }

        if (r.layer_types) |lts| {
            if (lts.len != r.num_hidden_layers) return error.InvalidDFlash2Config;
            for (lts, 0..) |lt_str, i| {
                const lt = try LayerType.parse(lt_str);
                if (lt == .sliding_attention and (!r.use_sliding_window or r.sliding_window == 0))
                    return error.InvalidDFlash2Config;
                cfg.layer_types[i] = lt;
            }
        } else {
            for (0..r.num_hidden_layers) |i| {
                cfg.layer_types[i] = if (r.use_sliding_window and r.sliding_window > 0) .sliding_attention else .full_attention;
            }
        }

        if (r.no_rope_layers) |nrl| {
            for (nrl) |li| {
                if (li >= r.num_hidden_layers) return error.InvalidDFlash2Config;
                cfg.no_rope[li] = true;
            }
        }

        return cfg;
    }

    pub fn loadFile(allocator: Allocator, io: std.Io, dir_path: []const u8) !Config {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        const bytes = try dir.readFileAlloc(io, "config.json", allocator, .limited(1 << 20));
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }
};

// ── Exact 81-tensor safetensors schema & strict validation ────────────────────────────────────────

pub const SchemaSummary = struct {
    tensor_count: usize,
    total_params: u64,
    total_bytes: u64,
};

fn expectEntry(parsed: *const st.ParsedHeader, key: []const u8, shape: []const c_int, summary: *SchemaSummary) !void {
    const entry = parsed.find(key) orelse return error.DFlash2MissingTensor;
    if (entry.wire_dtype != .bf16) return error.DFlash2WrongDtype;
    if (!std.mem.eql(c_int, entry.shape, shape)) return error.DFlash2WrongShape;
    var elems: u64 = 1;
    for (shape) |d| elems *= @intCast(d);
    if (entry.nbytes != elems * 2) return error.DFlash2WrongShape;
    summary.tensor_count += 1;
    summary.total_params += elems;
    summary.total_bytes += entry.nbytes;
}

/// Validates a parsed `model.safetensors` header against the exact `DFlash2DraftModel` schema:
/// all 6 global tensors + 15 tensors per layer (81 total for 5 layers), all BF16, zero missing
/// and zero unexpected tensors.
pub fn validateHeader(cfg: *const Config, parsed: *const st.ParsedHeader) !SchemaSummary {
    const expected = cfg.expectedTensorCount();
    if (parsed.entries.len != expected) return error.DFlash2TensorCountMismatch;

    const d: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.intermediate_size);
    const fc_in: c_int = @intCast(cfg.fcInDim());
    const qd: c_int = @intCast(cfg.qDim());
    const kvd: c_int = @intCast(cfg.kvDim());
    const hd: c_int = @intCast(cfg.head_dim);
    const ksz: c_int = @intCast(cfg.conv_kernel_size);
    const kproj_out: c_int = @intCast(cfg.kernelProjOutDim());
    const rank: c_int = @intCast(cfg.selector_rank);
    const vocab: c_int = @intCast(cfg.draft_vocab_size);

    var summary: SchemaSummary = .{ .tensor_count = 0, .total_params = 0, .total_bytes = 0 };

    // 6 global tensors
    try expectEntry(parsed, "fc.weight", &.{ d, fc_in }, &summary);
    try expectEntry(parsed, "hidden_norm.weight", &.{d}, &summary);
    try expectEntry(parsed, "norm.weight", &.{d}, &summary);
    try expectEntry(parsed, "candidate_selector.hidden_projection.weight", &.{ rank, d }, &summary);
    try expectEntry(parsed, "candidate_selector.predecessor_codebook", &.{ vocab, rank }, &summary);
    try expectEntry(parsed, "candidate_selector.successor_codebook", &.{ vocab, rank }, &summary);

    // 15 tensors per layer
    var name_buf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const specs = [_]struct { suffix: []const u8, shape: []const c_int }{
            .{ .suffix = "attention_conv.base_kernel", .shape = &.{ 2, ksz, d } },
            .{ .suffix = "attention_conv.kernel_projection.weight", .shape = &.{ kproj_out, d } },
            .{ .suffix = "input_layernorm.weight", .shape = &.{d} },
            .{ .suffix = "mlp.down_proj.weight", .shape = &.{ d, inter } },
            .{ .suffix = "mlp.gate_proj.weight", .shape = &.{ inter, d } },
            .{ .suffix = "mlp.up_proj.weight", .shape = &.{ inter, d } },
            .{ .suffix = "mlp_conv.base_kernel", .shape = &.{ 2, ksz, d } },
            .{ .suffix = "mlp_conv.kernel_projection.weight", .shape = &.{ kproj_out, d } },
            .{ .suffix = "post_attention_layernorm.weight", .shape = &.{d} },
            .{ .suffix = "self_attn.k_norm.weight", .shape = &.{hd} },
            .{ .suffix = "self_attn.k_proj.weight", .shape = &.{ kvd, d } },
            .{ .suffix = "self_attn.o_proj.weight", .shape = &.{ d, qd } },
            .{ .suffix = "self_attn.q_norm.weight", .shape = &.{hd} },
            .{ .suffix = "self_attn.q_proj.weight", .shape = &.{ qd, d } },
            .{ .suffix = "self_attn.v_proj.weight", .shape = &.{ kvd, d } },
        };
        for (specs) |sp| {
            const key = try std.fmt.bufPrint(&name_buf, "layers.{d}.{s}", .{ li, sp.suffix });
            try expectEntry(parsed, key, sp.shape, &summary);
        }
    }

    std.debug.assert(summary.tensor_count == expected);
    return summary;
}

// ── Typed weight structs ────────────────────────────────────────────────────────────────────────

pub const ConvW = struct {
    /// BF16 `[2, conv_kernel_size, hidden_size]` (index 0 = pre-sublayer `prepare`, index 1 = post-sublayer `finish`).
    base_kernel: Arr = api.none,
    /// BF16 `[2 * conv_kernel_size * conv_groups, hidden_size]`.
    kernel_projection: Arr = api.none,

    pub fn deinit(self: *ConvW) void {
        api.free(self.base_kernel);
        api.free(self.kernel_projection);
        self.* = .{};
    }
};

pub const AttnW = struct {
    /// Fused BF16 `[q_dim + 2 * kv_dim, hidden_size]` (`concat([q_proj, k_proj, v_proj], 0)`).
    qkv_proj: Arr = api.none,
    /// Zero-copy contiguous slice `[2 * kv_dim, hidden_size]` into `qkv_proj[q_dim..]` for tap ingest.
    kv_proj: Arr = api.none,
    o_proj: Arr = api.none,
    q_norm: Arr = api.none,
    k_norm: Arr = api.none,

    pub fn deinit(self: *AttnW) void {
        api.free(self.kv_proj);
        api.free(self.qkv_proj);
        api.free(self.o_proj);
        api.free(self.q_norm);
        api.free(self.k_norm);
        self.* = .{};
    }
};

pub const MlpW = struct {
    /// Fused BF16 `[2 * intermediate_size, hidden_size]` (`concat([gate_proj, up_proj], 0)`).
    gate_up_proj: Arr = api.none,
    down_proj: Arr = api.none,

    pub fn deinit(self: *MlpW) void {
        api.free(self.gate_up_proj);
        api.free(self.down_proj);
        self.* = .{};
    }
};

pub const LayerW = struct {
    input_layernorm: Arr = api.none,
    post_attention_layernorm: Arr = api.none,
    attention_conv: ConvW = .{},
    mlp_conv: ConvW = .{},
    self_attn: AttnW = .{},
    mlp: MlpW = .{},

    pub fn deinit(self: *LayerW) void {
        api.free(self.input_layernorm);
        api.free(self.post_attention_layernorm);
        self.attention_conv.deinit();
        self.mlp_conv.deinit();
        self.self_attn.deinit();
        self.mlp.deinit();
    }
};

pub const SelectorW = struct {
    hidden_projection: Arr = api.none,
    predecessor_codebook: Arr = api.none,
    successor_codebook: Arr = api.none,

    pub fn deinit(self: *SelectorW) void {
        api.free(self.hidden_projection);
        api.free(self.predecessor_codebook);
        api.free(self.successor_codebook);
        self.* = .{};
    }
};

pub const Weights = struct {
    fc: Arr = api.none,
    hidden_norm: Arr = api.none,
    norm: Arr = api.none,
    selector: SelectorW = .{},
    layers: [max_layers]LayerW = @splat(.{}),
    n_layers: usize = 0,

    pub fn layerSlice(self: *const Weights) []const LayerW {
        return self.layers[0..self.n_layers];
    }

    pub fn deinit(self: *Weights) void {
        api.free(self.fc);
        api.free(self.hidden_norm);
        api.free(self.norm);
        self.selector.deinit();
        for (self.layers[0..self.n_layers]) |*l| l.deinit();
        self.* = .{};
    }
};

fn takeChecked(loaded: *st.Loaded, key: []const u8, shape: []const c_int) !Arr {
    const arr = loaded.take(key) orelse return error.DFlash2MissingTensor;
    errdefer api.free(arr);
    if (api.dtype(arr) != .bfloat16) return error.DFlash2WrongDtype;
    if (!std.mem.eql(c_int, api.getShape(arr), shape)) return error.DFlash2WrongShape;
    return arr;
}

pub fn loadWeights(allocator: Allocator, io: std.Io, dir_path: []const u8, cfg: *const Config, s: api.Stream) !Weights {
    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(st_path);

    // Strictly validate all 81 tensor names, BF16 dtypes, and shapes before allocating GPU buffers.
    {
        const f = try std.Io.Dir.cwd().openFile(io, st_path, .{});
        defer f.close(io);
        var hdr_arena = std.heap.ArenaAllocator.init(allocator);
        defer hdr_arena.deinit();
        const parsed = try st.readHeaderFile(io, hdr_arena.allocator(), f);
        _ = try validateHeader(cfg, &parsed);
    }

    var loaded = try st.loadFile(allocator, io, st_path, s);
    defer loaded.deinit();

    const scope = api.enter(s);
    defer scope.end();

    const d: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.intermediate_size);
    const fc_in: c_int = @intCast(cfg.fcInDim());
    const qd: c_int = @intCast(cfg.qDim());
    const kvd: c_int = @intCast(cfg.kvDim());
    const hd: c_int = @intCast(cfg.head_dim);
    const ksz: c_int = @intCast(cfg.conv_kernel_size);
    const kproj_out: c_int = @intCast(cfg.kernelProjOutDim());
    const rank: c_int = @intCast(cfg.selector_rank);
    const vocab: c_int = @intCast(cfg.draft_vocab_size);

    var w: Weights = .{ .n_layers = cfg.num_hidden_layers };
    errdefer w.deinit();

    w.fc = try takeChecked(&loaded, "fc.weight", &.{ d, fc_in });
    w.hidden_norm = try takeChecked(&loaded, "hidden_norm.weight", &.{d});
    w.norm = try takeChecked(&loaded, "norm.weight", &.{d});
    w.selector.hidden_projection = try takeChecked(&loaded, "candidate_selector.hidden_projection.weight", &.{ rank, d });
    w.selector.predecessor_codebook = try takeChecked(&loaded, "candidate_selector.predecessor_codebook", &.{ vocab, rank });
    w.selector.successor_codebook = try takeChecked(&loaded, "candidate_selector.successor_codebook", &.{ vocab, rank });

    var buf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const lw = &w.layers[li];
        lw.input_layernorm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{li}), &.{d});
        lw.post_attention_layernorm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{d});
        lw.attention_conv.base_kernel = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{li}), &.{ 2, ksz, d });
        lw.attention_conv.kernel_projection = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), &.{ kproj_out, d });
        lw.mlp_conv.base_kernel = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{li}), &.{ 2, ksz, d });
        lw.mlp_conv.kernel_projection = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), &.{ kproj_out, d });
        const q_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ qd, d });
        defer api.free(q_proj);
        const k_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ kvd, d });
        defer api.free(k_proj);
        const v_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ kvd, d });
        defer api.free(v_proj);
        lw.self_attn.qkv_proj = try api.concat(&.{ q_proj, k_proj, v_proj }, 0);
        lw.self_attn.kv_proj = try api.slice(lw.self_attn.qkv_proj, &.{ qd, 0 }, &.{ qd + 2 * kvd, d }, &.{ 1, 1 });
        lw.self_attn.o_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ d, qd });
        lw.self_attn.q_norm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{hd});
        lw.self_attn.k_norm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{hd});
        const gate_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ inter, d });
        defer api.free(gate_proj);
        const up_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ inter, d });
        defer api.free(up_proj);
        lw.mlp.gate_up_proj = try api.concat(&.{ gate_proj, up_proj }, 0);
        lw.mlp.down_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ d, inter });
    }

    if (loaded.count() != 0) return error.DFlash2TensorCountMismatch;
    return w;
}

// ── Pure CPU math helpers (block construction, attention mask, dynamic conv, CandidateSelector) ──

/// Builds the `[anchor_id, mask_token_id, ..., mask_token_id]` block input of length `block_size`.
pub fn buildBlockInputIds(anchor_id: u32, block_size: usize, mask_token_id: u32, out: []u32) ![]const u32 {
    if (block_size < 2 or out.len < block_size) return error.InvalidDFlash2Block;
    out[0] = anchor_id;
    @memset(out[1..block_size], mask_token_id);
    return out[0..block_size];
}

/// Exact visibility predicate for DFlash2 attention over `[ctx_0 .. ctx_{ctx_len-1}, blk_0 .. blk_{B-1}]`.
///
/// Matches TensorFold `nc_df2_attend`: `is_causal = false` (every query `q_in_block in 0..B-1`
/// attends bidirectionally to ALL `B` tokens in the current draft block), and for sliding layers
/// attends to context keys with `k_idx >= (ctx_len + q_in_block + 1) -| sliding_window` (or all
/// `k_idx < ctx_len` for `full_attention` where `sliding_window == null`).
pub fn attentionVisible(
    q_in_block: usize,
    k_idx: usize,
    ctx_len: usize,
    block_size: usize,
    sliding_window: ?usize,
) bool {
    if (q_in_block >= block_size) return false;
    if (k_idx >= ctx_len + block_size) return false;
    // Intra-block keys are fully bidirectional (`is_causal = false`).
    if (k_idx >= ctx_len) return true;
    // Context keys obey exact per-query sliding window (`p = ctx_len + q_in_block`).
    if (sliding_window) |win| {
        const min_ctx = (ctx_len + q_in_block + 1) -| win;
        return k_idx >= min_ctx;
    }
    return true;
}

/// CPU reference implementation of `GroupedDynamicCausalConv` (`_grouped_dynamic_convolve`),
/// strictly causal within a single draft block (zero-padded for `t < offset`, never crossing block boundaries).
/// - `hidden`: `[B, D]`
/// - `dynamic`: `[B, K, G]` where `G = D / group_size`
/// - `base`: `[K, D]` (slice `base_kernel[0]` for `prepare` or `base_kernel[1]` for `finish`)
/// - `out`: `[B, D]`
pub fn groupedDynamicConvCpu(
    hidden: []const f32,
    dynamic: []const f32,
    base: []const f32,
    block_len: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    out: []f32,
) void {
    const groups = hidden_size / group_size;
    std.debug.assert(hidden.len == block_len * hidden_size);
    std.debug.assert(dynamic.len == block_len * kernel_size * groups);
    std.debug.assert(base.len == kernel_size * hidden_size);
    std.debug.assert(out.len == block_len * hidden_size);
    @memset(out, 0);
    for (0..block_len) |t| {
        for (0..kernel_size) |offset| {
            if (t < offset) continue;
            const src_row = hidden[(t - offset) * hidden_size ..][0..hidden_size];
            const base_row = base[offset * hidden_size ..][0..hidden_size];
            const dyn_row = dynamic[(t * kernel_size + offset) * groups ..][0..groups];
            const dst_row = out[t * hidden_size ..][0..hidden_size];
            for (0..groups) |g| {
                const dw = dyn_row[g];
                const g_off = g * group_size;
                for (0..group_size) |c| {
                    const ch = g_off + c;
                    dst_row[ch] += (base_row[ch] + dw) * src_row[ch];
                }
            }
        }
    }
}

/// Exact DFlash2 `CandidateSelector` bilinear transition score:
/// `S_t(a, b) = U_t(b) + <predecessor_codebook[a] * hidden_projection(h_t), successor_codebook[b]>`.
pub fn selectorScoreCpu(
    unary_logit: f32,
    pred_vec: []const f32,
    gate_vec: []const f32,
    succ_vec: []const f32,
) f32 {
    std.debug.assert(pred_vec.len == gate_vec.len and pred_vec.len == succ_vec.len);
    var dot: f32 = 0;
    for (pred_vec, gate_vec, succ_vec) |p, g, s| {
        dot = @mulAdd(f32, p * g, s, dot);
    }
    return unary_logit + dot;
}

/// Pairwise transition matrix `[K_prev, K_cand]` for Tree-DFlash2 best-first beam/tree expansion.
pub fn scoreTransitionMatrixCpu(
    unary_logits: []const f32,
    pred_vecs: []const f32,
    gate_vec: []const f32,
    succ_vecs: []const f32,
    k_prev: usize,
    k_cand: usize,
    rank: usize,
    out_scores: []f32,
) void {
    std.debug.assert(unary_logits.len == k_cand);
    std.debug.assert(pred_vecs.len == k_prev * rank);
    std.debug.assert(gate_vec.len == rank);
    std.debug.assert(succ_vecs.len == k_cand * rank);
    std.debug.assert(out_scores.len == k_prev * k_cand);
    for (0..k_prev) |pi| {
        const pv = pred_vecs[pi * rank ..][0..rank];
        for (0..k_cand) |ci| {
            const sv = succ_vecs[ci * rank ..][0..rank];
            out_scores[pi * k_cand + ci] = selectorScoreCpu(unary_logits[ci], pv, gate_vec, sv);
        }
    }
}

pub const TopKEntry = struct {
    id: u32,
    logit: f32,
};

/// Selects the top-`k` `(id, logit)` pairs from `row` in descending logit order (lowest ID wins ties).
pub fn extractTopK(row: []const f32, k: usize, out: []TopKEntry) usize {
    const n = @min(k, @min(row.len, out.len));
    if (n == 0) return 0;
    var count: usize = 0;
    for (row, 0..) |val, idx| {
        const id: u32 = @intCast(idx);
        if (count < n) {
            var pos = count;
            while (pos > 0 and (val > out[pos - 1].logit or (val == out[pos - 1].logit and id < out[pos - 1].id))) : (pos -= 1) {
                out[pos] = out[pos - 1];
            }
            out[pos] = .{ .id = id, .logit = val };
            count += 1;
        } else {
            const worst = out[n - 1];
            if (val > worst.logit or (val == worst.logit and id < worst.id)) {
                var pos = n - 1;
                while (pos > 0 and (val > out[pos - 1].logit or (val == out[pos - 1].logit and id < out[pos - 1].id))) : (pos -= 1) {
                    out[pos] = out[pos - 1];
                }
                out[pos] = .{ .id = id, .logit = val };
            }
        }
    }
    return count;
}

/// Calibrated log-odds confidence of `best_idx` over `scores` (clamped to `[-12, 12]`, matching `mistral5_mtp`).
pub fn logOddsConfidence(scores: []const f32, best_idx: usize) f32 {
    if (scores.len == 0 or best_idx >= scores.len) return -12.0;
    var max_v: f32 = -std.math.inf(f32);
    for (scores) |v| if (v > max_v) {
        max_v = v;
    };
    var sum_exp: f64 = 0;
    for (scores) |v| sum_exp += @exp(@as(f64, v - max_v));
    const p_raw = @exp(@as(f64, scores[best_idx] - max_v)) / sum_exp;
    const p = std.math.clamp(p_raw, 1e-12, 1.0 - 1e-12);
    return @floatCast(std.math.clamp(@log(p / (1.0 - p)), -12.0, 12.0));
}

// ── GPU Forward Pass & Runtime ──────────────────────────────────────────────────────────────────

pub const Runtime = struct {
    allocator: Allocator,
    config: Config,
    weights: Weights,
    s: api.Stream,

    pub fn loadFromDir(
        allocator: Allocator,
        io: std.Io,
        dir_path: []const u8,
        s: api.Stream,
        target_n_blocks: u32,
        target_dim: u32,
        target_vocab: u32,
    ) !*Runtime {
        const cfg = try Config.loadFile(allocator, io, dir_path);
        try cfg.validateAgainstTarget(target_n_blocks, target_dim, target_vocab);
        var w = try loadWeights(allocator, io, dir_path, &cfg, s);
        errdefer w.deinit();
        const rt = try allocator.create(Runtime);
        rt.* = .{
            .allocator = allocator,
            .config = cfg,
            .weights = w,
            .s = s,
        };
        log.info("[mistral5] loaded DFlash2 drafter from {s} ({d} layers, block={d}, targets={d}, selector_rank={d}, top_k={d})\n", .{
            dir_path,
            cfg.num_hidden_layers,
            cfg.block_size,
            cfg.n_target_layers,
            cfg.selector_rank,
            cfg.selector_top_k,
        });
        return rt;
    }

    pub fn deinit(self: *Runtime) void {
        self.weights.deinit();
        self.allocator.destroy(self);
    }

    /// Precompiles all 7 DFlash2 custom Metal pipelines and shortlist batch pipelines on tiny dummy
    /// tensors before `core.seal()` so inference incurs zero late PSO compilations.
    pub fn warmPipelines(
        self: *const Runtime,
        output_mode: @FieldType(@import("mistral5_weights.zig").DenseLin, "mode"),
        vocab_size: u32,
        dim: u32,
    ) !void {
        const cfg = &self.config;
        const scope = api.enter(self.s);
        defer scope.end();

        const b: c_int = 4;
        const d: c_int = 32;
        const k_sz: c_int = @intCast(cfg.conv_kernel_size);
        const g_sz: c_int = @intCast(cfg.conv_group_size);
        const groups: c_int = @max(@as(c_int, 1), @divTrunc(d, g_sz));
        const x_gdc = try api.zeros(&.{ b, groups * g_sz }, .bfloat16);
        defer api.free(x_gdc);
        const dyn_gdc = try api.zeros(&.{ b, 2 * k_sz * groups }, .bfloat16);
        defer api.free(dyn_gdc);
        const base_gdc = try api.zeros(&.{ 2, k_sz, groups * g_sz }, .bfloat16);
        defer api.free(base_gdc);
        const gdc0 = try gdcLaunch(x_gdc, dyn_gdc, base_gdc, x_gdc, 0, k_sz, g_sz, false);
        defer api.free(gdc0);
        const gdc1 = try gdcLaunch(x_gdc, dyn_gdc, base_gdc, x_gdc, 1, k_sz, g_sz, true);
        defer api.free(gdc1);

        const gu = try api.zeros(&.{ b, 2 * d }, .bfloat16);
        defer api.free(gu);
        const sw = try swigluLaunch(gu);
        defer api.free(sw);

        const src_k = try api.zeros(&.{ 1, 2, 2, 16 }, .bfloat16);
        defer api.free(src_k);
        const dst_k = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, 2, 4, 16 }));
        defer api.free(dst_k);
        const dst_v = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, 2, 4, 16 }));
        defer api.free(dst_v);
        try kvAppendLaunch(src_k, src_k, dst_k, dst_v, 0, 4);

        const q_a = try api.zeros(&.{ 1, 4, 4, 16 }, .bfloat16);
        defer api.free(q_a);
        const kb_a = try api.zeros(&.{ 1, 2, 4, 16 }, .bfloat16);
        defer api.free(kb_a);
        const attn_y = try attnFusedLaunch(q_a, dst_k, dst_v, kb_a, kb_a, 2, 0, 1, 0.25, 0);
        defer api.free(attn_y);

        const top_k: c_int = @intCast(@min(cfg.selector_top_k, max_selector_top_k));
        const sc_dummy = try api.zeros(&.{ 2, @max(top_k, 4) }, .float32);
        defer api.free(sc_dummy);
        const id_dummy = try api.zeros(&.{ 2, @max(top_k, 4) }, .uint32);
        defer api.free(id_dummy);
        const tk_mapped = try topkLaunch(sc_dummy, id_dummy, top_k);
        defer api.free(tk_mapped[0]);
        defer api.free(tk_mapped[1]);
        const tk_unmapped = try topkLaunch(sc_dummy, null, top_k);
        defer api.free(tk_unmapped[0]);
        defer api.free(tk_unmapped[1]);

        const rank: c_int = @intCast(@min(cfg.selector_rank, max_selector_gpu_rank));
        const gates_d = try api.zeros(&.{ 2, rank }, .bfloat16);
        defer api.free(gates_d);
        const cb_d = try api.zeros(&.{ @max(top_k, 4), rank }, .bfloat16);
        defer api.free(cb_d);
        const anchor_d = try api.zeros(&.{1}, .uint32);
        defer api.free(anchor_d);
        const sel = try selectLaunch(tk_mapped[0], tk_mapped[1], gates_d, cb_d, cb_d, anchor_d);
        defer api.free(sel[0]);
        defer api.free(sel[1]);

        try api.evalAll(&.{ gdc0, gdc1, sw, dst_k, dst_v, attn_y, tk_mapped[0], tk_unmapped[0], sel[0], sel[1] });
        try shortlist.warmDflash2Pipelines(self.s, output_mode, vocab_size, dim);
    }

    /// Concatenates the `n_target_layers` (`[0, 10, 19, 29, 39]`) post-block target readouts
    /// (`[T, dim]` each -> `[T, 5 * dim]`), projects through `fc` (`[3072, 15360]`), and normalizes
    /// with `hidden_norm` (`rms_norm_eps`).
    pub fn projectTargetFeatures(self: *const Runtime, taps: []const Arr) !Arr {
        const n_taps = self.config.n_target_layers;
        if (taps.len != n_taps) return error.TensorShape;
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const joined = try o.concat(taps, 1);
        const proj = try o.own(try mlp.linear(joined, self.weights.fc));
        const normed = try o.rms(proj, self.weights.hidden_norm, self.config.rms_norm_eps);
        return o.result(normed);
    }

    /// Ensures each layer KV buffer has at least `need` sequence capacity, growing geometrically
    /// so steady-state `ingestPendingTaps` writes only `new_len` tokens in-place (zero O(ctx) concat).
    fn ensureKvCapacity(self: *const Runtime, df_state: *state.DFlash2State, need: usize) !void {
        const n_layers = self.config.num_hidden_layers;
        const n_kv: c_int = @intCast(self.config.num_key_value_heads);
        const hd: c_int = @intCast(self.config.head_dim);
        if (n_layers == 0) return;
        const cur_cap = df_state.kv[0].cap_len;
        if (need <= cur_cap and df_state.kv[0].k.ctx != null) return;
        var next_cap: usize = @max(kv_min_cap, cur_cap);
        while (next_cap < need) next_cap *= 2;
        const next_cap_c: c_int = std.math.cast(c_int, next_cap) orelse return error.TensorShape;
        const cached = df_state.cached_len;
        for (0..n_layers) |li| {
            const slot = &df_state.kv[li];
            const new_k = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, n_kv, next_cap_c, hd }));
            errdefer api.free(new_k);
            const new_v = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, n_kv, next_cap_c, hd }));
            errdefer api.free(new_v);
            if (cached > 0 and slot.k.ctx != null and slot.v.ctx != null) {
                const old_k = try api.slice(slot.k, &.{ 0, 0, 0, 0 }, &.{ 1, n_kv, @intCast(cached), hd }, &.{ 1, 1, 1, 1 });
                defer api.free(old_k);
                const old_v = try api.slice(slot.v, &.{ 0, 0, 0, 0 }, &.{ 1, n_kv, @intCast(cached), hd }, &.{ 1, 1, 1, 1 });
                defer api.free(old_v);
                const old_kc = try api.contiguous(old_k);
                defer api.free(old_kc);
                const old_vc = try api.contiguous(old_v);
                defer api.free(old_vc);
                try kvAppendLaunch(old_kc, old_vc, new_k, new_v, 0, next_cap);
            }
            api.free(slot.k);
            api.free(slot.v);
            slot.k = new_k;
            slot.v = new_v;
            slot.cap_len = next_cap;
        }
    }

    /// Projects newly captured target-layer taps from `df_state.pending_taps` into each DFlash2 layer's
    /// pre-allocated KV cache (`df_state.kv[0..num_hidden_layers]`), using fused `kv_proj`, `k_norm`,
    /// RoPE (layers 0..3; skipped on layer 4 per `no_rope_layers=[4]`), and in-place `kv_append`.
    pub fn ingestPendingTaps(self: *const Runtime, df_state: *state.DFlash2State) !void {
        if (df_state.n_targets == 0) return;
        const n_taps = self.config.n_target_layers;
        if (df_state.n_targets != n_taps) return error.TensorShape;
        for (df_state.pending_taps[0..n_taps]) |a| if (a.ctx == null) return error.TensorShape;

        const target_hidden = try self.projectTargetFeatures(df_state.pending_taps[0..n_taps]);
        defer api.free(target_hidden);

        const shape = api.getShape(target_hidden);
        if (shape.len != 2 or shape[0] <= 0) return error.TensorShape;
        const new_len: usize = @intCast(shape[0]);
        const new_len_c: c_int = shape[0];
        const kv_dim: c_int = @intCast(self.config.kvDim());
        const kv_heads: c_int = @intCast(self.config.num_key_value_heads);
        const hd: c_int = @intCast(self.config.head_dim);
        const pos_offset: usize = df_state.cached_len;
        const pos_offset_c: c_int = @intCast(pos_offset);

        try self.ensureKvCapacity(df_state, pos_offset + new_len);

        for (self.weights.layerSlice(), 0..) |*lw, li| {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();

            const kv_lin = try o.own(try mlp.linear(target_hidden, lw.self_attn.kv_proj));
            const k_lin = try o.contiguous(try o.slice(kv_lin, 1, 0, kv_dim));
            const v_lin = try o.contiguous(try o.slice(kv_lin, 1, kv_dim, 2 * kv_dim));

            const k_3d = try o.reshape(k_lin, &.{ new_len_c, kv_heads, hd });
            const k_normed = try o.rms(k_3d, lw.self_attn.k_norm, self.config.rms_norm_eps);
            const k_4d = try o.transpose(try o.reshape(k_normed, &.{ 1, new_len_c, kv_heads, hd }), &.{ 0, 2, 1, 3 });
            const k_ready = if (self.config.hasRope(li))
                try o.own(try api.fastRope(k_4d, hd, false, self.config.rope_theta, 1.0, pos_offset_c, api.none))
            else
                k_4d;

            const v_4d = try o.transpose(try o.reshape(v_lin, &.{ 1, new_len_c, kv_heads, hd }), &.{ 0, 2, 1, 3 });
            const k_cont = try o.contiguous(k_ready);
            const v_cont = try o.contiguous(v_4d);

            const slot = &df_state.kv[li];
            try kvAppendLaunch(k_cont, v_cont, slot.k, slot.v, pos_offset, slot.cap_len);
        }

        df_state.n_layers = @intCast(self.config.num_hidden_layers);
        df_state.cached_len += new_len;
        df_state.clearPending();
    }

    /// Runs the 5-layer DFlash2 transformer + final `norm` over a `[block_size, hidden_size]` BF16
    /// block embedding (`[emb(t1), emb(mask), ..., emb(mask)]`), attending to cached target KV
    /// (with sliding window 4096 on layers 0..3 and full attention on layer 4) and bidirectionally
    /// within the 16-token block. Returns `[block_size, hidden_size]` BF16 hidden states.
    pub fn forwardHidden(self: *const Runtime, df_state: *const state.DFlash2State, block_emb: Arr) !Arr {
        const cfg = &self.config;
        const b_c: c_int = @intCast(cfg.block_size);
        const d_c: c_int = @intCast(cfg.hidden_size);
        try mlp.check(block_emb, .bfloat16, &.{ b_c, d_c });

        var h = try api.retain(block_emb);
        errdefer api.free(h);

        for (self.weights.layerSlice(), 0..) |*lw, li| {
            const next_h = try self.forwardLayer(h, &df_state.kv[li], df_state.cached_len, li, lw);
            api.free(h);
            h = next_h;
        }

        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const normed = try o.rms(h, self.weights.norm, cfg.rms_norm_eps);
        const out = try o.result(normed);
        api.free(h);
        return out;
    }

    fn forwardLayer(self: *const Runtime, x_in: Arr, layer_kv: *const state.DFlash2Kv, ctx_len: usize, layer_idx: usize, lw: *const LayerW) !Arr {
        const cfg = &self.config;
        const k_sz: c_int = @intCast(cfg.conv_kernel_size);
        const g_sz: c_int = @intCast(cfg.conv_group_size);
        var o: Ops = .{ .s = self.s };
        defer o.deinit();

        // 1. Pre-attention RMSNorm + fused `attention_conv.prepare` (`sushi_m5_dflash2_gdc`)
        const normed_attn = try o.rms(x_in, lw.input_layernorm, cfg.rms_norm_eps);
        const attn_dyn = try o.own(try mlp.linear(normed_attn, lw.attention_conv.kernel_projection));
        const attn_in = try o.own(try gdcLaunch(normed_attn, attn_dyn, lw.attention_conv.base_kernel, normed_attn, 0, k_sz, g_sz, false));

        // 2. Fused QKV + bidirectional GQA Flash-Decoding attention (`sushi_m5_dflash2_attn_p1/p2`) + O proj
        const attn_out = try self.dflashAttention(&o, attn_in, layer_kv, ctx_len, layer_idx, &lw.self_attn);

        // 3. Fused `attention_conv.finish` + residual add (`ADD_RES=true`)
        const h_mid = try o.own(try gdcLaunch(attn_out, attn_dyn, lw.attention_conv.base_kernel, x_in, 1, k_sz, g_sz, true));

        // 4. Post-attention RMSNorm + fused `mlp_conv.prepare` + fused Gate/Up NAX GEMM + fused SwiGLU + Down + fused `mlp_conv.finish` + residual
        const normed_mlp = try o.rms(h_mid, lw.post_attention_layernorm, cfg.rms_norm_eps);
        const mlp_dyn = try o.own(try mlp.linear(normed_mlp, lw.mlp_conv.kernel_projection));
        const mlp_in = try o.own(try gdcLaunch(normed_mlp, mlp_dyn, lw.mlp_conv.base_kernel, normed_mlp, 0, k_sz, g_sz, false));
        const gate_up = try o.own(try mlp.linear(mlp_in, lw.mlp.gate_up_proj));
        const swiglu = try o.own(try swigluLaunch(gate_up));
        const down = try o.own(try mlp.linear(swiglu, lw.mlp.down_proj));
        const h_out = try o.own(try gdcLaunch(down, mlp_dyn, lw.mlp_conv.base_kernel, h_mid, 1, k_sz, g_sz, true));

        return o.result(h_out);
    }

    fn dflashAttention(
        self: *const Runtime,
        o: *Ops,
        attn_in: Arr,
        layer_kv: *const state.DFlash2Kv,
        ctx_len: usize,
        layer_idx: usize,
        aw: *const AttnW,
    ) !Arr {
        const cfg = &self.config;
        const b_c: c_int = @intCast(cfg.block_size);
        const q_dim: c_int = @intCast(cfg.qDim());
        const kv_dim: c_int = @intCast(cfg.kvDim());
        const n_q: c_int = @intCast(cfg.num_attention_heads);
        const n_kv: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const block_pos: c_int = @intCast(ctx_len);

        // Single fused QKV NAX projection `[B, q_dim + 2 * kv_dim]` BF16
        const qkv = try o.own(try mlp.linear(attn_in, aw.qkv_proj));
        const q_lin = try o.contiguous(try o.slice(qkv, 1, 0, q_dim));
        const k_lin = try o.contiguous(try o.slice(qkv, 1, q_dim, q_dim + kv_dim));
        const v_lin = try o.contiguous(try o.slice(qkv, 1, q_dim + kv_dim, q_dim + 2 * kv_dim));

        // Per-head QK RMSNorm (head_dim=128)
        const q_normed = try o.rms(try o.reshape(q_lin, &.{ b_c, n_q, hd }), aw.q_norm, cfg.rms_norm_eps);
        const k_normed = try o.rms(try o.reshape(k_lin, &.{ b_c, n_kv, hd }), aw.k_norm, cfg.rms_norm_eps);

        const q_4d = try o.transpose(try o.reshape(q_normed, &.{ 1, b_c, n_q, hd }), &.{ 0, 2, 1, 3 });
        const k_blk_4d = try o.transpose(try o.reshape(k_normed, &.{ 1, b_c, n_kv, hd }), &.{ 0, 2, 1, 3 });
        const v_blk_4d = try o.contiguous(try o.transpose(try o.reshape(v_lin, &.{ 1, b_c, n_kv, hd }), &.{ 0, 2, 1, 3 }));

        // RoPE on layers 0..3; skipped on layer 4 (`no_rope_layers=[4]`)
        const q_rope = if (cfg.hasRope(layer_idx))
            try o.own(try api.fastRope(q_4d, hd, false, cfg.rope_theta, 1.0, block_pos, api.none))
        else
            try o.contiguous(q_4d);
        const k_blk = if (cfg.hasRope(layer_idx))
            try o.own(try api.fastRope(k_blk_4d, hd, false, cfg.rope_theta, 1.0, block_pos, api.none))
        else
            try o.contiguous(k_blk_4d);

        // Fused 2-pass BF16 bidirectional GQA Flash-Decoding directly over `layer_kv` + `k_blk/v_blk`
        const has_ctx = ctx_len > 0 and layer_kv.k.ctx != null and layer_kv.v.ctx != null;
        const win: usize = if (has_ctx and cfg.isSliding(layer_idx)) cfg.sliding_window else 0;
        const win_start: usize = if (win > 0) (ctx_len + 1) -| win else 0;
        const vis_ctx: usize = if (has_ctx) ctx_len - win_start else 0;
        const k_total = vis_ctx + cfg.block_size;
        const parts: usize = attnPartitionCount(k_total);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const k_ctx = if (has_ctx) layer_kv.k else k_blk;
        const v_ctx = if (has_ctx) layer_kv.v else v_blk_4d;

        const ctx_flat = try o.own(try attnFusedLaunch(q_rope, k_ctx, v_ctx, k_blk, v_blk_4d, vis_ctx, win_start, parts, scale, win));
        return o.own(try mlp.linear(ctx_flat, aw.o_proj));
    }

    /// Runs one DFlash2 block-diffusion draft round, returning up to `min(limit, effectiveBlockSize - 1)`
    /// drafted tokens selected via coarse shortlist (or full `lm_head`) + GPU top-K + GPU `CandidateSelector`.
    pub fn draft(self: *const Runtime, m: anytype, req: *state.Request, pending: u32, limit: usize) !types.Draft {
        return self.draftImpl(m, req, pending, limit, null);
    }

    /// Stochastic variant matching `mistral5_mtp.draftSampled` contract (populates `Draft.logits`).
    pub fn draftSampled(
        self: *const Runtime,
        m: anytype,
        req: *state.Request,
        pending: u32,
        limit: usize,
        sampling: sampler.SamplingParams,
        round_root: u64,
        draw_base: u64,
    ) !types.Draft {
        return self.draftImpl(m, req, pending, limit, .{
            .sampling = sampling,
            .root = round_root,
            .base = draw_base,
        });
    }

    const SampleOpts = struct {
        sampling: sampler.SamplingParams,
        root: u64,
        base: u64,
    };

    fn draftImpl(self: *const Runtime, m: anytype, req: *state.Request, pending: u32, limit: usize, sample_opt: ?SampleOpts) !types.Draft {
        const cfg = &self.config;
        const eff_slots: usize = effectiveBlockSize(cfg.block_size) - 1;
        const cap = @min(limit, @min(eff_slots, cfg.draftSlots()));
        if (cap == 0) {
            const ids = try m.allocator.alloc(u32, 1);
            ids[0] = pending;
            return .{ .allocator = m.allocator, .ids = ids, .conf = &.{}, .logits = &.{} };
        }

        // 1. Flush any newly captured target-layer block_readout taps into the pre-allocated DFlash2 KV cache.
        try self.ingestPendingTaps(&req.dflash2);

        // 2. Build `[pending, mask_token_id, ..., mask_token_id]` (always trained `cfg.block_size`) and embed.
        var block_ids_buf: [max_block_size]u32 = undefined;
        const block_ids = try buildBlockInputIds(pending, cfg.block_size, cfg.mask_token_id, &block_ids_buf);
        const block_emb = try m.embed(block_ids);
        defer api.free(block_emb);

        // 3. Run the 5-layer fused DFlash2 forward graph -> `[block_size, hidden_size]` BF16.
        const hidden_all = try self.forwardHidden(&req.dflash2, block_emb);
        defer api.free(hidden_all);

        // 4. Slice predicted future positions `1 .. 1 + cap` -> `[cap, hidden_size]` BF16
        //    and project `CandidateSelector.hidden_projection` in BF16.
        const pred_hidden = try types.rows(hidden_all, 1, 1 + cap);
        defer api.free(pred_hidden);
        const gates_bf16 = try mlp.linear(pred_hidden, self.weights.selector.hidden_projection);
        defer api.free(gates_bf16);

        const top_k: usize = @min(cfg.selector_top_k, max_selector_top_k);

        // 5. Fast GPU path (greedy / point-mass drafting):
        //    shortlist (or full lmHead) -> GPU top-K -> fused GPU CandidateSelector -> SINGLE 124-byte host read!
        if (sample_opt == null and cfg.selector_rank <= max_selector_gpu_rank) {
            const topk_pair = blk: {
                if (!fullLmHeadEnabled()) {
                    if (try shortlist.shortlistCandidates(m, pred_hidden, true)) |cand| {
                        defer cand.deinit();
                        break :blk try topkLaunch(cand.scores, cand.ids, @intCast(top_k));
                    }
                }
                const logits_arr = try m.lmHead(pred_hidden);
                defer api.free(logits_arr);
                break :blk try topkLaunch(logits_arr, null, @intCast(top_k));
            };
            defer api.free(topk_pair[0]);
            defer api.free(topk_pair[1]);

            const anchor_arr = try api.newData(&pending, &.{1}, .uint32);
            defer api.free(anchor_arr);
            const selected = try selectLaunch(
                topk_pair[0],
                topk_pair[1],
                gates_bf16,
                self.weights.selector.predecessor_codebook,
                self.weights.selector.successor_codebook,
                anchor_arr,
            );
            defer api.free(selected[0]);
            defer api.free(selected[1]);

            // Single CPU-GPU sync returning ONLY `[cap + 1] u32` IDs + `[cap] f32` confidences (~124 B).
            try api.evalAll(&selected);
            const ids_host = try api.hostResult(u32, selected[0], cfg.draft_vocab_size);
            const conf_host = try api.hostResult(f32, selected[1], null);
            if (ids_host.len != cap + 1 or conf_host.len != cap) return error.TensorShape;
            const out_ids = try m.allocator.dupe(u32, ids_host);
            errdefer m.allocator.free(out_ids);
            const out_conf = try m.allocator.dupe(f32, conf_host);
            return .{
                .allocator = m.allocator,
                .ids = out_ids,
                .conf = out_conf,
                .logits = &.{},
            };
        }

        // 6. Full-vocab host path (stochastic sampled drafting needing full `[cap, vocab]` `Draft.logits`,
        //    or custom models with `selector_rank > 512`).
        const logits_arr = try m.lmHead(pred_hidden);
        defer api.free(logits_arr);
        const gates_f32 = try api.astype(gates_bf16, .float32);
        defer api.free(gates_f32);

        try api.evalAll(&.{ logits_arr, gates_f32 });
        const vocab: usize = cfg.draft_vocab_size;
        const rank: usize = cfg.selector_rank;
        const logits_host = try api.data(f32, logits_arr);
        const gates_host = try api.data(f32, gates_f32);
        if (logits_host.len != cap * vocab or gates_host.len != cap * rank) return error.TensorShape;

        var topk: [max_block_size][max_selector_top_k]TopKEntry = undefined;
        var gather_ids: [1 + max_block_size * max_selector_top_k]u32 = undefined;
        var gather_len: usize = 0;
        gather_ids[gather_len] = pending;
        gather_len += 1;
        for (0..cap) |t| {
            const row = logits_host[t * vocab ..][0..vocab];
            const got = extractTopK(row, top_k, &topk[t]);
            if (got != top_k) return error.TensorShape;
            for (topk[t][0..top_k]) |e| {
                gather_ids[gather_len] = e.id;
                gather_len += 1;
            }
        }

        const pred_vecs_arr, const succ_vecs_arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const idx_arr = try o.own(try api.newData(&gather_ids, &.{@intCast(gather_len)}, .uint32));
            const p_bf = try o.take(self.weights.selector.predecessor_codebook, idx_arr, 0);
            const s_bf = try o.take(self.weights.selector.successor_codebook, idx_arr, 0);
            const p_f32 = try o.cast(p_bf, .float32);
            const s_f32 = try o.cast(s_bf, .float32);
            const p_out = try o.result(p_f32);
            errdefer api.free(p_out);
            const s_out = try o.result(s_f32);
            break :blk .{ p_out, s_out };
        };
        defer api.free(pred_vecs_arr);
        defer api.free(succ_vecs_arr);

        try api.evalAll(&.{ pred_vecs_arr, succ_vecs_arr });
        const pred_host = try api.data(f32, pred_vecs_arr);
        const succ_host = try api.data(f32, succ_vecs_arr);
        if (pred_host.len != gather_len * rank or succ_host.len != gather_len * rank) return error.TensorShape;

        const out_ids = try m.allocator.alloc(u32, cap + 1);
        errdefer m.allocator.free(out_ids);
        const out_conf = try m.allocator.alloc(f32, cap);
        errdefer m.allocator.free(out_conf);
        const out_logits: []f32 = if (sample_opt != null) try m.allocator.alloc(f32, cap * vocab) else &.{};
        errdefer if (sample_opt != null) m.allocator.free(out_logits);

        out_ids[0] = pending;
        var prev_gather_idx: usize = 0;
        var adj_scores: [max_selector_top_k]f32 = undefined;

        for (0..cap) |t| {
            const pred_vec = pred_host[prev_gather_idx * rank ..][0..rank];
            const gate_vec = gates_host[t * rank ..][0..rank];
            const slot_base = 1 + t * top_k;

            var best_k: usize = 0;
            var best_score: f32 = -std.math.inf(f32);
            for (0..top_k) |ki| {
                const succ_vec = succ_host[(slot_base + ki) * rank ..][0..rank];
                const sc = selectorScoreCpu(topk[t][ki].logit, pred_vec, gate_vec, succ_vec);
                adj_scores[ki] = sc;
                if (sc > best_score or (sc == best_score and topk[t][ki].id < topk[t][best_k].id)) {
                    best_score = sc;
                    best_k = ki;
                }
            }

            if (sample_opt) |so| {
                const dst_row = out_logits[t * vocab ..][0..vocab];
                @memcpy(dst_row, logits_host[t * vocab ..][0..vocab]);
                for (0..top_k) |ki| dst_row[topk[t][ki].id] = adj_scores[ki];
                var q = try spec.FilteredRow.init(m.allocator, dst_row, null, so.sampling);
                defer q.deinit(m.allocator);
                const u = spec.drawUniform(so.root, so.base +% t, spec.DRAFT_DRAW_SALT);
                const picked = q.sample(dst_row, null, u);
                const p = std.math.clamp(q.probOf(dst_row, null, picked), 1e-12, 1.0 - 1e-12);
                out_ids[t + 1] = picked;
                out_conf[t] = @floatCast(std.math.clamp(@log(p / (1.0 - p)), -12.0, 12.0));
                prev_gather_idx = slot_base + best_k;
                for (0..top_k) |ki| {
                    if (topk[t][ki].id == picked) {
                        prev_gather_idx = slot_base + ki;
                        break;
                    }
                }
            } else {
                out_ids[t + 1] = topk[t][best_k].id;
                out_conf[t] = logOddsConfidence(adj_scores[0..top_k], best_k);
                prev_gather_idx = slot_base + best_k;
            }
        }

        return .{
            .allocator = m.allocator,
            .ids = out_ids,
            .conf = out_conf,
            .logits = out_logits,
        };
    }
};

// ── Fused Metal kernel launchers ────────────────────────────────────────────────────────────────

fn attnPartitionCount(k_total: usize) usize {
    if (k_total >= 2048) return 16;
    if (k_total >= 256) return 8;
    return 1;
}

pub fn gdcLaunch(x: Arr, dyn: Arr, base: Arr, res: Arr, half_idx: c_int, k_sz: c_int, g_sz: c_int, add_res: bool) !Arr {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
    const b = sh[0];
    const d = sh[1];
    var cfg: api.KernelConfig = .{
        .grid = .{ d, b, 1 },
        .group = .{ @min(d, 256), 1, 1 },
    };
    try cfg.addOutput(&.{ b, d }, .bfloat16);
    try cfg.addTemplate("HALF", .{ .int = half_idx });
    try cfg.addTemplate("K_SZ", .{ .int = k_sz });
    try cfg.addTemplate("G_SZ", .{ .int = g_sz });
    try cfg.addTemplate("ADD_RES", .{ .boolean = add_res });
    return api.launch1(try mlp.kernel(msl.gdc_spec), &.{ x, dyn, base, res }, &cfg);
}

pub fn swigluLaunch(gate_up: Arr) !Arr {
    const sh = api.getShape(gate_up);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @rem(sh[1], 2) != 0) return error.TensorShape;
    const b = sh[0];
    const inter = @divExact(sh[1], 2);
    var cfg: api.KernelConfig = .{
        .grid = .{ inter, b, 1 },
        .group = .{ @min(inter, 256), 1, 1 },
    };
    try cfg.addOutput(&.{ b, inter }, .bfloat16);
    return api.launch1(try mlp.kernel(msl.swiglu_spec), &.{gate_up}, &cfg);
}

pub fn kvAppendLaunch(src_k: Arr, src_v: Arr, dst_k: Arr, dst_v: Arr, pos_off: usize, cap_len: usize) !void {
    const sh = api.getShape(src_k);
    if (sh.len != 4 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or sh[3] <= 0) return error.TensorShape;
    const n_kv = sh[1];
    const new_len = sh[2];
    const hd = sh[3];
    const meta_vals = [2]u32{ @intCast(pos_off), @intCast(cap_len) };
    const meta = try api.newData(&meta_vals, &.{2}, .uint32);
    defer api.free(meta);
    const total_x = new_len * hd;
    var cfg: api.KernelConfig = .{
        .grid = .{ total_x, n_kv, 1 },
        .group = .{ @min(total_x, 256), 1, 1 },
    };
    try cfg.addOutput(&.{ 1, n_kv, @intCast(cap_len), hd }, .bfloat16);
    try cfg.addOutput(&.{ 1, n_kv, @intCast(cap_len), hd }, .bfloat16);
    var outs = [_]Arr{ dst_k, dst_v };
    try api.launchInPlace(try mlp.kernel(msl.kv_append_spec), &.{ src_k, src_v, meta }, &cfg, &outs);
}

pub fn attnFusedLaunch(
    q: Arr,
    k_ctx: Arr,
    v_ctx: Arr,
    k_blk: Arr,
    v_blk: Arr,
    vis_ctx: usize,
    k_start: usize,
    parts: usize,
    scale: f32,
    sliding_window: usize,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 4 or qsh[0] != 1 or qsh[1] <= 0 or qsh[2] <= 0 or qsh[3] <= 0 or qsh[3] > 128 or @rem(qsh[3], 4) != 0)
        return error.TensorShape;
    const n_q = qsh[1];
    const b = qsh[2];
    const hd = qsh[3];
    const p_c: c_int = @intCast(@max(parts, 1));
    const meta_vals = [5]u32{
        @intCast(vis_ctx),
        @intCast(k_start),
        @intCast(@max(parts, 1)),
        @bitCast(scale),
        @intCast(sliding_window),
    };
    const meta = try api.newData(&meta_vals, &.{5}, .uint32);
    defer api.free(meta);

    var cfg1: api.KernelConfig = .{
        .grid = .{ n_q * 128, p_c, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg1.addOutput(&.{ p_c, n_q, b, hd }, .float32);
    try cfg1.addOutput(&.{ p_c, n_q, b }, .float32);
    try cfg1.addOutput(&.{ p_c, n_q, b }, .float32);
    const p1 = try api.launch3(try mlp.kernel(msl.attn_p1_spec), &.{ q, k_ctx, v_ctx, k_blk, v_blk, meta }, &cfg1);
    defer api.free(p1[0]);
    defer api.free(p1[1]);
    defer api.free(p1[2]);

    var cfg2: api.KernelConfig = .{
        .grid = .{ n_q * 32, b, 1 },
        .group = .{ 32, 1, 1 },
    };
    try cfg2.addOutput(&.{ b, n_q * hd }, .bfloat16);
    return api.launch1(try mlp.kernel(msl.attn_p2_spec), &.{ p1[0], p1[1], p1[2] }, &cfg2);
}

pub fn topkLaunch(scores: Arr, ids: ?Arr, top_k: c_int) ![2]Arr {
    const sh = api.getShape(scores);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] < top_k or top_k <= 0 or top_k > @as(c_int, @intCast(max_selector_top_k)))
        return error.TensorShape;
    const cap = sh[0];
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, cap, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ cap, top_k }, .uint32);
    try cfg.addOutput(&.{ cap, top_k }, .float32);
    try cfg.addTemplate("TOP_K", .{ .int = top_k });
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    return api.launch2(try mlp.kernel(msl.topk_spec), &.{ scores, ids orelse dummy }, &cfg);
}

pub fn selectLaunch(topk_ids: Arr, topk_vals: Arr, gates: Arr, pred_cb: Arr, succ_cb: Arr, anchor: Arr) ![2]Arr {
    const sh = api.getShape(topk_ids);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
    const cap = sh[0];
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, 1, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{cap + 1}, .uint32);
    try cfg.addOutput(&.{cap}, .float32);
    return api.launch2(try mlp.kernel(msl.select_spec), &.{ topk_ids, topk_vals, gates, pred_cb, succ_cb, anchor }, &cfg);
}

// ── Unit Tests ──────────────────────────────────────────────────────────────────────────────────

const nano_dflash2_config_json =
    \\{
    \\  "architectures": ["DFlash2DraftModel"],
    \\  "attention_bias": false,
    \\  "attention_dropout": 0.0,
    \\  "bos_token_id": 1,
    \\  "dflash_config": {
    \\    "block_size": 16,
    \\    "conv_group_size": 16,
    \\    "conv_kernel_size": 4,
    \\    "mask_token_id": 999,
    \\    "selector_rank": 256,
    \\    "selector_top_k": 32,
    \\    "tap_mode": "block_readout",
    \\    "target_layer_ids": [0, 10, 19, 29, 39]
    \\  },
    \\  "draft_vocab_size": 262144,
    \\  "dtype": "bfloat16",
    \\  "eos_token_id": 2,
    \\  "head_dim": 128,
    \\  "hidden_act": "silu",
    \\  "hidden_size": 3072,
    \\  "initializer_range": 0.02,
    \\  "intermediate_size": 12288,
    \\  "is_causal": false,
    \\  "layer_types": [
    \\    "sliding_attention",
    \\    "sliding_attention",
    \\    "sliding_attention",
    \\    "sliding_attention",
    \\    "full_attention"
    \\  ],
    \\  "max_position_embeddings": 1048576,
    \\  "max_window_layers": 5,
    \\  "model_type": "qwen3",
    \\  "no_rope_layers": [4],
    \\  "num_attention_heads": 24,
    \\  "num_hidden_layers": 5,
    \\  "num_key_value_heads": 8,
    \\  "num_target_layers": 40,
    \\  "pad_token_id": 11,
    \\  "rms_norm_eps": 1e-06,
    \\  "rope_parameters": {
    \\    "rope_theta": 10000.0,
    \\    "rope_type": "default"
    \\  },
    \\  "rope_theta": 10000.0,
    \\  "sliding_window": 4096,
    \\  "tie_word_embeddings": false,
    \\  "use_cache": true,
    \\  "use_sliding_window": true,
    \\  "vocab_size": 262144
    \\}
;

/// Builds a synthetic safetensors JSON header for all 81 tensors of `cfg` for schema validation tests.
fn buildSyntheticHeaderJson(allocator: Allocator, cfg: *const Config, omit_key: ?[]const u8, override_key: ?[]const u8, override_dtype: ?[]const u8, override_shape: ?[]const u32, extra_tensor: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '{');

    var offset: u64 = 0;
    var first = true;
    const Helper = struct {
        fn push(
            a: Allocator,
            buf: *std.ArrayList(u8),
            off: *u64,
            is_first: *bool,
            key: []const u8,
            shape: []const u32,
            omit: ?[]const u8,
            ov_k: ?[]const u8,
            ov_dt: ?[]const u8,
            ov_sh: ?[]const u32,
        ) !void {
            if (omit) |o_k| if (std.mem.eql(u8, key, o_k)) return;
            const matched = if (ov_k) |ok| std.mem.eql(u8, key, ok) else false;
            const dt = if (matched and ov_dt != null) ov_dt.? else "BF16";
            const sh = if (matched and ov_sh != null) ov_sh.? else shape;
            const item_sz: u64 = if (std.mem.eql(u8, dt, "F32")) 4 else 2;
            var nb: u64 = item_sz;
            for (sh) |dim| nb *= dim;
            if (!is_first.*) try buf.append(a, ',');
            is_first.* = false;
            const lo = off.*;
            const hi = lo + nb;
            off.* = hi;
            try buf.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ key, dt });
            for (sh, 0..) |dim, idx| {
                if (idx > 0) try buf.append(a, ',');
                try buf.print(a, "{d}", .{dim});
            }
            try buf.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ lo, hi });
        }
    };

    const d = cfg.hidden_size;
    const inter = cfg.intermediate_size;
    const fc_in = cfg.fcInDim();
    const qd = cfg.qDim();
    const kvd = cfg.kvDim();
    const hd = cfg.head_dim;
    const ksz = cfg.conv_kernel_size;
    const kproj_out = cfg.kernelProjOutDim();
    const rank = cfg.selector_rank;
    const vocab = cfg.draft_vocab_size;

    try Helper.push(allocator, &out, &offset, &first, "fc.weight", &.{ d, fc_in }, omit_key, override_key, override_dtype, override_shape);
    try Helper.push(allocator, &out, &offset, &first, "hidden_norm.weight", &.{d}, omit_key, override_key, override_dtype, override_shape);
    try Helper.push(allocator, &out, &offset, &first, "norm.weight", &.{d}, omit_key, override_key, override_dtype, override_shape);
    try Helper.push(allocator, &out, &offset, &first, "candidate_selector.hidden_projection.weight", &.{ rank, d }, omit_key, override_key, override_dtype, override_shape);
    try Helper.push(allocator, &out, &offset, &first, "candidate_selector.predecessor_codebook", &.{ vocab, rank }, omit_key, override_key, override_dtype, override_shape);
    try Helper.push(allocator, &out, &offset, &first, "candidate_selector.successor_codebook", &.{ vocab, rank }, omit_key, override_key, override_dtype, override_shape);

    var nbuf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const layer_specs = [_]struct { suffix: []const u8, shape: []const u32 }{
            .{ .suffix = "attention_conv.base_kernel", .shape = &.{ 2, ksz, d } },
            .{ .suffix = "attention_conv.kernel_projection.weight", .shape = &.{ kproj_out, d } },
            .{ .suffix = "input_layernorm.weight", .shape = &.{d} },
            .{ .suffix = "mlp.down_proj.weight", .shape = &.{ d, inter } },
            .{ .suffix = "mlp.gate_proj.weight", .shape = &.{ inter, d } },
            .{ .suffix = "mlp.up_proj.weight", .shape = &.{ inter, d } },
            .{ .suffix = "mlp_conv.base_kernel", .shape = &.{ 2, ksz, d } },
            .{ .suffix = "mlp_conv.kernel_projection.weight", .shape = &.{ kproj_out, d } },
            .{ .suffix = "post_attention_layernorm.weight", .shape = &.{d} },
            .{ .suffix = "self_attn.k_norm.weight", .shape = &.{hd} },
            .{ .suffix = "self_attn.k_proj.weight", .shape = &.{ kvd, d } },
            .{ .suffix = "self_attn.o_proj.weight", .shape = &.{ d, qd } },
            .{ .suffix = "self_attn.q_norm.weight", .shape = &.{hd} },
            .{ .suffix = "self_attn.q_proj.weight", .shape = &.{ qd, d } },
            .{ .suffix = "self_attn.v_proj.weight", .shape = &.{ kvd, d } },
        };
        for (layer_specs) |sp| {
            const k = try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}", .{ li, sp.suffix });
            try Helper.push(allocator, &out, &offset, &first, k, sp.shape, omit_key, override_key, override_dtype, override_shape);
        }
    }
    if (extra_tensor) {
        try Helper.push(allocator, &out, &offset, &first, "unexpected.weight", &.{d}, null, null, null, null);
    }
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

test "mistral5 dflash2 parses exact NemoChonk-Nano DFlash2 config.json and validates target compatibility" {
    const cfg = try Config.parseJson(std.testing.allocator, nano_dflash2_config_json);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 16), cfg.conv_group_size);
    try std.testing.expectEqual(@as(u32, 4), cfg.conv_kernel_size);
    try std.testing.expectEqual(@as(u32, 999), cfg.mask_token_id);
    try std.testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try std.testing.expectEqual(@as(u32, 32), cfg.selector_top_k);
    try std.testing.expectEqual(TapMode.block_readout, cfg.tap_mode);
    try std.testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 8), cfg.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 3072), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 12288), cfg.intermediate_size);
    try std.testing.expectEqual(@as(u32, 4096), cfg.sliding_window);
    try std.testing.expectEqual(@as(u32, 262144), cfg.vocab_size);
    try std.testing.expectEqual(@as(u32, 262144), cfg.draft_vocab_size);
    try std.testing.expectEqual(@as(u32, 192), cfg.convGroups());
    try std.testing.expectEqual(@as(u32, 1536), cfg.kernelProjOutDim());
    try std.testing.expectEqual(@as(u32, 15360), cfg.fcInDim());
    try std.testing.expectEqual(@as(u32, 3), cfg.gqaFactor());
    try std.testing.expectEqual(@as(usize, 81), cfg.expectedTensorCount());
    try std.testing.expectEqual(@as(usize, 15), cfg.draftSlots());

    // Layers 0..3: sliding_attention with RoPE; Layer 4: full_attention with no RoPE
    for (0..4) |li| {
        try std.testing.expect(cfg.isSliding(li));
        try std.testing.expect(cfg.hasRope(li));
    }
    try std.testing.expect(!cfg.isSliding(4));
    try std.testing.expect(!cfg.hasRope(4));

    // Matches NemoChonk-Nano target geometry (40 blocks, dim 3072, vocab 262144) and rejects Flash (52 blocks, dim 5632)
    try cfg.validateAgainstTarget(40, 3072, 262144);
    try expectError(error.DFlash2TargetMismatch, cfg.validateAgainstTarget(52, 5632, 262144));
    try expectError(error.DFlash2TargetMismatch, cfg.validateAgainstTarget(40, 3072, 131072));
}

test "mistral5 dflash2 target-layer tap mask matches [0, 10, 19, 29, 39] and rejects invalid taps" {
    const cfg = try Config.parseJson(std.testing.allocator, nano_dflash2_config_json);
    try std.testing.expectEqualSlices(u16, &.{ 0, 10, 19, 29, 39 }, cfg.targetLayerIds());

    const expected_mask: u64 = (@as(u64, 1) << 0) | (@as(u64, 1) << 10) | (@as(u64, 1) << 19) | (@as(u64, 1) << 29) | (@as(u64, 1) << 39);
    try std.testing.expectEqual(expected_mask, cfg.targetTapMask());

    for (0..40) |li| {
        const expected_slot: ?usize = switch (li) {
            0 => 0,
            10 => 1,
            19 => 2,
            29 => 3,
            39 => 4,
            else => null,
        };
        try std.testing.expectEqual(expected_slot, cfg.targetTapIndex(li));
    }
    try std.testing.expectEqual(@as(?usize, null), cfg.targetTapIndex(40));

    // Duplicate target layer ID must be rejected
    const dup_json =
        \\{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"intermediate_size":12288,"num_hidden_layers":5,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"vocab_size":262144,"num_target_layers":40,"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,"mask_token_id":999,"selector_rank":256,"selector_top_k":32,"tap_mode":"block_readout","target_layer_ids":[0,10,10,29,39]}}
    ;
    try expectError(error.InvalidDFlash2Config, Config.parseJson(std.testing.allocator, dup_json));

    // Out-of-bounds target layer ID (>= num_target_layers) must be rejected
    const oob_json =
        \\{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"intermediate_size":12288,"num_hidden_layers":5,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"vocab_size":262144,"num_target_layers":40,"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,"mask_token_id":999,"selector_rank":256,"selector_top_k":32,"tap_mode":"block_readout","target_layer_ids":[0,10,19,29,40]}}
    ;
    try expectError(error.InvalidDFlash2Config, Config.parseJson(std.testing.allocator, oob_json));
}

test "mistral5 dflash2 safetensors schema validates all 81 tensors, 921720064 params, and rejects drift" {
    const a = std.testing.allocator;
    const cfg = try Config.parseJson(a, nano_dflash2_config_json);

    // 1. Exact valid 81-tensor header matches TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 byte-for-byte
    {
        const json = try buildSyntheticHeaderJson(a, &cfg, null, null, null, null, false);
        defer a.free(json);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const parsed = try st.parseHeaderJson(arena.allocator(), json, 8 + json.len, null);
        const summary = try validateHeader(&cfg, &parsed);
        try std.testing.expectEqual(@as(usize, 81), summary.tensor_count);
        try std.testing.expectEqual(@as(u64, 921_720_064), summary.total_params);
        try std.testing.expectEqual(@as(u64, 1_843_440_128), summary.total_bytes);
    }

    // 2. Missing tensor -> DFlash2TensorCountMismatch
    {
        const json = try buildSyntheticHeaderJson(a, &cfg, "layers.4.mlp_conv.base_kernel", null, null, null, false);
        defer a.free(json);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const parsed = try st.parseHeaderJson(arena.allocator(), json, 8 + json.len, null);
        try expectError(error.DFlash2TensorCountMismatch, validateHeader(&cfg, &parsed));
    }

    // 3. Extra unexpected tensor -> DFlash2TensorCountMismatch
    {
        const json = try buildSyntheticHeaderJson(a, &cfg, null, null, null, null, true);
        defer a.free(json);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const parsed = try st.parseHeaderJson(arena.allocator(), json, 8 + json.len, null);
        try expectError(error.DFlash2TensorCountMismatch, validateHeader(&cfg, &parsed));
    }

    // 4. Wrong dtype (F16 instead of BF16) -> DFlash2WrongDtype
    {
        const json = try buildSyntheticHeaderJson(a, &cfg, null, "fc.weight", "F16", null, false);
        defer a.free(json);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const parsed = try st.parseHeaderJson(arena.allocator(), json, 8 + json.len, null);
        try expectError(error.DFlash2WrongDtype, validateHeader(&cfg, &parsed));
    }

    // 5. Wrong shape on kernel_projection -> DFlash2WrongShape
    {
        const json = try buildSyntheticHeaderJson(a, &cfg, null, "layers.2.attention_conv.kernel_projection.weight", null, &.{ 768, 3072 }, false);
        defer a.free(json);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const parsed = try st.parseHeaderJson(arena.allocator(), json, 8 + json.len, null);
        try expectError(error.DFlash2WrongShape, validateHeader(&cfg, &parsed));
    }
}

test "mistral5 dflash2 block-16 bidirectional attention mask enforces sliding window 4096 and full attention" {
    const block_size: usize = 16;
    const window: usize = 4096;

    // Context shorter than sliding window: every query sees all context + all 16 block tokens bidirectionally
    for (0..block_size) |q| {
        for (0..100 + block_size) |k| {
            try std.testing.expect(attentionVisible(q, k, 100, block_size, window));
            try std.testing.expect(attentionVisible(q, k, 100, block_size, null));
        }
        // Out-of-bounds key is masked
        try std.testing.expect(!attentionVisible(q, 100 + block_size, 100, block_size, window));
    }

    // Context longer than sliding window (ctx_len = 5000):
    // - Sliding layers (0..3) enforce exact per-query window `k >= (ctx_len + q + 1) - 4096`:
    //   q=0 masks k < 905, keeps [905..5000); q=15 masks k < 920, keeps [920..5000); all [5000..5016) visible bidirectionally
    // - Full attention layer (4) keeps all [0..5016) bidirectionally
    const ctx_len: usize = 5000;
    for (0..block_size) |q| {
        const min_k = ctx_len + q + 1 - window;
        try std.testing.expect(!attentionVisible(q, 0, ctx_len, block_size, window));
        try std.testing.expect(!attentionVisible(q, min_k - 1, ctx_len, block_size, window));
        try std.testing.expect(attentionVisible(q, min_k, ctx_len, block_size, window));
        try std.testing.expect(attentionVisible(q, 4999, ctx_len, block_size, window));
        // Future token inside block (k > q) IS visible (non-causal block diffusion)
        try std.testing.expect(attentionVisible(0, ctx_len + 15, ctx_len, block_size, window));
        try std.testing.expect(attentionVisible(15, ctx_len + 0, ctx_len, block_size, window));
        // Full attention sees token 0 even at ctx_len = 5000
        try std.testing.expect(attentionVisible(q, 0, ctx_len, block_size, null));
    }

    // Block input IDs: slot 0 = anchor, slots 1..15 = mask_token_id (999)
    var buf: [16]u32 = undefined;
    const ids = try buildBlockInputIds(42, 16, 999, &buf);
    try std.testing.expectEqual(@as(u32, 42), ids[0]);
    for (ids[1..]) |id| try std.testing.expectEqual(@as(u32, 999), id);
}

test "mistral5 dflash2 GroupedDynamicCausalConv and CandidateSelector CPU math" {
    // 1. GroupedDynamicCausalConv: B=4, D=4, K=2, group_size=2 (G=2)
    // Identity base kernel: offset 0 = 1.0, offset 1 = 0.0; dynamic adds +0.5 on offset 1 for group 0.
    const hidden = [_]f32{
        1, 2, 3, 4, // t=0
        5, 6, 7, 8, // t=1
        9, 10, 11, 12, // t=2
        13, 14, 15, 16, // t=3
    };
    const base = [_]f32{
        1, 1, 1, 1, // offset 0
        0, 0, 0, 0, // offset 1
    };
    const dyn = [_]f32{
        0, 0, 0.5, 0, // t=0 (offset 1 ignored due to causal block boundary)
        0, 0, 0.5, 0, // t=1: group 0 adds 0.5 * hidden[0] = (0.5, 1.0)
        0, 0, 0.5, 0, // t=2: group 0 adds 0.5 * hidden[1] = (2.5, 3.0)
        0, 0, 0.5, 0, // t=3: group 0 adds 0.5 * hidden[2] = (4.5, 5.0)
    };
    var out: [16]f32 = undefined;
    groupedDynamicConvCpu(&hidden, &dyn, &base, 4, 4, 2, 2, &out);
    // t=0: zero cross-block bleed
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, out[0..4]);
    // t=1: [5+0.5, 6+1.0, 7, 8]
    try std.testing.expectEqualSlices(f32, &.{ 5.5, 7.0, 7.0, 8.0 }, out[4..8]);
    // t=2: [9+2.5, 10+3.0, 11, 12]
    try std.testing.expectEqualSlices(f32, &.{ 11.5, 13.0, 11.0, 12.0 }, out[8..12]);

    // 2. CandidateSelector bilinear pair scoring & transition matrix
    const pred = [_]f32{ 1.0, 2.0, -1.0, 0.5 }; // 2 predecessors, rank 2
    const gate = [_]f32{ 0.5, 1.0 };
    const succ = [_]f32{ 2.0, 1.0, 0.0, 3.0 }; // 2 candidates, rank 2
    const unary = [_]f32{ 1.0, 1.5 };
    var scores: [4]f32 = undefined;
    scoreTransitionMatrixCpu(&unary, &pred, &gate, &succ, 2, 2, 2, &scores);
    // pred[0]*gate = (0.5, 2.0) -> dot succ[0]=(2,1) = 3.0 -> +1.0 = 4.0; dot succ[1]=(0,3) = 6.0 -> +1.5 = 7.5
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 7.5), scores[1], 1e-6);
    // pred[1]*gate = (-0.5, 0.5) -> dot succ[0]=(2,1) = -0.5 -> +1.0 = 0.5; dot succ[1]=(0,3) = 1.5 -> +1.5 = 3.0
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), scores[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), scores[3], 1e-6);

    // 3. Top-K extraction & tie-breaking (lowest ID wins ties)
    const logits = [_]f32{ 0.1, 2.5, 2.5, -1.0, 3.0 };
    var top3: [3]TopKEntry = undefined;
    try std.testing.expectEqual(@as(usize, 3), extractTopK(&logits, 3, &top3));
    try std.testing.expectEqual(@as(u32, 4), top3[0].id);
    try std.testing.expectEqual(@as(u32, 1), top3[1].id);
    try std.testing.expectEqual(@as(u32, 2), top3[2].id);
}

test "mistral5 dflash2 SUSHI_M5_DFLASH2_BLOCK parses and clamps 4..16 with default 16" {
    try std.testing.expectEqual(@as(?u32, null), parseBlockSize(null));
    try std.testing.expectEqual(@as(?u32, null), parseBlockSize(""));
    try std.testing.expectEqual(@as(?u32, null), parseBlockSize("0"));
    try std.testing.expectEqual(@as(?u32, null), parseBlockSize("abc"));
    try std.testing.expectEqual(@as(?u32, 4), parseBlockSize("2"));
    try std.testing.expectEqual(@as(?u32, 4), parseBlockSize("4"));
    try std.testing.expectEqual(@as(?u32, 8), parseBlockSize(" 8 "));
    try std.testing.expectEqual(@as(?u32, 12), parseBlockSize("12"));
    try std.testing.expectEqual(@as(?u32, 16), parseBlockSize("16"));
    try std.testing.expectEqual(@as(?u32, 16), parseBlockSize("32"));
    try std.testing.expectEqual(@as(usize, 1), attnPartitionCount(16));
    try std.testing.expectEqual(@as(usize, 8), attnPartitionCount(512));
    try std.testing.expectEqual(@as(usize, 16), attnPartitionCount(4096));
}

test "mistral5 dflash2 fused GPU kernels match CPU references (GDC, SwiGLU, KV append, Attention, TopK, Selector)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const toBf16 = struct {
        fn f(v: f32) u16 {
            return @truncate(@as(u32, @bitCast(mlp.bf(v))) >> 16);
        }
    }.f;
    const fromBf16 = struct {
        fn f(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }
    }.f;

    // 1. Fused GroupedDynamicCausalConv (`sushi_m5_dflash2_gdc`): prepare (HALF=0) and finish+residual (HALF=1, ADD_RES=true)
    {
        const B = 6;
        const D = 32;
        const K = 4;
        const GS = 16;
        const G = D / GS;
        var x_f: [B * D]f32 = undefined;
        var res_f: [B * D]f32 = undefined;
        var base_f: [2 * K * D]f32 = undefined;
        var dyn_f: [B * 2 * K * G]f32 = undefined;
        var x_bf: [B * D]u16 = undefined;
        var res_bf: [B * D]u16 = undefined;
        var base_bf: [2 * K * D]u16 = undefined;
        var dyn_bf: [B * 2 * K * G]u16 = undefined;
        var rng = std.Random.DefaultPrng.init(101);
        const r = rng.random();
        for (0..B * D) |i| {
            x_bf[i] = toBf16((@as(f32, @floatFromInt(r.intRangeLessThan(i32, -32, 32)))) / 16.0);
            res_bf[i] = toBf16((@as(f32, @floatFromInt(r.intRangeLessThan(i32, -32, 32)))) / 16.0);
            x_f[i] = fromBf16(x_bf[i]);
            res_f[i] = fromBf16(res_bf[i]);
        }
        for (0..2 * K * D) |i| {
            base_bf[i] = toBf16((@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16)))) / 32.0);
            base_f[i] = fromBf16(base_bf[i]);
        }
        for (0..B * 2 * K * G) |i| {
            dyn_bf[i] = toBf16((@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16)))) / 32.0);
            dyn_f[i] = fromBf16(dyn_bf[i]);
        }
        const x_a = try api.newData(&x_bf, &.{ B, D }, .bfloat16);
        defer api.free(x_a);
        const res_a = try api.newData(&res_bf, &.{ B, D }, .bfloat16);
        defer api.free(res_a);
        const base_a = try api.newData(&base_bf, &.{ 2, K, D }, .bfloat16);
        defer api.free(base_a);
        const dyn_a = try api.newData(&dyn_bf, &.{ B, 2 * K * G }, .bfloat16);
        defer api.free(dyn_a);

        // HALF=0 prepare
        const gpu0 = try gdcLaunch(x_a, dyn_a, base_a, x_a, 0, K, GS, false);
        defer api.free(gpu0);
        const got0 = try api.data(u16, gpu0);
        var dyn_half0: [B * K * G]f32 = undefined;
        for (0..B) |t| @memcpy(dyn_half0[t * K * G ..][0 .. K * G], dyn_f[t * 2 * K * G ..][0 .. K * G]);
        var want0: [B * D]f32 = undefined;
        groupedDynamicConvCpu(&x_f, &dyn_half0, base_f[0 .. K * D], B, D, K, GS, &want0);
        for (got0, want0) |gb, wf| try std.testing.expectApproxEqAbs(wf, fromBf16(gb), 2e-2);

        // HALF=1 finish + residual
        const gpu1 = try gdcLaunch(x_a, dyn_a, base_a, res_a, 1, K, GS, true);
        defer api.free(gpu1);
        const got1 = try api.data(u16, gpu1);
        var dyn_half1: [B * K * G]f32 = undefined;
        for (0..B) |t| @memcpy(dyn_half1[t * K * G ..][0 .. K * G], dyn_f[t * 2 * K * G + K * G ..][0 .. K * G]);
        var want1: [B * D]f32 = undefined;
        groupedDynamicConvCpu(&x_f, &dyn_half1, base_f[K * D ..][0 .. K * D], B, D, K, GS, &want1);
        for (got1, want1, res_f) |gb, wf, rf| try std.testing.expectApproxEqAbs(wf + rf, fromBf16(gb), 2e-2);
    }

    // 2. Fused SwiGLU (`sushi_m5_dflash2_swiglu`)
    {
        const B = 4;
        const inter = 16;
        var gu_bf: [B * 2 * inter]u16 = undefined;
        for (&gu_bf, 0..) |*v, i| v.* = toBf16((@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14))) / 4.0);
        const gu_a = try api.newData(&gu_bf, &.{ B, 2 * inter }, .bfloat16);
        defer api.free(gu_a);
        const out_a = try swigluLaunch(gu_a);
        defer api.free(out_a);
        const got = try api.data(u16, out_a);
        for (0..B) |t| {
            for (0..inter) |c| {
                const g = fromBf16(gu_bf[t * 2 * inter + c]);
                const u = fromBf16(gu_bf[t * 2 * inter + inter + c]);
                const want = (g / (1.0 + @exp(-g))) * u;
                try std.testing.expectApproxEqAbs(want, fromBf16(got[t * inter + c]), 5e-2);
            }
        }
    }

    // 3. Fused KV append (`sushi_m5_dflash2_kv_append`) + Fused 2-pass Bidirectional GQA Attention (`attn_p1/p2`)
    {
        const n_q = 6;
        const n_kv = 2;
        const gqa = n_q / n_kv;
        const hd = 32;
        const cap_len = 16;
        const ctx_len = 10;
        const B = 16;
        const win_start = 4; // simulate full-window prefix [4..10) = 6 ctx tokens + 16 block tokens
        const scale: f32 = 1.0 / @sqrt(@as(f32, hd));

        var rng = std.Random.DefaultPrng.init(202);
        const r = rng.random();
        var q_bf: [n_q * B * hd]u16 = undefined;
        var kc_bf: [n_kv * ctx_len * hd]u16 = undefined;
        var vc_bf: [n_kv * ctx_len * hd]u16 = undefined;
        var kb_bf: [n_kv * B * hd]u16 = undefined;
        var vb_bf: [n_kv * B * hd]u16 = undefined;
        for (&q_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&kc_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&vc_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&kb_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&vb_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);

        const q_a = try api.newData(&q_bf, &.{ 1, n_q, B, hd }, .bfloat16);
        defer api.free(q_a);
        const kb_a = try api.newData(&kb_bf, &.{ 1, n_kv, B, hd }, .bfloat16);
        defer api.free(kb_a);
        const vb_a = try api.newData(&vb_bf, &.{ 1, n_kv, B, hd }, .bfloat16);
        defer api.free(vb_a);

        // Append ctx in two chunks (6 + 4) into cap_len=16 using `kvAppendLaunch`
        const dst_k = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, n_kv, cap_len, hd }));
        defer api.free(dst_k);
        const dst_v = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ 1, n_kv, cap_len, hd }));
        defer api.free(dst_v);
        var c1_k: [n_kv * 6 * hd]u16 = undefined;
        var c1_v: [n_kv * 6 * hd]u16 = undefined;
        var c2_k: [n_kv * 4 * hd]u16 = undefined;
        var c2_v: [n_kv * 4 * hd]u16 = undefined;
        for (0..n_kv) |h| {
            @memcpy(c1_k[h * 6 * hd ..][0 .. 6 * hd], kc_bf[h * ctx_len * hd ..][0 .. 6 * hd]);
            @memcpy(c1_v[h * 6 * hd ..][0 .. 6 * hd], vc_bf[h * ctx_len * hd ..][0 .. 6 * hd]);
            @memcpy(c2_k[h * 4 * hd ..][0 .. 4 * hd], kc_bf[(h * ctx_len + 6) * hd ..][0 .. 4 * hd]);
            @memcpy(c2_v[h * 4 * hd ..][0 .. 4 * hd], vc_bf[(h * ctx_len + 6) * hd ..][0 .. 4 * hd]);
        }
        const a1k = try api.newData(&c1_k, &.{ 1, n_kv, 6, hd }, .bfloat16);
        defer api.free(a1k);
        const a1v = try api.newData(&c1_v, &.{ 1, n_kv, 6, hd }, .bfloat16);
        defer api.free(a1v);
        const a2k = try api.newData(&c2_k, &.{ 1, n_kv, 4, hd }, .bfloat16);
        defer api.free(a2k);
        const a2v = try api.newData(&c2_v, &.{ 1, n_kv, 4, hd }, .bfloat16);
        defer api.free(a2v);
        try kvAppendLaunch(a1k, a1v, dst_k, dst_v, 0, cap_len);
        try kvAppendLaunch(a2k, a2v, dst_k, dst_v, 6, cap_len);

        // Compare both single-partition (P=1) and multi-partition (P=4) GPU attention against exact CPU FP32 reference,
        // exercising both full attention (win=0) and per-query sliding window (win=7: row 0 starts at k=4, row 15 at k=19 -> k>=ctx_len).
        for ([_]usize{ 0, 7 }) |win| {
            const w_start: usize = if (win > 0) (ctx_len + 1) -| win else win_start;
            const v_ctx: usize = ctx_len - w_start;
            for ([_]usize{ 1, 4 }) |parts| {
                const out_a = try attnFusedLaunch(q_a, dst_k, dst_v, kb_a, vb_a, v_ctx, w_start, parts, scale, win);
                defer api.free(out_a);
                const got = try api.data(u16, out_a);
                for (0..n_q) |qh| {
                    const kvh = qh / gqa;
                    for (0..B) |bi| {
                        const abs_lo: usize = if (win > 0) (ctx_len + bi + 1) -| win else w_start;
                        const row_lo: usize = abs_lo -| w_start;
                        var scores: [ctx_len + B]f32 = undefined;
                        var max_s: f32 = -std.math.inf(f32);
                        for (row_lo..v_ctx + B) |ki| {
                            var dot: f32 = 0;
                            for (0..hd) |d| {
                                const qv = fromBf16(q_bf[(qh * B + bi) * hd + d]);
                                const kv = if (ki < v_ctx)
                                    fromBf16(kc_bf[(kvh * ctx_len + w_start + ki) * hd + d])
                                else
                                    fromBf16(kb_bf[(kvh * B + (ki - v_ctx)) * hd + d]);
                                dot += qv * kv;
                            }
                            scores[ki] = dot * scale;
                            if (scores[ki] > max_s) max_s = scores[ki];
                        }
                        var sum_e: f32 = 0;
                        for (row_lo..v_ctx + B) |ki| {
                            scores[ki] = @exp(scores[ki] - max_s);
                            sum_e += scores[ki];
                        }
                        for (0..hd) |d| {
                            var acc: f32 = 0;
                            for (row_lo..v_ctx + B) |ki| {
                                const vv = if (ki < v_ctx)
                                    fromBf16(vc_bf[(kvh * ctx_len + w_start + ki) * hd + d])
                                else
                                    fromBf16(vb_bf[(kvh * B + (ki - v_ctx)) * hd + d]);
                                acc += (scores[ki] / sum_e) * vv;
                            }
                            try std.testing.expectApproxEqAbs(acc, fromBf16(got[(bi * n_q + qh) * hd + d]), 2e-2);
                        }
                    }
                }
            }
        }
    }

    // 4. GPU Top-K (`sushi_m5_dflash2_topk`, MAPPED=true & false) + Fused GPU CandidateSelector (`sushi_m5_dflash2_select`)
    {
        const cap = 5;
        const N = 40;
        const K = 8;
        const V = 64;
        const rank = 32;
        const anchor: u32 = 7;

        var rng = std.Random.DefaultPrng.init(303);
        const r = rng.random();
        var sc: [cap * N]f32 = undefined;
        var cand_ids: [cap * N]u32 = undefined;
        for (0..cap) |t| {
            for (0..N) |j| {
                sc[t * N + j] = @as(f32, @floatFromInt(r.intRangeLessThan(i32, -20, 20))) / 4.0;
                cand_ids[t * N + j] = @intCast((j * 3 + t * 5) % V);
            }
        }
        // Inject an exact tie on row 0 to verify lowest-ID tie-breaking.
        sc[0] = 9.5;
        sc[1] = 9.5;
        cand_ids[0] = 20;
        cand_ids[1] = 10;

        const sc_a = try api.newData(&sc, &.{ cap, N }, .float32);
        defer api.free(sc_a);
        const ids_a = try api.newData(&cand_ids, &.{ cap, N }, .uint32);
        defer api.free(ids_a);

        // Mapped top-K parity
        const tk_m = try topkLaunch(sc_a, ids_a, K);
        defer api.free(tk_m[0]);
        defer api.free(tk_m[1]);
        try api.evalAll(&tk_m);
        const got_tk_ids = try api.data(u32, tk_m[0]);
        const got_tk_vals = try api.data(f32, tk_m[1]);
        // Tie on row 0: id 10 must precede id 20!
        try std.testing.expectEqual(@as(u32, 10), got_tk_ids[0]);
        try std.testing.expectEqual(@as(u32, 20), got_tk_ids[1]);

        // Unmapped top-K parity against CPU `extractTopK`
        const tk_u = try topkLaunch(sc_a, null, K);
        defer api.free(tk_u[0]);
        defer api.free(tk_u[1]);
        try api.evalAll(&tk_u);
        const got_u_ids = try api.data(u32, tk_u[0]);
        const got_u_vals = try api.data(f32, tk_u[1]);
        for (0..cap) |t| {
            var ref: [K]TopKEntry = undefined;
            _ = extractTopK(sc[t * N ..][0..N], K, &ref);
            for (0..K) |ki| {
                try std.testing.expectEqual(ref[ki].id, got_u_ids[t * K + ki]);
                try std.testing.expectApproxEqAbs(ref[ki].logit, got_u_vals[t * K + ki], 1e-6);
            }
        }

        // Fused GPU CandidateSelector chain parity against CPU `selectorScoreCpu` + `logOddsConfidence`
        var gates_bf: [cap * rank]u16 = undefined;
        var pred_bf: [V * rank]u16 = undefined;
        var succ_bf: [V * rank]u16 = undefined;
        for (&gates_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&pred_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        for (&succ_bf) |*v| v.* = toBf16(@as(f32, @floatFromInt(r.intRangeLessThan(i32, -16, 16))) / 16.0);
        const gates_a = try api.newData(&gates_bf, &.{ cap, rank }, .bfloat16);
        defer api.free(gates_a);
        const pred_a = try api.newData(&pred_bf, &.{ V, rank }, .bfloat16);
        defer api.free(pred_a);
        const succ_a = try api.newData(&succ_bf, &.{ V, rank }, .bfloat16);
        defer api.free(succ_a);
        const anchor_a = try api.newData(&anchor, &.{1}, .uint32);
        defer api.free(anchor_a);

        const sel = try selectLaunch(tk_m[0], tk_m[1], gates_a, pred_a, succ_a, anchor_a);
        defer api.free(sel[0]);
        defer api.free(sel[1]);
        try api.evalAll(&sel);
        const got_ids = try api.data(u32, sel[0]);
        const got_conf = try api.data(f32, sel[1]);
        try std.testing.expectEqual(anchor, got_ids[0]);

        var prev_id: u32 = anchor;
        for (0..cap) |t| {
            var p_vec: [rank]f32 = undefined;
            var g_vec: [rank]f32 = undefined;
            for (0..rank) |d| {
                p_vec[d] = fromBf16(pred_bf[@as(usize, prev_id) * rank + d]);
                g_vec[d] = fromBf16(gates_bf[t * rank + d]);
            }
            var adj: [K]f32 = undefined;
            var best_k: usize = 0;
            var best_sc: f32 = -std.math.inf(f32);
            for (0..K) |ki| {
                const cid = got_tk_ids[t * K + ki];
                var s_vec: [rank]f32 = undefined;
                for (0..rank) |d| s_vec[d] = fromBf16(succ_bf[@as(usize, cid) * rank + d]);
                adj[ki] = selectorScoreCpu(got_tk_vals[t * K + ki], &p_vec, &g_vec, &s_vec);
                if (adj[ki] > best_sc or (adj[ki] == best_sc and cid < got_tk_ids[t * K + best_k])) {
                    best_sc = adj[ki];
                    best_k = ki;
                }
            }
            const want_id = got_tk_ids[t * K + best_k];
            const want_conf = logOddsConfidence(&adj, best_k);
            try std.testing.expectEqual(want_id, got_ids[t + 1]);
            try std.testing.expectApproxEqAbs(want_conf, got_conf[t], 1e-4);
            prev_id = want_id;
        }
    }
}
