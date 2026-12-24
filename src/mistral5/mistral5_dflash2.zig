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
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");

const Arr = api.Arr;
const Allocator = std.mem.Allocator;

pub const env_dir = "SUSHI_M5_DFLASH2_DIR";
pub const max_layers: usize = state.max_dflash2_layers;
pub const max_target_layers: usize = state.max_dflash2_targets;
pub const max_block_size: usize = 32;
pub const max_selector_top_k: usize = 64;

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
    q_proj: Arr = api.none,
    k_proj: Arr = api.none,
    v_proj: Arr = api.none,
    o_proj: Arr = api.none,
    q_norm: Arr = api.none,
    k_norm: Arr = api.none,

    pub fn deinit(self: *AttnW) void {
        api.free(self.q_proj);
        api.free(self.k_proj);
        api.free(self.v_proj);
        api.free(self.o_proj);
        api.free(self.q_norm);
        api.free(self.k_norm);
        self.* = .{};
    }
};

pub const MlpW = struct {
    gate_proj: Arr = api.none,
    up_proj: Arr = api.none,
    down_proj: Arr = api.none,

    pub fn deinit(self: *MlpW) void {
        api.free(self.gate_proj);
        api.free(self.up_proj);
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
        lw.self_attn.q_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ qd, d });
        lw.self_attn.k_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ kvd, d });
        lw.self_attn.v_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ kvd, d });
        lw.self_attn.o_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ d, qd });
        lw.self_attn.q_norm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{hd});
        lw.self_attn.k_norm = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{hd});
        lw.mlp.gate_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ inter, d });
        lw.mlp.up_proj = try takeChecked(&loaded, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ inter, d });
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
/// DFlash2 sets `is_causal = false`: every query `q_in_block in 0..B-1` attends bidirectionally to
/// ALL `B` tokens in the current draft block, and to context keys `k_idx < ctx_len` that fall inside
/// the layer's sliding window (`ctx_len - window <= k_idx < ctx_len`, or all `k_idx < ctx_len` for
/// `full_attention` where `window == null`).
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
    // Context keys are visible within the layer's window (or unconditionally for full attention).
    if (sliding_window) |win| {
        const min_ctx = ctx_len -| win;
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

    /// Projects newly captured target-layer taps from `df_state.pending_taps` into each DFlash2 layer's
    /// KV cache (`df_state.kv[0..num_hidden_layers]`), applying `k_norm` and RoPE (layers 0..3; skipped
    /// on layer 4 per `no_rope_layers=[4]`). Clears `pending_taps` on success.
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
        const kv_heads: c_int = @intCast(self.config.num_key_value_heads);
        const hd: c_int = @intCast(self.config.head_dim);
        const pos_offset: c_int = @intCast(df_state.cached_len);

        for (self.weights.layerSlice(), 0..) |*lw, li| {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();

            const k_lin = try o.own(try mlp.linear(target_hidden, lw.self_attn.k_proj));
            const v_lin = try o.own(try mlp.linear(target_hidden, lw.self_attn.v_proj));

            const k_3d = try o.reshape(k_lin, &.{ new_len_c, kv_heads, hd });
            const k_normed = try o.rms(k_3d, lw.self_attn.k_norm, self.config.rms_norm_eps);
            const k_4d = try o.transpose(try o.reshape(k_normed, &.{ 1, new_len_c, kv_heads, hd }), &.{ 0, 2, 1, 3 });
            const k_ready = if (self.config.hasRope(li))
                try o.own(try api.fastRope(k_4d, hd, false, self.config.rope_theta, 1.0, pos_offset, api.none))
            else
                k_4d;

            const v_4d = try o.transpose(try o.reshape(v_lin, &.{ 1, new_len_c, kv_heads, hd }), &.{ 0, 2, 1, 3 });
            const k_cont = try o.contiguous(k_ready);
            const v_cont = try o.contiguous(v_4d);

            const slot = &df_state.kv[li];
            const next_k = if (slot.k.ctx != null) try api.concat(&.{ slot.k, k_cont }, 2) else try api.retain(k_cont);
            errdefer api.free(next_k);
            const next_v = if (slot.v.ctx != null) try api.concat(&.{ slot.v, v_cont }, 2) else try api.retain(v_cont);
            errdefer api.free(next_v);

            api.free(slot.k);
            api.free(slot.v);
            slot.k = next_k;
            slot.v = next_v;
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
        var o: Ops = .{ .s = self.s };
        defer o.deinit();

        // 1. Pre-attention RMSNorm + `attention_conv.prepare`
        const normed_attn = try o.rms(x_in, lw.input_layernorm, cfg.rms_norm_eps);
        const attn_prep = try groupedDynamicConvPrepare(&o, normed_attn, &lw.attention_conv, cfg);

        // 2. DFlash2 cross+self bidirectional block attention
        const attn_out = try self.dflashAttention(&o, attn_prep.prepared, layer_kv, ctx_len, layer_idx, &lw.self_attn);

        // 3. `attention_conv.finish` + residual
        const attn_conv_out = try groupedDynamicConvFinish(&o, attn_out, attn_prep.finish_delta, &lw.attention_conv, cfg);
        const h_mid = try o.binary(.add, x_in, attn_conv_out);

        // 4. Post-attention RMSNorm + `mlp_conv.prepare` + SwiGLU MLP + `mlp_conv.finish` + residual
        const normed_mlp = try o.rms(h_mid, lw.post_attention_layernorm, cfg.rms_norm_eps);
        const mlp_prep = try groupedDynamicConvPrepare(&o, normed_mlp, &lw.mlp_conv, cfg);
        const gate = try o.own(try mlp.linear(mlp_prep.prepared, lw.mlp.gate_proj));
        const up = try o.own(try mlp.linear(mlp_prep.prepared, lw.mlp.up_proj));
        const swiglu = try o.binary(.mul, try o.silu(gate), up);
        const down = try o.own(try mlp.linear(swiglu, lw.mlp.down_proj));
        const mlp_conv_out = try groupedDynamicConvFinish(&o, down, mlp_prep.finish_delta, &lw.mlp_conv, cfg);
        const h_out = try o.binary(.add, h_mid, mlp_conv_out);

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
        const n_q: c_int = @intCast(cfg.num_attention_heads);
        const n_kv: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const gqa: c_int = @intCast(cfg.gqaFactor());
        const block_pos: c_int = @intCast(ctx_len);

        // Q/K/V projections for the `block_size` draft tokens
        const q_lin = try o.own(try mlp.linear(attn_in, aw.q_proj));
        const k_lin = try o.own(try mlp.linear(attn_in, aw.k_proj));
        const v_lin = try o.own(try mlp.linear(attn_in, aw.v_proj));

        // Per-head QK RMSNorm (head_dim=128)
        const q_normed = try o.rms(try o.reshape(q_lin, &.{ b_c, n_q, hd }), aw.q_norm, cfg.rms_norm_eps);
        const k_normed = try o.rms(try o.reshape(k_lin, &.{ b_c, n_kv, hd }), aw.k_norm, cfg.rms_norm_eps);

        const q_4d = try o.transpose(try o.reshape(q_normed, &.{ 1, b_c, n_q, hd }), &.{ 0, 2, 1, 3 });
        const k_blk_4d = try o.transpose(try o.reshape(k_normed, &.{ 1, b_c, n_kv, hd }), &.{ 0, 2, 1, 3 });
        const v_blk_4d = try o.transpose(try o.reshape(v_lin, &.{ 1, b_c, n_kv, hd }), &.{ 0, 2, 1, 3 });

        // RoPE on layers 0..3; skipped on layer 4 (`no_rope_layers=[4]`)
        const q_rope = if (cfg.hasRope(layer_idx))
            try o.own(try api.fastRope(q_4d, hd, false, cfg.rope_theta, 1.0, block_pos, api.none))
        else
            q_4d;
        const k_blk = if (cfg.hasRope(layer_idx))
            try o.own(try api.fastRope(k_blk_4d, hd, false, cfg.rope_theta, 1.0, block_pos, api.none))
        else
            k_blk_4d;

        // Slice cached target context KV to sliding window (4096 on layers 0..3; full on layer 4)
        var k_all = k_blk;
        var v_all = v_blk_4d;
        var k_total: c_int = b_c;
        if (ctx_len > 0 and layer_kv.k.ctx != null and layer_kv.v.ctx != null) {
            const win_start: usize = if (cfg.isSliding(layer_idx)) ctx_len -| cfg.sliding_window else 0;
            const vis_ctx = ctx_len - win_start;
            const k_ctx = if (win_start > 0)
                try o.slice(layer_kv.k, 2, @intCast(win_start), @intCast(ctx_len))
            else
                layer_kv.k;
            const v_ctx = if (win_start > 0)
                try o.slice(layer_kv.v, 2, @intCast(win_start), @intCast(ctx_len))
            else
                layer_kv.v;
            k_all = try o.concat(&.{ k_ctx, k_blk }, 2);
            v_all = try o.concat(&.{ v_ctx, v_blk_4d }, 2);
            k_total = @intCast(vis_ctx + cfg.block_size);
        }

        // GQA expansion: `[1, n_kv, K_total, hd]` -> `[n_kv, gqa, K_total, hd]` -> `[1, n_q, K_total, hd]`
        const k_exp = if (gqa > 1) blk: {
            const k_b = try o.broadcast(try o.reshape(try o.contiguous(k_all), &.{ n_kv, 1, k_total, hd }), &.{ n_kv, gqa, k_total, hd });
            break :blk try o.reshape(try o.contiguous(k_b), &.{ 1, n_q, k_total, hd });
        } else k_all;
        const v_exp = if (gqa > 1) blk: {
            const v_b = try o.broadcast(try o.reshape(try o.contiguous(v_all), &.{ n_kv, 1, k_total, hd }), &.{ n_kv, gqa, k_total, hd });
            break :blk try o.reshape(try o.contiguous(v_b), &.{ 1, n_q, k_total, hd });
        } else v_all;

        // Bidirectional block-16 attention in FP32 (`is_causal = false`):
        // every query in the block attends to all `k_total` visible context + block keys.
        const q_f32 = try o.cast(q_rope, .float32);
        const k_f32_t = try o.transpose(try o.cast(k_exp, .float32), &.{ 0, 1, 3, 2 });
        const v_f32 = try o.cast(v_exp, .float32);
        const inv_sqrt_d = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))), .float32);
        const scores = try o.binary(.mul, try o.binary(.mm, q_f32, k_f32_t), inv_sqrt_d);
        const probs = try o.softmax(scores, -1);
        const ctx_f32 = try o.binary(.mm, probs, v_f32);
        const ctx_bf16 = try o.cast(ctx_f32, .bfloat16);
        const ctx_flat = try o.reshape(try o.contiguous(try o.transpose(ctx_bf16, &.{ 0, 2, 1, 3 })), &.{ b_c, n_q * hd });
        return o.own(try mlp.linear(ctx_flat, aw.o_proj));
    }

    /// Runs one DFlash2 block-diffusion draft round, returning up to `min(limit, block_size - 1)`
    /// drafted tokens selected via the target `lm_head` + low-rank `CandidateSelector`.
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
        const cap = @min(limit, cfg.draftSlots());
        if (cap == 0) {
            const ids = try m.allocator.alloc(u32, 1);
            ids[0] = pending;
            return .{ .allocator = m.allocator, .ids = ids, .conf = &.{}, .logits = &.{} };
        }

        // 1. Flush any newly captured target-layer block_readout taps into the DFlash2 KV cache.
        try self.ingestPendingTaps(&req.dflash2);

        // 2. Build `[pending, mask_token_id, ..., mask_token_id]` and embed via target `tok_embeddings`.
        var block_ids_buf: [max_block_size]u32 = undefined;
        const block_ids = try buildBlockInputIds(pending, cfg.block_size, cfg.mask_token_id, &block_ids_buf);
        const block_emb = try m.embed(block_ids);
        defer api.free(block_emb);

        // 3. Run the 5-layer DFlash2 forward graph -> `[block_size, hidden_size]` BF16.
        const hidden_all = try self.forwardHidden(&req.dflash2, block_emb);
        defer api.free(hidden_all);

        // 4. Slice predicted future positions `1 .. 1 + cap` -> `[cap, hidden_size]` BF16
        //    and project through target `lm_head` + `CandidateSelector.hidden_projection`.
        const pred_hidden = try types.rows(hidden_all, 1, 1 + cap);
        defer api.free(pred_hidden);

        const logits_arr = try m.lmHead(pred_hidden);
        defer api.free(logits_arr);
        const gates_bf16 = try mlp.linear(pred_hidden, self.weights.selector.hidden_projection);
        defer api.free(gates_bf16);
        const gates_f32 = try api.astype(gates_bf16, .float32);
        defer api.free(gates_f32);

        try api.evalAll(&.{ logits_arr, gates_f32 });
        const vocab: usize = cfg.draft_vocab_size;
        const rank: usize = cfg.selector_rank;
        const top_k: usize = @min(cfg.selector_top_k, max_selector_top_k);
        const logits_host = try api.data(f32, logits_arr);
        const gates_host = try api.data(f32, gates_f32);
        if (logits_host.len != cap * vocab or gates_host.len != cap * rank) return error.TensorShape;

        // 5. Extract top-K unary candidates per slot and gather ONLY the needed codebook rows on GPU.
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

        // Gather predecessor & successor codebook vectors for `[anchor, slot0_topK, ..., slot{cap-1}_topK]`.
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

        // 6. Linear-chain CandidateSelector decoding across slots `0..cap-1`.
        const out_ids = try m.allocator.alloc(u32, cap + 1);
        errdefer m.allocator.free(out_ids);
        const out_conf = try m.allocator.alloc(f32, cap);
        errdefer m.allocator.free(out_conf);
        const out_logits: []f32 = if (sample_opt != null) try m.allocator.alloc(f32, cap * vocab) else &.{};
        errdefer if (sample_opt != null) m.allocator.free(out_logits);

        out_ids[0] = pending;
        var prev_gather_idx: usize = 0; // index 0 holds `anchor = pending`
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
                // Apply selector bilinear adjustment to the top-K candidates in the sampled distribution.
                for (0..top_k) |ki| dst_row[topk[t][ki].id] = adj_scores[ki];
                var q = try spec.FilteredRow.init(m.allocator, dst_row, null, so.sampling);
                defer q.deinit(m.allocator);
                const u = spec.drawUniform(so.root, so.base +% t, spec.DRAFT_DRAW_SALT);
                const picked = q.sample(dst_row, null, u);
                const p = std.math.clamp(q.probOf(dst_row, null, picked), 1e-12, 1.0 - 1e-12);
                out_ids[t + 1] = picked;
                out_conf[t] = @floatCast(std.math.clamp(@log(p / (1.0 - p)), -12.0, 12.0));
                // Track predecessor index if sampled token is in top-K; otherwise fall back to best_k.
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

const ConvPrep = struct {
    prepared: Arr,
    finish_delta: Arr,
};

fn groupedDynamicConvPrepare(o: *Ops, x: Arr, conv: *const ConvW, cfg: *const Config) !ConvPrep {
    const b_c: c_int = @intCast(cfg.block_size);
    const k_c: c_int = @intCast(cfg.conv_kernel_size);
    const g_c: c_int = @intCast(cfg.convGroups());
    const half: c_int = k_c * g_c;

    const dyn_flat = try o.own(try mlp.linear(x, conv.kernel_projection));
    const prep_delta = try o.reshape(try o.contiguous(try o.slice(dyn_flat, 1, 0, half)), &.{ b_c, k_c, g_c });
    const finish_delta = try o.reshape(try o.contiguous(try o.slice(dyn_flat, 1, half, 2 * half)), &.{ b_c, k_c, g_c });

    const base_prep = try o.reshape(try o.slice(conv.base_kernel, 0, 0, 1), &.{ k_c, g_c, @intCast(cfg.conv_group_size) });
    const prepared = try groupedDynamicConvolve(o, x, prep_delta, base_prep, cfg);
    return .{ .prepared = prepared, .finish_delta = finish_delta };
}

fn groupedDynamicConvFinish(o: *Ops, x: Arr, finish_delta: Arr, conv: *const ConvW, cfg: *const Config) !Arr {
    const k_c: c_int = @intCast(cfg.conv_kernel_size);
    const g_c: c_int = @intCast(cfg.convGroups());
    const base_finish = try o.reshape(try o.slice(conv.base_kernel, 0, 1, 2), &.{ k_c, g_c, @intCast(cfg.conv_group_size) });
    return groupedDynamicConvolve(o, x, finish_delta, base_finish, cfg);
}

fn groupedDynamicConvolve(o: *Ops, x: Arr, dyn: Arr, base: Arr, cfg: *const Config) !Arr {
    const b_c: c_int = @intCast(cfg.block_size);
    const d_c: c_int = @intCast(cfg.hidden_size);
    const k_c: c_int = @intCast(cfg.conv_kernel_size);
    const g_c: c_int = @intCast(cfg.convGroups());
    const gs_c: c_int = @intCast(cfg.conv_group_size);

    const blocks = try o.reshape(x, &.{ b_c, g_c, gs_c });
    var acc: Arr = api.none;
    var offset: c_int = 0;
    while (offset < k_c and offset < b_c) : (offset += 1) {
        const vals = if (offset == 0) blocks else blk: {
            const pad = try o.zeros(&.{ offset, g_c, gs_c }, .bfloat16);
            const shifted = try o.slice(blocks, 0, 0, b_c - offset);
            break :blk try o.concat(&.{ pad, shifted }, 0);
        };
        const base_tap = try o.reshape(try o.slice(base, 0, offset, offset + 1), &.{ 1, g_c, gs_c });
        const dyn_tap = try o.reshape(try o.contiguous(try o.slice(dyn, 1, offset, offset + 1)), &.{ b_c, g_c, 1 });
        const eff_w = try o.binary(.add, base_tap, dyn_tap);
        const term = try o.binary(.mul, eff_w, vals);
        acc = if (offset == 0) term else try o.binary(.add, acc, term);
    }
    return o.reshape(acc, &.{ b_c, d_c });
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
    // - Sliding layers (0..3) mask k < 5000 - 4096 = 904, keep [904..5000), and keep all [5000..5016) bidirectionally
    // - Full attention layer (4) keeps all [0..5016) bidirectionally
    const ctx_len: usize = 5000;
    for (0..block_size) |q| {
        try std.testing.expect(!attentionVisible(q, 0, ctx_len, block_size, window));
        try std.testing.expect(!attentionVisible(q, 903, ctx_len, block_size, window));
        try std.testing.expect(attentionVisible(q, 904, ctx_len, block_size, window));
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
