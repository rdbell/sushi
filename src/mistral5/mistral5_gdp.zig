//! Separate or packed BF16 projections. K, V and beta are head-major.
const std = @import("std");
const api = @import("../tensor/api.zig");

const Arr = api.Arr;
const types = @import("mistral5_types.zig");
const mlp = @import("mistral5_mlp.zig");
const rep_stage = @import("../rep_stage.zig");
const kernel = mlp.kernel;

pub const dk = types.gdp_dk;
pub const dv = types.gdp_dv;
pub const updates = types.gdp_updates;
pub const l2_eps = types.gdp_l2_eps;
pub const fused_verify_max_rows: c_int = 12;
pub const fused_verify_env: [:0]const u8 = "SUSHI_M5_GDP_FUSED_VERIFY";

var fused_verify_cache: std.atomic.Value(u8) = .init(0); // 0 = unset, 1 = off, 2 = on

pub fn parseFusedVerifyEnv(raw: ?[]const u8) bool {
    const v = raw orelse return false;
    return v.len > 0 and v[0] != '0';
}

/// Opt-in multi-row (2..=12) fused GDP conv+recurrence+gate megakernel (default OFF).
pub fn fusedVerifyEnabled() bool {
    const cached = fused_verify_cache.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw = std.c.getenv(fused_verify_env);
    const on = parseFusedVerifyEnv(if (raw) |v| std.mem.span(v) else null);
    fused_verify_cache.store(if (on) 2 else 1, .release);
    return on;
}

pub fn setFusedVerifyForTest(enabled: ?bool) u8 {
    const next: u8 = if (enabled) |on| (if (on) 2 else 1) else 0;
    return fused_verify_cache.swap(next, .acq_rel);
}

pub fn restoreFusedVerifyForTest(prev: u8) void {
    fused_verify_cache.store(prev, .release);
}

pub fn shouldFuse(fuse: bool, is_packed: bool, rows: c_int, fused_verify_on: bool, gdp_rep: u32) bool {
    if (!fuse or !is_packed) return false;
    if (rows == 1) return true;
    return fused_verify_on and rows >= 2 and rows <= fused_verify_max_rows and gdp_rep <= 1;
}

pub const Geometry = types.GdpGeometry;

pub const Options = struct {
    eps: f32 = 1e-5,
    lower_bound: ?f32 = null,
    // The checkpoint's Mamba2 RMSNormGated sets norm_before_gate=False.
    norm_before_gate: bool = false,
};

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}
fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub fn logDecay(decay: f32, a_log: f32, bias: f32, floor: ?f32) f32 {
    const x = decay + bias;
    const softplus = if (x > 20) x else @log(1 + @exp(x));
    const g = -@exp(a_log) * softplus;
    return if (floor) |f| @max(f, g) else g;
}

pub fn convCpu(history: *[3]f32, x: f32, w: [4]f32) f32 {
    var y: f32 = 0;
    for (history, w[0..3]) |h, c| y = @mulAdd(f32, h, c, y);
    history.* = .{ history[1], history[2], x };
    return silu(@mulAdd(f32, x, w[3], y));
}

pub fn normalize(x: *[dk]f32, scale: f32) void {
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    const r = scale / @sqrt(sum + l2_eps);
    for (x) |*v| v.* *= r;
}

/// One head, normalized Q (including 1/sqrt(dk)) and K, exponentiated decay, sigmoid beta.
pub fn stepCpu(state: *[dv][dk]f32, q: *const [dk]f32, k: *const [updates][dk]f32, v: *const [updates][dv]f32, decay: f32, beta: [updates]f32) [dv]f32 {
    var y: [dv]f32 = @splat(0);
    for (state, 0..) |*row, i| {
        for (row) |*x| x.* *= decay;
        for (k, v, beta) |*key, *value, b| {
            var p: f32 = 0;
            for (row, key) |x, w| p += x * w;
            const delta = b * (value[i] - p);
            for (row, key) |*x, w| x.* += delta * w;
        }
        for (row, q) |x, w| y[i] += x * w;
    }
    return y;
}

pub fn gateCpu(y: *[dv]f32, gate: *const [dv]f32, weight: *const [dv]f32, opts: Options) void {
    var ss: f32 = 0;
    for (y, gate) |*x, g| {
        if (!opts.norm_before_gate) x.* *= silu(g);
        ss += x.* * x.*;
    }
    const inv = 1 / @sqrt(ss / dv + opts.eps);
    for (y, gate, weight) |*x, g, w| {
        x.* = x.* * inv * w;
        if (opts.norm_before_gate) x.* *= silu(g);
    }
}

/// FP32 oracle for one packed projected row of any head count.
pub fn rowCpuFor(
    comptime n_heads: u32,
    state: *[n_heads][dv][dk]f32,
    history: *[3][Geometry.init(n_heads).channels]f32,
    x: *const [Geometry.init(n_heads).projected]f32,
    gates: *const [Geometry.init(n_heads).gate_dim]f32,
    conv: *const [Geometry.init(n_heads).channels][4]f32,
    a: [n_heads]f32,
    bias: [n_heads]f32,
    weight: *const [Geometry.init(n_heads).output_dim]f32,
    opts: Options,
    out: *[Geometry.init(n_heads).output_dim]f32,
) void {
    const geom = comptime Geometry.init(n_heads);
    var z: [geom.channels]f32 = undefined;
    for (&z, conv, 0..) |*r, w, c| {
        var h = [3]f32{ history[0][c], history[1][c], history[2][c] };
        r.* = convCpu(&h, x[c], w);
        for (h, 0..) |val, i| history[i][c] = val;
    }
    for (0..n_heads) |i| {
        const q = z[i * dk ..][0..dk];
        normalize(q, 1.0 / @sqrt(128.0));
        var k: [updates][dk]f32 = undefined;
        var v: [updates][dv]f32 = undefined;
        var b: [updates]f32 = undefined;
        for (0..updates) |h| {
            const j = i * updates + h;
            k[h] = z[geom.q_dim + j * dk ..][0..dk].*;
            normalize(&k[h], 1);
            v[h] = z[geom.q_dim + geom.k_dim + j * dv ..][0..dv].*;
            b[h] = sigmoid(gates[n_heads + j]);
        }
        const d = @exp(logDecay(gates[i], a[i], bias[i], opts.lower_bound));
        var y = stepCpu(&state[i], q, &k, &v, d, b);
        gateCpu(&y, x[geom.channels + i * dv ..][0..dv], weight[i * dv ..][0..dv], opts);
        out[i * dv ..][0..dv].* = y;
    }
}

fn convTiles(rows: c_int) c_int {
    return if (rows < 64) 1 else 1 + @divTrunc(rows - 1, 32);
}

const msl = @import("msl.zig").gdp;
pub const conv_source = msl.conv_source;
pub const step_source = msl.step_source;
pub const gate_source = msl.gate_source;
pub const wave = msl.wave;
pub const specs = msl.specs;

pub const Cache = types.GdpCache;

// Keep the catalog's hist input slot. Each lane reads and shifts its own
// three float4s through the writable binding alone.
fn stepOutputs(self: *const Cache, out: Arr) [3]Arr {
    return .{ self.state, out, self.hist };
}

pub const Params = struct { conv: Arr, a_log: Arr, dt_bias: Arr, o_norm: Arr };

pub fn fresh(shape: []const c_int) !Arr {
    return api.core_mod.handle(try api.core_mod.fresh(.float32, shape));
}

pub fn addConvTemplates(cfg: *api.KernelConfig, n_heads: c_int, cold: ?bool, is_packed: bool) !void {
    try cfg.addTemplate("HEADS", .{ .int = n_heads });
    if (cold) |c| try cfg.addTemplate("COLD", .{ .boolean = c });
    try cfg.addTemplate("PACKED", .{ .boolean = is_packed });
}

pub fn addStepTemplates(cfg: *api.KernelConfig, n_heads: c_int, cold: ?bool, lower_bound: ?f32, is_packed: ?bool) !void {
    try cfg.addTemplate("HEADS", .{ .int = n_heads });
    if (cold) |c| try cfg.addTemplate("COLD", .{ .boolean = c });
    try cfg.addTemplate("BOUNDED", .{ .boolean = lower_bound != null });
    try cfg.addTemplate("LOWER", .{ .int = @bitCast(lower_bound orelse @as(f32, 0)) });
    if (is_packed) |p| try cfg.addTemplate("PACKED", .{ .boolean = p });
}

pub fn checkCaches(caches: []const *Cache, dims: Dimensions) !void {
    for (caches) |cache| {
        try mlp.check(cache.state, .float32, &.{ dims.n_heads, dv, dk });
        try mlp.check(cache.hist, .float32, &.{ 3, dims.ch });
    }
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// On a failed launch discard the slot or restore its snapshot.
pub fn applySeparate(cache: *Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, false);
}

pub fn applyPacked(cache: *Cache, packed_in: Arr, p: Params, opts: Options) !Arr {
    return apply(cache, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, true);
}

/// One contiguous BF16 row per distinct cache. On launch failure restore or discard all slots.
pub fn applyPackedBatch(caches: []const *Cache, packed_in: Arr, p: Params, opts: Options) !Arr {
    return applyBatch(caches, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts);
}

/// Same slot order and failure contract as applyPackedBatch.
pub fn applySeparateBatch(caches: []const *Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options) !Arr {
    return applyBatch(caches, false, q, k, v, wo_gate, decay, beta, p, opts);
}

fn applyBatch(caches: []const *Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options) !Arr {
    if (caches.len == 0) return error.TensorShape;
    const dims = try validate(caches[0], is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const rows = dims.rows;
    const nh = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    if (rows != caches.len) return error.TensorShape;
    try checkCaches(caches[1..], dims);

    const y = try fresh(&.{ rows, out_dim });
    defer api.free(y);
    const z = try fresh(&.{ rows, ch });
    defer api.free(z);
    var base: usize = 0;
    while (base < caches.len) : (base += wave) {
        const slots = caches[base..][0..@min(wave, caches.len - base)];
        const count: c_int = @intCast(slots.len);
        const threads = @divExact(ch, 4);
        var conv: api.KernelConfig = .{ .grid = .{ threads, count, 1 }, .group = .{ if (@rem(threads, 128) == 0) 128 else 32, 1, 1 } };
        var step: api.KernelConfig = .{ .grid = .{ out_dim * 32, count, 1 }, .group = .{ 128, 1, 1 } };
        var histories: [wave + 1]Arr = undefined;
        var states: [wave + 1]Arr = undefined;
        var mask: u32 = 0;
        for (0..wave) |i| {
            const slot = slots[@min(i, slots.len - 1)];
            if (slot.cold) mask |= @as(u32, 1) << @intCast(i);
            histories[i] = slot.hist;
            states[i] = slot.state;
            try conv.addOutput(&.{ 3, ch }, .float32);
            try step.addOutput(&.{ nh, dv, dk }, .float32);
        }
        histories[wave] = z;
        states[wave] = y;
        try conv.addOutput(&.{ rows, ch }, .float32);
        try addConvTemplates(&conv, nh, null, is_packed);
        try step.addOutput(&.{ rows, out_dim }, .float32);
        try addStepTemplates(&step, nh, null, opts.lower_bound, is_packed);

        // Runtime metadata avoids a pipeline specialization for every cold mask.
        const meta = try api.newData(&[2]u32{ @intCast(base), mask }, &.{2}, .uint32);
        defer api.free(meta);
        try api.launchInPlace(try kernel(specs[4]), &.{ q, k, v, p.conv, meta }, &conv, &histories);
        try api.launchInPlace(try kernel(specs[5]), &.{ z, decay, beta, p.a_log, p.dt_bias, meta }, &step, &states);
        for (slots) |slot| slot.cold = false;
    }
    return applyGate(y, wo_gate, p.o_norm, rows, nh, is_packed, opts);
}

pub const Dimensions = struct { rows: c_int, n_heads: c_int, ch: c_int, out_dim: c_int };

pub fn validate(cache: *Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options) !Dimensions {
    const state_shape = api.getShape(cache.state);
    if (api.dtype(cache.state) != .float32 or state_shape.len != 3 or state_shape[0] <= 0 or state_shape[0] > 128 or state_shape[1] != dv or state_shape[2] != dk) return error.TensorShape;
    const n_heads: c_int = state_shape[0];
    const g = Geometry.init(@intCast(n_heads));
    const ch: c_int = @intCast(g.channels);
    const out_dim: c_int = @intCast(g.output_dim);
    const rows = try mlp.rows(q, @intCast(if (is_packed) g.projected + g.gate_dim else g.q_dim));
    if (rows > @divTrunc(@as(c_int, std.math.maxInt(c_int)), @divExact(out_dim, 2)) or !(opts.eps > 0)) return error.TensorShape;
    if (!is_packed) {
        try mlp.check(k, .bfloat16, &.{ rows, @intCast(g.k_dim) });
        try mlp.check(v, .bfloat16, &.{ rows, updates * out_dim });
        try mlp.check(wo_gate, .bfloat16, &.{ rows, out_dim });
        try mlp.check(decay, .bfloat16, &.{ rows, n_heads });
        try mlp.check(beta, .bfloat16, &.{ rows, updates * n_heads });
    }
    try mlp.check(p.conv, .bfloat16, &.{ ch, 4 });
    try mlp.check(p.a_log, .float32, &.{n_heads});
    try mlp.check(p.dt_bias, .float32, &.{n_heads});
    try mlp.check(p.o_norm, .bfloat16, &.{out_dim});
    try mlp.check(cache.hist, .float32, &.{ 3, ch });
    return .{ .rows = rows, .n_heads = n_heads, .ch = ch, .out_dim = out_dim };
}

fn apply(cache: *Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options, comptime fuse: bool) !Arr {
    const dims = try validate(cache, is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const rows = dims.rows;
    const n_heads = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    const gdp_rep = rep_stage.repeatCount(.gdp);
    const fused = shouldFuse(fuse, is_packed, rows, fusedVerifyEnabled(), gdp_rep);
    const prefill = @import("mistral5_gdp_prefill.zig");
    // Non-NAX: non-speculative short prefills and 2..15-row prefill tail chunks also use the
    // shared prefill step kernel (MTP verify dispatches via mistral5_gdp_trace.zig).
    const shared_step = rows >= 16 or (rows > 1 and !@import("sushi_device").current().has(.matrix_g17));
    var step: api.KernelConfig = if (shared_step) prefill.launch(n_heads) else .{ .grid = .{ out_dim * 32, 1, 1 }, .group = .{ 128, 1, 1 } };
    try step.addOutput(&.{ n_heads, dv, dk }, .float32);
    try step.addOutput(&.{ rows, out_dim }, if (fused) .bfloat16 else .float32);
    try addStepTemplates(&step, n_heads, cache.cold, opts.lower_bound, null);

    if (fused) {
        const out = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ rows, out_dim }));
        errdefer api.free(out);
        try step.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
        try step.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
        try step.addTemplate("MULTI", .{ .boolean = rows > 1 });
        try step.addOutput(&.{ 3, ch }, .float32);
        // A smaller pipeline grant processes multiple row pairs per SIMD group.
        const k1 = try kernel(specs[3]);
        var threads: c_int = 1024;
        while (true) {
            step.grid = .{ n_heads * threads, 1, 1 };
            step.group = .{ threads, 1, 1 };
            api.launchInPlace(k1, &.{ q, p.conv, cache.hist, p.a_log, p.dt_bias, p.o_norm }, &step, &stepOutputs(cache, out)) catch |err| {
                if (err != error.ThreadGroupTooLarge or threads == 256) return err;
                threads = @divExact(threads, 2);
                continue;
            };
            break;
        }
        cache.cold = false;
        return out;
    }
    const y = try fresh(&.{ rows, out_dim });
    defer api.free(y);
    {
        const z = try fresh(&.{ rows, ch });
        defer api.free(z);
        const conv_threads = @divExact(ch, 4);
        const conv_tg: c_int = if (@rem(conv_threads, 128) == 0) 128 else 32;
        var conv: api.KernelConfig = .{ .grid = .{ conv_threads, convTiles(rows), 1 }, .group = .{ conv_tg, 1, 1 } };
        try conv.addOutput(&.{ 3, ch }, .float32);
        try conv.addOutput(&.{ rows, ch }, .float32);
        try addConvTemplates(&conv, n_heads, cache.cold, is_packed);
        try api.launchInPlace(try kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, z });

        try step.addTemplate("PACKED", .{ .boolean = is_packed });
        const step_k = if (shared_step) try kernel(prefill.specs[0]) else try kernel(specs[1]);
        if (gdp_rep > 1) {
            @branchHint(.unlikely);
            // Reuse the result allocation and read the original state on every pass.
            var probe = step;
            try probe.addTemplate("COMMIT_STATE", .{ .boolean = false });
            const rep_g = rep_stage.enterCount(gdp_rep - 1);
            defer rep_g.end();
            try api.launchInPlace(step_k, &.{ z, decay, beta, p.a_log, p.dt_bias }, &probe, &.{ cache.state, y });
        }
        try step.addTemplate("COMMIT_STATE", .{ .boolean = true });
        try api.launchInPlace(step_k, &.{ z, decay, beta, p.a_log, p.dt_bias }, &step, &.{ cache.state, y });
    }
    cache.cold = false;
    return applyGate(y, wo_gate, p.o_norm, rows, n_heads, is_packed, opts);
}

pub fn applyGate(y: Arr, wo_gate: Arr, weight: Arr, rows: c_int, n_heads: c_int, is_packed: bool, opts: Options) !Arr {
    const out_dim = n_heads * dv;
    var gate: api.KernelConfig = .{ .grid = .{ @divExact(out_dim, 2), rows, 1 }, .group = .{ 32, 1, 1 } };
    try gate.addOutput(&.{ rows, out_dim }, .bfloat16);
    try gate.addTemplate("HEADS", .{ .int = n_heads });
    try gate.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
    try gate.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
    try gate.addTemplate("PACKED", .{ .boolean = is_packed });
    return api.launch1(try kernel(specs[2]), &.{ y, wo_gate, weight }, &gate);
}

test "GDP fused head matches three expanded GDN steps across token boundaries" {
    var state: [dv][dk]f32 = @splat(@splat(0.125));
    var expanded = state;
    var q: [dk]f32 = undefined;
    var k: [3][dk]f32 = undefined;
    var v: [3][dv]f32 = undefined;
    const b = [3]f32{ 0.25, 0.5, 0.875 };
    for (0..2) |t| {
        for (&q, 0..) |*x, i| x.* = @floatFromInt((i + t) % 7);
        normalize(&q, 1.0 / @sqrt(128.0));
        for (0..3) |h| {
            for (&k[h], 0..) |*x, i| x.* = @floatFromInt((i + h + t) % 5);
            normalize(&k[h], 1);
            for (&v[h], 0..) |*x, i| x.* = @floatFromInt((i + h) % 9);
            for (&expanded, 0..) |*row, i| {
                if (h == 0) for (row) |*x| {
                    x.* *= 0.75;
                };
                var p: f32 = 0;
                for (row, k[h]) |x, w| p += x * w;
                for (row, k[h]) |*x, w| x.* += (v[h][i] - p) * b[h] * w;
            }
        }
        const y = stepCpu(&state, &q, &k, &v, 0.75, b);
        for (expanded, state, y) |row, actual, o| {
            var expected: f32 = 0;
            for (row, actual, q) |x, a, w| {
                try std.testing.expectApproxEqAbs(x, a, 1e-6);
                expected += x * w;
            }
            try std.testing.expectApproxEqAbs(expected, o, 1e-6);
        }
    }
}

test "GDP causal window stores raw channels and clamps log decay" {
    var hist = [3]f32{ 1, 2, 3 };
    try std.testing.expectApproxEqAbs(silu(30), convCpu(&hist, 4, .{ 1, 2, 3, 4 }), 1e-6);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 4 }, &hist);
    try std.testing.expectEqual(@as(f32, -2), logDecay(21, 0, 1, -2));
    try std.testing.expectEqual(@as(f32, -20), logDecay(50, 0, 1, -20));
    try std.testing.expectApproxEqAbs(-@log(@as(f32, 2)), logDecay(1, 0, -1, null), 1e-6);
}

test "GDP packed row uses head-major values, unscaled sigmoid and per-head gate (Nano 24h & Flash 40h)" {
    const alloc = std.testing.allocator;
    inline for (.{ 24, 40 }) |nh| {
        const g = comptime Geometry.init(nh);
        const state = try alloc.create([nh][dv][dk]f32);
        defer alloc.destroy(state);
        @memset(std.mem.asBytes(state), 0);
        const hist = try alloc.create([3][g.channels]f32);
        defer alloc.destroy(hist);
        @memset(std.mem.asBytes(hist), 0);
        const x = try alloc.create([g.projected]f32);
        defer alloc.destroy(x);
        @memset(x, 0);
        const i = nh - 1;
        x[i * dk] = 1;
        x[g.q_dim + (i * 3 + 1) * dk] = 1;
        x[g.q_dim + g.k_dim + (i * 3 + 1) * dv] = 2;
        x[g.channels + i * dv] = 1;
        var out: [g.output_dim]f32 = undefined;
        const weights: [g.output_dim]f32 = @splat(1);
        const conv = try alloc.create([g.channels][4]f32);
        defer alloc.destroy(conv);
        @memset(conv, .{ 0, 0, 0, 1 });
        const gates: [g.gate_dim]f32 = @splat(0);
        rowCpuFor(nh, state, hist, x, &gates, conv, @splat(0), @splat(0), &weights, .{ .eps = 1, .lower_bound = if (nh == 40) -20.0 else null }, &out);
        const k = silu(1) / @sqrt(silu(1) * silu(1) + l2_eps);
        const value = silu(2) * 0.5 * k;
        const y = value * k / @sqrt(@as(f32, 128)) * silu(1);
        try std.testing.expectApproxEqAbs(value, state[i][0][0], 1e-6);
        try std.testing.expectApproxEqAbs(y / @sqrt(1 + y * y / dv), out[i * dv], 1e-6);
        for (out, 0..) |o, j| if (j != i * dv) try std.testing.expectEqual(@as(f32, 0), o);
    }
}

test "GDP optional normalize-before-gate scales the normalized value" {
    var y: [dv]f32 = @splat(2);
    const gate: [dv]f32 = @splat(-1);
    const weight: [dv]f32 = @splat(3);
    gateCpu(&y, &gate, &weight, .{ .eps = 0.25, .norm_before_gate = true });
    try std.testing.expectApproxEqAbs(6 * silu(-1) / @sqrt(@as(f32, 4.25)), y[0], 1e-6);
}

test "mistral5 FAST6 projection packed GDP matches separate decode and prefill" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const g = comptime Geometry.init(2);
    const filter: [g.channels * 4]u16 = @splat(0x3e80);
    const norm: [g.output_dim]u16 = @splat(0x3f80);
    const conv = try api.newData(&filter, &.{ g.channels, 4 }, .bfloat16);
    defer api.free(conv);
    const weight = try api.newData(&norm, &.{g.output_dim}, .bfloat16);
    defer api.free(weight);
    const zero = try api.zeros(&.{2}, .float32);
    defer api.free(zero);
    const p = Params{ .conv = conv, .o_norm = weight, .a_log = zero, .dt_bias = zero };
    var cache = Cache{ .cold = true };
    defer cache.deinit();
    cache.hist = try fresh(&.{ 3, g.channels });
    cache.state = try fresh(&.{ 2, dv, dk });
    for ([_]c_int{ 2, 65 }) |t| {
        var parts: [6]Arr = @splat(api.none);
        defer for (parts) |a| if (a.ctx != null) api.free(a);
        var data: [65 * g.k_dim]u16 = undefined;
        for (&parts, [_]c_int{ g.q_dim, g.k_dim, 3 * g.output_dim, g.output_dim, 2, 6 }, 0..) |*a, width, i| {
            for (data[0..@intCast(t * width)], 0..) |*v, j| v.* = @intCast(0x3d00 + (i * 97 + j * 37) % 640);
            a.* = try api.newData(&data, &.{ t, width }, .bfloat16);
        }
        const joined = try api.concat(&parts, 1);
        defer api.free(joined);
        cache.cold = true;
        const separate = try applySeparate(&cache, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], p, .{});
        defer api.free(separate);
        cache.cold = true;
        const fused = try applyPacked(&cache, joined, p, .{});
        defer api.free(fused);
        const got = try api.data(u16, fused);
        try std.testing.expectEqualSlices(u16, try api.data(u16, separate), got);
        if (t == 65) {
            // Two serial windows cross the tiled boundaries with warm history.
            const width = g.projected + g.gate_dim;
            const history = try api.data(f32, cache.hist);
            const input = try api.data(u16, joined);
            for (history, 0..) |v, j| {
                const idx = (62 + j / g.channels) * width + j % g.channels;
                try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, input[idx]) << 16)), v);
            }
            cache.cold = true;
            for ([_]c_int{ 0, 33 }, [_]c_int{ 33, 65 }) |start, end| {
                const chunk = try api.slice(joined, &.{ start, 0 }, &.{ end, width }, &.{ 1, 1 });
                defer api.free(chunk);
                const ref = try applyPacked(&cache, chunk, p, .{});
                defer api.free(ref);
                try std.testing.expectEqualSlices(u16, got[@intCast(start * @as(c_int, g.output_dim))..@intCast(end * @as(c_int, g.output_dim))], try api.data(u16, ref));
            }
        }
    }
}

test "mistral5 gdp packed single token matches split kernels" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 24, 40 }) |nh| {
        const g = comptime Geometry.init(nh);
        const opts = Options{ .norm_before_gate = nh == 40, .lower_bound = if (nh == 40) -20 else null };
        var data: [g.channels * 4]u16 = undefined;
        for (&data, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
        const conv = try api.newData(&data, &.{ g.channels, 4 }, .bfloat16);
        defer api.free(conv);
        const norm = try api.newData(&data, &.{g.output_dim}, .bfloat16);
        defer api.free(norm);
        const zero = try api.zeros(&.{nh}, .float32);
        defer api.free(zero);
        const p = Params{ .conv = conv, .a_log = zero, .dt_bias = zero, .o_norm = norm };
        var slots: [2]Cache = @splat(.{ .cold = true });
        defer for (&slots) |*slot| slot.deinit();
        for (&slots) |*slot| {
            slot.state = try fresh(&.{ nh, dv, dk });
            slot.hist = try fresh(&.{ 3, g.channels });
        }
        // Fill and then shift all three taps with distinct tokens.
        for (0..4) |t| {
            const x = try api.newData(data[t * 17 ..].ptr, &.{ 1, nh * 772 }, .bfloat16);
            defer api.free(x);
            const ref = try apply(&slots[0], true, x, x, x, x, x, x, p, opts, false);
            defer api.free(ref);
            const got = try applyPacked(&slots[1], x, p, opts);
            defer api.free(got);
            try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
            try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].hist), try api.data(f32, slots[1].hist));
            try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].state), try api.data(f32, slots[1].state));
        }
    }
}

test "mistral5_gdp plain decode waves match serial packed output and caches" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const g = comptime Geometry.init(2);
    const width = g.projected + g.gate_dim;
    var data: [12 * width]u16 = undefined;
    for (&data, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
    const conv = try api.newData(&data, &.{ g.channels, 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(&data, &.{g.output_dim}, .bfloat16);
    defer api.free(norm);
    const zero = try api.zeros(&.{g.heads}, .float32);
    defer api.free(zero);
    const p = Params{ .conv = conv, .a_log = zero, .dt_bias = zero, .o_norm = norm };
    var serial: [12]Cache = @splat(.{});
    var batch: [12]Cache = @splat(.{});
    defer for (&serial) |*slot| slot.deinit();
    defer for (&batch) |*slot| slot.deinit();
    var caches: [12]*Cache = undefined;
    for (&serial, &batch, &caches) |*ref, *got, *ptr| {
        ptr.* = got;
        for ([_]*Cache{ ref, got }) |slot| {
            slot.state = try fresh(&.{ g.heads, dv, dk });
            slot.hist = try fresh(&.{ 3, g.channels });
            slot.cold = true;
        }
    }
    for ([_]usize{ 1, 4, 8, 12, 12 }, 0..) |n, tick| {
        const rows: c_int = @intCast(n);
        const opts = Options{ .lower_bound = -0.5 };
        const x = try api.newData(&data, &.{ rows, width }, .bfloat16);
        defer api.free(x);
        const split = tick == 4;
        if (split) {
            serial[9].cold = true;
            batch[9].cold = true;
        }
        const out = if (!split) try applyPackedBatch(caches[0..n], x, p, opts) else blk: {
            var parts: [6]Arr = @splat(api.none);
            defer for (parts) |a| if (a.ctx != null) api.free(a);
            var col: c_int = 0;
            for (&parts, [_]c_int{ g.q_dim, g.k_dim, 3 * g.output_dim, g.output_dim, g.heads, 3 * g.heads }) |*a, w| {
                const view = try api.slice(x, &.{ 0, col }, &.{ rows, col + w }, &.{ 1, 1 });
                defer api.free(view);
                a.* = try api.contiguous(view);
                col += w;
            }
            break :blk try applySeparateBatch(caches[0..n], parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], p, opts);
        };
        defer api.free(out);
        try mlp.check(out, .bfloat16, &.{ rows, g.output_dim });
        var expected: [12]Arr = @splat(api.none);
        defer for (expected) |a| if (a.ctx != null) api.free(a);
        for (0..n) |i| {
            const row = try api.newData(data[i * width ..].ptr, &.{ 1, width }, .bfloat16);
            defer api.free(row);
            expected[i] = try applyPacked(&serial[i], row, p, opts);
        }
        const result = try api.data(u16, out);
        for (0..n) |i| {
            try std.testing.expect(!batch[i].cold);
            try std.testing.expectEqualSlices(u16, try api.data(u16, expected[i]), result[i * g.output_dim ..][0..g.output_dim]);
            try std.testing.expectEqualSlices(f32, try api.data(f32, serial[i].hist), try api.data(f32, batch[i].hist));
            try std.testing.expectEqualSlices(f32, try api.data(f32, serial[i].state), try api.data(f32, batch[i].state));
        }
    }
}

test "GDP prefill grid covers each state row and convolution tail" {
    const prefill = @import("mistral5_gdp_prefill.zig");
    for ([_]c_int{ 24, 40 }) |nh| {
        const step = prefill.launch(nh);
        try std.testing.expectEqual(nh * @divExact(dv, 2) * 32, step.grid[0]);
        try std.testing.expectEqual(nh * 4, @divExact(step.grid[0], step.group[0]));
    }
    for ([_]c_int{ 63, 64, 65, 8192 }, [_]c_int{ 1, 2, 3, 256 }) |rows, tiles|
        try std.testing.expectEqual(tiles, convTiles(rows));
}

test "GDP step1 binds the same history across warm ticks" {
    var markers: [4]u8 = undefined;
    const cache: Cache = .{ .state = .{ .ctx = &markers[0] }, .hist = .{ .ctx = &markers[1] } };
    for (markers[2..]) |*token| {
        const out: Arr = .{ .ctx = token };
        const dst = stepOutputs(&cache, out);
        try std.testing.expect(dst[0].ctx == cache.state.ctx);
        try std.testing.expect(dst[1].ctx == out.ctx);
        try std.testing.expect(dst[2].ctx == cache.hist.ctx);
    }
}

test "mistral5_gdp non-NAX shared_step rows 2..15 matches specs[1] bit-for-bit (cold and warm)" {
    try api.requireGpu();
    const device = @import("sushi_device");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const g = comptime Geometry.init(2);
    const width = g.projected + g.gate_dim;
    var conv_data: [g.channels * 4]u16 = undefined;
    for (&conv_data, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
    const conv = try api.newData(&conv_data, &.{ g.channels, 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(&conv_data, &.{g.output_dim}, .bfloat16);
    defer api.free(norm);
    const a_log_vals = [_]f32{ -0.25, 0.125 };
    const dt_bias_vals = [_]f32{ 0.5, -0.75 };
    const a_log = try api.newData(&a_log_vals, &.{g.heads}, .float32);
    defer api.free(a_log);
    const dt_bias = try api.newData(&dt_bias_vals, &.{g.heads}, .float32);
    defer api.free(dt_bias);
    const p = Params{ .conv = conv, .a_log = a_log, .dt_bias = dt_bias, .o_norm = norm };
    const opts = Options{ .lower_bound = -20.0 };

    var in_data: [2 * 15 * width]u16 = undefined;
    for (&in_data, 0..) |*v, j| v.* = @intCast(0x3c80 + (j * 53 + 19) % 512 + (j % 5 % 2) * 32768);

    for ([_]c_int{ 2, 3, 5, 15 }) |rows| {
        var ref_cache = Cache{ .cold = true };
        var got_cache = Cache{ .cold = true };
        defer ref_cache.deinit();
        defer got_cache.deinit();
        ref_cache.state = try fresh(&.{ g.heads, dv, dk });
        ref_cache.hist = try fresh(&.{ 3, g.channels });
        got_cache.state = try fresh(&.{ g.heads, dv, dk });
        got_cache.hist = try fresh(&.{ 3, g.channels });

        // Pass 0: cold cache; Pass 1: warm cache with distinct input rows.
        for (0..2) |pass| {
            const off = pass * 15 * width;
            const x = try api.newData(in_data[off..].ptr, &.{ rows, width }, .bfloat16);
            defer api.free(x);

            const ref_out = blk: {
                const nax_scope = device.forceMatrix(true);
                defer nax_scope.end();
                break :blk try applyPacked(&ref_cache, x, p, opts);
            };
            defer api.free(ref_out);

            const got_out = blk: {
                const saved = rep_stage.setStateForTest(rep_stage.stageBit(.gdp), if (rows == 5) 4 else 1);
                defer rep_stage.restoreStateForTest(saved);
                const simd_scope = device.withProfile(device.simdOnly());
                defer simd_scope.end();
                break :blk try applyPacked(&got_cache, x, p, opts);
            };
            defer api.free(got_out);

            try std.testing.expectEqualSlices(u16, try api.data(u16, ref_out), try api.data(u16, got_out));
            try std.testing.expectEqualSlices(f32, try api.data(f32, ref_cache.hist), try api.data(f32, got_cache.hist));
            try std.testing.expectEqualSlices(f32, try api.data(f32, ref_cache.state), try api.data(f32, got_cache.state));
        }
    }
}

test "GDP fused verify env parsing, atomic cache, and dispatch gate contract" {
    try std.testing.expect(!parseFusedVerifyEnv(null));
    try std.testing.expect(!parseFusedVerifyEnv(""));
    try std.testing.expect(!parseFusedVerifyEnv("0"));
    try std.testing.expect(!parseFusedVerifyEnv("01"));
    try std.testing.expect(parseFusedVerifyEnv("1"));
    try std.testing.expect(parseFusedVerifyEnv("true"));

    const prev = setFusedVerifyForTest(false);
    defer restoreFusedVerifyForTest(prev);
    try std.testing.expect(!fusedVerifyEnabled());
    _ = setFusedVerifyForTest(true);
    try std.testing.expect(fusedVerifyEnabled());

    // rows == 1 always fuses on packed path regardless of SUSHI_M5_GDP_FUSED_VERIFY.
    try std.testing.expect(shouldFuse(true, true, 1, false, 1));
    try std.testing.expect(shouldFuse(true, true, 1, true, 4));
    try std.testing.expect(!shouldFuse(false, true, 1, true, 1));
    try std.testing.expect(!shouldFuse(true, false, 1, true, 1));

    // rows in 2..=12 fuse iff opt-in flag is on, packed, fuse=true, and not repeating a probe.
    for ([_]c_int{ 2, 3, 4, 7, 8, 9, 12 }) |rows| {
        try std.testing.expect(!shouldFuse(true, true, rows, false, 1));
        try std.testing.expect(shouldFuse(true, true, rows, true, 1));
        try std.testing.expect(!shouldFuse(true, true, rows, true, 2));
        try std.testing.expect(!shouldFuse(true, false, rows, true, 1));
        try std.testing.expect(!shouldFuse(false, true, rows, true, 1));
    }

    // rows > 12 or <= 0 fall back cleanly to the split/prefill path.
    for ([_]c_int{ 0, 13, 16, 64 }) |rows| {
        try std.testing.expect(!shouldFuse(true, true, rows, true, 1));
    }
}

test "GDP step1 multi-row spec contract and threadgroup memory budget" {
    const spec = specs[3];
    try std.testing.expectEqual(@as(usize, 6), specs.len);
    try std.testing.expectEqualStrings("sushi_m5_gdp_step1", spec.name);
    try std.testing.expectEqual(@as(usize, 6), spec.inputs.len);
    try std.testing.expectEqual(@as(usize, 3), spec.outputs.len);
    try std.testing.expectEqual(@as(usize, 7), spec.params.len);
    try std.testing.expectEqualStrings("MULTI", spec.params[6].name);
    try std.testing.expect(spec.params[6].kind == .ct_bool);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "if constexpr (!MULTI)") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "packed_in_shape[0]") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "mem_flags::mem_device | mem_flags::mem_threadgroup") != null);

    // Multi-row tile (8 tokens) TG storage: vec[8][176]*16 + values[8][32]*8 + dec_beta[8]*16 = 24,704 B < 32 KiB.
    const multi_tg_bytes: usize = 8 * 176 * @sizeOf([4]f32) + 8 * 32 * @sizeOf([2]f32) + 8 * @sizeOf([4]f32);
    try std.testing.expectEqual(@as(usize, 24_704), multi_tg_bytes);
    try std.testing.expect(multi_tg_bytes <= 32 * 1024);
}

test "GDP multi-row direct sliding window matches sequential history update across T=2..12" {
    for ([_]bool{ true, false }) |cold| {
        for ([_]usize{ 2, 3, 4, 7, 8, 9, 12 }) |total| {
            const init_h = [3]f32{ 11.0, 22.0, 33.0 };
            var xs: [12]f32 = undefined;
            for (&xs, 0..) |*x, t| x.* = @as(f32, @floatFromInt(100 + t));
            const w = [4]f32{ 0.25, -0.5, 0.75, 1.0 };

            // Sequential reference (rolling history).
            var seq_h: [3]f32 = if (cold) .{ 0, 0, 0 } else init_h;
            var seq_y: [12]f32 = undefined;
            for (0..total) |t| seq_y[t] = convCpu(&seq_h, xs[t], w);

            // Direct indexed window matching the MULTI=true MSL kernel.
            for (0..total) |t| {
                const p0: f32 = if (t < 3) (if (cold) 0.0 else init_h[t]) else xs[t - 3];
                const p1: f32 = if (t < 2) (if (cold) 0.0 else init_h[t + 1]) else xs[t - 2];
                const p2: f32 = if (t < 1) (if (cold) 0.0 else init_h[t + 2]) else xs[t - 1];
                const raw = @mulAdd(f32, xs[t], w[3], @mulAdd(f32, p2, w[2], @mulAdd(f32, p1, w[1], p0 * w[0])));
                try std.testing.expectApproxEqAbs(seq_y[t], silu(raw), 1e-6);
            }
            const direct_h = [3]f32{
                if (total < 3) (if (cold) 0.0 else init_h[total]) else xs[total - 3],
                if (total < 2) (if (cold) 0.0 else init_h[total + 1]) else xs[total - 2],
                xs[total - 1],
            };
            try std.testing.expectEqualSlices(f32, &seq_h, &direct_h);
        }
    }
}

test "mistral5 gdp fused verify rows 2..12 matches split kernels bit-for-bit (cold and warm)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const prev_fused = setFusedVerifyForTest(true);
    defer restoreFusedVerifyForTest(prev_fused);
    const scope = api.enter(api.stream());
    defer scope.end();

    inline for (.{ 24, 40 }) |nh| {
        const g = comptime Geometry.init(nh);
        const width = g.projected + g.gate_dim;
        const opts = Options{ .norm_before_gate = nh == 40, .lower_bound = if (nh == 40) -20.0 else null };
        const conv_buf = try std.testing.allocator.alloc(u16, g.channels * 4);
        defer std.testing.allocator.free(conv_buf);
        for (conv_buf, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
        const conv = try api.newData(conv_buf.ptr, &.{ g.channels, 4 }, .bfloat16);
        defer api.free(conv);
        const norm = try api.newData(conv_buf.ptr, &.{g.output_dim}, .bfloat16);
        defer api.free(norm);
        const a_log_buf = try std.testing.allocator.alloc(f32, nh);
        defer std.testing.allocator.free(a_log_buf);
        const dt_bias_buf = try std.testing.allocator.alloc(f32, nh);
        defer std.testing.allocator.free(dt_bias_buf);
        for (0..nh) |h| {
            a_log_buf[h] = -0.35 + 0.02 * @as(f32, @floatFromInt(h % 11));
            dt_bias_buf[h] = -0.6 + 0.15 * @as(f32, @floatFromInt(h % 9));
        }
        const a_log = try api.newData(a_log_buf.ptr, &.{nh}, .float32);
        defer api.free(a_log);
        const dt_bias = try api.newData(dt_bias_buf.ptr, &.{nh}, .float32);
        defer api.free(dt_bias);
        const p = Params{ .conv = conv, .a_log = a_log, .dt_bias = dt_bias, .o_norm = norm };

        const in_buf = try std.testing.allocator.alloc(u16, 2 * @as(usize, @intCast(fused_verify_max_rows)) * width);
        defer std.testing.allocator.free(in_buf);
        for (in_buf, 0..) |*v, j| v.* = @intCast(0x3c80 + (j * 53 + 19) % 512 + (j % 5 % 2) * 32768);

        for ([_]c_int{ 2, 3, 4, 7, 8, 9, 12 }) |rows| {
            var slots: [2]Cache = @splat(.{ .cold = true });
            defer for (&slots) |*slot| slot.deinit();
            for (&slots) |*slot| {
                slot.state = try fresh(&.{ nh, dv, dk });
                slot.hist = try fresh(&.{ 3, g.channels });
            }
            for (0..2) |pass| {
                const off = pass * @as(usize, @intCast(fused_verify_max_rows)) * width;
                const x = try api.newData(in_buf[off..].ptr, &.{ rows, width }, .bfloat16);
                defer api.free(x);
                const ref = try apply(&slots[0], true, x, x, x, x, x, x, p, opts, false);
                defer api.free(ref);
                const got = try applyPacked(&slots[1], x, p, opts);
                defer api.free(got);
                try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
                try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].hist), try api.data(f32, slots[1].hist));
                try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].state), try api.data(f32, slots[1].state));
            }
        }
    }
}
