# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8 decoder layer groups over stacked weights and shared hybrid caches."""
import pypto.language as pl

import decode_delta_rule
import decode_kv_append
import decode_layer
import decode_short_conv
from config import MAX_VERIFY_TOKENS, QWEN3_8_27B
from decode_projection import check_batch, padded_batch

# model config
C = QWEN3_8_27B.hidden_size
INTER = QWEN3_8_27B.intermediate_size
LAYERS = QWEN3_8_27B.num_hidden_layers
INTERVAL = QWEN3_8_27B.full_attention_interval
GROUPS = LAYERS // INTERVAL
GDN_PER_GROUP = INTERVAL - 1
CQKV = decode_layer.CQKV
CV = decode_layer.CV
H = decode_layer.H
D = decode_layer.D
KCONV = decode_layer.KCONV
QKV_WIDTH = decode_layer.QKV_WIDTH
ATT_WIDTH = decode_layer.ATT_WIDTH
KV_WIDTH = decode_layer.KV_WIDTH
HEAD_DIM = decode_layer.HEAD_DIM
ROT = decode_layer.ROT
PAGE = decode_layer.PAGE

# tiling
SEED_ROW_TILE = 4
ACTIVE_HEAD_TILE = 2

# smoke validation
# Two groups, not one: `build_kernel`'s group loop runs `count` times, and a single
# iteration would never carry state from one group to the next or advance the layer
# offsets. Eight layers of stacked weight is 3.4 GB; all sixteen groups is the real
# 27.8B model and belongs behind `--groups`, not in every CI run.
SMOKE_GROUPS = 2
SMOKE_PAGES = 4
SMOKE_CONTEXT = 320                 # not a multiple of PAGE, so the tail mask binds
STATE_FIRST_ROW = 2                 # offsets every state row off the request index
NORM_W_SCALE = decode_layer.NORM_W_SCALE


def build_kernel(batch: int = 16, max_pages: int = 32, groups: int = GROUPS,
                 groups_per_call: int | None = None, inline: bool = False,
                 active_rows: int = 0, verify_width: int = 1):
    """Run consecutive LLLA groups starting at the supplied group index."""
    if not 1 <= groups <= GROUPS:
        raise ValueError(f"groups must be in [1, {GROUPS}]")
    count = groups if groups_per_call is None else groups_per_call
    if not 1 <= count <= groups:
        raise ValueError("groups_per_call must be within the stacked group count")
    m = padded_batch(batch)
    check_batch(m)
    layers = groups * INTERVAL
    gdn_layers = groups * GDN_PER_GROUP
    if not 1 <= verify_width <= MAX_VERIFY_TOKENS:
        raise ValueError(f"verify_width must be in [1, {MAX_VERIFY_TOKENS}]")
    if verify_width > 1:
        if active_rows not in (0, verify_width):
            raise ValueError("verification requires one sequence of verify_width live rows")
        active_rows = verify_width
    gdn_options = {"inline": True, "active_rows": active_rows, "verify_width": verify_width}
    if active_rows:
        gdn_options["head_tile"] = 1 if verify_width > 1 else ACTIVE_HEAD_TILE
    linear_0 = decode_layer.build_gdn_kernel(m, **gdn_options)
    linear_1 = decode_layer.build_gdn_kernel(m, **gdn_options)
    linear_2 = decode_layer.build_gdn_kernel(m, **gdn_options)
    full = decode_layer.build_attn_kernel(m, max_pages, inline=True)
    jit = pl.jit.inline if inline else pl.jit

    @jit(auto_scope=False)
    def qwen3_decode_fwd(
        residual: pl.Tensor[[m, C], pl.FP32],
        delta: pl.Tensor[[m, C], pl.BF16],
        norm_in_w: pl.Tensor[[layers * C], pl.BF16],
        norm_post_w: pl.Tensor[[layers * C], pl.BF16],
        w_gate: pl.Tensor[[layers * INTER, C], pl.INT8],
        w_gate_scale: pl.Tensor[[layers * INTER], pl.FP32],
        w_up: pl.Tensor[[layers * INTER, C], pl.INT8],
        w_up_scale: pl.Tensor[[layers * INTER], pl.FP32],
        w_down: pl.Tensor[[layers * C, INTER], pl.INT8],
        w_down_scale: pl.Tensor[[layers * C], pl.FP32],
        w_qkv: pl.Tensor[[gdn_layers * CQKV, C], pl.INT8],
        w_qkv_scale: pl.Tensor[[gdn_layers * CQKV], pl.FP32],
        w_z: pl.Tensor[[gdn_layers * CV, C], pl.INT8],
        w_z_scale: pl.Tensor[[gdn_layers * CV], pl.FP32],
        w_ab: pl.Tensor[[gdn_layers * 2 * H, C], pl.BF16],
        conv_w: pl.Tensor[[gdn_layers * KCONV, CQKV], pl.FP32],
        a_log: pl.Tensor[[gdn_layers * H], pl.BF16],
        dt_bias: pl.Tensor[[gdn_layers * H], pl.BF16],
        norm_w: pl.Tensor[[gdn_layers * D], pl.BF16],
        w_out: pl.Tensor[[gdn_layers * C, CV], pl.BF16],
        decode_w_qkv: pl.Tensor[[groups * QKV_WIDTH, C], pl.INT8],
        decode_w_qkv_scale: pl.Tensor[[groups * QKV_WIDTH], pl.FP32],
        w_o: pl.Tensor[[groups * C, ATT_WIDTH], pl.INT8],
        w_o_scale: pl.Tensor[[groups * C], pl.FP32],
        q_norm_w: pl.Tensor[[groups * HEAD_DIM], pl.BF16],
        k_norm_w: pl.Tensor[[groups * HEAD_DIM], pl.BF16],
        rope_cos: pl.Tensor[[m, ROT], pl.FP32],
        rope_sin: pl.Tensor[[m, ROT], pl.FP32],
        state_rows: pl.Tensor[[gdn_layers * m], pl.INT32],
        block_tables: pl.Tensor[[groups * m, max_pages], pl.INT32],
        seq_lens: pl.Tensor[[m], pl.INT32],
        tail_mask: pl.Tensor[[PAGE + 1, PAGE], pl.FP32],
        conv_state: pl.InOut[pl.Tensor[[decode_short_conv.CSTATE_DYN, KCONV - 1, CQKV], pl.BF16]],
        final_state: pl.InOut[pl.Tensor[[decode_delta_rule.DSTATE_DYN, H, D, D], pl.FP32]],
        k_pages: pl.InOut[pl.Tensor[[decode_kv_append.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[decode_kv_append.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        residual_out: pl.Out[pl.Tensor[[m, C], pl.FP32]],
        mlp_out: pl.Out[pl.Tensor[[m, C], pl.BF16]],
        group_start: pl.Scalar[pl.INDEX],
    ):
        conv_state.bind_dynamic(0, decode_short_conv.CSTATE_DYN)
        final_state.bind_dynamic(0, decode_delta_rule.DSTATE_DYN)
        k_pages.bind_dynamic(0, decode_kv_append.KVROWS_DYN)
        v_pages.bind_dynamic(0, decode_kv_append.KVROWS_DYN)
        for row in pl.spmd(m // SEED_ROW_TILE, name_hint="decode_fwd_seed"):
            start = row * SEED_ROW_TILE
            residual_out[start : start + SEED_ROW_TILE, 0:C] = residual[start : start + SEED_ROW_TILE, 0:C]
            mlp_out[start : start + SEED_ROW_TILE, 0:C] = delta[start : start + SEED_ROW_TILE, 0:C]

        residual_b = pl.create_tensor([m, C], dtype=pl.FP32)
        delta_b = pl.create_tensor([m, C], dtype=pl.BF16)
        # Constant slice sizes, not subscripts: the child JIT's argument shape was once
        # inferred as the full parent extent at a dynamic offset. That no longer
        # reproduces; the explicit form is kept because it costs only width.
        for group in pl.range(group_start, group_start + count):
            gdn_base = group * GDN_PER_GROUP
            layer_base = group * INTERVAL

            norm_in_w_0 = pl.slice(norm_in_w, [C], [(layer_base + 0) * C])
            norm_post_w_0 = pl.slice(norm_post_w, [C], [(layer_base + 0) * C])
            w_gate_0 = pl.slice(w_gate, [INTER, C], [(layer_base + 0) * INTER, 0])
            w_gate_scale_0 = pl.slice(w_gate_scale, [INTER], [(layer_base + 0) * INTER])
            w_up_0 = pl.slice(w_up, [INTER, C], [(layer_base + 0) * INTER, 0])
            w_up_scale_0 = pl.slice(w_up_scale, [INTER], [(layer_base + 0) * INTER])
            w_down_0 = pl.slice(w_down, [C, INTER], [(layer_base + 0) * C, 0])
            w_down_scale_0 = pl.slice(w_down_scale, [C], [(layer_base + 0) * C])
            w_qkv_0 = pl.slice(w_qkv, [CQKV, C], [(gdn_base + 0) * CQKV, 0])
            w_qkv_scale_0 = pl.slice(w_qkv_scale, [CQKV], [(gdn_base + 0) * CQKV])
            w_z_0 = pl.slice(w_z, [CV, C], [(gdn_base + 0) * CV, 0])
            w_z_scale_0 = pl.slice(w_z_scale, [CV], [(gdn_base + 0) * CV])
            w_ab_0 = pl.slice(w_ab, [2 * H, C], [(gdn_base + 0) * (2 * H), 0])
            conv_w_0 = pl.slice(conv_w, [KCONV, CQKV], [(gdn_base + 0) * KCONV, 0])
            a_log_0 = pl.slice(a_log, [H], [(gdn_base + 0) * H])
            dt_bias_0 = pl.slice(dt_bias, [H], [(gdn_base + 0) * H])
            norm_w_0 = pl.slice(norm_w, [D], [(gdn_base + 0) * D])
            w_out_0 = pl.slice(w_out, [C, CV], [(gdn_base + 0) * C, 0])
            state_rows_0 = pl.slice(state_rows, [m], [(gdn_base + 0) * m])
            with pl.scope():
                linear_0(
                    residual_out, mlp_out, norm_in_w_0, norm_post_w_0,
                    w_qkv_0, w_qkv_scale_0, w_z_0, w_z_scale_0, w_ab_0, conv_w_0,
                    a_log_0, dt_bias_0, norm_w_0, w_out_0, state_rows_0,
                    w_gate_0, w_gate_scale_0, w_up_0, w_up_scale_0, w_down_0, w_down_scale_0,
                    conv_state, final_state,
                    residual_b, delta_b,
                )

            norm_in_w_1 = pl.slice(norm_in_w, [C], [(layer_base + 1) * C])
            norm_post_w_1 = pl.slice(norm_post_w, [C], [(layer_base + 1) * C])
            w_gate_1 = pl.slice(w_gate, [INTER, C], [(layer_base + 1) * INTER, 0])
            w_gate_scale_1 = pl.slice(w_gate_scale, [INTER], [(layer_base + 1) * INTER])
            w_up_1 = pl.slice(w_up, [INTER, C], [(layer_base + 1) * INTER, 0])
            w_up_scale_1 = pl.slice(w_up_scale, [INTER], [(layer_base + 1) * INTER])
            w_down_1 = pl.slice(w_down, [C, INTER], [(layer_base + 1) * C, 0])
            w_down_scale_1 = pl.slice(w_down_scale, [C], [(layer_base + 1) * C])
            w_qkv_1 = pl.slice(w_qkv, [CQKV, C], [(gdn_base + 1) * CQKV, 0])
            w_qkv_scale_1 = pl.slice(w_qkv_scale, [CQKV], [(gdn_base + 1) * CQKV])
            w_z_1 = pl.slice(w_z, [CV, C], [(gdn_base + 1) * CV, 0])
            w_z_scale_1 = pl.slice(w_z_scale, [CV], [(gdn_base + 1) * CV])
            w_ab_1 = pl.slice(w_ab, [2 * H, C], [(gdn_base + 1) * (2 * H), 0])
            conv_w_1 = pl.slice(conv_w, [KCONV, CQKV], [(gdn_base + 1) * KCONV, 0])
            a_log_1 = pl.slice(a_log, [H], [(gdn_base + 1) * H])
            dt_bias_1 = pl.slice(dt_bias, [H], [(gdn_base + 1) * H])
            norm_w_1 = pl.slice(norm_w, [D], [(gdn_base + 1) * D])
            w_out_1 = pl.slice(w_out, [C, CV], [(gdn_base + 1) * C, 0])
            state_rows_1 = pl.slice(state_rows, [m], [(gdn_base + 1) * m])
            with pl.scope():
                linear_1(
                    residual_b, delta_b, norm_in_w_1, norm_post_w_1,
                    w_qkv_1, w_qkv_scale_1, w_z_1, w_z_scale_1, w_ab_1, conv_w_1,
                    a_log_1, dt_bias_1, norm_w_1, w_out_1, state_rows_1,
                    w_gate_1, w_gate_scale_1, w_up_1, w_up_scale_1, w_down_1, w_down_scale_1,
                    conv_state, final_state,
                    residual_out, mlp_out,
                )

            norm_in_w_2 = pl.slice(norm_in_w, [C], [(layer_base + 2) * C])
            norm_post_w_2 = pl.slice(norm_post_w, [C], [(layer_base + 2) * C])
            w_gate_2 = pl.slice(w_gate, [INTER, C], [(layer_base + 2) * INTER, 0])
            w_gate_scale_2 = pl.slice(w_gate_scale, [INTER], [(layer_base + 2) * INTER])
            w_up_2 = pl.slice(w_up, [INTER, C], [(layer_base + 2) * INTER, 0])
            w_up_scale_2 = pl.slice(w_up_scale, [INTER], [(layer_base + 2) * INTER])
            w_down_2 = pl.slice(w_down, [C, INTER], [(layer_base + 2) * C, 0])
            w_down_scale_2 = pl.slice(w_down_scale, [C], [(layer_base + 2) * C])
            w_qkv_2 = pl.slice(w_qkv, [CQKV, C], [(gdn_base + 2) * CQKV, 0])
            w_qkv_scale_2 = pl.slice(w_qkv_scale, [CQKV], [(gdn_base + 2) * CQKV])
            w_z_2 = pl.slice(w_z, [CV, C], [(gdn_base + 2) * CV, 0])
            w_z_scale_2 = pl.slice(w_z_scale, [CV], [(gdn_base + 2) * CV])
            w_ab_2 = pl.slice(w_ab, [2 * H, C], [(gdn_base + 2) * (2 * H), 0])
            conv_w_2 = pl.slice(conv_w, [KCONV, CQKV], [(gdn_base + 2) * KCONV, 0])
            a_log_2 = pl.slice(a_log, [H], [(gdn_base + 2) * H])
            dt_bias_2 = pl.slice(dt_bias, [H], [(gdn_base + 2) * H])
            norm_w_2 = pl.slice(norm_w, [D], [(gdn_base + 2) * D])
            w_out_2 = pl.slice(w_out, [C, CV], [(gdn_base + 2) * C, 0])
            state_rows_2 = pl.slice(state_rows, [m], [(gdn_base + 2) * m])
            with pl.scope():
                linear_2(
                    residual_out, mlp_out, norm_in_w_2, norm_post_w_2,
                    w_qkv_2, w_qkv_scale_2, w_z_2, w_z_scale_2, w_ab_2, conv_w_2,
                    a_log_2, dt_bias_2, norm_w_2, w_out_2, state_rows_2,
                    w_gate_2, w_gate_scale_2, w_up_2, w_up_scale_2, w_down_2, w_down_scale_2,
                    conv_state, final_state,
                    residual_b, delta_b,
                )

            norm_in_w_3 = pl.slice(norm_in_w, [C], [(layer_base + 3) * C])
            norm_post_w_3 = pl.slice(norm_post_w, [C], [(layer_base + 3) * C])
            w_gate_3 = pl.slice(w_gate, [INTER, C], [(layer_base + 3) * INTER, 0])
            w_gate_scale_3 = pl.slice(w_gate_scale, [INTER], [(layer_base + 3) * INTER])
            w_up_3 = pl.slice(w_up, [INTER, C], [(layer_base + 3) * INTER, 0])
            w_up_scale_3 = pl.slice(w_up_scale, [INTER], [(layer_base + 3) * INTER])
            w_down_3 = pl.slice(w_down, [C, INTER], [(layer_base + 3) * C, 0])
            w_down_scale_3 = pl.slice(w_down_scale, [C], [(layer_base + 3) * C])
            decode_w_qkv_3 = pl.slice(decode_w_qkv, [QKV_WIDTH, C], [group * QKV_WIDTH, 0])
            decode_w_qkv_scale_3 = pl.slice(decode_w_qkv_scale, [QKV_WIDTH], [group * QKV_WIDTH])
            w_o_3 = pl.slice(w_o, [C, ATT_WIDTH], [group * C, 0])
            w_o_scale_3 = pl.slice(w_o_scale, [C], [group * C])
            q_norm_w_3 = pl.slice(q_norm_w, [HEAD_DIM], [group * HEAD_DIM])
            k_norm_w_3 = pl.slice(k_norm_w, [HEAD_DIM], [group * HEAD_DIM])
            pages = pl.slice(block_tables, [m, max_pages], [group * m, 0])
            with pl.scope():
                full(
                    residual_b, delta_b, norm_in_w_3, norm_post_w_3,
                    decode_w_qkv_3, decode_w_qkv_scale_3, q_norm_w_3, k_norm_w_3, rope_cos, rope_sin,
                    pages, seq_lens, tail_mask, w_o_3, w_o_scale_3,
                    w_gate_3, w_gate_scale_3, w_up_3, w_up_scale_3, w_down_3, w_down_scale_3,
                    k_pages, v_pages,
                    residual_out, mlp_out,
                )
        return conv_state, final_state, k_pages, v_pages, residual_out, mlp_out

    return qwen3_decode_fwd


def build_l3_kernel(batch: int, *, max_pages: int, kv_rows: int, state_count: int,
                    groups: int = GROUPS, active_rows: int = 0, verify_width: int = 1):
    """Build a HOST decoder entry over stacked weights and resident hybrid caches."""
    m = padded_batch(batch)
    check_batch(m)
    if max_pages < 1 or kv_rows < groups * max_pages * PAGE or state_count < groups * GDN_PER_GROUP:
        raise ValueError("decode cache extents must cover every layer")
    layers = groups * INTERVAL
    gdn_layers = groups * GDN_PER_GROUP
    states = state_count
    if verify_width > 1 and states < gdn_layers * verify_width:
        raise ValueError("verification needs one destination per prefix and GDN layer")
    kernel = build_kernel(m, max_pages, groups=groups, active_rows=active_rows, verify_width=verify_width)

    @pl.jit.host
    def l3_decode_fwd(
        residual: pl.Tensor[[m, C], pl.FP32],
        delta: pl.Tensor[[m, C], pl.BF16],
        norm_in_w: pl.Tensor[[layers * C], pl.BF16],
        norm_post_w: pl.Tensor[[layers * C], pl.BF16],
        w_gate: pl.Tensor[[layers * INTER, C], pl.INT8],
        w_gate_scale: pl.Tensor[[layers * INTER], pl.FP32],
        w_up: pl.Tensor[[layers * INTER, C], pl.INT8],
        w_up_scale: pl.Tensor[[layers * INTER], pl.FP32],
        w_down: pl.Tensor[[layers * C, INTER], pl.INT8],
        w_down_scale: pl.Tensor[[layers * C], pl.FP32],
        w_qkv: pl.Tensor[[gdn_layers * CQKV, C], pl.INT8],
        w_qkv_scale: pl.Tensor[[gdn_layers * CQKV], pl.FP32],
        w_z: pl.Tensor[[gdn_layers * CV, C], pl.INT8],
        w_z_scale: pl.Tensor[[gdn_layers * CV], pl.FP32],
        w_ab: pl.Tensor[[gdn_layers * 2 * H, C], pl.BF16],
        conv_w: pl.Tensor[[gdn_layers * KCONV, CQKV], pl.FP32],
        a_log: pl.Tensor[[gdn_layers * H], pl.BF16],
        dt_bias: pl.Tensor[[gdn_layers * H], pl.BF16],
        norm_w: pl.Tensor[[gdn_layers * D], pl.BF16],
        w_out: pl.Tensor[[gdn_layers * C, CV], pl.BF16],
        decode_w_qkv: pl.Tensor[[groups * QKV_WIDTH, C], pl.INT8],
        decode_w_qkv_scale: pl.Tensor[[groups * QKV_WIDTH], pl.FP32],
        w_o: pl.Tensor[[groups * C, ATT_WIDTH], pl.INT8],
        w_o_scale: pl.Tensor[[groups * C], pl.FP32],
        q_norm_w: pl.Tensor[[groups * HEAD_DIM], pl.BF16],
        k_norm_w: pl.Tensor[[groups * HEAD_DIM], pl.BF16],
        rope_cos: pl.Tensor[[m, ROT], pl.FP32],
        rope_sin: pl.Tensor[[m, ROT], pl.FP32],
        state_rows: pl.Tensor[[gdn_layers * m], pl.INT32],
        block_tables: pl.Tensor[[groups * m, max_pages], pl.INT32],
        seq_lens: pl.Tensor[[m], pl.INT32],
        tail_mask: pl.Tensor[[PAGE + 1, PAGE], pl.FP32],
        conv_state: pl.InOut[pl.Tensor[[states, KCONV - 1, CQKV], pl.BF16]],
        final_state: pl.InOut[pl.Tensor[[states, H, D, D], pl.FP32]],
        k_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        residual_out: pl.Out[pl.Tensor[[m, C], pl.FP32]],
        mlp_out: pl.Out[pl.Tensor[[m, C], pl.BF16]],
        group_start: pl.Scalar[pl.INDEX],
    ):
        return kernel(
            residual, delta, norm_in_w, norm_post_w,
            w_gate, w_gate_scale, w_up, w_up_scale,
            w_down, w_down_scale, w_qkv, w_qkv_scale,
            w_z, w_z_scale, w_ab, conv_w,
            a_log, dt_bias, norm_w, w_out,
            decode_w_qkv, decode_w_qkv_scale, w_o, w_o_scale,
            q_norm_w, k_norm_w, rope_cos, rope_sin,
            state_rows, block_tables, seq_lens, tail_mask,
            conv_state, final_state, k_pages, v_pages,
            residual_out, mlp_out, group_start,
        )

    return l3_decode_fwd


def smoke_pools(batch: int, groups: int, max_pages: int) -> tuple[int, int]:
    """The cache extents the smoke fixtures fill: one page run and one state row per request.

    `build_l3_kernel` only floors these -- it refuses a pool that cannot hold one layer's
    worth -- so the entry and its fixtures have to agree on the real extent here or the
    block tables would point outside the pool they were sized against.
    """
    m = padded_batch(batch)
    return groups * m * max_pages * PAGE, groups * GDN_PER_GROUP * m + STATE_FIRST_ROW


def build_tensor_specs(batch: int, groups: int, max_pages: int = SMOKE_PAGES,
                       context: int = SMOKE_CONTEXT, seed: int = 17, verify_width: int = 1):
    """Scattered state rows and strided pages, shared only within a verification sequence.

    Context includes the pending token. Verification uses zero inputs for padding,
    an initialized prefix and empty slots for every candidate. Each projection
    keeps its ordinary padded extent.
    """
    import torch
    from golden import ScalarSpec, TensorSpec

    import decode_attention
    import reference

    m = padded_batch(batch)
    check_batch(m)
    layers = groups * INTERVAL
    gdn_layers = groups * GDN_PER_GROUP
    if not 1 <= verify_width <= MAX_VERIFY_TOKENS or context < 1:
        raise ValueError("invalid verification width or context length")
    window_end = context + verify_width - 1
    pages = (window_end + PAGE - 1) // PAGE
    if pages > max_pages:
        raise ValueError(f"context={context} needs {pages} pages, over max_pages={max_pages}")
    kv_rows, states = smoke_pools(batch, groups, max_pages)
    pool_pages = kv_rows // PAGE

    def gen(offset):
        return torch.Generator().manual_seed(seed + offset)

    def int8_weight(rows, cols, offset):
        return lambda: torch.randint(-127, 128, (rows, cols), generator=gen(offset),
                                     dtype=torch.int8)

    def scale(rows, offset):
        if verify_width > 1:
            return lambda: (torch.rand(rows, generator=gen(offset)) + 1) * 1e-4
        return lambda: torch.rand(rows, generator=gen(offset)) * 0.01 + 0.001

    def bf16_weight(shape, offset, std=0.02):
        return lambda: (torch.randn(shape, generator=gen(offset)) * std).to(torch.bfloat16)

    def norm_weight(rows, offset):
        return lambda: (torch.randn(rows, generator=gen(offset)) * NORM_W_SCALE).to(torch.bfloat16)

    def rope(index):
        return lambda: reference.rotary_cos_sin(seq_lens_vec - 1, QWEN3_8_27B)[index].float()

    def stream(offset, dtype):
        def make():
            x = torch.randn(m, C, generator=gen(offset)).to(dtype)
            if verify_width > 1:
                x[verify_width:].zero_()
            return x
        return make

    def rowmap():
        order = torch.randperm(states - STATE_FIRST_ROW, generator=gen(40))
        return (order[:gdn_layers * m] + STATE_FIRST_ROW).to(torch.int32)

    table_rows = torch.zeros(groups * m, max_pages, dtype=torch.int32)
    for row in range(groups * m):
        for p in range(pages):
            table_rows[row, p] = (p * groups * m + row) % pool_pages
    # The rows no sequence owns are zero, which is `decode_attention`'s contract: the
    # mask closes an unowned column only after its score exists, so a large value there
    # still reaches `row_max` and the PV matmul. Serving must hold the same, and this
    # fixture would otherwise run the composed entry at a cache state it must never see.
    seq_lens_vec = torch.full((m,), context, dtype=torch.int32)
    if verify_width > 1:
        tables = table_rows.view(groups, m, max_pages)
        tables[:, 1:verify_width] = tables[:, :1].clone()
        seq_lens_vec[:verify_width] += torch.arange(verify_width, dtype=torch.int32)
        seq_lens_vec[verify_width:] = 1
        cached_lengths = torch.zeros_like(seq_lens_vec)
        cached_lengths[0] = context - 1
    else:
        cached_lengths = seq_lens_vec
    owned = decode_attention.owned_mask(table_rows, cached_lengths, kv_rows)

    def pool(offset):
        def make():
            t = torch.randn(kv_rows, KV_WIDTH, generator=gen(offset)) * 0.5
            t[~owned] = 0.0
            return t.to(torch.bfloat16)
        return make

    return [
        TensorSpec("residual", [m, C], torch.float32, init_value=stream(0, torch.float32)),
        TensorSpec("delta", [m, C], torch.bfloat16, init_value=stream(1, torch.bfloat16)),
        TensorSpec("norm_in_w", [layers * C], torch.bfloat16, init_value=norm_weight(layers * C, 2)),
        TensorSpec("norm_post_w", [layers * C], torch.bfloat16, init_value=norm_weight(layers * C, 3)),
        TensorSpec("w_gate", [layers * INTER, C], torch.int8,
                   init_value=int8_weight(layers * INTER, C, 4)),
        TensorSpec("w_gate_scale", [layers * INTER], torch.float32,
                   init_value=scale(layers * INTER, 5)),
        TensorSpec("w_up", [layers * INTER, C], torch.int8,
                   init_value=int8_weight(layers * INTER, C, 6)),
        TensorSpec("w_up_scale", [layers * INTER], torch.float32,
                   init_value=scale(layers * INTER, 7)),
        TensorSpec("w_down", [layers * C, INTER], torch.int8,
                   init_value=int8_weight(layers * C, INTER, 8)),
        TensorSpec("w_down_scale", [layers * C], torch.float32, init_value=scale(layers * C, 9)),
        TensorSpec("w_qkv", [gdn_layers * CQKV, C], torch.int8,
                   init_value=int8_weight(gdn_layers * CQKV, C, 10)),
        TensorSpec("w_qkv_scale", [gdn_layers * CQKV], torch.float32,
                   init_value=scale(gdn_layers * CQKV, 11)),
        TensorSpec("w_z", [gdn_layers * CV, C], torch.int8,
                   init_value=int8_weight(gdn_layers * CV, C, 12)),
        TensorSpec("w_z_scale", [gdn_layers * CV], torch.float32,
                   init_value=scale(gdn_layers * CV, 13)),
        TensorSpec("w_ab", [gdn_layers * 2 * H, C], torch.bfloat16,
                   init_value=bf16_weight((gdn_layers * 2 * H, C), 14)),
        TensorSpec("conv_w", [gdn_layers * KCONV, CQKV], torch.float32,
                   init_value=lambda: torch.randn(gdn_layers * KCONV, CQKV, generator=gen(15)) * 0.1),
        TensorSpec("a_log", [gdn_layers * H], torch.bfloat16,
                   init_value=bf16_weight((gdn_layers * H,), 16, std=1.0)),
        TensorSpec("dt_bias", [gdn_layers * H], torch.bfloat16,
                   init_value=bf16_weight((gdn_layers * H,), 17, std=1.0)),
        TensorSpec("norm_w", [gdn_layers * D], torch.bfloat16,
                   init_value=norm_weight(gdn_layers * D, 18)),
        TensorSpec("w_out", [gdn_layers * C, CV], torch.bfloat16,
                   init_value=bf16_weight((gdn_layers * C, CV), 19)),
        TensorSpec("decode_w_qkv", [groups * QKV_WIDTH, C], torch.int8,
                   init_value=int8_weight(groups * QKV_WIDTH, C, 20)),
        TensorSpec("decode_w_qkv_scale", [groups * QKV_WIDTH], torch.float32,
                   init_value=scale(groups * QKV_WIDTH, 21)),
        TensorSpec("w_o", [groups * C, ATT_WIDTH], torch.int8,
                   init_value=int8_weight(groups * C, ATT_WIDTH, 22)),
        TensorSpec("w_o_scale", [groups * C], torch.float32, init_value=scale(groups * C, 23)),
        TensorSpec("q_norm_w", [groups * HEAD_DIM], torch.bfloat16,
                   init_value=norm_weight(groups * HEAD_DIM, 24)),
        TensorSpec("k_norm_w", [groups * HEAD_DIM], torch.bfloat16,
                   init_value=norm_weight(groups * HEAD_DIM, 25)),
        TensorSpec("rope_cos", [m, ROT], torch.float32, init_value=rope(0)),
        TensorSpec("rope_sin", [m, ROT], torch.float32, init_value=rope(1)),
        TensorSpec("state_rows", [gdn_layers * m], torch.int32, init_value=rowmap),
        TensorSpec("block_tables", [groups * m, max_pages], torch.int32,
                   init_value=lambda: table_rows),
        TensorSpec("seq_lens", [m], torch.int32, init_value=lambda: seq_lens_vec),
        TensorSpec("tail_mask", [PAGE + 1, PAGE], torch.float32,
                   init_value=lambda: decode_attention.build_tail_mask()),
        TensorSpec("conv_state", [states, KCONV - 1, CQKV], torch.bfloat16,
                   init_value=lambda: (torch.randn(states, KCONV - 1, CQKV,
                                                   generator=gen(30)) * 0.5).to(torch.bfloat16)),
        TensorSpec("final_state", [states, H, D, D], torch.float32,
                   init_value=lambda: torch.randn(states, H, D, D, generator=gen(31)) * 0.1),
        TensorSpec("k_pages", [kv_rows, KV_WIDTH], torch.bfloat16, init_value=pool(32)),
        TensorSpec("v_pages", [kv_rows, KV_WIDTH], torch.bfloat16, init_value=pool(33)),
        TensorSpec("residual_out", [m, C], torch.float32),
        TensorSpec("mlp_out", [m, C], torch.bfloat16),
        ScalarSpec("group_start", torch.int64, 0),
    ]


def bind_checkpoint(specs, weights, groups, token_ids, context):
    from dataclasses import replace

    import torch

    from weights import decode_layer_tensors

    stacks = {}
    for layer in range(groups * INTERVAL):
        tensors = decode_layer_tensors(weights, f"model.language_model.layers.{layer}")
        if layer % INTERVAL == INTERVAL - 1:
            for suffix in ("", "_scale"):
                tensors["decode_w_qkv" + suffix] = tensors.pop("w_qkv" + suffix)
                tensors["w_o" + suffix] = tensors.pop("w_out" + suffix)
        for name, value in tensors.items():
            stacks.setdefault(name, []).append(value)

    def bind(spec):
        if spec.name in stacks:
            value = torch.cat(stacks.pop(spec.name))
            if tuple(value.shape) != tuple(spec.shape) or value.dtype != spec.dtype:
                raise ValueError(f"{spec.name} has incompatible shape or dtype")
            return replace(spec, init_value=value)
        if spec.name == "delta":
            value = torch.zeros(spec.shape, dtype=spec.dtype)
            value[:len(token_ids)] = weights["model.language_model.embed_tokens.weight"][token_ids]
            return replace(spec, init_value=value)
        if spec.name == "residual" or (context == 1 and spec.name in ("final_state", "conv_state")):
            return replace(spec, init_value=0)
        return spec

    bound = [bind(spec) for spec in specs]
    if stacks:
        raise ValueError(f"unbound checkpoint weights: {sorted(stacks)}")
    return bound


def commit_verified_prefix(state_rows, block_tables, seq_lens, k_pages, v_pages, *, width, accepted):
    m = len(seq_lens)
    if not 1 <= width <= min(m, MAX_VERIFY_TOKENS) or not 0 <= accepted < width:
        raise ValueError("expected 0 <= accepted < width, including one pending token")
    if block_tables.ndim != 2 or len(block_tables) % m or k_pages.shape != v_pages.shape:
        raise ValueError("expected stacked page tables and matching K/V pools")

    groups = len(block_tables) // m
    rows = state_rows.view(groups * GDN_PER_GROUP, m)
    live_rows = rows[:, :width]
    if not groups or live_rows.min() < 0 or live_rows.unique().numel() != live_rows.numel():
        raise ValueError("verification destinations must be distinct and nonnegative")

    table = block_tables.view(groups, m, -1)[:, :width]
    positions = seq_lens[:width].long() - 1
    if positions[0] < 0 or not (positions.diff() == 1).all() or positions[-1] >= table.shape[-1] * PAGE:
        raise ValueError("verification positions must be consecutive and in range")
    page_count = int(positions[-1]) // PAGE + 1
    pages = table[:, 0, :page_count]
    if not (table[:, :, :page_count] == pages[:, None]).all():
        raise ValueError("all live queries in a layer must share their page table")
    if pages.min() < 0 or pages.max() >= len(k_pages) // PAGE or pages.unique().numel() != pages.numel():
        raise ValueError("each layer needs its own valid physical pages")

    rejected = positions[accepted + 1:]
    if len(rejected):
        physical_rows = pages[:, rejected // PAGE].long() * PAGE + rejected % PAGE
        for pool in (k_pages, v_pages):
            pool.index_fill_(0, physical_rows.flatten().to(pool.device), 0)
    if accepted:
        rows[:, [0, accepted]] = rows[:, [accepted, 0]]
    return int(seq_lens[accepted])


def check_prefix_commit():
    import torch

    import reference

    width, groups = MAX_VERIFY_TOKENS, 2
    specs = build_tensor_specs(1, groups, max_pages=2, context=PAGE - 1, verify_width=width)
    names = {"seq_lens", "block_tables", "state_rows"}
    data = {spec.name: spec.create_tensor() for spec in specs if spec.name in names}
    lens, tables, rows = data["seq_lens"], data["block_tables"], data["state_rows"]
    m = len(lens)
    gen = torch.Generator().manual_seed(97)
    kv_rows, _ = smoke_pools(1, groups, 2)
    bank = torch.zeros(2, kv_rows, 8, dtype=torch.bfloat16)
    stream = torch.randn(groups, 2, width, 8, generator=gen).bfloat16()
    shared = tables.view(groups, m, -1)[:, :width]
    for layer in range(groups):
        start = int(shared[layer, 0, 0]) * PAGE
        bank[:, start:start + PAGE - 2].fill_(3)
    expected = bank.clone()
    for layer in range(groups):
        reference.append_kv_pages(*bank, shared[layer], lens[:width], *stream[layer], PAGE)
    for keep in range(width):
        for layer in range(groups):
            reference.append_kv_pages(
                *expected, shared[layer, :1], lens[keep:keep + 1],
                *stream[layer, :, keep:keep + 1], PAGE,
            )
        active, actual = rows.clone(), bank.clone()
        length = commit_verified_prefix(active, tables, lens, *actual, width=width, accepted=keep)
        if length != PAGE - 1 + keep:
            raise AssertionError("wrong committed length")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(active[::m], rows[keep::m], rtol=0, atol=0)
        torch.testing.assert_close(active.view(-1, m).sort().values, rows.view(-1, m).sort().values)
    print(f"[GOLDEN] PASS all {width} commit boundaries, including cross-page rejection")


def serial_golden(specs, groups, max_pages, width, config):
    import os
    from dataclasses import replace
    from unittest.mock import patch

    import torch
    from golden import TensorSpec, run

    def golden(tensors):
        m = len(tensors["seq_lens"])
        rows = tensors["state_rows"].view(-1, m).long()
        kv_rows = len(tensors["k_pages"])
        states = len(tensors["final_state"])
        control = build_l3_kernel(
            m, max_pages=max_pages, kv_rows=kv_rows, state_count=states,
            groups=groups, active_rows=1,
        )
        serial = dict(tensors)
        for name in ("conv_state", "final_state", "k_pages", "v_pages"):
            serial[name] = tensors[name].clone()
        table = tensors["block_tables"].clone().view(groups, m, max_pages)
        table[:, 1:, 0] = torch.arange(groups * m).reshape(groups, m)[:, 1:]
        serial["block_tables"] = table.view(-1, max_pages)
        runtime_dir = None
        for i in range(width):
            for name in ("residual", "delta", "rope_cos", "rope_sin", "seq_lens"):
                x = torch.zeros_like(tensors[name])
                x[0] = tensors[name][i]
                if name == "seq_lens":
                    x[1:] = 1
                serial[name] = x
            inputs = [
                replace(spec, init_value=serial[spec.name]) if isinstance(spec, TensorSpec) and spec.is_input
                else spec for spec in specs
            ]
            with patch.dict(os.environ, PYPTO_BENCH="0"):
                result = run(
                    fn=control,
                    specs=inputs,
                    golden_fn=None,
                    runtime_dir=runtime_dir,
                    config={**config, "enable_chip_swimlane": 0},
                    return_tensors=True,
                )
            if not result.passed:
                raise RuntimeError(f"serial verification control failed at {i}: {result.error}")
            runtime_dir = str(result.work_dir)
            serial.update(result.tensors)
            for name in ("residual_out", "mlp_out"):
                tensors[name][i].copy_(serial[name][0])
            for name in ("conv_state", "final_state"):
                tensors[name][rows[:, i]] = serial[name][rows[:, 0]]
        for name in ("k_pages", "v_pages"):
            tensors[name].copy_(serial[name])
        print(f"[control] collected {width} serial prefixes across {groups * INTERVAL} layers", flush=True)

    return golden


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--groups", type=int, default=SMOKE_GROUPS,
                        help=f"LLLA groups to stack; {GROUPS} is the whole model")
    parser.add_argument("--max-pages", type=int, default=SMOKE_PAGES,
                        help="pages per sequence per full-attention layer")
    parser.add_argument("--context", type=int, default=SMOKE_CONTEXT,
                        help="tokens in the cache, this one included")
    parser.add_argument("--active-rows", type=int, default=0,
                        help="live recurrence rows; zero processes all padded rows")
    parser.add_argument("--verify-width", type=int, choices=range(1, MAX_VERIFY_TOKENS + 1), default=1,
                        help="one pending token plus drafts, checked against serial decode for widths above one")
    parser.add_argument("--checkpoint-dir", help="local W8A8 checkpoint with scaled GDN projections and MTP")
    parser.add_argument("--input-ids", type=int, nargs="+", help="pending token then proposed tokens")
    parser.add_argument("--golden-only", action="store_true", help="check physical prefix commits on the host")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0,
                        choices=range(5))
    args = parser.parse_args()

    if args.golden_only:
        check_prefix_commit()
        raise SystemExit(0)
    width = args.verify_width
    kv_rows, state_count = smoke_pools(args.batch, args.groups, args.max_pages)
    config = decode_layer.run_config(args.backend_type, args.execution_mode, args.device, args.enable_chip_swimlane)
    specs = build_tensor_specs(args.batch, args.groups, args.max_pages, args.context, verify_width=width)
    if args.checkpoint_dir or args.input_ids:
        if not args.checkpoint_dir or not args.input_ids or len(args.input_ids) != width:
            parser.error("--checkpoint-dir requires exactly --verify-width input IDs")
        if min(args.input_ids) < 0 or max(args.input_ids) >= QWEN3_8_27B.vocab_size:
            parser.error("input ID outside vocabulary")
        if args.golden_data:
            parser.error("replay already supplies all checkpoint inputs")
        if not args.compile_only:
            from contract import make_text_contract
            from weights import load_text_weights

            contract = make_text_contract(quantized_gdn=True, include_mtp=True)
            weights = load_text_weights(args.checkpoint_dir, contract=contract)
            specs = bind_checkpoint(specs, weights, args.groups, args.input_ids, args.context)
            del weights
        if not args.active_rows:
            args.active_rows = width
    oracle = serial_golden(specs, args.groups, args.max_pages, width, config) if width > 1 else None
    print(f"[case] decode_fwd batch={args.batch} groups={args.groups} width={width} "
          f"layers={args.groups * INTERVAL} active_rows={width if width > 1 else args.active_rows}", flush=True)
    result = run(
        fn=build_l3_kernel(args.batch, max_pages=args.max_pages, kv_rows=kv_rows,
                           state_count=state_count, groups=args.groups,
                           active_rows=args.active_rows, verify_width=width),
        specs=specs,
        golden_fn=oracle,
        golden_data=args.golden_data,
        save_data=args.save_data,
        runtime_dir=args.runtime_dir,
        compile_only=args.compile_only,
        rtol=0,
        atol=0,
        config=config,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(f"FAILED at batch={args.batch} groups={args.groups}")
