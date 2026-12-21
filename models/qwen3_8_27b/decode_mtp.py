# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One W8A8 self-draft step from an embedding and the preceding normalized hidden row.

The caller owns the MTP layer's private KV pages, the shared embedding table and
the shared vocabulary projection. Each live row is one request at one position.
"""
import pypto.language as pl

import a8w8_linear
import decode_attention
import decode_kv_append
import decode_layer
import quant_x
import rmsnorm
from config import DECODE_BATCH_TILE, QWEN3_8_27B

C = QWEN3_8_27B.hidden_size
PAIR = 2 * C
INTER = QWEN3_8_27B.intermediate_size
QKV_WIDTH = decode_layer.QKV_WIDTH
ATT_WIDTH = decode_layer.ATT_WIDTH
HEAD_DIM = decode_layer.HEAD_DIM
KV_WIDTH = decode_layer.KV_WIDTH
PAGE = decode_layer.PAGE
ROT = decode_layer.ROT

M = DECODE_BATCH_TILE
FC_GROUPS = 2 * quant_x.COL_GROUPS
COPY_TILE = 4

SMOKE_PAGES = 2


def build_kernel(max_pages: int, inline: bool = False):
    if max_pages < 1:
        raise ValueError("the MTP layer needs at least one page")
    embed_norm = rmsnorm.build_kernel(tok_tile=M, inline=True)
    hidden_norm = rmsnorm.build_kernel(tok_tile=M, inline=True)
    quant = quant_x.build_fanned_kernel(M, col_groups=FC_GROUPS, channels=PAIR, inline=True)
    fc = a8w8_linear.build_kernel(
        M, PAIR, C, name="mtp_fc", inline=True,
        m_tile=M, n_tile=128, k_tile=512, m_group=1, n_group=2, cluster_capped=True,
    )
    layer = decode_layer.build_attn_kernel(M, max_pages, inline=True)
    final_norm = rmsnorm.build_fanned_residual_kernel(M, inline=True)

    @(pl.jit.inline if inline else pl.jit)
    def qwen3_decode_mtp(
        embedding: pl.Tensor[[M, C], pl.BF16],
        previous_hidden: pl.Tensor[[M, C], pl.BF16],
        embed_norm_w: pl.Tensor[[C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, PAIR], pl.INT8],
        fc_scale: pl.Tensor[[C], pl.FP32],
        final_norm_w: pl.Tensor[[C], pl.BF16],
        norm_in_w: pl.Tensor[[C], pl.BF16],
        norm_post_w: pl.Tensor[[C], pl.BF16],
        w_qkv: pl.Tensor[[QKV_WIDTH, C], pl.INT8],
        w_qkv_scale: pl.Tensor[[QKV_WIDTH], pl.FP32],
        q_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
        k_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
        rope_cos: pl.Tensor[[M, ROT], pl.FP32],
        rope_sin: pl.Tensor[[M, ROT], pl.FP32],
        block_table: pl.Tensor[[M, max_pages], pl.INT32],
        seq_lens: pl.Tensor[[M], pl.INT32],
        tail_mask: pl.Tensor[[PAGE + 1, PAGE], pl.FP32],
        w_out: pl.Tensor[[C, ATT_WIDTH], pl.INT8],
        w_out_scale: pl.Tensor[[C], pl.FP32],
        w_gate: pl.Tensor[[INTER, C], pl.INT8],
        w_gate_scale: pl.Tensor[[INTER], pl.FP32],
        w_up: pl.Tensor[[INTER, C], pl.INT8],
        w_up_scale: pl.Tensor[[INTER], pl.FP32],
        w_down: pl.Tensor[[C, INTER], pl.INT8],
        w_down_scale: pl.Tensor[[C], pl.FP32],
        k_pages: pl.InOut[pl.Tensor[[decode_kv_append.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[decode_kv_append.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        hidden_out: pl.Out[pl.Tensor[[M, C], pl.BF16]],
    ):
        k_pages.bind_dynamic(0, decode_kv_append.KVROWS_DYN)
        v_pages.bind_dynamic(0, decode_kv_append.KVROWS_DYN)
        e = pl.create_tensor([M, C], dtype=pl.BF16)
        h = pl.create_tensor([M, C], dtype=pl.BF16)
        embed_norm(embedding, embed_norm_w, e)
        hidden_norm(previous_hidden, hidden_norm_w, h)
        pair = pl.create_tensor([M, PAIR], dtype=pl.BF16)
        zero = pl.create_tensor([M, C], dtype=pl.FP32)
        blocks = pl.min(M // COPY_TILE, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for blk in pl.spmd(blocks, name_hint="mtp_pair"):
            stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for tile in pl.range(blk, M // COPY_TILE, stride):
                start = tile * COPY_TILE
                pair[start : start + COPY_TILE, 0:C] = e[start : start + COPY_TILE, 0:C]
                pair[start : start + COPY_TILE, C:PAIR] = h[start : start + COPY_TILE, 0:C]
                zero[start : start + COPY_TILE, 0:C] = pl.full([COPY_TILE, C], value=0.0, dtype=pl.FP32)

        codes = pl.create_tensor([M, PAIR], dtype=pl.INT8)
        scale = pl.create_tensor([1, M], dtype=pl.FP32)
        delta = pl.create_tensor([M, C], dtype=pl.BF16)
        quant(pair, codes, scale)
        fc(codes, scale, fc_w, fc_scale, delta)
        residual = pl.create_tensor([M, C], dtype=pl.FP32)
        mlp = pl.create_tensor([M, C], dtype=pl.BF16)
        layer(
            zero, delta, norm_in_w, norm_post_w,
            w_qkv, w_qkv_scale, q_norm_w, k_norm_w,
            rope_cos, rope_sin, block_table, seq_lens, tail_mask,
            w_out, w_out_scale,
            w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale,
            k_pages, v_pages,
            residual, mlp,
        )
        total = pl.create_tensor([M, C], dtype=pl.FP32)
        final_norm(residual, mlp, final_norm_w, total, hidden_out)
        return k_pages, v_pages, hidden_out

    return qwen3_decode_mtp


def build_tensor_specs(max_pages=SMOKE_PAGES, context=PAGE + 1, weights=None):
    from dataclasses import replace

    import torch
    from golden import TensorSpec

    from weights import decode_layer_tensors

    def draw(shape, offset, scale=1.0):
        gen = torch.Generator().manual_seed(71 + offset)
        return (torch.randn(shape, generator=gen) * scale).bfloat16()

    def codes():
        return torch.randint(-127, 128, (C, PAIR), generator=torch.Generator().manual_seed(80), dtype=torch.int8)

    layer = decode_layer.build_tensor_specs("attn", M, context=context, max_pages=max_pages)
    specs = [
        TensorSpec("embedding", [M, C], torch.bfloat16, init_value=lambda: draw((M, C), 0)),
        TensorSpec("previous_hidden", [M, C], torch.bfloat16, init_value=lambda: draw((M, C), 1)),
        TensorSpec("embed_norm_w", [C], torch.bfloat16, init_value=lambda: draw(C, 2, 0.1)),
        TensorSpec("hidden_norm_w", [C], torch.bfloat16, init_value=lambda: draw(C, 3, 0.1)),
        TensorSpec("fc_w", [C, PAIR], torch.int8, init_value=codes),
        TensorSpec("fc_scale", [C], torch.float32, init_value=PAIR ** -0.5 / 74),
        TensorSpec("final_norm_w", [C], torch.bfloat16, init_value=lambda: draw(C, 4, 0.1)),
        *(s for s in layer if s.name not in ("residual", "delta", "residual_out", "mlp_out")),
        TensorSpec("hidden_out", [M, C], torch.bfloat16),
    ]
    if weights is None:
        return specs
    bound = decode_layer_tensors(weights, "mtp.layers.0")
    bound.update(
        embed_norm_w=weights["mtp.pre_fc_norm_embedding.weight"],
        hidden_norm_w=weights["mtp.pre_fc_norm_hidden.weight"],
        fc_w=weights["mtp.fc.weight"],
        fc_scale=weights["mtp.fc.weight_scale"],
        final_norm_w=weights["mtp.norm.weight"],
    )
    return [replace(s, init_value=bound[s.name]) if s.name in bound else s for s in specs]


def reference_hidden(tensors, quant):
    import torch

    import reference

    eps = QWEN3_8_27B.rms_norm_eps
    embed_norm = reference.rmsnorm(tensors["embedding"], tensors["embed_norm_w"], eps)
    hidden_norm = reference.rmsnorm(tensors["previous_hidden"], tensors["hidden_norm_w"], eps)
    pair = torch.cat((embed_norm, hidden_norm), dim=1)
    if quant:
        pair = reference.dequantize(*reference.quantize_rows(pair.bfloat16()))
    fc = pair @ reference.dequantize(tensors["fc_w"], tensors["fc_scale"]).T
    mixer, _ = decode_layer.mixer_oracle("attn", tensors, quant)
    layer = reference.residual_layer(
        torch.zeros_like(fc), fc.bfloat16() if quant else fc,
        tensors["norm_in_w"], tensors["norm_post_w"], mixer, tensors, QWEN3_8_27B, quant=quant,
    )
    return reference.rmsnorm(layer["out"], tensors["final_norm_w"], eps)


def golden_mtp(tensors):
    tensors["hidden_out"].copy_(reference_hidden(tensors, quant=True))


def compare_hidden(actual, expected, *, inputs, expected_outputs, **_kwargs):
    from utils import floor_ratios

    truth = reference_hidden({**inputs, **expected_outputs}, quant=False)
    floor, over, near, row_floor, row_over, row_near = floor_ratios(actual.double(), expected.double(), truth)
    detail = (f"MTP floor={floor:.4e} ratio={over:.3f} vs fake-quant={near:.3f}, "
              f"row floor={row_floor:.4e} ratio={row_over:.3f} vs fake-quant={row_near:.3f}")
    ok = (over <= decode_layer.MAX_OVER_FLOOR and near <= decode_layer.MAX_VS_GOLDEN
          and row_over <= decode_layer.MAX_ROW_OVER_FLOOR and row_near <= decode_layer.MAX_ROW_VS_GOLDEN)
    return ok, "" if ok else detail


def compare_fns():
    return {
        "hidden_out": compare_hidden,
        "k_pages": decode_attention.compare_pages("k_pages"),
        "v_pages": decode_attention.compare_pages("v_pages"),
    }


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3", "a5"), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--context", type=int, default=PAGE + 1)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=range(5), default=0)
    args = parser.parse_args()

    pages = (args.context + PAGE - 1) // PAGE
    weights = None
    if args.checkpoint_dir and not (args.compile_only or args.golden_data):
        from contract import make_text_contract
        from weights import load_text_weights

        contract = make_text_contract(quantized_gdn=True, include_mtp=True)
        weights = load_text_weights(args.checkpoint_dir, contract=contract)
    specs = build_tensor_specs(pages, args.context, weights)
    del weights
    result = run(
        fn=build_kernel(pages),
        specs=specs,
        golden_fn=golden_mtp,
        compare_fn=compare_fns(),
        save_data=args.save_data,
        golden_data=args.golden_data,
        runtime_dir=args.runtime_dir,
        compile_only=args.compile_only,
        config=decode_layer.run_config(args.platform, args.sim, args.device, args.enable_chip_swimlane),
    )
    if not result.passed:
        raise SystemExit(result.error or "MTP verification failed")
