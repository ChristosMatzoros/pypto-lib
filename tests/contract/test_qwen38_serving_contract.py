# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8 serving capabilities and read/write cache ABI."""

import ast
from pathlib import Path

import pytest

from models.qwen3_8_27b import config, contract
from models.qwen3_8_27b.serving_contract import QWEN3_8_27B_SERVING_CONTRACT as CONTRACT

_GDN_PROJECTIONS = {
    f"model.language_model.layers.{layer}.linear_attn.{projection}.weight"
    for layer in config.QWEN3_8_27B.layers_of_type(config.LINEAR_ATTENTION)
    for projection in ("in_proj_a", "in_proj_b", "out_proj")
}


@pytest.mark.parametrize("num_tokens", [2048, 4096, 32768])
def test_fused_prefill_accepts_complete_extents(num_tokens):
    CONTRACT.validate_prefill_tokens(num_tokens)


@pytest.mark.parametrize("num_tokens", [0, -1, 1, 2047, 2049, 32769, 34816])
def test_fused_prefill_rejects_padding_or_oversized_extents(num_tokens):
    with pytest.raises(ValueError):
        CONTRACT.validate_prefill_tokens(num_tokens)


@pytest.mark.parametrize("num_tokens", [True, 2048.0, "2048"])
def test_fused_prefill_rejects_non_integer_extents(num_tokens):
    with pytest.raises(TypeError):
        CONTRACT.validate_prefill_tokens(num_tokens)


def test_cache_page_size_matches_model_cache_addressing():
    assert CONTRACT.kv_page_tokens == config.KV_PAGE_SIZE
    assert CONTRACT.prefill_request_alignment % config.KV_PAGE_SIZE == 0
    assert CONTRACT.prefill_tile_tokens % CONTRACT.prefill_request_alignment == 0


def test_contract_publishes_the_advertised_capacities():
    """The contract reads these from `config`; serving sizes its tensors against them."""
    assert CONTRACT.prefill_tile_tokens == 2048
    assert CONTRACT.prefill_request_alignment == 256
    assert CONTRACT.max_prefill_tokens_per_request == 32768
    assert CONTRACT.decode_batch_tile == 16
    assert CONTRACT.max_decode_batch_size == 128


@pytest.mark.parametrize(("module", "kernel", "host"), [
    ("prefill_text_fwd", "qwen3_prefill_text_fwd", "l3_prefill_fwd"),
    ("decode_fwd", "qwen3_decode_fwd", "l3_decode_fwd"),
])
def test_host_entry_preserves_argument_order_and_mutable_cache_directions(module, kernel, host):
    path = Path(config.__file__).parent / (module + ".py")
    nodes = {n.name: n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef)}
    host_args = nodes[host].args.args
    assert [arg.arg for arg in host_args] == [arg.arg for arg in nodes[kernel].args.args]
    forwarded = next(n for n in ast.walk(nodes[host]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name))
    assert [arg.id for arg in forwarded.args] == [arg.arg for arg in host_args]
    for args in (host_args, nodes[kernel].args.args):
        for arg in args:
            if arg.arg in ("conv_state", "final_state", "k_pages", "v_pages"):
                assert isinstance(arg.annotation, ast.Subscript)
                assert ast.unparse(arg.annotation.value) == "pl.InOut"


def test_verification_window_fits_one_decode_tile():
    assert config.MAX_VERIFY_TOKENS == 5
    assert config.MAX_VERIFY_TOKENS <= CONTRACT.decode_batch_tile


def test_default_text_contract_keeps_gdn_projections_in_bf16():
    raw = {spec.name: spec for spec in contract.text_weight_specs()}
    assert not any(spec.role in ("gdn_codes", "gdn_scale") for spec in raw.values())
    for name in _GDN_PROJECTIONS:
        assert raw[name].dtype == contract.BF16
        assert name + "_scale" not in raw
        assert name + "_offset" not in raw


def test_quantized_gdn_has_per_row_scales_and_the_default_resident_layout():
    quantized = contract.make_text_contract(quantized_gdn=True)
    default = contract.QWEN3_8_27B_TEXT_CONTRACT
    prepared = quantized.prepared_weight_specs
    assert prepared == default.prepared_weight_specs
    assert quantized.memory.resident_weight_bytes == default.memory.resident_weight_bytes

    codes = {spec.name: spec for spec in quantized.weight_specs if spec.role == "gdn_codes"}
    scales = {spec.name: spec for spec in quantized.weight_specs if spec.role == "gdn_scale"}
    resident = {spec.name: spec for spec in prepared}
    assert codes.keys() == _GDN_PROJECTIONS
    assert scales.keys() == {name + "_scale" for name in _GDN_PROJECTIONS}
    for name, weight in codes.items():
        scale = scales[name + "_scale"]
        assert weight.dtype == contract.INT8
        assert scale.dtype == contract.FP32
        assert scale.shape == (weight.shape[0], 1)
        assert resident[name].dtype == contract.BF16
        assert resident[name].shape == weight.shape


def test_draft_module_owns_one_extra_attention_layer_of_kv():
    base = contract.make_text_contract()
    with_mtp = contract.make_text_contract(include_mtp=True)
    assert with_mtp.include_mtp and not base.include_mtp
    draft_kv = with_mtp.memory.kv_cache_bytes_per_token - base.memory.kv_cache_bytes_per_token
    assert draft_kv == 4 * 1024
    assert with_mtp.memory.gdn_state_bytes_per_sequence == base.memory.gdn_state_bytes_per_sequence
    assert with_mtp.memory.conv_state_bytes_per_sequence == base.memory.conv_state_bytes_per_sequence
    assert with_mtp.memory.resident_weight_bytes > base.memory.resident_weight_bytes
