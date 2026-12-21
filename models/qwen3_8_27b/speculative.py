# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Greedy single-sequence W8A8 self-drafting and cache validation on the CPU."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.nn.functional as F

import reference
from config import DECODE_BATCH_TILE, LINEAR_ATTENTION, MAX_VERIFY_TOKENS, QWEN3_8_27B
from contract import make_text_contract
from weights import load_text_weights, write_fixture_checkpoint


@dataclass
class Cache:
    length: int
    gdn: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]]


@dataclass
class Verification:
    start: int
    hidden: torch.Tensor
    gdn: dict[int, list[tuple[torch.Tensor, torch.Tensor]]]
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]]

    def commit(self, count: int) -> Cache:
        if not 1 <= count <= len(self.hidden):
            raise ValueError("commit must include the pending token and at most the verified rows")
        end = self.start + count
        gdn = {layer: rows[count - 1] for layer, rows in self.gdn.items()}
        kv = {layer: (k[:end], v[:end]) for layer, (k, v) in self.kv.items()}
        return Cache(end, gdn, kv)


def accepted_prefix(drafts: list[int], targets: list[int]) -> int:
    if len(targets) != len(drafts) + 1:
        raise ValueError("one target prediction is required per input row")
    return next((i for i, token in enumerate(drafts) if token != targets[i]), len(drafts))


def _padded_linear(x, weight):
    pad = (-len(x)) % DECODE_BATCH_TILE
    return F.linear(F.pad(x, (0, 0, 0, pad)), weight)[:len(x)]


def _w8a8_linear(x, weights, name):
    codes, scales = reference.quantize_rows(x)
    acc = torch._int_mm(codes.contiguous(), weights[name + ".weight"].t())
    return (acc.float() * weights[name + ".weight_scale"] * scales[:, None]).bfloat16()


def _norm(x, weights, name, cfg):
    return reference.rmsnorm(x, weights[name + ".weight"], cfg.rms_norm_eps).bfloat16()


def _mlp_block(x, weights, prefix, cfg):
    norm = _norm(x, weights, prefix + ".post_attention_layernorm", cfg)
    gate = _w8a8_linear(norm, weights, prefix + ".mlp.gate_proj")
    up = _w8a8_linear(norm, weights, prefix + ".mlp.up_proj")
    act = reference.swiglu_act(gate, up).bfloat16()
    return x + _w8a8_linear(act, weights, prefix + ".mlp.down_proj")


def _attention(x, weights, prefix, cfg, past, start):
    heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    qg, key, value = (_w8a8_linear(x, weights, f"{prefix}.{proj}_proj") for proj in ("q", "k", "v"))
    cos, sin = reference.rotary_cos_sin(torch.arange(start, start + len(x)), cfg)
    query, key = reference.attn_qk_norm_rope(
        qg, key, weights[prefix + ".q_norm.weight"], weights[prefix + ".k_norm.weight"],
        cos, sin, heads, kv_heads, dim, cfg.rms_norm_eps,
    )
    key = key.bfloat16()
    if past is not None:
        key = torch.cat((past[0], key))
        value = torch.cat((past[1], value))
    attended = reference.causal_gqa_attention(query.bfloat16(), key, value, heads, kv_heads, dim)
    gated = reference.attn_gate(attended.bfloat16(), qg, heads, dim)
    return _w8a8_linear(gated, weights, prefix + ".o_proj"), (key, value)


def _gdn(x, weights, prefix, cfg, past, oracle):
    h, hg, d = cfg.linear_num_value_heads, cfg.linear_num_key_heads, cfg.linear_value_head_dim
    t, taps = len(x), cfg.linear_conv_kernel_dim
    stream = _w8a8_linear(x, weights, prefix + ".in_proj_qkv")
    z = _w8a8_linear(x, weights, prefix + ".in_proj_z").view(t, h, d)
    a, b = (_padded_linear(x, weights[f"{prefix}.in_proj_{kind}.weight"]) for kind in ("a", "b"))
    if past is None:
        history = stream.new_zeros(taps - 1, stream.shape[1])
        state = torch.zeros(h, d, d)
    else:
        history, state = past
    padded = torch.cat((history, stream))
    conv = reference.short_conv(stream, weights[prefix + ".conv1d.weight"], history).bfloat16()
    q, k, v = conv.view(t, -1, d).split((hg, hg, h), dim=1)
    q, k, beta, g = reference.qk_norm_gate(q, k, a, b, weights[prefix + ".A_log"], weights[prefix + ".dt_bias"])
    rows = []
    if oracle:
        seed = state.transpose(-1, -2).double()
        if oracle == "prefill":
            o = reference.delta_rule(q, k, v.double(), beta, g, t, initial_state=seed)["o"]
        elif oracle == "recurrent":
            o, _ = reference.recurrent_delta_rule(q, k, v, beta, g, initial_state=seed)
        else:
            raise ValueError(f"unknown delta-rule oracle {oracle}")
    else:
        q = q.float().repeat_interleave(h // hg, dim=1)
        k = k.float().repeat_interleave(h // hg, dim=1)
        output = []
        for i in range(t):
            state = state * g[i].float().exp()[:, None, None]
            delta = (v[i].float() - (state * k[i, :, None]).sum(-1)) * beta[i].float()[:, None]
            state = state + delta[..., None] * k[i, :, None]
            output.append((state * q[i, :, None]).sum(-1))
            rows.append((padded[i + 1:i + taps], state))
        o = torch.stack(output)
    rounded = o.half().float()
    normed = (rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)).bfloat16()
    scaled = normed * weights[prefix + ".norm.weight"]
    y = (scaled.float() * F.silu(z.float())).bfloat16().view(t, h * d)
    return _padded_linear(y, weights[prefix + ".out_proj.weight"]), rows


def target(ids, weights, cfg, cache=None, *, oracle=None):
    cache = cache or Cache(0, {}, {})
    x = weights["model.language_model.embed_tokens.weight"][ids].float()
    gdn, kv = {}, {}
    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.language_model.layers.{layer}"
        norm = _norm(x, weights, prefix + ".input_layernorm", cfg)
        if kind == LINEAR_ATTENTION:
            y, gdn[layer] = _gdn(norm, weights, prefix + ".linear_attn", cfg, cache.gdn.get(layer), oracle)
        else:
            y, kv[layer] = _attention(norm, weights, prefix + ".self_attn", cfg, cache.kv.get(layer), cache.length)
        x = _mlp_block(x + y, weights, prefix, cfg)
    hidden = _norm(x, weights, "model.language_model.norm", cfg)
    if oracle:
        return hidden
    return Verification(cache.length, hidden, gdn, kv)


def draft(ids, hidden, weights, cfg, past):
    embed = weights["model.language_model.embed_tokens.weight"][ids]
    embed_norm = _norm(embed, weights, "mtp.pre_fc_norm_embedding", cfg)
    hidden_norm = _norm(hidden, weights, "mtp.pre_fc_norm_hidden", cfg)
    x = _w8a8_linear(torch.cat((embed_norm, hidden_norm), dim=-1), weights, "mtp.fc").float()
    prefix = "mtp.layers.0"
    norm = _norm(x, weights, prefix + ".input_layernorm", cfg)
    start = len(past[0]) if past is not None else 0
    y, kv = _attention(norm, weights, prefix + ".self_attn", cfg, past, start)
    x = _mlp_block(x + y, weights, prefix, cfg)
    return _norm(x, weights, "mtp.norm", cfg), kv


def _predict(hidden, head):
    scores = _padded_linear(hidden.float(), head)
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite vocabulary logits")
    return scores.argmax(-1).tolist()


def compare_cache(actual, expected):
    if actual.length != expected.length:
        raise AssertionError("cache lengths differ")
    for name in ("gdn", "kv"):
        left, right = getattr(actual, name), getattr(expected, name)
        if left.keys() != right.keys():
            raise AssertionError(f"{name} layer sets differ")
        for layer, pair in left.items():
            for x, y in zip(pair, right[layer], strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0, msg=f"{name} layer {layer}")


def check_physical(verified, committed, index):
    import decode_fwd

    width = len(verified.hidden)
    groups = len(verified.kv)
    length = verified.start + width
    page = decode_fwd.PAGE
    pages = (length + page - 1) // page
    lens = torch.arange(verified.start + 1, length + 1, dtype=torch.int32)
    table = torch.arange(groups * pages, dtype=torch.int32).flip(0).view(groups, pages)
    tables = table.repeat_interleave(width, dim=0)
    rows = torch.arange(len(verified.gdn) * width, dtype=torch.int32).flip(0)
    initial = rows.view(-1, width).clone()

    def pack(cache):
        bank = torch.zeros(2, groups * pages * page, decode_fwd.KV_WIDTH, dtype=torch.bfloat16)
        for i, pair in enumerate(cache.kv.values()):
            reference.write_kv_pages(*bank, table, *pair, 0, page, i)
        return bank

    bank = pack(verified)
    end = decode_fwd.commit_verified_prefix(rows, tables, lens, *bank, width=width, accepted=index)
    if end != committed.length:
        raise AssertionError("committed page length mismatch")
    torch.testing.assert_close(rows[::width], initial[:, index], rtol=0, atol=0)
    torch.testing.assert_close(bank, pack(committed), rtol=0, atol=0)


def check_serial(ids, weights, cfg, cache, verified):
    for i, token in enumerate(ids):
        one = target([token], weights, cfg, cache)
        cache = one.commit(1)
        torch.testing.assert_close(verified.hidden[i], one.hidden[0], rtol=0, atol=0)
        compare_cache(verified.commit(i + 1), cache)
        if cfg == QWEN3_8_27B:
            check_physical(verified, cache, i)
    print(f"[CPU] {len(ids)} prefixes match serial hidden rows, state and caches", flush=True)


def check_draft(embedding, previous, past, hidden, updated, weights):
    from golden.validation import validate_golden

    import decode_mtp

    length = len(updated[0])
    page, m = decode_mtp.PAGE, decode_mtp.M
    pages = (length + page - 1) // page
    specs = decode_mtp.build_tensor_specs(pages, length, weights)
    buffers = {"k_pages", "v_pages", "hidden_out"}
    inputs = {s.name: s.create_tensor() for s in specs if s.name not in buffers}
    inputs["embedding"][:] = embedding
    inputs["previous_hidden"][:] = previous
    inputs["seq_lens"].fill_(length)
    inputs["block_table"] = torch.arange(m * pages, dtype=torch.int32).view(m, pages)
    cos, sin = reference.rotary_cos_sin(inputs["seq_lens"] - 1, QWEN3_8_27B)
    inputs["rope_cos"], inputs["rope_sin"] = cos.float(), sin.float()

    def pools(kv):
        bank = torch.zeros(2, m * pages * page, decode_mtp.KV_WIDTH, dtype=torch.bfloat16)
        if kv is not None:
            for i in range(m):
                reference.write_kv_pages(*bank, inputs["block_table"], *kv, 0, page, i)
        return {"k_pages": bank[0], "v_pages": bank[1]}

    expected = pools(past)
    expected["hidden_out"] = torch.empty_like(inputs["embedding"])
    decode_mtp.golden_mtp({**inputs, **expected})
    actual = pools(updated)
    actual["hidden_out"] = hidden.expand(m, -1)
    validate_golden(actual, expected, compare_fn=decode_mtp.compare_fns(), inputs=inputs)
    rel = (hidden.double() - expected["hidden_out"][:1]).norm() / expected["hidden_out"][:1].double().norm()
    print(f"[CPU] draft vs paged fake-quant hidden rel={float(rel):.4e}")


def _check_prompt_span(ids, weights, cfg, cache, prefill, head):
    chunked = target(ids, weights, cfg, cache, oracle="prefill")
    recurrent = target(ids, weights, cfg, cache, oracle="recurrent")
    torch.testing.assert_close(chunked, recurrent, rtol=0, atol=0)
    last = prefill.hidden[-1:].float()
    diff = float((chunked[-1:].float() - last).norm() / last.norm())
    print(f"[CPU] prompt span {prefill.start} float64 rules identical after rounding, "
          f"FP32 vs prefill last hidden rel={diff:.4e} "
          f"top1={_predict(last, head)[0]}/{_predict(chunked[-1:], head)[0]}")
    check_serial(ids, weights, cfg, cache, prefill)


@torch.inference_mode()
def generate(prompt, weights, cfg, count, depth, check=False):
    if not prompt or count < 1 or not 0 <= depth < MAX_VERIFY_TOKENS:
        raise ValueError("need a nonempty prompt, a positive count and a supported draft depth")
    if len(prompt) + count > cfg.max_position_embeddings:
        raise ValueError("generation exceeds model context")
    head = weights["lm_head.weight"].float()
    cache = None
    hidden_chunks = []
    for start in range(0, len(prompt), MAX_VERIFY_TOKENS):
        ids = prompt[start:start + MAX_VERIFY_TOKENS]
        prefill = target(ids, weights, cfg, cache)
        if check:
            _check_prompt_span(ids, weights, cfg, cache, prefill, head)
        cache = prefill.commit(len(ids))
        hidden_chunks.append(prefill.hidden)
        del prefill
    prompt_hidden = torch.cat(hidden_chunks)
    hidden = prompt_hidden[-1:]
    pending = _predict(hidden, head)[0]
    draft_kv = None
    if len(prompt) > 1 and depth:
        _, draft_kv = draft(prompt[1:], prompt_hidden[:-1], weights, cfg, None)
    generated = [pending]
    proposed = accepted = passes = 0
    decode_start = perf_counter()
    while len(generated) < count:
        drafts = []
        draft_hidden, candidate_kv = hidden, draft_kv
        token = pending
        draft_count = min(depth, count - len(generated) - 1)
        for i in range(draft_count):
            draft_hidden, candidate_kv = draft([token], draft_hidden, weights, cfg, candidate_kv)
            if i == 0:
                if check and passes == 0 and cfg == QWEN3_8_27B:
                    embed = weights["model.language_model.embed_tokens.weight"][token]
                    check_draft(embed, hidden, draft_kv, draft_hidden, candidate_kv, weights)
                draft_kv = candidate_kv
            token = _predict(draft_hidden, head)[0]
            drafts.append(token)

        ids = [pending] + drafts
        verified = target(ids, weights, cfg, cache)
        if check:
            check_serial(ids, weights, cfg, cache, verified)
        targets = _predict(verified.hidden, head)
        keep = accepted_prefix(drafts, targets)
        cache = verified.commit(keep + 1)
        if keep:
            _, draft_kv = draft(drafts[:keep], verified.hidden[:keep], weights, cfg, draft_kv)
        hidden = verified.hidden[keep:keep + 1]
        pending = targets[keep]
        generated.extend(drafts[:keep] + [pending])
        proposed += len(drafts)
        accepted += keep
        passes += 1
        if check:
            print(f"[CPU] step={passes} drafts={drafts} target={targets} accepted={keep}", flush=True)
    elapsed = perf_counter() - decode_start
    print(f"[CPU] depth={depth} generated={len(generated)} passes={passes} accepted={accepted}/{proposed} "
          f"serial_checks={check} decode_seconds={elapsed:.3f}", flush=True)
    return generated


def check_fixture():
    cfg = reference.tiny_config()
    contract = make_text_contract(cfg, include_mtp=True, quantized_gdn=True)
    with TemporaryDirectory(prefix="qwen38_draft_") as directory:
        write_fixture_checkpoint(directory, contract)
        weights = load_text_weights(directory, contract=contract)
    for name, tensor in weights.items():
        if name.endswith((".weight_scale", ".in_proj_a.weight", ".in_proj_b.weight", ".out_proj.weight")):
            tensor.mul_(0.002)

    prompt = [3, 5, 7, 9, 11, 13]
    cache = target(prompt[:2], weights, cfg).commit(2)
    window = [4, 6, 8, 10, 12]
    verified = target(window, weights, cfg, cache)
    check_serial(window, weights, cfg, cache, verified)
    for i in range(len(window)):
        answers = window[1:i + 1] + [17] * (len(window) - i)
        keep = accepted_prefix(window[1:], answers)
        if keep != i:
            raise AssertionError("incorrect acceptance boundary")
        continuation = target([17], weights, cfg, verified.commit(keep + 1))
        serial = cache
        for token in window[:i + 1] + [17]:
            step = target([token], weights, cfg, serial)
            serial = step.commit(1)
        compare_cache(continuation.commit(1), serial)
        torch.testing.assert_close(continuation.hidden, step.hidden, rtol=0, atol=0)
    control = generate(prompt, weights, cfg, 8, 0)
    if generate(prompt, weights, cfg, 8, 4, check=True) != control:
        raise AssertionError("drafting changed the greedy token stream")
    print("[GOLDEN] PASS greedy decoding and all five continuations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="use a local W8A8 checkpoint instead of the tiny fixture")
    parser.add_argument("--prompt", default="Huawei is")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--drafts", type=int, choices=range(MAX_VERIFY_TOKENS), nargs="+", default=[2])
    parser.add_argument("--check", action="store_true", help="check all prefix states against serial decode")
    args = parser.parse_args()
    if not args.checkpoint_dir:
        check_fixture()
        raise SystemExit(0)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.checkpoint_dir / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not ids or args.tokens < 1:
        parser.error("a nonempty prompt and positive --tokens are required")
    contract = make_text_contract(include_mtp=True, quantized_gdn=True)
    weights = load_text_weights(args.checkpoint_dir, contract=contract)
    print(f"[CPU] prompt={ids}", flush=True)
    control = None
    for depth in args.drafts:
        start = perf_counter()
        tokens = generate(ids, weights, QWEN3_8_27B, args.tokens, depth, args.check)
        elapsed = perf_counter() - start
        if control is not None and tokens != control:
            raise AssertionError(f"depth {depth} changed the greedy token stream")
        control = tokens
        print(f"[CPU] generation_seconds={elapsed:.3f} ids={tokens} text={tokenizer.decode(tokens)!r}")
