# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gated DeltaNet short convolution, decode: ordered token windows and silu.

Per token and channel, with `s` the last `K - 1` rows of the stream,

    window = concat(s, x_t)                     # [K, C], newest last
    out    = silu(sum_j w[j] * window[j])       # fp32 accumulate
    s      = window[1:]                         # drop the oldest

and the q, k and v slices of the channel axis are written to their own outputs.

**The state holds rows of the pre-convolution, pre-activation stream** -- not the conv
output, not the silu output. A row leaves the window after `K - 1` steps, so nothing
accumulates in it and BF16 is faithful to the module.

`conv_state` is **time-major**, `[rows, K - 1, C]`, which is the layout the AscendC
operator's ABI fixes. transformers keeps it channel-major, so the boundary transposes --
`reference.recurrent_short_conv` documents which side is which.

The weight is `[K, C]`, tap-major: tap *j* is one contiguous per-channel row.

The taps are written out straight rather than looped. A loop index is a `Scalar`, so it
cannot drive the trace-time choice between reading the conv state and reading the
incoming token.
"""
import pypto.language as pl

from config import MAX_VERIFY_TOKENS, QWEN3_8_27B
from utils import _check, _report

# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")
CSTATE_DYN = pl.dynamic("CSTATE_DYN")           # rows of the conv-state pool

# model config
C = QWEN3_8_27B.qkv_width                       # q and k at HG heads, v at H
K = QWEN3_8_27B.linear_conv_kernel_dim          # taps, newest last
H = QWEN3_8_27B.linear_num_value_heads
HG = QWEN3_8_27B.linear_num_key_heads
D = QWEN3_8_27B.linear_value_head_dim
STATE_LEN = K - 1
# scheduling: see `rmsnorm.EARLY_RESOLVE`, which carries the note and the measurement
EARLY_RESOLVE = True
                               # stream rows the window carries
KEY_WIDTH = HG * D                              # q, then k, then v along the channel axis
VAL_WIDTH = H * D

# validation
# one token, then several; a token is one state row of the pool.
DEFAULT_CASES = (1, 5)

# tiling
C_TILE = 2048           # channels per task: the widest that does not straddle q/k/v
TOK_TILE = 4            # tokens one task walks; see the table above

def build_kernel(c_tile: int = C_TILE, tok_tile: int = TOK_TILE, width: int = 1):
    """The decode convolution at a given tiling; returns `(inline, jit)` forms."""
    if type(width) is not int or not 1 <= width <= MAX_VERIFY_TOKENS:
        raise ValueError(f"width must be in [1, {MAX_VERIFY_TOKENS}]")
    if tok_tile < 1 or c_tile < 1 or C % c_tile or KEY_WIDTH % c_tile:
        raise ValueError(f"c_tile={c_tile} must divide C={C} and KEY_WIDTH={KEY_WIDTH}, "
                         "so that no tile straddles the q/k/v boundaries")
    lanes = C // c_tile

    def _gdn_decode_short_conv(
        x: pl.Tensor[[T_DYN, C], pl.BF16],
        w: pl.Tensor[[K, C], pl.FP32],
        state_rows: pl.Tensor[[T_DYN], pl.INT32],
        conv_state: pl.InOut[pl.Tensor[[CSTATE_DYN, STATE_LEN, C], pl.BF16]],
        q: pl.Out[pl.Tensor[[T_DYN, HG, D], pl.BF16]],
        k: pl.Out[pl.Tensor[[T_DYN, HG, D], pl.BF16]],
        v: pl.Out[pl.Tensor[[T_DYN, H, D], pl.BF16]],
    ):
        """Each complete group reads its first row and writes every named prefix row."""
        x.bind_dynamic(0, T_DYN)
        conv_state.bind_dynamic(0, CSTATE_DYN)
        state_rows.bind_dynamic(0, T_DYN)
        q.bind_dynamic(0, T_DYN)
        k.bind_dynamic(0, T_DYN)
        v.bind_dynamic(0, T_DYN)
        t_dim = pl.tensor.dim(x, 0)
        q_flat = pl.reshape(q, [t_dim, KEY_WIDTH])
        k_flat = pl.reshape(k, [t_dim, KEY_WIDTH])
        v_flat = pl.reshape(v, [t_dim, VAL_WIDTH])
        # A store whose source is a tile reshaped to two leading unit axes lowers to a
        # tile with a single-element row, which ptoas rejects on its 32-byte row
        # alignment. Addressing the pool through a flat view of the same buffer keeps
        # the stored tile the shape the arithmetic already produced.
        cs2 = pl.reshape(conv_state, [pl.tensor.dim(conv_state, 0) * STATE_LEN, C])

        tok_tasks = (t_dim // width + tok_tile - 1) // tok_tile
        tasks = tok_tasks * lanes
        # Vector-only, so the launch takes this allocation's AIVs.
        # Bound, not inline: a launch width holding a call fails codegen.
        blocks = pl.min(tasks, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for blk in pl.spmd(blocks,
                           name_hint="decode_short_conv",
                           allow_early_resolve=EARLY_RESOLVE):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for task in pl.range(blk, tasks, workers):
                t0 = (task // lanes) * tok_tile
                c0 = (task % lanes) * c_tile
                w0 = w[0:1, c0 : c0 + c_tile]
                w1 = w[1:2, c0 : c0 + c_tile]
                w2 = w[2:3, c0 : c0 + c_tile]
                w3 = w[3:4, c0 : c0 + c_tile]
                for i in pl.unroll(tok_tile):
                    base = (t0 + i) * width
                    if base < t_dim:
                        seed = pl.cast(pl.read(state_rows, [base]), pl.INDEX) * STATE_LEN
                        x0 = cs2[seed : seed + 1, c0 : c0 + c_tile]
                        x1 = cs2[seed + 1 : seed + 2, c0 : c0 + c_tile]
                        x2 = cs2[seed + 2 : seed + 3, c0 : c0 + c_tile]
                        for step, (a, b, c) in pl.range(width, init_values=(x0, x1, x2)):
                            t = base + step
                            xt = x[t : t + 1, c0 : c0 + c_tile]
                            tap0 = pl.mul(pl.cast(a, pl.FP32), w0)
                            tap1 = pl.mul(pl.cast(b, pl.FP32), w1)
                            tap2 = pl.mul(pl.cast(c, pl.FP32), w2)
                            tap3 = pl.mul(pl.cast(xt, pl.FP32), w3)
                            acc = pl.add(pl.add(tap0, tap1), pl.add(tap2, tap3))
                            den = pl.add(pl.exp(pl.neg(acc)), 1.0)
                            out_tile = pl.cast(pl.div(acc, den), target_type=pl.BF16, mode="rint")
                            if c0 < KEY_WIDTH:
                                q_flat[t : t + 1, c0 : c0 + c_tile] = out_tile
                            elif c0 < 2 * KEY_WIDTH:
                                qk = c0 - KEY_WIDTH
                                k_flat[t : t + 1, qk : qk + c_tile] = out_tile
                            else:
                                vc = c0 - 2 * KEY_WIDTH
                                v_flat[t : t + 1, vc : vc + c_tile] = out_tile

                            dst = pl.cast(pl.read(state_rows, [t]), pl.INDEX) * STATE_LEN
                            cs2[dst : dst + 1, c0 : c0 + c_tile] = b
                            cs2[dst + 1 : dst + 2, c0 : c0 + c_tile] = c
                            cs2[dst + 2 : dst + 3, c0 : c0 + c_tile] = xt
                            end0, end1, end2 = pl.yield_(b, c, xt)
        return conv_state, q, k, v

    return pl.jit.inline(_gdn_decode_short_conv), pl.jit(_gdn_decode_short_conv)


gdn_decode_short_conv, gdn_decode_short_conv_test = build_kernel()


def golden_state_from_channel_major(state):
    """`[..., C, K-1]`, transformers' layout, to this kernel's time-major `[..., K-1, C]`."""
    return state.transpose(-1, -2).contiguous()


def golden_state_to_channel_major(state):
    """This kernel's `[..., K-1, C]` back to transformers' `[..., C, K-1]`."""
    return state.transpose(-1, -2).contiguous()


def golden_step(x, w, state, rows, width=1):
    """One decode launch, in float64, against a `[rows, K-1, C]` pool.

    Returns `(out, state)` with `out` the full `[tokens, C]` activated stream and
    `state` updated for the rows `rows` names, untouched elsewhere.
    """
    import torch

    tokens = x.shape[0]
    if tokens < 1 or not 1 <= width <= MAX_VERIFY_TOKENS or tokens % width:
        raise ValueError("the input must contain complete verification groups")
    if rows.numel() != tokens or rows.unique().numel() != tokens or rows.min() < 0 or rows.max() >= len(state):
        raise ValueError("each token needs a distinct destination in the pool")
    s = state.double().clone()
    wf = w.double()
    out = torch.zeros(tokens, C, dtype=torch.float64)
    for t in range(tokens):
        r = int(rows[t])
        src = int(rows[t - 1]) if t % width else r
        window = torch.cat([s[src], x[t : t + 1].double()])
        out[t] = (window * wf).sum(dim=0)
        s[r] = window[1:]
    return torch.nn.functional.silu(out), s


def golden_gdn_decode_short_conv(tensors, width=1):
    out, s = golden_step(tensors["x"], tensors["w"], tensors["conv_state"],
                         tensors["state_rows"], width)
    tokens = out.shape[0]
    tensors["q"].copy_(out[:, 0:KEY_WIDTH].reshape(tokens, HG, D).to(tensors["q"].dtype))
    tensors["k"].copy_(out[:, KEY_WIDTH : 2 * KEY_WIDTH].reshape(tokens, HG, D)
                       .to(tensors["k"].dtype))
    tensors["v"].copy_(out[:, 2 * KEY_WIDTH :].reshape(tokens, H, D).to(tensors["v"].dtype))
    tensors["conv_state"].copy_(s.to(tensors["conv_state"].dtype))


POOL_ROWS = 6


def build_tensor_specs(tokens: int = 5, pool_rows: int = POOL_ROWS):
    import torch
    from golden import TensorSpec

    bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32

    def gen(offset):
        return torch.Generator().manual_seed(42 + offset)

    # Distinct rows, and deliberately not the identity mapping. Distinctness is the
    # kernel's contract and this test cannot prove it: at these sizes the blocks run
    # in task-index order, which is token order, so a fixture mapping two tokens to
    # one row would agree with a sequential golden by accident.
    rows = torch.randperm(pool_rows, generator=gen(7))[:tokens].to(i32)
    if len(set(rows.tolist())) != tokens:
        raise ValueError("state_rows must name a distinct pool row per token")

    return [
        TensorSpec("x", [tokens, C], bf,
                   init_value=lambda: torch.randn(tokens, C, generator=gen(1)).to(bf)),
        TensorSpec("w", [K, C], f32,
                   init_value=lambda: torch.randn(K, C, generator=gen(2)) * 0.3),
        TensorSpec("state_rows", [tokens], i32, init_value=lambda: rows),
        # A non-zero window, so a kernel that silently starts from zero fails.
        TensorSpec("conv_state", [pool_rows, STATE_LEN, C], bf,
                   init_value=lambda: torch.randn(pool_rows, STATE_LEN, C,
                                                  generator=gen(3)).to(bf)),
        TensorSpec("q", [tokens, HG, D], bf),
        TensorSpec("k", [tokens, HG, D], bf),
        TensorSpec("v", [tokens, H, D], bf),
    ]



# ---------------------------------------------------------------------------
# Reference self-check. The convolution's decode state is one of the two a decode step
# carries, and it is a different kind from the delta rule's: it holds raw stream rows, so
# the prefill hand-off is a slice of the conv's own input rather than something a prefill
# kernel has to emit. All three checks below turn on that being true.
# ---------------------------------------------------------------------------

CHECK_T = 32            # tokens the chunked path walks
CHECK_HEAD = 24         # tokens prefilled before the hand-off
EXACT_TOL = 1e-12       # float64 against float64: a mismatch is a layout bug, not rounding
MODULE_TOL = 1e-5       # their fp32 against our float64


def run_short_conv_goldens() -> None:
    """`reference.recurrent_short_conv` against the chunked form, a hand-off and the module."""
    import torch

    import reference

    c, k, t = C, K, CHECK_T
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(t, c, generator=gen, dtype=torch.float32)
    w = torch.randn(c, k, generator=gen, dtype=torch.float32) * 0.3

    def rel(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm())

    # From a zero state the recurrent form must equal the chunked one.
    chunked = reference.short_conv(x, w)
    stepped, _state = reference.recurrent_short_conv(x, w)
    g1 = rel(stepped, chunked)

    # The hand-off. Prefill the first `CHECK_HEAD` tokens, carry the last K-1 STREAM rows,
    # and step the rest; the result must match the whole-sequence prefill on those rows.
    carried = x[CHECK_HEAD - (k - 1) : CHECK_HEAD]
    tail, ours_state = reference.recurrent_short_conv(x[CHECK_HEAD:], w, initial_state=carried)
    g2 = rel(tail, chunked[CHECK_HEAD:])

    for width in range(2, MAX_VERIFY_TOKENS + 1):
        n = 2 * width
        bank = torch.randn(n + 1, STATE_LEN, C, generator=gen).bfloat16()
        dest = torch.randperm(n + 1, generator=gen)
        stream = x[:n].bfloat16()
        values, prefixes = golden_step(stream, w.T, bank, dest[:n], width)
        torch.testing.assert_close(prefixes[dest[-1]], bank[dest[-1]].double(), rtol=0, atol=0)
        for start in (0, width):
            seed = bank[dest[start]]
            chunk = stream[start:start + width]
            truth = reference.short_conv(chunk, w, initial_state=seed)
            _check(rel(values[start:start + width], truth) <= EXACT_TOL, "ordered convolution differs from prefill")
            history = torch.cat((seed, chunk))
            for i in range(width):
                expected = history[i + 1:i + K].double()
                torch.testing.assert_close(prefixes[dest[start + i]], expected, rtol=0, atol=0)
    print(f"  [ordered prefixes] widths 2..{MAX_VERIFY_TOKENS}, two sequences, all histories exact")

    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_update
    except ImportError:
        print(f"[decode_short_conv] C={c} K={k}: vs chunked {g1:.3e}, hand-off {g2:.3e} "
              f"(tol {EXACT_TOL:.0e}); module comparison SKIPPED, qwen3_5 unavailable "
              f"-> {'PASS' if g1 <= EXACT_TOL and g2 <= EXACT_TOL else 'FAIL'}", flush=True)
        _check(g1 <= EXACT_TOL and g2 <= EXACT_TOL,
               "the recurrent convolution does not reproduce the chunked one")
        _report("decode_short_conv reference (module comparison skipped)")
        return

    # Against transformers' own update function, which keeps the state channel-major --
    # the transpose is the whole point of the comparison.
    weight_param = torch.nn.Parameter(w.clone())
    their_state = carried.t().contiguous().unsqueeze(0).clone()
    theirs = torch.zeros(t - CHECK_HEAD, c, dtype=torch.float64)
    for i in range(t - CHECK_HEAD):
        step = x[CHECK_HEAD + i].reshape(1, c, 1)
        out = causal_conv1d_update(step, their_state, weight_param, None, "silu")
        theirs[i] = out.reshape(c).double()
    g3 = rel(tail, theirs)
    g3_state = rel(their_state[0].t().double(), ours_state)

    ok = g1 <= EXACT_TOL and g2 <= EXACT_TOL and g3 <= MODULE_TOL and g3_state <= MODULE_TOL
    print(f"[decode_short_conv] C={c} K={k}: vs chunked {g1:.3e}, hand-off {g2:.3e} "
          f"(tol {EXACT_TOL:.0e}), vs causal_conv1d_update o {g3:.3e} state {g3_state:.3e} "
          f"(tol {MODULE_TOL:.0e}, their fp32) -> {'PASS' if ok else 'FAIL'}", flush=True)
    _check(ok, "a decode_short_conv reference check failed; see the line above")
    _report("decode_short_conv reference")


if __name__ == "__main__":
    import argparse

    import torch
    from golden import run

    from utils import rel_frobenius

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=None,
                        help="one shape instead of DEFAULT_CASES")
    parser.add_argument("--width", type=int, choices=range(1, MAX_VERIFY_TOKENS + 1), default=1,
                        help="consecutive tokens per sequence, including the pending token")
    parser.add_argument("--pool-rows", type=int, default=POOL_ROWS)
    parser.add_argument("--c-tile", type=int, default=C_TILE)
    parser.add_argument("--tok-tile", type=int, default=TOK_TILE)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--golden-only", action="store_true",
                        help="stop after the host golden checks; they need no device")
    args = parser.parse_args()
    if args.tokens is not None:
        cases = [args.tokens]
    elif args.width > 1:
        cases = [args.width]
    else:
        cases = list(DEFAULT_CASES)
    if any(t < 1 or t % args.width for t in cases):
        parser.error("--tokens must be a positive multiple of --width")
    if max(cases) > args.pool_rows:
        parser.error(f"--tokens {max(cases)} must not exceed --pool-rows {args.pool_rows}; "
                     "one destination per token")
    torch.set_num_threads(min(torch.get_num_threads(), 32))
    torch.backends.mkldnn.enabled = False

    # The host goldens are CPU-only and gated behind `--golden-only`: the device CI
    # runner's time belongs to the device, and the cases below score their own output
    # against this operator's Torch golden anyway.
    if args.golden_only:
        run_short_conv_goldens()
        raise SystemExit(0)

    _, fn = build_kernel(args.c_tile, args.tok_tile, args.width)
    for tokens in cases:
        print(f"[case] decode_short_conv tokens={tokens}", flush=True)
        result = run(
            fn=fn,
            specs=build_tensor_specs(tokens=tokens, pool_rows=args.pool_rows),
            golden_fn=lambda tensors: golden_gdn_decode_short_conv(tensors, args.width),
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            compile_only=args.compile_only,
            config=dict(
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                device_id=args.device,
            ),
            rtol=2e-2,
            atol=2e-2,
            # The window shift must be exact: it moves BF16 rows, so anything but 0 is a
            # layout or ordering bug, not rounding.
            compare_fn={"conv_state": rel_frobenius(0.0, "conv_state"),
                        "q": rel_frobenius(6e-3, "q"), "k": rel_frobenius(6e-3, "k"),
                        "v": rel_frobenius(6e-3, "v")},
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at tokens={tokens}")
