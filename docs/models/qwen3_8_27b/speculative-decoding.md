# Greedy self-drafting for Qwen3.8-27B

The W8A8 model has two PyPTO entry points for speculative decoding.
[decode_mtp.py](../../../models/qwen3_8_27b/decode_mtp.py) produces normalized
draft hidden rows. [decode_fwd.py](../../../models/qwen3_8_27b/decode_fwd.py)
verifies one sequence of up to five inputs in a single target call.
[speculative.py](../../../models/qwen3_8_27b/speculative.py) is a CPU reference
that connects the steps with a shared embedding and vocabulary projection.
A resident device loop and serving integration remain outstanding.

## Which token is committed

The target has emitted a pending token that its caches have yet to consume.
For draft depth `k`, score the pending token followed by the `k` proposals.
Row zero predicts the first proposal. Compare each proposal to the target
argmax at the preceding input row and stop at the first disagreement.
If `a` proposals match, commit **1 + a input rows** and emit the accepted
proposals followed by the prediction at row `a`. That last token becomes
pending, even when every proposal matched. A rejection at the first position
still advances the target by one token.

The draft pairs the embedding of token `t + 1` with the previous normalized
hidden row at `t`. The two RMSNorms have separate weights. The embedding
comes first in the concatenation. The FC quantizer uses one activation scale
across both halves. The single full-attention layer has private KV pages.
This ordering follows the
[vLLM Qwen3.5 MTP implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py#L123-L155).
The host implementation seeds draft KV with shifted prompt pairs. After each
round it keeps the first pair and replays accepted inputs with target hidden
rows. Subsequent speculative pairs depended on draft hidden rows and are
discarded. Include this extra work in a throughput measurement.

## Why verification uses an ordered recurrence

Every full-attention layer consumes the output of three GDN layers. A later
query needs the convolution window and recurrent state after the preceding
token at **each** of those layers. Advancing only attention would give it
invalid inputs. Repeating the whole target stack would stream the weights
once per token.

The prefill path uses [128-token chunks](../../../models/qwen3_8_27b/chunk_cumsum.py)
and [16-row diagonal solves](../../../models/qwen3_8_27b/solve_tril.py).
A partial chunk would need valid-length handling and intermediate state
exports at every possible commit boundary. Zero padding alone still shifts the
convolution history and can decay the recurrent state. The existing prefill
path remains an independent mathematical check.

In [decode_delta_rule.py](../../../models/qwen3_8_27b/decode_delta_rule.py)
each task keeps a tile of one sequence's state across an ordered `pl.range`.
Heads and value tiles remain independent. The state has layout
`[head, value, key]` in decode, transposed from the prefill reference.
[decode_short_conv.py](../../../models/qwen3_8_27b/decode_short_conv.py)
carries the three unactivated BF16 history rows through the same input order.
Both operators publish every prefix to the same distinct row indices in
their respective pools. The first row overwrites the input because the
pending token always commits. The remaining rows are scratch.

All live attention lanes use the same table within a layer, consecutive RoPE
positions and inclusive lengths. The append precedes attention. The additive
tail mask applies before the maximum and exponentiation. As in ordinary
decode, scores must remain finite and small relative to the mask magnitude.
Reserve exclusive, zero-filled KV slots and private padding pages. Call
`decode_fwd.commit_verified_prefix` with the descriptors for just the layer
groups that ran. It selects both state pools by swapping row indices,
clears only the rejected target KV suffix, and returns the next position.
Scratch row contents have no meaning until overwritten by the next verifier.

## Storage and traffic

These are byte counts for one request. Timings depend on the allocation.

| Storage | Derivation | Size |
| --- | --- | ---: |
| One target recurrent prefix | 48 layers × 48 heads × 128 × 128 × 4 bytes | 144 MiB |
| One convolution prefix | 48 layers × 3 taps × 10,240 channels × 2 bytes | 2.8125 MiB |
| Target KV per input | 16 layers × 2 × 1,024 channels × 2 bytes | 64 KiB |
| Draft KV per input | 1 layer × 2 × 1,024 channels × 2 bytes | 4 KiB |

Saving the entire live hybrid state to a backup and restoring it on a
rejection would move 587.25 MiB counting reads and writes. A backup alone
would also require replay to recover a partially accepted prefix. The
ordered approach writes the ordinary first state plus **146.8125 MiB per
proposal**, regardless of acceptance. Four proposals require 587.25 MiB of
additional state capacity, which can come from existing padded scratch rows.
A commit swaps 48 pairs of indices at most and clears 64 KiB per rejected
target position. It performs no bulk GDN restore.

## Validation

From the repository root, set `CHECKPOINT` to the local directory containing
the scaled GDN W8A8 variant and its tokenizer. The original published
checkpoint contract remains the default.

```bash
M=models/qwen3_8_27b
python "$M/weights.py" --validate-checkpoint --checkpoint-dir "$CHECKPOINT" --quantized-gdn --mtp
python "$M/decode_delta_rule.py" --golden-only
python "$M/decode_short_conv.py" --golden-only
python "$M/decode_fwd.py" --golden-only
python "$M/speculative.py"
python "$M/speculative.py" --checkpoint-dir "$CHECKPOINT" --prompt 'Huawei is' --tokens 10 --drafts 2 --check
python "$M/speculative.py" --checkpoint-dir "$CHECKPOINT" --prompt 'Huawei is' --tokens 64 --drafts 0 1 2 4
python "$M/speculative.py" --checkpoint-dir "$CHECKPOINT" --prompt $'def fibonacci(n):\n    ' --tokens 64 --drafts 0 1 2 4
```

`--validate-checkpoint` checks the index, shard headers and byte counts.
Loading the tensors checks zero offsets and finite, positive GDN scales.
The loader consumes the GDN A, B and output scales and flattens retained
W8A8 scales such as `mtp.fc.weight_scale` from `[out, 1]` to `[out]`.

`decode_fwd.py --golden-only` checks all five commit lengths across a page
boundary. Running `speculative.py` without a checkpoint uses a two-layer
fixture. With a full checkpoint, `--check` imports the PyPTO entries for
their host validation helpers. All of these checks run on the CPU.

The host diagnostic uses greedy argmax, fixed generation lengths, FP32
recurrent arithmetic and an FP32 vocabulary projection over the stored
weights. It uses CPU PyTorch with INT8 matrix multiplication. It needs
substantial host memory for the full checkpoint. `--check` compares the
final normalized hidden rows, each layer's caches and the entire reconstructed
target KV pool to serial decode at every possible commit. It also compares
the first draft to a separate paged fake-quant golden. The float64 delta-rule
control compares recurrent and chunked forms at matched precision. Its
reported distance to the FP32 path is a separate diagnostic. Matching token
IDs alone cannot establish hidden-state agreement.

For device validation, use the allocated worker to run `decode_mtp.py` and
`decode_fwd.py` separately. For the latter, use `--groups 16 --batch 1
--context 1 --verify-width 3 --checkpoint-dir DIR --input-ids 78574 36341 369`
to check a fresh window against three one-row device calls. Longer contexts
seed a synthetic prefix. For 512 tokens with four proposals set
`--max-pages 5`. The draft entry takes the same checkpoint flag with seeded
inputs and its own pages. Its synthetic lanes vary the lengths while using
one RoPE position, `context - 1`. For real requests, supply RoPE at
`seq_lens[i] - 1` for each lane. Both entries expose `--save-data`, `--golden-data`
and `--runtime-dir` for [capture and replay](../../run-and-validate/save-and-replay.md).
The serial control checks the target stack before the final norm and head.
Its work belongs outside the measured loop.

For a device throughput comparison, time the entire generation with the
same prompt and token budget at each depth. Count output tokens once,
including corrections and bonuses. Record acceptance as accepted proposals
divided by proposed tokens, including proposals after a mismatch in the
denominator. Report target passes separately. They exclude the initial
prompt pass. A per-kernel median alone cannot establish a generation speedup.
