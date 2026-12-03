# Tensor core prefill (opt-in)

`--prefill-matmul wmma` (`generate.exe`, `bench_decode.exe`, `tools/chat.py`) runs two parts of the prefill on
tensor cores: the large matmuls with a WMMA kernel ([src/wmma.cu](../src/wmma.cu)), and the causal attention
with a flash-style kernel built on `mma.sync` ([src/attention_mma.cu](../src/attention_mma.cu)). It needs bf16
weights and a GPU of compute capability 8.0 or newer. The attention kernel is used when the position is known on
the host, the head size is 64 and there are three query heads per KV head; otherwise the ordinary attention
runs. The default is `reg`, whose results this mode does not change. Single-token decoding and the CUDA Graph do
not use it.

The price is accuracy: the tensor cores take bf16 inputs, so the matmul activations are rounded from fp32 to bf16
(the weights are bf16 already), and the attention rounds Q, K, V and the softmax weights to bf16 (it accumulates
in fp32). Speed and accuracy belong together:

**Speed.** One prefill in ms, `bench_decode.exe --dtype bf16`, median (min-max) of 7 rounds that alternated the
variants, at commit `bcc0cf1`:

| Prompt tokens | `reg` | `wmma` | Time saved |
|---|---|---|---|
| 32 | 11.03 (11.00-11.77) | 7.57 (7.49-7.97) | 31% |
| 128 | 14.31 (14.26-14.34) | 8.53 (8.46-9.15) | 40% |
| 512 | 42.54 (42.27-43.04) | 15.45 (15.30-15.64) | 64% |
| 1024 | 100.70 (94.35-106.70) | 30.12 (30.09-31.03) | 70% |

The `reg` timings at 1024 tokens are spread over 13% (the GPU clock varies); the ranges of the two modes do not
overlap. Before the tensor core attention (at commit `ffffd6c`, the same protocol) `wmma` took 7.54, 9.75, 25.63
and 69.25 ms at 32, 128, 512 and 1024 tokens; at 32 tokens nothing changed. Decode time per token is not
affected, since decoding does not use this mode.

**Accuracy.** A 497-token English text, written for this project, compared with PyTorch (fp32):

| | `reg` | `wmma` |
|---|---|---|
| Positions with the same most likely next token | 497 of 497 | 493 of 497 (99.2%) |
| Largest logit difference | 2.8e-4 | 0.79 |
| Mean logit difference | 1.7e-5 | 0.059 |
| Largest difference relative to the largest logit | 7.2e-6 | 2.1e-2 |

With the matmul alone on tensor cores (before the attention kernel existed) the same text gave 492 of 497, a
mean difference of 0.056 and the same largest difference.

Logit differences are measured at every 32nd position and the last one (17 positions). For this comparison the
logits of every position are computed, so `lm_head` also runs on tensor cores; in generation it does not. On 3
short prompts (5, 15 and 7 tokens), 60 greedy tokens were the same with `reg` and `wmma`. This is one text and
three prompts: it does not show that the output stays the same on other input.

Both kernels are tested against a double-precision CPU reference computed from bf16-rounded inputs, which separates
kernel bugs from the cost of the format. For the attention the relative L2 error against that reference is about
1.5e-3 (the test limit is 4e-3), the rest being the rounding of the softmax weights to bf16. All logits of a
512-token prefill in the default mode are bitwise identical to the build before the matmul kernel was added; the
default mode does not call the attention kernel, and its timings did not change (table above).

See also the [README](../README.md) and [benchmarks.md](benchmarks.md).
