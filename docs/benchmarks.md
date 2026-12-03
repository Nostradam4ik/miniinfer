# Benchmarks

Details behind the numbers in the [README](../README.md). GPU: NVIDIA GeForce RTX 4060 Laptop.

## Comparison with llama.cpp

llama.cpp build `b12728` (official Windows CUDA 13.5 binary) with GGUF files from
[ggml-org/SmolLM2-135M-GGUF](https://huggingface.co/ggml-org/SmolLM2-135M-GGUF). Median of 7 rounds in
tok/s, min to max in parentheses. Decode is 128 single-token steps. Measured on 2026-11-27 at commit `c34f5a2`.

| Engine | Decode | Prefill, 128 tokens | Prefill, 512 tokens |
|---|---|---|---|
| **MiniInfer bf16** (CUDA Graph for decode) | **446** (418-455) | 8,945 (8,914-8,957) | 12,067 (11,924-12,107) |
| MiniInfer bf16, no graph | 356 (332-373) | | |
| MiniInfer bf16, `wmma` prefill (rounds activations to bf16) | | 13,734 (13,142-13,793) | 20,229 (19,343-20,293) |
| llama.cpp BF16 | 387 (376-394) | 14,108 (12,854-14,951) | **25,876** (25,120-26,185) |
| llama.cpp Q8_0 | 460 (450-479) | 12,251 (9,752-13,026) | 27,348 (25,784-28,446) |
| llama.cpp Q4_K_M | 445 (433-462) | 10,586 (9,619-10,846) | 25,637 (24,725-26,659) |

**Method.** [tools/compare_llamacpp.py](../tools/compare_llamacpp.py) alternates the engines, rotating the order
each round, so thermal and clock drift of the laptop GPU affects all of them. Both sides report the *mean*
per-token time of a run (`llama-bench` reports a mean). Neither side times sampling; MiniInfer's decode time
includes copying the logits to the host. Greedy output of MiniInfer (default mode, an earlier build) and
llama.cpp BF16 was identical on 3 prompts of 60 tokens each.

**How to read it.**

- The decode lead is **not** evidence that this engine is better than llama.cpp. MiniInfer is hard-wired for
  one architecture and replays one CUDA Graph; llama.cpp is a general engine that supports many
  architectures and backends. Without the graph, MiniInfer is slower than llama.cpp BF16 (356 vs 387). Even
  with the graph, llama.cpp Q8_0 has a higher median (460 vs 446, the ranges overlap), and Q4_K_M (445) is level
  with MiniInfer.
- Prefill is the weak side. At 512 tokens llama.cpp BF16 is 2.1x faster than the default mode and 1.3x faster
  than `wmma`.
- At 128 tokens llama.cpp BF16 ranged from 12,854 to 14,951 tok/s in this run and is 1.6x faster than the default
  mode. The `wmma` median (13,734) is inside that range, so it does not show which engine is faster. This column
  has been unstable: in one earlier run llama.cpp BF16 ranged from 6,932 to 13,075 tok/s.
- The `wmma` row is not the same computation as the default: it rounds activations to bf16 (see
  [tensor-core-prefill.md](tensor-core-prefill.md) for what that changes). How llama.cpp rounds its activations was not
  checked.
- Compare numbers only within one run. With the same llama.cpp build, four runs of the script gave llama.cpp
  BF16 prefill medians of 23,017, 26,873, 23,132 and 25,876 tok/s at 512 tokens. The cause is not known.
- Not identical settings: llama.cpp ran with its defaults, which store the KV cache in fp16 (MiniInfer uses
  fp32) and keep the token embedding lookup on the CPU.
- Quantized llama.cpp is only 15-19% faster than its own bf16 in decode here, although the weights are much
  smaller. For a model this small, memory bandwidth is not the only limit.
- One laptop GPU, Windows, one tiny model. Do not extrapolate to larger models or batched serving.

To reproduce:

```
.venv\Scripts\python.exe tools\compare_llamacpp.py --mini-wmma --llama-bench <path>\llama-bench.exe ^
  --gguf <path>\SmolLM2-135M-BF16.gguf --gguf <path>\SmolLM2-135M-Q8_0.gguf --gguf <path>\SmolLM2-135M-Q4_K_M.gguf
```

## Prefill

Time of one prefill in ms, `bench_decode.exe --dtype bf16`, median of 7 rounds that alternated three builds:
with the scalar dot product in the attention kernel, after the attention change, and after the later matmul
change.

| Prompt tokens | Scalar | + attention | + matmul |
|---|---|---|---|
| 32 | 11.9 | 11.7 | 11.1 |
| 128 | 19.3 | 15.9 | 15.1 |
| 512 | 107.5 | 57.4 | 55.0 |
| 1024 | 250.2 | 136.9 | 135.2 |

At 1024 tokens the last step is within the spread (126-147 ms before it, 119-137 ms after). Decode time per
token did not change beyond the run-to-run spread, and after each of the two changes the prefill logits for a
512-token prompt were bitwise identical in bf16 and fp32.

- Tracing the prefill with Nsight Systems showed that attention dominated long prompts: 74 of 108 ms at 512
  tokens (that traced run was slower than the untraced ones). GPU idle time was under 1 ms, so kernel launches
  were not the problem.
- Variants of the attention kernel showed that the Q.K dot product took about 95% of its time. Loading it as
  `float4` instead of single floats made the kernel about 3x faster at 512 keys. Keeping Q in registers did not
  help, and neither did using more threads for the weighted sum of V. The likely reason is the number of load
  instructions (neighboring threads read different keys, so their loads cannot be coalesced); it was not
  checked with hardware counters.
- Traced again after the attention change, the tiled matmul was the largest cost: 12.1 of 15.8 ms at 128
  tokens and 30.4 of 57.5 ms at 512. Attention took 2.0 and 23.9 ms.
- The matmul kernel now loads four elements of A and of B per instruction when K and N are multiples of 4. In a
  standalone harness this was 22-24% faster, but inside the model the gain is much smaller (table above). The
  cause of the difference is not known.

### Shared K and V loads in attention

Three query heads share each KV head. For prefill, one attention block per (token, KV head) now serves all
three, so K and V are loaded once instead of three times. It runs when there are more than 4 query rows, the
position comes from the host and the scores of three heads fit into the default shared memory (at most 4085
keys). Decoding uses the per-head kernel as before.

Time of one prefill in ms, `bench_decode.exe --dtype bf16`, median (min-max) of 7 rounds that alternated the
build before the change and the build with it:

| Prompt tokens | `reg` before | `reg` after | `wmma` before | `wmma` after |
|---|---|---|---|---|
| 5 | 10.77 (10.71-11.31) | 10.83 (10.74-11.38) | 7.28 (7.11-7.60) | 7.21 (7.16-7.67) |
| 16 | 10.94 (10.83-11.39) | 10.93 (10.86-11.40) | 7.33 (7.29-7.42) | 7.42 (7.31-7.86) |
| 32 | 11.15 (11.07-11.71) | 11.11 (11.01-11.50) | 7.61 (7.59-8.14) | 7.59 (7.51-8.08) |
| 128 | 15.17 (15.10-15.72) | 14.31 (14.27-14.34) | 10.12 (10.08-10.51) | 9.58 (9.29-10.65) |
| 512 | 55.53 (54.72-55.72) | 42.40 (42.29-43.19) | 37.97 (37.81-38.33) | 25.42 (25.27-26.13) |
| 1024 | 130.13 (127.09-140.61) | 105.97 (100.25-107.57) | 107.56 (101.52-120.84) | 74.60 (72.09-74.67) |

- The medians fell by 24% (`reg`) and 33% (`wmma`) at 512 tokens, and by 19% and 31% at 1024. At 128 tokens
  they fell by 5-6%; in `wmma` the ranges overlap there. At 5 to 32 tokens the differences are within the spread.
- Decode time per token (mean of 128 steps, median of the same 7 rounds) stayed within the spread: 2.40
  (2.23-2.74) before and 2.46 (2.26-2.81) after with the CUDA Graph, 3.07 (2.93-3.61) and 2.97 (2.76-3.02)
  without it.
- All logits of a 512-token prefill in the default mode are bitwise identical to the build before the change,
  in bf16 and fp32.
- In a standalone harness the attention kernel itself took 32-50% less time at 32 to 1024 tokens. For one token
  with 1024 keys it took 17% more, which is why decoding keeps the per-head kernel.
- The `reg` against `wmma` tables were measured before this change.

### Tensor core attention

Used with `--prefill-matmul wmma` ([src/attention_mma.cu](../src/attention_mma.cu)). One block takes 32 query
tokens and the three query heads of one KV head. Per step of 64 keys it computes S = Q.K^T and O += P.V with
`mma.sync.m16n8k16` (bf16 inputs, fp32 accumulation), with an online softmax, so the score matrix is never stored
and there is no shared-memory limit on the number of keys. Q, K, V and P are rounded to bf16. It runs for more than
4 query rows with a host-known position, head size 64 and three query heads per KV head; the default mode,
decoding and the CUDA Graph keep the other kernels.

**Why attention first.** A Nsight Systems trace of a 512-token `wmma` prefill (25.3 ms of GPU time) showed the scalar
attention at 11.3 ms (45%) and the WMMA matmuls at 10.9 ms (43%). Before writing a new GEMM, the 150 large
matmuls of the 30 layers at 512 tokens were timed in one program: 9.89 ms (9.66-10.70) with the WMMA kernel and
8.56 ms (7.35-8.88) with cuBLAS bf16, median of 7 rounds. So a perfect GEMM could save about 1.3 ms of 25.4, and
the GEMM was left alone.

**Kernel alone** (standalone harness: 30 calls, as for the 30 layers; median of 7 rounds alternating the variants,
min-max in parentheses; random inputs; ms). The tensor core column is the kernel as it is in the library:

| Prompt tokens | scalar attention | tensor core attention |
|---|---|---|
| 32 | 0.45 (0.38-0.61) | 0.53 (0.41-0.58) |
| 128 | 1.27 (1.25-3.41) | 0.51 (0.42-1.75) |
| 512 | 11.38 (11.34-11.39) | 1.39 (1.37-1.62) |
| 1024 | 41.95 (40.23-42.29) | 3.61 (3.42-3.77) |

At 32 tokens the ranges overlap: there is no difference. Blocks of 16 and of 64 queries were tried too; 32 was
the fastest at 512 tokens (1.39 against 1.62 ms for both others), while 16 was 5% faster at 1024.

**In the model.** One prefill in ms, `bench_decode.exe --dtype bf16`, median (min-max) of 7 rounds that rotated
four builds: the commit before the kernel (`ffffd6c`) and the one with it (`bcc0cf1`), each in both modes:

| Prompt tokens | `reg` before | `reg` after | `wmma` before | `wmma` after |
|---|---|---|---|---|
| 32 | 11.10 (11.01-12.77) | 11.03 (11.00-11.77) | 7.54 (7.47-7.61) | 7.57 (7.49-7.97) |
| 128 | 14.35 (14.28-14.73) | 14.31 (14.26-14.34) | 9.75 (9.34-9.94) | 8.53 (8.46-9.15) |
| 512 | 42.65 (42.36-46.57) | 42.54 (42.27-43.04) | 25.63 (25.29-26.15) | 15.45 (15.30-15.64) |
| 1024 | 103.06 (93.66-106.76) | 100.70 (94.35-106.70) | 69.25 (66.14-74.59) | 30.12 (30.09-31.03) |

- `reg` is the same code before and after; its columns show the run-to-run spread (up to 13% at 1024 tokens).
- The 512-token `wmma` prefill is 40% faster, the 1024-token one 57%. At 32 tokens there is no difference.
- Accuracy against PyTorch on the 497-token text: same most likely token at 493 of 497 positions (492 before), largest
  logit difference 0.79 (0.79 before). Against a double-precision CPU reference on bf16-rounded inputs the kernel's
  relative L2 error is about 1.5e-3 (the test limit is 4e-3).
- Eight tests cover it, including NaN after the cached keys, writes past the output, causality, and that a prefill
  with a cache equals the matching rows of a full one bit for bit. Six injected bugs (no causal mask, no zero
  fill past the keys, no row guard on the output, a wrong `ldmatrix` offset, no rescaling of the accumulator, a
  key tile skipped too early) each made them fail.

## Matmul benchmark (fp32, GFLOPS)

| N | naive | tiled | reg (4x4) | cuBLAS |
|---|---|---|---|---|
| 512 | 484 | 632 | 2704 | 4024 |
| 1024 | 533 | 726 | 3713 | 5278 |
| 2048 | 697 | 1019 | 4821 | 6497 |

RTX 4060 Laptop, mean of 20 runs, `matmul.exe <N>`. After generalizing the kernels to arbitrary M, N, K the
`reg` kernel became ~20% slower than the square-only version (4668 GFLOPS at N=1024); the cause has not been
investigated.
