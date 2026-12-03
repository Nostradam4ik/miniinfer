# Benchmarks

Details behind the numbers in the [README](../README.md). GPU: NVIDIA GeForce RTX 4060 Laptop.

## Comparison with llama.cpp

llama.cpp build `b12728` (official Windows CUDA 13.5 binary) with GGUF files from
[ggml-org/SmolLM2-135M-GGUF](https://huggingface.co/ggml-org/SmolLM2-135M-GGUF). Median of 7 rounds in
tok/s, min to max in parentheses. Decode is 128 single-token steps. Measured on 2026-12-03 at commit `bcc0cf1`
(one run of the script, all configurations alternated; the raw output is not in the repository).

| Engine | Decode | Prefill, 32 tokens | Prefill, 128 tokens | Prefill, 512 tokens | Prefill, 1024 tokens |
|---|---|---|---|---|---|
| MiniInfer bf16 (CUDA Graph for decode) | 398 (372-448) | 2,891 (2,730-2,909) | 8,725 (8,625-8,989) | 12,073 (11,877-12,107) | 10,150 (9,587-10,920) |
| MiniInfer bf16, no graph | 346 (318-365) | | | | |
| MiniInfer bf16, `wmma` prefill (matmul and attention on tensor cores, bf16 rounding) | | 4,194 (3,951-4,284) | 14,936 (13,974-15,094) | **33,225** (32,737-33,442) | **33,997** (33,629-34,065) |
| llama.cpp BF16 | 369 (348-373) | 3,593 (2,491-4,053) | 10,802 (10,144-14,230) | 22,857 (20,978-23,514) | 23,087 (22,613-24,157) |
| llama.cpp Q8_0 | 440 (422-478) | 3,789 (3,658-4,093) | 11,512 (6,374-11,914) | 23,910 (19,794-24,783) | 24,278 (22,148-25,220) |
| llama.cpp Q4_K_M | 460 (431-474) | 3,352 (3,011-3,873) | 10,183 (9,023-10,521) | 22,439 (14,445-23,425) | 23,284 (22,423-23,847) |

**Method.** [tools/compare_llamacpp.py](../tools/compare_llamacpp.py) alternates the engines, rotating the order
each round, so thermal and clock drift of the laptop GPU affects all of them. Both sides report the *mean*
per-token time of a run (`llama-bench` reports a mean). Neither side times sampling; MiniInfer's decode time
includes copying the logits to the host. Greedy output of MiniInfer (default mode, an earlier build) and
llama.cpp BF16 was identical on 3 prompts of 60 tokens each.

**How to read it.**

- Decode: with the graph, the MiniInfer median (398) is 1.08x the llama.cpp BF16 median (369), but the ranges
  overlap (372-448 against 348-373), so this run does not show a difference. The run of 2026-11-27 gave 446
  against 387, a bigger lead; the MiniInfer median differed by 12% between the two runs (a run of
  `bench_decode` alone gives about 455). The medians of llama.cpp Q8_0 (440) and Q4_K_M (460) are higher than
  MiniInfer's. Without the graph, MiniInfer is slower than llama.cpp BF16 (346 vs 369). Even a clear decode lead
  would **not** be evidence that this engine is better than llama.cpp: MiniInfer is hard-wired for one
  architecture and replays one CUDA Graph; llama.cpp is a general engine that supports many architectures and
  backends.
- Prefill, default mode: llama.cpp BF16 is faster at every length. At 512 tokens it is 1.9x faster (22,857 against
  12,073) and the ranges do not overlap; at 128 tokens 1.2x, also without overlap.
- Prefill, `wmma` mode: at 512 and 1024 tokens its median is 1.45x and 1.47x that of llama.cpp BF16, and the
  ranges do not overlap (32,737 against at most 23,514; 33,629 against at most 24,157). At 128 tokens the median
  is 1.38x higher but the ranges overlap (13,974 against up to 14,230), and at 32 tokens too (3,951 against up to
  4,053), so this run does not show which is faster there. An earlier run of the same code that included only
  llama.cpp BF16 (lengths 32, 128, 512 and 1024, 7 rounds) gave non-overlapping ranges at all four lengths, with
  22,828 for llama.cpp at 512 tokens; the two runs differ in what llama.cpp reached at 128 tokens (10,802 and
  13,343).
- The `wmma` row is not the same computation as the default: it rounds the matmul activations and, in the
  attention, Q, K, V and the softmax weights to bf16 (see [tensor-core-prefill.md](tensor-core-prefill.md) for what
  that changes). How llama.cpp rounds its activations was not checked.
- Compare numbers only within one run. With the same llama.cpp build, six runs of the script gave llama.cpp
  BF16 prefill medians of 23,017, 26,873, 23,132, 25,876, 22,828 and 22,857 tok/s at 512 tokens. The cause is not
  known.
- Not identical settings: llama.cpp ran with its defaults, which store the KV cache in fp16 (MiniInfer uses
  fp32) and keep the token embedding lookup on the CPU.
- Quantized llama.cpp is only 19-25% faster than its own bf16 in decode here, although the weights are much
  smaller. For a model this small, memory bandwidth is not the only limit.
- One laptop GPU, Windows, one tiny model. Do not extrapolate to larger models or batched serving.

To reproduce:

```
.venv\Scripts\python.exe tools\compare_llamacpp.py --mini-wmma --prefill 32 128 512 1024 --llama-bench <path>\llama-bench.exe ^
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
