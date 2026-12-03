# Design: a faster prefill with `mma.sync` and a tensor core attention

Date: 2026-12-03. Status: **approved.**

**Note (2026-12-03, after phase 1).** The order of work changed: the tensor core attention came first and the GEMM
(phase 2) is skipped, for the reasons in section 6. So goal 1 of section 3 is not done, and "GEMM first" in section 4
is not what happened. Sections 1, 3 and 4 are kept as written before the measurements; the prefill gap described in
section 1 is the state before this work. The results are in section 6.

## 1. Intent

MiniInfer's decode is already as fast as llama.cpp BF16 on this GPU. Its prefill is not: at 512 tokens llama.cpp BF16
is 1.3x faster than the opt-in `wmma` mode and 2.1x faster than the default mode (README, 2026-11-27). This work
closes that gap, by hand-written kernels, and shows with measurements how far it gets and why.

The person reading the result is an engineer who writes GPU kernels. What convinces them is a number that can be
reproduced, a profile that explains it, and a clear statement of what was not achieved.

## 2. Where the time goes (measured 2026-12-03)

`bench_decode.exe --dtype bf16 --prefill-matmul wmma`, 512 tokens, 25.32 ms (README: 25.42 ms). Nsight Systems,
GPU kernel time, per prefill (the trace holds two):

| Part | ms | Share |
|---|---|---|
| `attention_shared_kv_kernel` (scalar, CUDA cores) | 11.3 | 45% |
| `matmul_wmma_kernel` (150 launches) | 10.9 | 43% |
| everything else (norm, RoPE, SiLU, add, casts, transpose) | about 3 | 12% |

Consequences, both **estimates from FLOP counts, not measurements**:

- The matmuls are about 138 GFLOP, so 10.9 ms is about 12.7 TFLOPS. A good `mma.sync` kernel should be several
  times faster.
- Causal attention at 512 tokens is only about 4.5 GFLOP, so 11.3 ms is far from what the hardware can do.
- Making the matmul twice as fast alone saves about 5 ms and ends near llama.cpp (about 20 ms). Attention is an
  equal part of the gap.

## 3. Goals, non-goals, anti-goals

**Goals**
1. A tensor core GEMM for prefill with `mma.sync.m16n8k16` (bf16 in, fp32 accumulate), `ldmatrix` and a
   multi-stage `cp.async` pipeline, written without CUTLASS.
2. A tensor core causal attention for prefill, if the profile after goal 1 still shows attention as the
   largest part (decision rule in section 6).
3. The speed measured against cuBLAS (as a ceiling for the GEMM) and against llama.cpp (for the whole prefill),
   in one script, by the same protocol as the existing comparison.
4. A write-up with the profiles, including the negative results.

**Non-goals**
- Decode, quantization, batching, other models, other GPUs. Only compute capability 8.9 is tuned.
- Using CUTLASS or cuBLAS inside the engine. cuBLAS is only a measuring stick.

**Anti-goals** (the project fails even if the code works)
- A speed claim that the protocol does not support: different inputs, a single run, cherry-picked sizes.
- A speedup bought by lower accuracy that is not stated next to it.
- The default (`reg`) mode changes its results.
- Wording that says or hints that the result holds for larger models or other GPUs.

## 4. Approaches considered

1. **GEMM first, then decide on attention by the profile (chosen).** Clear first result in 2-3 weeks.
2. **The whole prefill at once** (GEMM, attention, fused epilogues). Best possible result, 5-6 weeks, and a
   failure in the middle leaves nothing finished.
3. **Profile and small fixes only.** Fast, but not the kind of result this is for.

## 5. Decisions

- The GEMM uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` through inline PTX, `ldmatrix`
  (`.trans` for the row-major weights), `cp.async` with 3 or 4 stages and a swizzled or padded shared layout.
- The model's shapes are small: hidden 576, MLP 1536, 9 query and 3 KV heads of 64. N is 576, 192 or 1536, so
  tile sizes are chosen by measurement over a sweep, not fixed in advance. Rows past M are handled by
  zero-staging as in the current kernel.
- The activations are fp32 in global memory. Casting them to bf16 in the kernel (as now) or in a separate pass is
  decided by measurement. This is an open point.
- The accuracy contract stays the same as today's `wmma` mode: weights bf16, activations rounded to bf16, fp32
  accumulation.
- The new kernels are opt-in behind the existing `--prefill-matmul` flag until the numbers are final.

## 6. Plan of work and decision points

Phase 0 changed the order. The GEMM has little room left, so attention goes first.

**Phase 0 result (2026-12-03, done).** 512 tokens, 7 rounds alternating the variants, `bench_decode` prefill
median (min - max): `reg` 42.3 ms (42.2 - 42.5), `wmma` 25.4 ms (25.3 - 26.0). The 150 large matmuls of 30 layers
at M=512 (`mm_tc` spike, one program, same inputs): `wmma` 9.89 ms (9.66 - 10.70), cuBLAS bf16 8.56 ms
(7.35 - 8.88). So a perfect GEMM saves about 1.3 ms of 25.4 (5%), and the earlier 5.5 ms goal is not reachable.
The spike runs the launches back to back, so its `wmma` time is lower than the 10.9 ms in the Nsight trace in
section 2. Only numbers from the same program are compared.

**Phase 1 result (2026-12-03, done; gate passed).** The tensor core attention (`src/attention_mma.cu`, used with
`--prefill-matmul wmma`) takes 1.39 ms for the 30 layers at 512 tokens in the spike, against 11.38 ms. In the
model, prefill at 512 tokens went from 25.63 to 15.45 ms (median of 7 alternated rounds). Whole-model check against
PyTorch: top-1 493 of 497 positions (492 before), largest logit difference 0.79 (0.79 before). The protocol run of
`compare_llamacpp.py --mini-wmma` against llama.cpp BF16 (median of 7 rounds, tok/s, min - max in brackets):

| Tokens | MiniInfer wmma | llama.cpp BF16 |
|---|---|---|
| 32 | 4255 (4222 - 4290) | 3478 (2616 - 3809) |
| 128 | 15059 (14747 - 15094) | 13343 (12118 - 14194) |
| 512 | 33312 (33139 - 33355) | 22828 (20022 - 25859) |
| 1024 | 33975 (33333 - 34031) | 22906 (20579 - 24902) |

The primary criterion of section 7 (512 tokens) is met: the ranges do not overlap there or at 1024 tokens. At 32
and 128 tokens they did not overlap in this run, but they did in a second, full run with Q8_0 and Q4_K_M added
(`wmma` 14,936 (13,974 - 15,094) against llama.cpp BF16 10,802 (10,144 - 14,230) at 128 tokens; 4,194 (3,951 - 4,284)
against 3,593 (2,491 - 4,053) at 32), so the short lengths are not settled. The second run is the one in the README.
Phase 2 is skipped. Limits of this claim: one laptop GPU, one small model, one llama.cpp build; MiniInfer's wmma mode rounds Q, K, V, softmax
weights and activations to bf16, and I did not check what llama.cpp rounds internally. Raw output is not in the
repository.

| Phase | Work | Done when |
|---|---|---|
| 0 | Reproduce the baseline, measure a cuBLAS bf16 GEMM at the model's shapes | **done**, numbers above |
| 1 | Tensor core causal attention (online softmax, GQA shared K/V as now), tests with a CPU reference | attention at 512 tokens is at most 3 ms, or an honest explanation |
| gate | Re-profile the whole prefill and run the protocol of section 7 | If the primary criterion is met, skip phase 2. If not, phase 2 runs only when the remaining gap is not larger than what a GEMM can still give (about 1.3 ms at 512 tokens) |
| 2 | `mma.sync` GEMM with `ldmatrix` and `cp.async`, tests, tile sweep | summed matmul time at 512 tokens is not above the cuBLAS time of phase 0 by more than 10%, or an honest explanation |
| 3 | Final protocol runs, write-up, one-command reproduction | README and docs updated |

The 3 ms goal for attention is still my guess (an estimate from FLOP counts, see section 2). It is revised after the
first attention measurement. If phase 2 is skipped, the write-up says why, with the phase 0 numbers: a hand-written
GEMM could gain at most about 5%.

## 7. Success criterion (written before any new measurement)

- **Primary:** at 512 tokens the median prefill of the best new mode is **not slower than the median of
  llama.cpp BF16** in the same `compare_llamacpp.py` run.
- **Reported in any case:** 32, 128, 512 and 1024 tokens; the GEMM as a percentage of cuBLAS; the share of each
  part before and after.
- If the primary criterion is not met, the write-up says so and explains the remaining gap with the profile.

## 8. Correctness and measurement

- Each new kernel has a CPU reference (double precision, on the bf16-rounded inputs, as the current WMMA test).
- Tests put NaN after the data (as in the existing matmul tests), cover M that is not a multiple of the tile,
  and include a deliberate bug (mutation check) to confirm that the tests fail.
- Whole-model check: same most-likely token as PyTorch at no fewer positions than today's `wmma` mode (492 of 497
  on the 497-token text), and the largest logit difference not above 0.79. Default mode stays bitwise identical.
- Speed: median of 7 rounds that alternate the variants, min and max shown, GPU clocks noted. llama.cpp itself
  varied by 15% between runs (23.0k to 26.9k tok/s), so a claim needs the ranges, not one pair of medians.

## 9. Risks

- One laptop GPU: clocks and temperature move the results by several percent.
- The attention estimate is based on FLOP counts. Memory traffic or softmax may dominate in practice.
- The cast of fp32 activations may cost enough to hide part of the GEMM gain.
- `mma.sync` code is architecture-specific. It will not be faster on a GPU that was not tuned for.

## 10. Left to the implementer

Tile shapes, stage count, swizzle details, warp layout, and the form of the attention kernel, as long as the
measurements in sections 7 and 8 are done as written.
