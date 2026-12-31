# MiniInfer

[![CI](https://github.com/Nostradam4ik/miniinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/Nostradam4ik/miniinfer/actions/workflows/ci.yml)
(CI has no GPU: it checks formatting, builds and runs the CPU-only tests. GPU correctness is verified locally.)

An LLM inference engine written from scratch in C++/CUDA: hand-written kernels, no cuDNN, no PyTorch at
runtime. It runs [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (Llama architecture, GQA,
tied embeddings, 30 layers, 9 query / 3 KV heads) end to end on the GPU. It is a learning project: the goal
was to understand where the time goes in LLM decoding.

**Result:** decode speed went from **59 tokens/s (fp32, no CUDA Graph) to 455 tokens/s (bf16 weights + CUDA
Graph)**, that is 17.0 to 2.2 ms/token (7.7x), on an NVIDIA GeForce RTX 4060 Laptop (Ada, sm_89, 8 GB,
~256 GB/s), measured by `bench_decode.exe` (median of 64 steps). In the default mode, logits on a short
reference prompt are within 1.05e-5 of PyTorch (relative to the largest logit), and greedy generation matches
it token for token on two test prompts, 20 tokens each ([more checks](#how-correctness-is-established)). An
opt-in [tensor core prefill](docs/tensor-core-prefill.md) is faster and less exact.

![One run of chat.py: after a shortened startup wait, 120 tokens of a story appear in under a second](docs/img/demo.gif)

One run of `chat.py` with greedy decoding (the default), generated text unedited. This is not a screen capture:
[tools/record_demo.py](tools/record_demo.py) recorded when each piece of output arrived and redraws it. **The
startup wait of `chat.py` and `generate.exe`, 6.8 s in this run, is shortened to 1 s.** From the first generated
text on, the timing is as recorded; only the last frame is held longer. The speed line at the end does not include
the startup. This is a base model: it continues text, it does not answer questions.

## How it works

```mermaid
flowchart TD
    T[Token ids] --> E[Embedding] --> N1
    subgraph L["Decoder layer, 30 times"]
        N1[RMSNorm + Q, K, V] --> R[RoPE on Q and K]
        R --> C[(KV cache: K, V)]
        C --> A[Causal attention, GQA]
        A --> O["Output projection + residual"]
        O --> N2["RMSNorm + gate, up, SiLU"]
        N2 --> D["Down projection + residual"]
    end
    D --> H[RMSNorm + lm_head] --> G[Logits] --> S[Sampler: greedy, temperature, top-p]
```

- **Memory:** a small `Tensor` type, a pooled GPU allocator and an arena for CUDA Graph buffers.
- **Matmul:** naive, shared-memory tiled and 4x4 register-tiled kernels (benchmarked against cuBLAS), a
  bandwidth-oriented GEMV for decoding (M <= 4) and an opt-in WMMA kernel on tensor cores for prefill.
- **Attention:** a scalar kernel with the scores in shared memory (decoding and the default prefill) and an opt-in
  flash-style kernel on tensor cores (`mma.sync`, online softmax) for prefill.
- **Transformer ops:** RMSNorm, RoPE, attention with a KV cache, SiLU-gated MLP, embedding, and fused versions
  of them for decoding.
- **Weights:** fp16 or bf16 storage with fp32 accumulation.
- **CUDA Graph:** the decode step is captured once and replayed with one launch. Token and position live in
  device memory, so one graph serves every position.

## From 17.0 to 2.2 ms per token

![Decode time per token after each step](docs/img/decode-speedup.svg)

Measured with `bench_decode.exe` (median of 64 steps, including the logits copy to the host). The
memory-bandwidth floor for fp32 weights is ~540 MB per token at ~256 GB/s = ~2.1 ms
(~1.05 ms for bf16, which is half the size).

| Step | ms/token | tok/s | What changed |
|---|---|---|---|
| Baseline | 17.0 | 59 | `cudaMalloc`/`cudaFree` for each of 455 ops per token |
| + memory pool, no needless zeroing | 12.0 | 84 | 0 `cudaMalloc` per token; the implicit sync from `cudaFree` is gone |
| + GEMV kernel for M <= 4 | 5.7 | 174 | M=1 matmul: 9.0 to 2.3 ms per token (`bench_ops.exe`) |
| + kernel fusion | 3.6 | 278 | 455 to 184 launches per token |
| + fp16 weights | 2.9 | 347 | weights 651 to 326 MB |
| + bf16 weights | 2.7 | 373 | same size, but lossless because the checkpoint is stored in bf16 (fp16 flushes 24 of 163M weights to zero) |
| + CUDA Graph (bf16) | **2.2** | **455** | one launch per step; same results as without the graph |

Total: 7.7x. Run-to-run spread is about +-0.2 ms (laptop GPU clocks vary with temperature).

I profiled before optimizing. What was measured, what it showed, and what followed:

1. **One small matmul was slow.** `bench_ops.exe` showed a 64x64-tile matmul taking 44 us at M=1 regardless of
   size, even for a raw launch with no allocation. So the cause was the kernel shape (tiles built for large M),
   not memory or launches. Fix: a separate GEMV kernel.
2. **Most ops cost little more than a launch.** `bench_layer_ops.exe` showed QKV, RoPE, attention and o_proj at
   9-12 us against ~7.5 us for an empty launch. Fix: kernel fusion, then CUDA Graphs.
3. **After the graph, launches are no longer the bottleneck.** `bench_layer_ops.exe --graph` (bf16) showed
   ~2.05 ms of pure graph time: ~1.1 ms of weight streaming from DRAM plus ~0.9 ms of accumulated latency from
   ~180 small kernels. `lm_head` already runs at ~243 GB/s, close to the memory limit.
4. **A negative result:** GEMV vector width (1, 2 or 4 columns per thread) made no measurable difference, even
   inside the graph.

**Prefill** was optimized next. Nsight Systems traces led to two changes: loading `float4` in the attention
dot product, then four elements at a time in the tiled matmul. At 512 tokens the two together took prefill from
107.5 to 55.0 ms (`bench_decode.exe --dtype bf16`, median of 7 alternated rounds). The matmul change was 22-24%
faster in a standalone harness but gained much less inside the model; the cause is not known.
[Details](docs/benchmarks.md#prefill).

A later trace showed attention as the largest cost of a 512-token `wmma` prefill. Three query heads share each
KV head, so one block now serves all three and loads K and V once. In a separate before/after run
(`bench_decode.exe --dtype bf16`, median of 7 alternated rounds) a 512-token prefill went from 55.53 to 42.40 ms
in the default mode and from 37.97 to 25.42 ms with `wmma`, with bitwise identical logits (checked in the
default mode). At 32 tokens and below there was no difference beyond the spread.
[Details](docs/benchmarks.md#shared-k-and-v-loads-in-attention).

After that, attention was still 11.3 of 25.4 ms in a Nsight Systems trace of a 512-token `wmma` prefill, while the
matmuls had little room left: 150 large matmuls took 9.89 ms with the WMMA kernel and 8.56 ms with cuBLAS bf16
(one program, same inputs). So the next step was a flash-style attention kernel on tensor cores, used together
with `wmma`. In a before/after run (`bench_decode.exe --dtype bf16`, median of 7 alternated rounds) a 512-token
prefill in `wmma` mode went from 25.63 to 15.45 ms, and 1024 tokens from 69.25 to 30.12 ms. At 32 tokens nothing
changed, and the default mode is untouched (its timings stayed the same).
[Details](docs/benchmarks.md#tensor-core-attention).

## How correctness is established

- Every kernel has a CPU reference implementation.
- Activations are compared with PyTorch layer by layer, then logits and greedy generation end to end.
- The matmul tests put NaN padding after the data, because out-of-bounds reads normally hit zeroed memory and
  go unnoticed. NaN-filled pool blocks catch outputs that a kernel does not write. The difference helper treats
  NaN as a failure (`std::fmax` silently ignores NaN).
- CUDA Graph against the eager path in fp32, fp16 and bf16: the test requires bitwise identical K/V caches and
  logits within 1e-6 relative difference.
- Bugs were injected on purpose (mutation checks) to confirm that the tests actually fail.
- There are 178 tests, including comparisons against PyTorch.

The opt-in `--prefill-matmul wmma` mode is not expected to match: it rounds the matmul activations to bf16, and
its attention rounds Q, K, V and the softmax weights to bf16. Compared with PyTorch (fp32) on one 497-token
text, it kept the same most likely next token at 493 of 497 positions (the default: 497 of 497). The largest
logit difference at 17 sampled positions was 0.79. For this comparison `lm_head` also ran on tensor cores; in
generation it does not. The mode saved 31% of prefill time at 32 tokens, 40% at 128, 64% at 512 and 70% at 1024
(`bench_decode.exe --dtype bf16`, median of 7 alternated rounds). One text and three short prompts do not show
that output stays the same on other input.
[Speed and accuracy tables](docs/tensor-core-prefill.md).

## Comparison with llama.cpp

Same model, same GPU, llama.cpp build `b12728`, measured on 2026-12-03 at commit `bcc0cf1`. Median of 7 rounds
in tok/s, min to max in parentheses.

| Engine | Decode | Prefill, 128 tokens | Prefill, 512 tokens |
|---|---|---|---|
| MiniInfer bf16 (CUDA Graph for decode) | 398 (372-448) | 8,725 (8,625-8,989) | 12,073 (11,877-12,107) |
| MiniInfer bf16, no graph | 346 (318-365) | | |
| MiniInfer bf16, `wmma` prefill (matmul and attention on tensor cores, bf16 rounding) | | 14,936 (13,974-15,094) | 33,225 (32,737-33,442) |
| llama.cpp BF16 | 369 (348-373) | 10,802 (10,144-14,230) | 22,857 (20,978-23,514) |
| llama.cpp Q8_0 | 440 (422-478) | 11,512 (6,374-11,914) | 23,910 (19,794-24,783) |
| llama.cpp Q4_K_M | 460 (431-474) | 10,183 (9,023-10,521) | 22,439 (14,445-23,425) |

- **Prefill depends on the mode.** The default mode is slower than llama.cpp BF16: at 512 tokens llama.cpp is 1.9x
  faster, at 128 tokens 1.2x (the ranges do not overlap). The `wmma` mode is faster: at 512 tokens its median is
  1.45x that of llama.cpp BF16 (1.47x at 1024 tokens), and the ranges do not overlap. At 128 tokens the median is
  1.38x higher but the ranges overlap (13,974 against up to 14,230), so that run does not separate them; the same
  holds at 32 tokens. `wmma` is not the same computation as the default: it rounds to bf16 (see
  [tensor-core-prefill.md](docs/tensor-core-prefill.md)), and how llama.cpp rounds was not checked.
- **Decode:** the median of MiniInfer with the graph is 1.08x that of llama.cpp BF16 here, but the ranges overlap
  (372-448 against 348-373), so this run does not show a difference (the run of 2026-11-27 gave 446 against 387).
  The medians of llama.cpp Q8_0 (440) and Q4_K_M (460) are higher than MiniInfer's. In any case this would **not**
  show that it is the better engine: it is hard-wired for one architecture and replays one CUDA Graph. Without
  the graph it is slower than llama.cpp BF16 (346 against 369).
- **Settings differ:** llama.cpp ran with its defaults, which store the KV cache in fp16 (MiniInfer uses fp32)
  and keep the token embedding lookup on the CPU.
- **Why 398 here and 455 above:** these are separate runs measured differently. 455 comes from the median step
  of a 64-step `bench_decode.exe` run. 398 is the median over 7 rounds, alternated with the other
  configurations, of the mean time per token of a 128-step run; earlier runs of the same script gave 446 and 437.
  How much of the gap each difference explains was not measured.
- One laptop GPU, Windows, one tiny model. Do not extrapolate to larger models or batched serving.

[Method, all caveats and how to reproduce](docs/benchmarks.md#comparison-with-llamacpp).

## What's next

None of these has been tried yet.

- **Prefill in the default mode.** It does not use tensor cores and stays well behind llama.cpp (see the table).
  The `wmma` mode closes the gap at the price of bf16 rounding. A hand-written `mma.sync` GEMM has little room:
  cuBLAS bf16 took 13% less time than the WMMA kernel on the model's matmuls. Short prompts gain least from
  `wmma` (31% at 32 tokens); the reason was not investigated.
- **Decode.** Device-side argmax for greedy decoding (skips the 196 KB logits copy every step, est.
  0.1-0.3 ms), bigger fusions to cut the ~0.9 ms of small-kernel latency, and int8/int4 weights (the quantized
  llama.cpp results suggest a modest gain on a model this small).

## Limitations

- Single model family (Llama-style, small), single GPU, batch size 1 in the optimized decode path.
- Attention keeps scores in shared memory, so the context is limited to 12,256 tokens.
- Tokenization is done in Python, not in C++.
- Tuned and measured on one GPU only.

## Build

Requirements: an NVIDIA GPU, a CUDA Toolkit (developed with 13.5), CMake 3.24+, Ninja and a C++17 compiler
(on Windows: Visual Studio 2022 or its Build Tools). On Windows, from any terminal, with `CUDA_PATH` pointing
to the toolkit, run `build.bat`. With the compiler and `nvcc` already on `PATH`:

```
cmake --preset release
cmake --build --preset release
```

The default target is compute capability 8.9. For another GPU add `-DCMAKE_CUDA_ARCHITECTURES=<cc>` (or
`native`) to the configure step or to `build.bat`. The GPU results here were measured on Windows only.

## Run

Set up the model and the PyTorch reference once (downloads SmolLM2-135M, writes `model/` and `reference/`):

```
py -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install transformers safetensors numpy huggingface_hub
.venv\Scripts\python.exe tools\export_reference.py
```

Generate text (bf16 weights and CUDA Graph are on by default in `chat.py`):

```
.venv\Scripts\python.exe tools\chat.py "Once upon a time" --max 60
.venv\Scripts\python.exe tools\chat.py "The best way to learn programming is" --max 60 --temp 0.8 --top-p 0.95 --seed 3
```

Tokenization happens in Python; `chat.py` passes token ids to `build\generate.exe` (`generate.exe --help`,
flags `--dtype f32|f16|bf16`, `--graph`). Benchmarks: `bench_decode.exe [--dtype bf16] [--graph]`,
`bench_ops.exe`, `bench_layer_ops.exe [--graph]`, `matmul.exe <N>`
([matmul results](docs/benchmarks.md#matmul-benchmark-fp32-gflops)).

## Tests

```
build\tests.exe            # all tests
build\tests.exe matmul     # only tests with "matmul" in the name
```

The `ref_*` tests need `model/` and `reference/` from the step above. Without them they print a "skipped"
message and still pass, so check that the message is absent.

## Development

[CONTRIBUTING.md](CONTRIBUTING.md) describes the checks and C++/CUDA conventions; [AGENTS.md](AGENTS.md) gives
the same project knowledge to coding agents ([CLAUDE.md](CLAUDE.md) points to it). `pre-commit` runs
clang-format and ruff. Parts of this project were developed with AI assistance (Claude Code); see the commit
trailers.

## Learn from this project

[docs/practice.md](docs/practice.md) has a reading path through the kernels, seven bugs to plant and find with the
tests, and a mock GPU programming interview with answers.

## Project layout

```
src/        kernels and engine (ops.cu, gemv.cu, ops_fused.cu, wmma.cu, attention_mma.cu, lowp.cu, model.cuh, graph.cuh, ...)
            bench_*.cu, generate_cli.cu, matmul.cu: executables
tests/      test framework and tests
tools/      export_reference.py (model + PyTorch reference), chat.py (tokenization + CLI wrapper),
            compare_llamacpp.py (benchmark against llama.cpp), record_demo.py (the GIF above, needs ffmpeg)
docs/       benchmark details, tensor core prefill, practice guide, design documents
```

## License

MIT, see [LICENSE](LICENSE).
