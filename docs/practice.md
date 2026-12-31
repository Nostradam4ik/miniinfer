# Practice: learn GPU kernels with this repository

For people who know some C++ and want to learn how GPU kernels are written, tested and measured. There are three
parts: a reading path, bugs to plant and find, and a mock interview. Answers are hidden; try first, then open them.

This is an independent project, not affiliated with NVIDIA. The interview questions were written for this
repository. They are not leaked or official questions, and answering them does not predict the result of a real
interview.

**What you need.** Parts 1 and 3 need only the source code. Part 2 needs an NVIDIA GPU; the `attention_mma` exercises
need compute capability 8.0 or newer. Build as described in the [README](../README.md#build). The model download is
not needed for the tests used here.

## Part 1. Reading path

Read in this order. After each file, answer the question without looking.

| # | File | Question |
|---|---|---|
| 1 | [gpu_alloc.cuh](../src/gpu_alloc.cuh) | Why is a pool faster than `cudaMalloc` and `cudaFree` for every tensor? |
| 2 | [gemv.cu](../src/gemv.cu) | Which thread reads which weights, and who adds the partial sums? |
| 3 | [ops_fused.cu](../src/ops_fused.cu) | What is saved when two operations share one launch? |
| 4 | [graph.cuh](../src/graph.cuh) | How can one recorded graph serve every token position? |
| 5 | [wmma.cu](../src/wmma.cu) | What is one fragment, and which part of the result does a warp produce? |
| 6 | [attention_mma.cu](../src/attention_mma.cu) | Why is the T x S score matrix never stored? |

**Warm-up on paper.** `attention_mma_kernel` is launched for T = 70 tokens and 3 KV heads. A block handles 32 query
tokens of one KV head with 6 warps. How many blocks are there? Which query head and which rows does warp 5 of the
block with `tile = 1`, `kvh = 1` compute? Which two rows does its lane 13 hold?

<details><summary>Answer</summary>

`ceil(70 / 32) * 3 = 9` blocks. Head `1 * 3 + 5 % 3 = 5`, first row `(1 * 2 + 5 / 3) * 16 = 48`, so rows 48 to 63.
Lane 13 has `g = 13 / 4 = 3`, so it holds rows `48 + 3 = 51` and `51 + 8 = 59`.

</details>

## Part 2. Break it

For each exercise: **predict** what goes wrong and which kind of test notices, make the change, rebuild, run the
tests, and explain the result. Undo it with `git restore src/` before the next one.

```
build\tests.exe attention_mma      # exercises 1 to 6
build\tests.exe gemv               # exercise 7
```

The results below were seen on an RTX 4060 Laptop. Exercises 4, 5 and 7 create race conditions, so another GPU or
another run may show different failures, or none. That is part of the lesson.

**1. An off-by-one in the mask.** In `attention_mma.cu` change `key > ((e & 2) ? qpos1 : qpos0)` to `key >= ...`.

<details><summary>What happens</summary>

A token no longer sees itself. The first token then sees nothing, its sum `l` is 0, and dividing by it gives NaN. The
CPU comparison fails, and so do three other tests. The causality test still passes: it checks that no token sees the
future, and none does.

</details>

**2. A forgotten rescale.** Change `o[nt][e] *= alpha[e >> 1];` to `o[nt][e] *= 1.f;`.

<details><summary>What happens</summary>

The accumulator and the sum `l` are now relative to different maxima. Inputs with one key tile (64 keys) are still
right, because there is nothing to rescale. The CPU comparison fails because it includes longer inputs. A test
with only short inputs would have missed this.

</details>

**3. No maximum.** Change `const float m_new = fmaxf(m[i], mx[i]);` to `const float m_new = 0.f;`.

<details><summary>What happens</summary>

Seven of eight tests pass. For moderate scores the result is mathematically the same. Only
`attention_mma_is_numerically_stable_for_large_scores` fails, because `exp2f` overflows. Rare failures need their own
test.

</details>

**4. No barrier after loading.** Delete the second `__syncthreads();` in the key loop, the one after K and V are staged.

<details><summary>What happens</summary>

Warps read shared memory before the others have filled it. Five tests failed here.

</details>

**5. No barrier before loading.** Delete the first `__syncthreads();` in the key loop instead.

<details><summary>What happens</summary>

A fast warp overwrites the keys of a tile while a slow warp still reads them. Four tests failed here.

</details>

**6. Reading past the keys.** Change `if (key < nkeys)` to `if (key >= 0)`.

<details><summary>What happens</summary>

The kernel loads cache rows that hold no valid keys. Their weight is 0, but `0 * NaN` is NaN. Two tests failed here.
Without NaN after the data this bug could stay hidden, since unused memory is often zero.

</details>

**7. No barrier in the GEMV.** In `gemv.cu`, `gemv_kernel`, delete the `__syncthreads();` after the partial sums are
written to `part`.

<details><summary>What happens</summary>

The first threads add up partial sums that are not all written yet. Three tests failed here.

</details>

## Part 3. Mock interview (about 60 minutes)

One person asks, the other answers aloud without opening the code. Ask "how do you know?" after every number.

For each answer give 0 (no idea), 1 (right idea), 2 (right, with the reason) or 3 (also names a limit or a
trade-off). Repeat the questions with 0 or 1 a few days later.

### Warm-up: the project (10 minutes)

**Q1. Describe the project in two minutes. What was the bottleneck and how did you find it?**

<details><summary>A good answer covers</summary>

What it does, one bottleneck, the measurement that showed it, the change, the numbers before and after, and what is
still slow. For example: a matmul for one token took 44 us whatever its size, so the kernel shape was the
problem; a separate GEMV took the M=1 matmuls from 9.0 to 2.3 ms per token.

</details>

**Q2. Is it faster than llama.cpp?**

<details><summary>A good answer covers</summary>

"It depends", with the conditions. On one laptop GPU and one small model, the tensor core prefill is 1.45x
llama.cpp BF16 at 512 tokens, with bf16 rounding. The default prefill is slower. For decoding the ranges overlap in the
latest run, so it shows no difference.

</details>

### GPU basics (15 minutes)

**Q3. Compare registers, shared memory and global memory. Where do Q, K and V live in the attention kernel, and why?**

<details><summary>A good answer covers</summary>

Registers are private to a thread and fastest. Shared memory is on the chip and visible to the block. Global memory is
large and slow. Each warp needs its own Q for the whole kernel, so Q stays in registers. K and V are used by all six
warps, so the block loads them once into shared memory, 64 keys at a time.

</details>

**Q4. A warp reads 8 rows of shared memory, 4 consecutive 32-bit words from each. Rows are 128 bytes long. What is
wrong, and why does the code use 144 bytes?**

<details><summary>A good answer covers</summary>

Shared memory has 32 banks, each 4 bytes wide, so 128 bytes later you are in the same bank again. With 128-byte rows
the 32 lanes hit only 4 banks: an 8-way conflict. With 144 bytes (36 words) row `g` starts at bank `4 * g`, so the lanes
use banks `4 * g + (0..3)`: all 32 are different.

</details>

**Q5. When do you need `__syncthreads()`? Give an example that needs two in one loop.**

<details><summary>A good answer covers</summary>

When threads of a block exchange data through shared memory. In a loop that reuses a buffer, one barrier
stops reads before the writes are finished, the other stops new writes before the reads are finished. See exercises
4 and 5.

</details>

**Q6. Decoding one token uses all the weights once. What limits the speed? Estimate the best possible time.**

<details><summary>A good answer covers</summary>

Memory bandwidth. About 540 MB of fp32 weights at 256 GB/s is about 2.1 ms; bf16 halves it. Faster arithmetic does not
help. Smaller weights do. A larger batch also helps the total throughput, since one read of the weights serves
several requests.

</details>

### Coding (15 minutes)

**Q7. Write a CUDA kernel for C = A x B. Start simple, then use shared memory.**

<details><summary>A good answer covers</summary>

First one thread per output element with a loop over K. Then tiles: load a tile of A and of B into shared memory,
barrier, multiply, barrier, next tile. Handle sizes that are not a multiple of the tile. Say how you would test it.
Compare with the matmul kernels in [ops.cu](../src/ops.cu).

</details>

**Q8. Write a C++ class that owns a GPU buffer.**

<details><summary>A good answer covers</summary>

Allocation in the constructor, release in the destructor, copying deleted, move operations that leave the source empty,
and correct self-move. Compare with [tensor.cuh](../src/tensor.cuh).

</details>

### Going deeper (15 minutes)

**Q9. Compute a softmax over keys that arrive in batches, without storing the scores.**

<details><summary>A good answer covers</summary>

Keep the maximum `m`, the sum `l` and the weighted sum `o`. When a batch raises the maximum, multiply `l` and `o` by
`exp(m_old - m_new)`, then add the batch. Divide `o` by `l` once at the end. Subtracting the maximum prevents
overflow and does not change the ratios.

</details>

**Q10. A 512-token prefill takes 25.4 ms. All large matmuls together take 9.9 ms, and cuBLAS needs 8.6 ms for them.
Attention takes 11.3 ms. What do you optimize?**

<details><summary>A good answer covers</summary>

Attention. If cuBLAS is close to the limit, a better matmul saves about 1.3 ms, or 5%. Attention is the larger part, and
its operation count suggests that far less time is possible. Here a tensor core attention brought the prefill to
15.45 ms. A careful answer adds that the numbers come from different measurements.

</details>

**Q11. Why does a CUDA Graph help here, and what can go wrong when recording one?**

<details><summary>A good answer covers</summary>

A token needs about 180 short kernels, and launching each costs about as much as its work. The graph launches them with
one call. Addresses and arguments are fixed when it is recorded, so token and position are read from device memory, and
temporary buffers must stay valid (here they come from an arena). Host synchronization is not allowed while recording,
and a launch on another stream is left out.

</details>

**Q12. Your optimized kernel gives slightly different numbers. Is that a bug?**

<details><summary>A good answer covers</summary>

Find out where the difference comes from. Compare with a CPU reference in double precision that uses inputs rounded in
the same way: what remains is the kernel's own error. Then measure the effect on the model. Here the same most likely
token was kept at 493 of 497 positions, on one text only.

</details>

### Open question (5 minutes)

**Q13. The engine must now serve 32 users at once. What changes?**

<details><summary>Points to discuss</summary>

There is no single right answer, and this project does not do it. Memory for 32 KV caches, requests of different
lengths, joining and leaving a running batch, latency against throughput, when prefill should interrupt decoding, and at
which batch size the limit moves from memory bandwidth to arithmetic.

</details>

## Found a mistake?

Open an issue. If you ran part 2 on another GPU and saw different failures, that is worth reporting too.
