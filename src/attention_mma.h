#pragma once
// Causal GQA attention for prefill on tensor cores (mma.sync, bf16 inputs, fp32 accumulation, online softmax).
// Q, K, V and the softmax weights are rounded to bf16 inside the kernel, so the result differs from attention()
// (about 1e-3 relative error). It is used together with MatmulKind::Wmma, which rounds activations to bf16 too.
#include "tensor.cuh"

// True if attention_mma() can run this case: a prefill (more than kGemvMaxRows queries) with a host-known
// position, head_dim 64, three query heads per KV head, and a GPU with bf16 tensor cores.
bool attention_mma_supported(int T, int num_heads, int num_kv_heads, int head_dim, bool device_pos);

// Same arguments and meaning as attention() without the device position. There is no limit on the number of
// keys: the scores are never stored. Throws std::invalid_argument for a case attention_mma_supported() rejects.
Tensor attention_mma(const Tensor& q, const Tensor& k, const Tensor& v, int num_heads, int num_kv_heads, int head_dim,
                     int pos_offset = 0);

// Raw launch on exec_stream() for 3 * num_kv_heads query heads of size 64: q [T x ..], k, v [>= pos_offset + T rows],
// out [T x ..], fp32, 8-byte aligned. No checks: use attention_mma() unless the output must be a given buffer.
void launch_attention_mma(const float* q, const float* k, const float* v, float* out, int T, int num_kv_heads,
                          int pos_offset);
