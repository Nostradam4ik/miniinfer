// Causal attention on tensor cores, flash style: the T x S score matrix is never stored.
//
// One block = 32 query tokens (two 16-row tiles) and the three query heads that share one KV head. One warp
// owns 16 query rows of one head. Per step the block stages 64 keys and values as bf16 in shared memory
// (every element is loaded once for all three heads) and each warp does:
//   1. S = Q K^T: 8 x 4 mma.m16n8k16. Q sits in registers for the whole kernel. B fragments of K come from
//      shared memory with plain 32-bit loads, because K[key][dim] is already the "column" layout mma wants.
//   2. Scale, causal mask, and the online softmax: the running row maximum m and sum l are updated and the
//      accumulator O is rescaled by exp(m_old - m_new). A row lives in the four lanes of a quad, so the
//      maximum is reduced with two shuffles.
//   3. O += P V: 4 x 8 mma. The accumulator layout of S is exactly the A layout of P, so P goes from
//      registers to registers (rounded to bf16). V[key][dim] is the "row" layout, so ldmatrix.trans loads it.
// At the end O is divided by l and written as fp32.
//
// Row r of the m16n8 accumulator is held by lane / 4 (and r + 8), columns 2 * (lane % 4) and +1 of each
// 8-wide tile. The A fragment of m16n8k16 has the same row/column pattern, in four registers of two bf16.
//
// The softmax works in base 2: scores are multiplied by log2(e) / sqrt(head_dim) once, then exp2f is used.
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "attention_mma.h"
#include "cuda_utils.cuh"
#include "ops.cuh"
#include "wmma.h"

namespace {

constexpr int kHeadDim = 64;
constexpr int kGroup = 3;          // query heads per KV head
constexpr int kRowTiles = 2;       // 16-row query tiles per block
constexpr int kKeyTile = 64;       // keys per step
constexpr int kLd = kHeadDim + 8;  // shared row length in bf16 (144 bytes): ldmatrix and the 32-bit loads are free
                                   // of bank conflicts, and every row start is 16-byte aligned
constexpr int kThreads = kGroup * kRowTiles * 32;

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);  // lo goes to the low half: the lower column
    return *reinterpret_cast<const uint32_t*>(&v);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four 8x8 bf16 matrices, each transposed on load. Lanes 8i..8i+7 give the row addresses of matrix i.
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
#endif

// q: [T x 9*64], k, v: [S x 3*64], out: [T x 9*64], all fp32 and 8-byte aligned. grid = (ceil(T / 32), 3 KV heads).
__global__ void __launch_bounds__(kThreads) attention_mma_kernel(const float* q, const float* k, const float* v,
                                                                 float* out, int T, int pos_offset, float scale_log2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 Ks[kKeyTile * kLd];
    __shared__ __align__(16) __nv_bfloat16 Vs[kKeyTile * kLd];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int kvh = blockIdx.y, num_kv = gridDim.y, num_heads = num_kv * kGroup;
    const int tile = gridDim.x - 1 - blockIdx.x;  // blocks with more keys start first
    const int h = kvh * kGroup + warp % kGroup;
    const int t0 = (tile * kRowTiles + warp / kGroup) * 16;              // first query of this warp
    const int r0 = t0 + g, r1 = t0 + g + 8;                              // the two rows this lane holds
    const int nkeys = pos_offset + min((tile + 1) * kRowTiles * 16, T);  // keys the last query of the block sees
    const int ntiles = (nkeys + kKeyTile - 1) / kKeyTile;
    const size_t kv_stride = static_cast<size_t>(num_kv) * kHeadDim;

    // Q as the A operand of the four k-steps (16 dims each). Rows past T are zeros.
    uint32_t qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = (i & 1) ? r1 : r0;
            const int col = 16 * ks + 2 * tq + (i >> 1) * 8;
            float2 f = make_float2(0.f, 0.f);
            if (row < T)
                f = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(row) * num_heads + h) * kHeadDim + col);
            qa[ks][i] = pack_bf16(f.x, f.y);
        }

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // running maximum and sum of the two rows
    float o[8][4];                                           // 16 x 64 output, eight 16 x 8 tiles
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

    const int qpos0 = pos_offset + r0, qpos1 = pos_offset + r1;  // absolute positions of the two rows
    const int last_qpos = pos_offset + t0 + 15;

    for (int kt = 0; kt < ntiles; ++kt) {
        __syncthreads();  // all warps finished the previous tile
        // Keys past nkeys are staged as zeros, so V never holds NaN or garbage that 0 * x could spread.
        for (int idx = threadIdx.x; idx < kKeyTile * kHeadDim / 4; idx += kThreads) {
            const int r = idx / (kHeadDim / 4), c = idx % (kHeadDim / 4) * 4;
            const int key = kt * kKeyTile + r;
            float4 kf = make_float4(0.f, 0.f, 0.f, 0.f), vf = kf;
            if (key < nkeys) {
                kf = *reinterpret_cast<const float4*>(k + key * kv_stride + static_cast<size_t>(kvh) * kHeadDim + c);
                vf = *reinterpret_cast<const float4*>(v + key * kv_stride + static_cast<size_t>(kvh) * kHeadDim + c);
            }
            *reinterpret_cast<uint2*>(Ks + r * kLd + c) = make_uint2(pack_bf16(kf.x, kf.y), pack_bf16(kf.z, kf.w));
            *reinterpret_cast<uint2*>(Vs + r * kLd + c) = make_uint2(pack_bf16(vf.x, vf.y), pack_bf16(vf.z, vf.w));
        }
        __syncthreads();

        // All keys of this tile come after the last row of this warp: nothing to add. (Uniform per warp.)
        if (kt * kKeyTile > last_qpos) continue;

        float s[8][4];  // scores of 64 keys: eight 16 x 8 tiles
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                // B fragment: key 8 * nt + g, dims 16 * ks + 2 * tq (+1) and (+8, +9).
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(Ks + (8 * nt + g) * kLd + 16 * ks + 2 * tq);
                mma_16816(s[nt], qa[ks], kp[0], kp[4]);
            }

        // Scale, mask, row maximum. s[nt][e]: key 8 * nt + 2 * tq + (e & 1), row r0 for e < 2, r1 otherwise.
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = kt * kKeyTile + 8 * nt + 2 * tq + (e & 1);
                const float val = key > ((e & 2) ? qpos1 : qpos0) ? -INFINITY : s[nt][e] * scale_log2;
                s[nt][e] = val;
                mx[e >> 1] = fmaxf(mx[e >> 1], val);
            }
        float alpha[2], m_used[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float m_new = fmaxf(m[i], mx[i]);
            m_used[i] = m_new == -INFINITY ? 0.f : m_new;  // a row without a visible key yet: exp2(-inf - 0) = 0
            alpha[i] = exp2f(m[i] - m_used[i]);
            m[i] = m_new;
        }
        float row_sum[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = exp2f(s[nt][e] - m_used[e >> 1]);
                s[nt][e] = p;
                row_sum[e >> 1] += p;
            }
#pragma unroll
        for (int i = 0; i < 2; ++i) l[i] = l[i] * alpha[i] + row_sum[i];  // this lane's part; summed at the end
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[nt][e] *= alpha[e >> 1];

        // O += P V, 16 keys per step. P (rounded to bf16 here) is the A operand, V comes through ldmatrix.trans:
        // matrix i of the load is keys 16 * kk + 8 * (i & 1) .., dims 16 * dp + 8 * (i >> 1) ..
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t pa[4] = {pack_bf16(s[2 * kk][0], s[2 * kk][1]), pack_bf16(s[2 * kk][2], s[2 * kk][3]),
                                    pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t vb[4];
                const int key = 16 * kk + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4_trans(vb, Vs + key * kLd + 16 * dp + (lane >> 4) * 8);
                mma_16816(o[2 * dp], pa, vb[0], vb[1]);
                mma_16816(o[2 * dp + 1], pa, vb[2], vb[3]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {  // every lane of a quad holds a part of the row sum
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
    const float inv0 = 1.f / l[0], inv1 = 1.f / l[1];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = 8 * nt + 2 * tq;
        if (r0 < T)
            *reinterpret_cast<float2*>(out + (static_cast<size_t>(r0) * num_heads + h) * kHeadDim + d) =
                make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
        if (r1 < T)
            *reinterpret_cast<float2*>(out + (static_cast<size_t>(r1) * num_heads + h) * kHeadDim + d) =
                make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
    }
#else
    // Code built for an older target can still be compiled by the driver for a newer GPU, which passes
    // wmma_supported_by_device(). The launch must then fail instead of leaving the output unwritten.
    __trap();
#endif
}

}  // namespace

bool attention_mma_supported(int T, int num_heads, int num_kv_heads, int head_dim, bool device_pos) {
    return T > kGemvMaxRows && !device_pos && head_dim == kHeadDim && num_kv_heads > 0 &&
           num_heads == kGroup * num_kv_heads && wmma_supported_by_device();
}

Tensor attention_mma(const Tensor& q, const Tensor& k, const Tensor& v, int num_heads, int num_kv_heads, int head_dim,
                     int pos_offset) {
    if (pos_offset < 0) throw std::invalid_argument("attention_mma: negative pos_offset");
    if (q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2)
        throw std::invalid_argument("attention_mma: q, k, v must be 2D");
    if (num_heads <= 0 || num_kv_heads <= 0 || q.dim(1) != num_heads * head_dim ||
        k.dim(1) != num_kv_heads * head_dim || v.dim(1) != num_kv_heads * head_dim || k.dim(0) != v.dim(0))
        throw std::invalid_argument("attention_mma: shape mismatch");
    const int T = q.dim(0), S = k.dim(0);
    if (!attention_mma_supported(T, num_heads, num_kv_heads, head_dim, false))
        throw std::invalid_argument("attention_mma: needs more than " + std::to_string(kGemvMaxRows) +
                                    " queries, head_dim 64, 3 query heads per KV head and bf16 tensor cores");
    if (S < pos_offset + T) throw std::invalid_argument("attention_mma: need S >= pos_offset + T");
    Tensor out = Tensor::uninitialized({T, num_heads * head_dim});
    launch_attention_mma(q.data(), k.data(), v.data(), out.data(), T, num_kv_heads, pos_offset);
    return out;
}

void launch_attention_mma(const float* q, const float* k, const float* v, float* out, int T, int num_kv_heads,
                          int pos_offset) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt(static_cast<float>(kHeadDim));
    attention_mma_kernel<<<dim3((T + 16 * kRowTiles - 1) / (16 * kRowTiles), num_kv_heads), kThreads, 0,
                           exec_stream()>>>(q, k, v, out, T, pos_offset, scale_log2);
    CUDA_CHECK(cudaGetLastError());
}
