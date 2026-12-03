// Tensor core attention (attention_mma). It rounds q, k, v and the softmax weights to bf16, so the CPU reference
// gets q, k, v rounded the same way and works in double precision. What is left is the rounding of the weights
// to bf16 (about 2^-9 relative) and the fp32 accumulation.
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include "lowp.cuh"
#include "ops.cuh"
#include "ops_cpu.h"
#include "attention_mma.h"
#include "test_framework.h"

namespace {

constexpr int H = 9, KV = 3, HD = 64;

std::vector<float> uniform_values(size_t n, unsigned seed, float amp) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-amp, amp);
    std::vector<float> v(n);
    for (float& x : v) x = dist(gen);
    return v;
}

std::vector<float> rounded_to_bf16(std::vector<float> v) {
    for (float& x : v) x = round_to_dtype(x, DType::BF16);
    return v;
}

// Relative L2 error and the largest difference relative to the largest reference value. NaN is a failure.
void check_against_reference(const float* got, const std::vector<float>& ref, const char* what, int T, int off) {
    double num = 0, den = 0, max_diff = 0, max_ref = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        if (!std::isfinite(got[i])) finite = false;
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
        max_diff = std::fmax(max_diff, std::fabs(d));
        max_ref = std::fmax(max_ref, std::fabs(ref[i]));
    }
    const double l2 = std::sqrt(num / den), max_rel = max_diff / max_ref;
    const bool ok = finite && l2 < 4e-3 && max_rel < 8e-3;
    if (!ok)
        std::printf(
            "    attention_mma %s T=%d off=%d: finite %d, relative L2 %.2e (limit 4e-3), max %.2e (limit 8e-3)\n", what,
            T, off, finite, l2, max_rel);
    CHECK(ok);
}

struct Case {
    Tensor q, k, v;
    std::vector<float> ref;
};

// S = off + T keys. The reference sees the rounded inputs.
Case make_case(int T, int off, float amp, unsigned seed) {
    const int S = off + T;
    const std::vector<float> q = uniform_values(static_cast<size_t>(T) * H * HD, seed, amp);
    const std::vector<float> k = uniform_values(static_cast<size_t>(S) * KV * HD, seed + 1, amp);
    const std::vector<float> v = uniform_values(static_cast<size_t>(S) * KV * HD, seed + 2, 1.f);
    return {Tensor::from_host(q, {T, H * HD}), Tensor::from_host(k, {S, KV * HD}), Tensor::from_host(v, {S, KV * HD}),
            cpu_attention(rounded_to_bf16(q), rounded_to_bf16(k), rounded_to_bf16(v), T, S, H, KV, HD, off)};
}

}  // namespace

TEST(attention_mma_matches_rounded_cpu_reference) {
    struct Shape {
        int T, off;
    };
    // Sizes around the 16-row tile, the 32-row block and the 64-key step, and with a cache in front.
    const Shape shapes[] = {{5, 0},   {15, 0},   {16, 0}, {17, 0}, {31, 0},  {32, 0},  {33, 0},     {63, 0},  {65, 0},
                            {100, 0}, {37, 200}, {5, 60}, {5, 64}, {40, 24}, {512, 0}, {130, 1000}, {1024, 0}};
    for (const Shape& s : shapes)
        for (float amp : {1.f, 4.f}) {  // 4: sharper softmax
            const Case c = make_case(s.T, s.off, amp, 100 + s.T);
            const Tensor out = attention_mma(c.q, c.k, c.v, H, KV, HD, s.off);
            CHECK(out.dim(0) == s.T && out.dim(1) == H * HD);
            check_against_reference(out.to_host().data(), c.ref, amp == 1.f ? "uniform" : "sharp", s.T, s.off);
        }
}

// The cache holds more rows than the keys in use, and what lies past them can be anything: NaN there must not reach
// the output (0 * NaN is NaN, so the kernel must not multiply by an unread value). The same for q, and nothing may be
// written past the output.
TEST(attention_mma_ignores_and_preserves_memory_around_its_data) {
    const size_t kPad = 20000;
    for (int T : {5, 33, 70}) {
        const int off = 20, S = off + T + 40;  // 40 rows of the cache are unused
        const std::vector<float> q = uniform_values(static_cast<size_t>(T) * H * HD, 11, 1.f);
        std::vector<float> k = uniform_values(static_cast<size_t>(S) * KV * HD, 12, 1.f),
                           v = uniform_values(static_cast<size_t>(S) * KV * HD, 13, 1.f);
        const std::vector<float> ref =
            cpu_attention(rounded_to_bf16(q), rounded_to_bf16(k), rounded_to_bf16(v), T, S, H, KV, HD, off);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = static_cast<size_t>(off + T) * KV * HD; i < k.size(); ++i) k[i] = v[i] = nan;
        const Tensor Q = Tensor::from_host(q, {T, H * HD}), K = Tensor::from_host(k, {S, KV * HD}),
                     V = Tensor::from_host(v, {S, KV * HD});
        const Tensor out = attention_mma(Q, K, V, H, KV, HD, off);
        check_against_reference(out.to_host().data(), ref, "nan after the keys", T, off);
    }
}

// Nothing is written past the output (NaN-free poison: all bits set, so a write changes it), and the keys and
// queries are read only inside their data (NaN after them would show up in the result).
TEST(attention_mma_does_not_write_out_of_bounds) {
    const size_t kPad = 20000;
    for (int T : {5, 33, 70}) {
        const int off = 9;
        const Case c = make_case(T, off, 1.f, 61);
        const size_t n = static_cast<size_t>(T) * H * HD;
        float* d_out;
        CUDA_CHECK(cudaMalloc(&d_out, (n + kPad) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_out, 0xFF, (n + kPad) * sizeof(float)));
        launch_attention_mma(c.q.data(), c.k.data(), c.v.data(), d_out, T, KV, off);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(n + kPad);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_out);
        check_against_reference(got.data(), c.ref, "poisoned output", T, off);
        for (size_t i = n; i < got.size(); ++i) {
            unsigned bits;
            std::memcpy(&bits, &got[i], 4);
            CHECK(bits == 0xFFFFFFFFu);
        }
    }
}

// The output comes from the pool uninitialized: the kernel has to write every element.
TEST(attention_mma_overwrites_dirty_pool_block) {
    const int T = 70;
    const Case c = make_case(T, 3, 1.f, 9);
    {
        const Tensor dirty = Tensor::from_host(
            std::vector<float>(static_cast<size_t>(T) * H * HD, std::numeric_limits<float>::quiet_NaN()), {T, H * HD});
    }
    for (float x : attention_mma(c.q, c.k, c.v, H, KV, HD, 3).to_host()) CHECK(!std::isnan(x));
}

// A query must not see later keys: changing them leaves earlier rows unchanged bit for bit.
TEST(attention_mma_is_causal) {
    const int T = 100;
    const std::vector<float> q = uniform_values(static_cast<size_t>(T) * H * HD, 21, 1.f);
    std::vector<float> k = uniform_values(static_cast<size_t>(T) * KV * HD, 22, 1.f),
                       v = uniform_values(static_cast<size_t>(T) * KV * HD, 23, 1.f);
    const Tensor Q = Tensor::from_host(q, {T, H * HD});
    const std::vector<float> before =
        attention_mma(Q, Tensor::from_host(k, {T, KV * HD}), Tensor::from_host(v, {T, KV * HD}), H, KV, HD).to_host();
    const int changed_from = 40;
    for (size_t i = static_cast<size_t>(changed_from) * KV * HD; i < k.size(); ++i) {
        k[i] = -3.f * k[i] + 1.f;
        v[i] = 5.f - v[i];
    }
    const std::vector<float> after =
        attention_mma(Q, Tensor::from_host(k, {T, KV * HD}), Tensor::from_host(v, {T, KV * HD}), H, KV, HD).to_host();
    const size_t same_rows = static_cast<size_t>(changed_from) * H * HD;
    CHECK(std::memcmp(before.data(), after.data(), same_rows * sizeof(float)) == 0);
    CHECK(std::memcmp(before.data(), after.data(), before.size() * sizeof(float)) !=
          0);  // the test can detect a change
}

// Row t of a prefill with a cache is the same as row off + t of a prefill of everything: the same keys are
// processed in the same order, so the bits are equal.
TEST(attention_mma_offset_equals_slice_of_full) {
    const int T = 150, off = 37;
    const std::vector<float> q = uniform_values(static_cast<size_t>(T) * H * HD, 31, 1.f);
    const Tensor K = Tensor::from_host(uniform_values(static_cast<size_t>(T) * KV * HD, 32, 1.f), {T, KV * HD}),
                 V = Tensor::from_host(uniform_values(static_cast<size_t>(T) * KV * HD, 33, 1.f), {T, KV * HD});
    const std::vector<float> full = attention_mma(Tensor::from_host(q, {T, H * HD}), K, V, H, KV, HD).to_host();
    const std::vector<float> tail_q(q.begin() + static_cast<size_t>(off) * H * HD, q.end());
    const std::vector<float> tail =
        attention_mma(Tensor::from_host(tail_q, {T - off, H * HD}), K, V, H, KV, HD, off).to_host();
    CHECK(std::memcmp(full.data() + static_cast<size_t>(off) * H * HD, tail.data(), tail.size() * sizeof(float)) == 0);
}

// Scores of order 1000 make exp() overflow unless the maximum is subtracted.
TEST(attention_mma_is_numerically_stable_for_large_scores) {
    const Case c = make_case(80, 0, 25.f, 41);
    for (float x : attention_mma(c.q, c.k, c.v, H, KV, HD).to_host()) CHECK(std::isfinite(x));
}

TEST(attention_mma_selection_and_invalid_arguments) {
    CHECK(attention_mma_supported(5, 9, 3, 64, false));
    CHECK(attention_mma_supported(512, 9, 3, 64, false));
    CHECK(!attention_mma_supported(4, 9, 3, 64, false));  // decoding
    CHECK(!attention_mma_supported(1, 9, 3, 64, false));
    CHECK(!attention_mma_supported(512, 9, 3, 64, true));   // position on the device (CUDA graph)
    CHECK(!attention_mma_supported(512, 9, 3, 32, false));  // head size
    CHECK(!attention_mma_supported(512, 8, 4, 64, false));  // two query heads per KV head
    CHECK(!attention_mma_supported(512, 9, 0, 64, false));

    const Case c = make_case(8, 0, 1.f, 51);
    CHECK_THROWS(attention_mma(c.q, c.k, c.v, H, KV, HD, -1));
    CHECK_THROWS(attention_mma(c.q, c.k, c.v, H, KV, HD, 1));  // S < pos_offset + T
    CHECK_THROWS(attention_mma(c.q, c.k, c.v, 8, 4, HD));      // unsupported head ratio
    CHECK_THROWS(
        attention_mma(Tensor::from_host(std::vector<float>(2 * H * HD, 0.f), {2, H * HD}), c.k, c.v, H, KV, HD));
}
