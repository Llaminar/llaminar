/**
 * @file Test__Qwen4ExpSequenceParallelHCPolicy.cpp
 * @brief Device-free unit tests for QFN Sequence-Parallel HyperConnections geometry and crossover gates.
 */
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "tensors/Tensors.h"
#include "utils/CPUFeatures.h"

#include <cstring>
#include <gtest/gtest.h>
#include <vector>
#if defined(HAVE_ONEDNN) && defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>
#endif

using namespace llaminar2;

TEST(Test__Qwen4ExpSequenceParallelHCPolicy, ContiguousRowPartitionCoversArbitraryTopologies)
{
    for (int P : {1, 2, 3, 4, 5, 7, 8})
    {
        for (int L : {0, 1, 2, 3, 4, 7, 16, 31, 64, 83, 128, 255, 512, 2048})
        {
            const int expected_chunk = (L == 0) ? 0 : (L + P - 1) / P;
            int cursor = 0;
            for (int r = 0; r < P; ++r)
            {
                const auto s = computeQwen4ExpSPRowSlice(L, r, P);
                EXPECT_EQ(s.chunk_rows, expected_chunk) << "L=" << L << " P=" << P << " r=" << r;
                EXPECT_EQ(s.row_start, cursor) << "L=" << L << " P=" << P << " r=" << r;
                EXPECT_GE(s.row_count, 0);
                EXPECT_LE(s.row_count, expected_chunk);
                EXPECT_LE(s.row_count, qwen4ExpSPLocalRowCapacity(L, P));
                cursor += s.row_count;
            }
            EXPECT_EQ(cursor, L) << "L=" << L << " P=" << P;

            if (L > 0)
            {
                const auto last = locateQwen4ExpSPLastRow(L, P);
                ASSERT_GE(last.owner_rank, 0);
                ASSERT_LT(last.owner_rank, P);
                const auto owner_slice = computeQwen4ExpSPRowSlice(L, last.owner_rank, P);
                EXPECT_EQ(owner_slice.row_start + last.local_row, L - 1);
                EXPECT_LT(last.local_row, owner_slice.row_count);
            }
            else
            {
                const auto last = locateQwen4ExpSPLastRow(0, P);
                EXPECT_EQ(last.owner_rank, -1);
                EXPECT_EQ(last.local_row, -1);
            }
        }
    }
}

TEST(Test__Qwen4ExpSequenceParallelHCPolicy, CalibratedCrossoverGatesROCmAndCUDA)
{
    Qwen4ExpSPHCAdmissionInput base{};
    base.device_type = DeviceType::ROCm;
    base.tp_degree = 4;
    base.bucket_rows = 512;
    base.batch_size = 1;
    base.is_prefill = true;
    base.peer_push_ready = true;
    base.allreduce_fp32 = false;
    base.high_bandwidth_p2p = false;
    base.mode = Qwen4ExpSequenceParallelHCMode::Auto;

    // ROCm: M >= 256 wins in Auto for FP16 across P >= 2 and commutative P == 2 FP32;
    // P >= 3 FP32 is gated OFF in Auto (0-ULP vs RCCL) and admitted under explicit On.
    EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(base));
    {
        auto x = base; x.bucket_rows = 256;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.bucket_rows = 255;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.bucket_rows = 128;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.mode = Qwen4ExpSequenceParallelHCMode::On;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.bucket_rows = 83;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.bucket_rows = 1;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
    {
        auto x = base; x.tp_degree = 2; x.bucket_rows = 256;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = true;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.tp_degree = 3;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = false;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.tp_degree = 4; x.allreduce_fp32 = true;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.mode = Qwen4ExpSequenceParallelHCMode::On;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.tp_degree = 1;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }

    // CUDA PCIe PXB (!high_bandwidth_p2p): gated OFF in Auto for BOTH FP16 and FP32.
    {
        auto x = base;
        x.device_type = DeviceType::CUDA;
        x.tp_degree = 2;
        x.bucket_rows = 512;
        x.allreduce_fp32 = false;
        x.high_bandwidth_p2p = false;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = true;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        // Explicit On override admits strict 0-ULP testing on CUDA PCIe PXB (FP16 & FP32).
        x.mode = Qwen4ExpSequenceParallelHCMode::On;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = false;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        // CUDA NVLink (high_bandwidth_p2p): wins for M >= 128 (FP16 P>=2 or FP32 P==2).
        x.mode = Qwen4ExpSequenceParallelHCMode::Auto;
        x.high_bandwidth_p2p = true;
        x.bucket_rows = 128;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = true;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.tp_degree = 4;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.allreduce_fp32 = false;
        EXPECT_TRUE(shouldUseQwen4ExpSequenceParallelHC(x));
        x.bucket_rows = 127;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }

    // Prerequisites: non-prefill, PeerPush absent, batch != 1, CPU, or Off always reject.
    {
        auto x = base; x.is_prefill = false;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
    {
        auto x = base; x.peer_push_ready = false;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
    {
        auto x = base; x.batch_size = 2;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
    {
        auto x = base; x.device_type = DeviceType::CPU;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
    {
        auto x = base; x.mode = Qwen4ExpSequenceParallelHCMode::Off;
        EXPECT_FALSE(shouldUseQwen4ExpSequenceParallelHC(x));
    }
}

#if defined(HAVE_ONEDNN) && defined(__AVX512F__) && defined(__FMA__)
TEST(Test__Qwen4ExpSequenceParallelHCPolicy, FusedHCInjectKBlock1024MatchesFloatingPointGemmBitExact)
{
    if (activeISALevel() < ISALevel::AVX512)
        GTEST_SKIP() << "AVX-512 runtime ISA not active";

    constexpr int H = 2048;
    constexpr int K = 4 * H;
    constexpr int N = 4;

    auto weight = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(N), static_cast<size_t>(K)});
    float *w_ptr = weight->mutable_data();
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            w_ptr[static_cast<size_t>(n) * K + k] = ((((n * 37 + k * 13) % 61) - 30) / 128.0f);

    std::vector<float> w_t(static_cast<size_t>(K) * N);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            w_t[static_cast<size_t>(k) * N + n] = w_ptr[static_cast<size_t>(n) * K + k];

    auto gemm = weight->createGemm();
    ASSERT_NE(gemm, nullptr);

    for (const int M : {65, 218, 219, 256})
    {
        SCOPED_TRACE(::testing::Message() << "M=" << M);
        auto act = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        auto ref_out = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        float *a_ptr = act->mutable_data();
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                a_ptr[static_cast<size_t>(m) * K + k] = ((((m * 29 + k * 17) % 53) - 26) / 64.0f);

        ASSERT_TRUE(gemm->multiply_tensor(act.get(), ref_out.get(), M, N, K, true, 1.0f, 0.0f));

        std::vector<float> fused_out(static_cast<size_t>(M) * N, 0.0f);
        for (int row = 0; row < M; ++row)
        {
            __m128 acc = _mm_setzero_ps();
            for (int br = 0; br < 4; ++br)
            {
                const float *n_br = a_ptr + static_cast<size_t>(row) * K + static_cast<size_t>(br) * H;
                const float *wt0 = w_t.data() + static_cast<size_t>(br) * H * 4u;
                const float *wt1 = wt0 + 1024u * 4u;
                __m128 p0 = _mm_setzero_ps(), p1 = _mm_setzero_ps();
                for (int k = 0; k < 1024; ++k)
                {
                    p0 = _mm_fmadd_ps(_mm_broadcast_ss(n_br + k), _mm_loadu_ps(wt0 + static_cast<size_t>(k) * 4u), p0);
                    p1 = _mm_fmadd_ps(_mm_broadcast_ss(n_br + 1024 + k), _mm_loadu_ps(wt1 + static_cast<size_t>(k) * 4u), p1);
                }
                acc = _mm_add_ps(_mm_add_ps(acc, p0), p1);
            }
            _mm_storeu_ps(fused_out.data() + static_cast<size_t>(row) * N, acc);
        }

        EXPECT_EQ(std::memcmp(ref_out->data(), fused_out.data(), fused_out.size() * sizeof(float)), 0);
    }
}
#endif
