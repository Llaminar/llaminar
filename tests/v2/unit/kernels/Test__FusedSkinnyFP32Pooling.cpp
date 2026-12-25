/**
 * @file Test__FusedSkinnyFP32Pooling.cpp
 * @brief Fork-count and byte-identity contracts of pooled skinny FP32 fused projections.
 *
 * A backend-native fused FP32 transaction whose members all route to the
 * decode-equivalent skinny primitive (one-row decode, or small M-by-N shapes
 * such as the GDN alpha/beta projections) runs every member's tasks in one
 * OpenMP workshare. These device-free checks drive the public engine:
 *
 * - every pooled output is byte-identical to that member's own public
 *   multiply_tensor result across member counts, M including row-tile tails,
 *   N tails, bias, and worker counts from one upward;
 * - a pooled fused call forks exactly one team, where the per-member calls
 *   fork one per member;
 * - the pooled primitive keeps the beta epilogue identical to the
 *   single-member primitive and rejects overlapping storage.
 *
 * Timing and economy are not asserted here; they are Release A/B evidence.
 */
#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "tensors/TensorKernels.h"
#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"
#include "../../utils/CPUProjectionTestWorkspace.h"
#include "../../utils/TestTensorFactory.h"

using namespace llaminar2;
using llaminar2::test::TestTensorFactory;

namespace
{
    using Engine = gemm::FloatingPointGemmKernel;

    /** @brief One fused member: weights, its engine, bias and both outputs. */
    struct Member
    {
        std::unique_ptr<FP32Tensor> weights;
        std::unique_ptr<Engine> engine;
        std::unique_ptr<FP32Tensor> bias;
        std::unique_ptr<FP32Tensor> fused_output;
        std::unique_ptr<FP32Tensor> direct_output;
    };

    /** @brief Build one member with deterministic N-by-K weights and an optional bias. */
    Member makeMember(int n, int k, bool with_bias, uint32_t seed)
    {
        Member member;
        member.weights = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(n), static_cast<size_t>(k)}, -0.5f, 0.5f, seed);
        member.engine = std::make_unique<Engine>(member.weights.get());
        if (with_bias)
            member.bias = TestTensorFactory::createFP32Random({static_cast<size_t>(n)}, -0.25f, 0.25f, seed + 7u);
        return member;
    }

    /** @brief Byte-compare two FP32 buffers of @p count words. */
    bool sameBytes(const float *left, const float *right, size_t count)
    {
        return std::memcmp(left, right, count * sizeof(float)) == 0;
    }

    /** @brief Worker counts from one through the available processors, plus an oversubscribed team. */
    std::vector<int> workerCounts()
    {
        const int processors = std::max(1, omp_get_num_procs());
        std::vector<int> counts;
        for (int workers = 1; workers <= std::min(processors, 8); ++workers)
            counts.push_back(workers);
        if (processors > 8)
            counts.push_back(processors);
        counts.push_back(processors + 3);
        return counts;
    }
} // namespace

/**
 * @test Pooled fused outputs equal each member's own public multiply bytes.
 * @details M=1 admits any N (decode); M>1 admits N<=64 at every row count. Each case runs the
 *          pooled multiply_fused_tensor and the member's own multiply_tensor
 *          at the same worker count and compares bytes exactly.
 */
TEST(FusedSkinnyFP32Pooling, PooledOutputsMatchPerMemberBytes)
{
    const int saved_threads = omp_get_max_threads();
    struct Shape { int m; std::vector<int> n; };
    const std::vector<Shape> shapes{
        {1, {48, 48}},
        {1, {300, 17, 1}},
        {1, {7, 129, 64, 3}},
        {2, {48, 48}},
        {3, {1, 64}},
        {4, {33, 48, 5}},
        {5, {48, 48}},
        {11, {48, 48, 2, 64}},
        {12, {48, 48}},
        {64, {16, 9}},
        {71, {32, 32}}, // Wide prefill: full, four-row and three-row tiles.
    };
    constexpr int K = 129; // Not a multiple of any vector width.
    uint32_t seed = 100;
    for (const auto &shape : shapes)
    {
        for (const bool with_bias : {false, true})
        {
            for (const int workers : workerCounts())
            {
                SCOPED_TRACE("m=" + std::to_string(shape.m) + " members=" + std::to_string(shape.n.size()) +
                             " bias=" + std::to_string(with_bias) + " workers=" + std::to_string(workers));
                omp_set_num_threads(workers);
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(shape.m), static_cast<size_t>(K)}, -1.0f, 1.0f, ++seed);
                std::vector<Member> members;
                std::vector<ITensorGemm::TensorProjectionDesc> descs;
                for (const int n : shape.n)
                {
                    members.push_back(makeMember(n, K, with_bias, ++seed));
                    auto &member = members.back();
                    member.fused_output = TestTensorFactory::createFP32Zeros(
                        {static_cast<size_t>(shape.m), static_cast<size_t>(n)});
                    member.direct_output = TestTensorFactory::createFP32Zeros(
                        {static_cast<size_t>(shape.m), static_cast<size_t>(n)});
                }
                for (size_t index = 0; index < members.size(); ++index)
                    descs.emplace_back(members[index].engine.get(), members[index].fused_output.get(),
                                       shape.n[index], members[index].bias.get(), "member");
                ASSERT_TRUE(members.front().engine->multiply_fused_tensor(input.get(), descs, shape.m, K));
                for (size_t index = 0; index < members.size(); ++index)
                {
                    auto &member = members[index];
                    ASSERT_TRUE(member.engine->multiply_tensor(
                        input.get(), member.direct_output.get(), shape.m, shape.n[index], K,
                        /*transpose_B=*/true, 1.0f, 0.0f, member.bias.get()));
                    EXPECT_TRUE(sameBytes(member.fused_output->data(), member.direct_output->data(),
                                          static_cast<size_t>(shape.m) * shape.n[index]))
                        << "member " << index;
                }
            }
        }
    }
    omp_set_num_threads(saved_threads);
}

/**
 * @test A pooled fused call forks one team; per-member calls fork one each.
 * @details Observed through the production fork authority on the calling
 *          thread, outside any enclosing team.
 */
TEST(FusedSkinnyFP32Pooling, FusedCallForksOneTeam)
{
    const int saved_threads = omp_get_max_threads();
    omp_set_num_threads(std::max(2, omp_get_num_procs()));
    constexpr int K = 256;
    for (const int m : {1, 4, 12, 200})
    {
        for (const size_t count : {2u, 3u, 4u})
        {
            SCOPED_TRACE("m=" + std::to_string(m) + " members=" + std::to_string(count));
            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(m), static_cast<size_t>(K)}, -1.0f, 1.0f, 7u + m);
            std::vector<Member> members;
            std::vector<ITensorGemm::TensorProjectionDesc> descs;
            for (size_t index = 0; index < count; ++index)
            {
                members.push_back(makeMember(48, K, false, 300u + static_cast<uint32_t>(index)));
                members.back().fused_output = TestTensorFactory::createFP32Zeros({static_cast<size_t>(m), 48});
            }
            for (auto &member : members)
                descs.emplace_back(member.engine.get(), member.fused_output.get(), 48);
            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                ASSERT_TRUE(members.front().engine->multiply_fused_tensor(input.get(), descs, m, K));
                EXPECT_EQ(scope.forks(), 1u);
            }
            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                for (auto &member : members)
                    ASSERT_TRUE(member.engine->multiply_tensor(
                        input.get(), member.fused_output.get(), m, 48, K));
                EXPECT_EQ(scope.forks(), count);
            }
        }
    }
    omp_set_num_threads(saved_threads);
}

/**
 * @test The pooled primitive's beta epilogue equals the single-member primitive.
 * @details Outputs start from identical nonzero contents, so the beta read of
 *          the preceding value is exercised for every member.
 */
TEST(FusedSkinnyFP32Pooling, PooledBetaEpilogueMatchesSingleMemberPrimitive)
{
    constexpr int M = 6;
    constexpr int K = 97;
    const std::array<int, 3> widths{5, 48, 64};
    auto input = TestTensorFactory::createFP32Random({M, K}, -1.0f, 1.0f, 11u);
    std::array<std::unique_ptr<FP32Tensor>, 3> weights;
    std::array<std::vector<float>, 3> pooled;
    std::array<std::vector<float>, 3> single;
    std::array<gemm::SkinnyFP32Member, 3> members{};
    for (size_t index = 0; index < widths.size(); ++index)
    {
        const int n = widths[index];
        weights[index] = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(n), static_cast<size_t>(K)}, -0.5f, 0.5f, 40u + static_cast<uint32_t>(index));
        pooled[index].resize(static_cast<size_t>(M) * n);
        for (size_t word = 0; word < pooled[index].size(); ++word)
            pooled[index][word] = 0.125f * static_cast<float>(word % 17) - 1.0f;
        single[index] = pooled[index];
        members[index] = gemm::SkinnyFP32Member{weights[index]->data(), pooled[index].data(), n, nullptr};
    }
    ASSERT_TRUE(gemm::run_fp32_skinny_matmul_members(input->data(), members.data(), 3, M, K, 0.75f, 0.5f));
    for (size_t index = 0; index < widths.size(); ++index)
    {
        ASSERT_TRUE(gemm::run_fp32_skinny_matmul(input->data(), weights[index]->data(), single[index].data(),
                                                 M, widths[index], K, /*transpose_B=*/true, 0.75f, 0.5f));
        EXPECT_TRUE(sameBytes(pooled[index].data(), single[index].data(), pooled[index].size()))
            << "member " << index;
    }
}

/**
 * @test Overlapping pooled storage and oversized transactions are rejected before any write.
 */
TEST(FusedSkinnyFP32Pooling, OverlappingStorageIsRejected)
{
    constexpr int M = 2;
    constexpr int K = 8;
    std::vector<float> input(static_cast<size_t>(M) * K, 1.0f);
    std::vector<float> weights(static_cast<size_t>(4) * K, 1.0f);
    std::vector<float> outputs(static_cast<size_t>(M) * 8, 0.0f);
    const std::array<gemm::SkinnyFP32Member, 2> overlapping{
        gemm::SkinnyFP32Member{weights.data(), outputs.data(), 4, nullptr},
        gemm::SkinnyFP32Member{weights.data(), outputs.data() + 4, 4, nullptr}};
    EXPECT_THROW(gemm::run_fp32_skinny_matmul_members(input.data(), overlapping.data(), 2, M, K),
                 std::invalid_argument);
    EXPECT_TRUE(std::all_of(outputs.begin(), outputs.end(), [](float value) { return value == 0.0f; }));

    const std::array<gemm::SkinnyFP32Member, 1> aliasing{
        gemm::SkinnyFP32Member{weights.data(), input.data(), 4, nullptr}};
    EXPECT_THROW(gemm::run_fp32_skinny_matmul_members(input.data(), aliasing.data(), 1, M, K),
                 std::invalid_argument);

    std::array<gemm::SkinnyFP32Member, gemm::kSkinnyFP32MaxPooledMembers + 1> oversized{};
    EXPECT_THROW(gemm::run_fp32_skinny_matmul_members(input.data(), oversized.data(),
                                                      static_cast<int>(oversized.size()), M, K),
                 std::invalid_argument);
}

/**
 * @test 6x16 blocked prefill FP16/BF16/FP32 exact 256-lane tree replay is byte-identical
 *       to the scalar exact-tree oracle across M/N/K tails, bias/beta, and enclosing teams.
 */
TEST(FusedSkinnyFP32Pooling, Prefill6x16BlockedMatchesScalarExactTreeReplay)
{
    const int saved_threads = omp_get_max_threads();
    struct Case { int m; int n; int k; float alpha; float beta; bool with_bias; bool inside_team; };
    const std::vector<Case> cases{
        {8,   32,  512, 1.0f,  0.0f, false, false},
        {19,  49,  512, 0.75f, 0.5f, true,  false},
        {37,  256, 2048, 1.0f, 0.0f, false, false},
        {131, 49,  512, 1.0f,  0.0f, true,  true},
    };
    uint32_t seed = 9001u;
    const int high_t = std::min(16, std::max(1, omp_get_num_procs()));
    for (const int threads : {1, std::min(4, high_t), high_t})
    {
        omp_set_num_threads(threads);
        for (const auto &c : cases)
        {
            SCOPED_TRACE("threads=" + std::to_string(threads) + " m=" + std::to_string(c.m) +
                         " n=" + std::to_string(c.n) + " k=" + std::to_string(c.k) +
                         " inside_team=" + std::to_string(c.inside_team));
            auto a = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(c.m), static_cast<size_t>(c.k)}, -1.0f, 1.0f, ++seed);
            auto w_fp16 = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(c.n), static_cast<size_t>(c.k)}, -0.5f, 0.5f, ++seed);
            auto w_bf16 = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(c.n), static_cast<size_t>(c.k)}, -0.5f, 0.5f, ++seed);
            auto w_fp32 = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(c.n), static_cast<size_t>(c.k)}, -0.5f, 0.5f, ++seed);
            std::unique_ptr<FP32Tensor> bias;
            if (c.with_bias)
                bias = TestTensorFactory::createFP32Random({static_cast<size_t>(c.n)}, -0.25f, 0.25f, ++seed);

            const size_t out_n = static_cast<size_t>(c.m) * static_cast<size_t>(c.n);
            std::vector<float> init_out(out_n);
            for (size_t i = 0; i < out_n; ++i)
                init_out[i] = 0.0625f * static_cast<float>((i % 23) - 11);

            auto verify_one = [&]<TensorType WT, bool HalfRNE, bool SkinnyEp>(const void *b_ptr, const char *label)
            {
                std::vector<float> ref = init_out;
                std::vector<float> got = init_out;
                ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul_isa<WT, ISALevel::Scalar, HalfRNE, false, SkinnyEp>(
                    a->data(), b_ptr, ref.data(), c.m, c.n, c.k, c.alpha, c.beta, bias ? bias->data() : nullptr)));
                if (c.inside_team)
                {
                    bool team_ok = false;
#pragma omp parallel
                    {
                        const bool ok = gemm::run_gpu_aligned_expert_fp32_matmul<WT, HalfRNE, false, SkinnyEp>(
                            a->data(), b_ptr, got.data(), c.m, c.n, c.k, c.alpha, c.beta, bias ? bias->data() : nullptr);
#pragma omp master
                        team_ok = ok;
                    }
                    ASSERT_TRUE(team_ok);
                }
                else
                {
                    ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul<WT, HalfRNE, false, SkinnyEp>(
                        a->data(), b_ptr, got.data(), c.m, c.n, c.k, c.alpha, c.beta, bias ? bias->data() : nullptr)));
                }
                EXPECT_TRUE(sameBytes(ref.data(), got.data(), out_n)) << label;
            };

            verify_one.template operator()<TensorType::FP16, true, false>(w_fp16->typed_data(), "FP16_HalfRNE");
            verify_one.template operator()<TensorType::BF16, false, true>(w_bf16->typed_data(), "BF16_Skinny");
            verify_one.template operator()<TensorType::FP32, false, false>(w_fp32->data(), "FP32");
        }
    }
    omp_set_num_threads(saved_threads);
}

/**
 * @test In-register AVX-512 M=1 1x4 256-lane tree (including K=256 fast path and
 *       K=2048/8192 cache-line-aligned 4-pass streaming) is 0-ULP byte-identical
 *       to the scalar 256-lane exact-tree oracle across BF16, FP16, and FP32.
 */
TEST(FusedSkinnyFP32Pooling, M1InReg1x4DotMatchesScalarExactTreeReplay)
{
    const int saved_threads = omp_get_max_threads();
    omp_set_num_threads(std::min(8, std::max(1, omp_get_num_procs())));
    struct Shape { int n; int k; };
    const std::vector<Shape> shapes{{4, 256}, {17, 256}, {64, 512}, {21, 2048}, {8, 8192}};
    uint32_t seed = 17777u;
    for (const auto &s : shapes)
    {
        SCOPED_TRACE("n=" + std::to_string(s.n) + " k=" + std::to_string(s.k));
        auto a = TestTensorFactory::createFP32Random({1u, static_cast<size_t>(s.k)}, -1.0f, 1.0f, ++seed);
        auto w_bf16 = TestTensorFactory::createBF16Random(
            {static_cast<size_t>(s.n), static_cast<size_t>(s.k)}, -0.5f, 0.5f, ++seed);
        auto w_fp16 = TestTensorFactory::createFP16Random(
            {static_cast<size_t>(s.n), static_cast<size_t>(s.k)}, -0.5f, 0.5f, ++seed);
        auto w_fp32 = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(s.n), static_cast<size_t>(s.k)}, -0.5f, 0.5f, ++seed);

        auto check = [&]<TensorType WT, bool HalfRNE, bool SkinnyEp>(const void *b_ptr, const char *label)
        {
            std::vector<float> ref(static_cast<size_t>(s.n), 0.0f);
            std::vector<float> got(static_cast<size_t>(s.n), 0.0f);
            ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul_isa<WT, ISALevel::Scalar, HalfRNE, false, SkinnyEp>(
                a->data(), b_ptr, ref.data(), 1, s.n, s.k, 1.0f, 0.0f, nullptr)));
            ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul<WT, HalfRNE, false, SkinnyEp>(
                a->data(), b_ptr, got.data(), 1, s.n, s.k, 1.0f, 0.0f, nullptr)));
            EXPECT_TRUE(sameBytes(ref.data(), got.data(), static_cast<size_t>(s.n))) << label;
        };
        check.template operator()<TensorType::BF16, false, true>(w_bf16->typed_data(), "BF16_Skinny");
        check.template operator()<TensorType::BF16, false, false>(w_bf16->typed_data(), "BF16_Exact");
        check.template operator()<TensorType::FP16, true, false>(w_fp16->typed_data(), "FP16_HalfRNE");
        check.template operator()<TensorType::FP16, false, true>(w_fp16->typed_data(), "FP16_Skinny");
        check.template operator()<TensorType::FP32, false, false>(w_fp32->data(), "FP32");

        // Also verify dot_gpu_aligned_expert_one_row sequential AVX-512 path matches Scalar 0-ULP.
        for (int col = 0; col < 4; ++col)
        {
            const std::size_t off = static_cast<std::size_t>(col) * static_cast<std::size_t>(s.k);
            const float ref_b = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                a->data(), w_bf16->typed_data(), off, s.k, ISALevel::Scalar);
            const float got_b = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                a->data(), w_bf16->typed_data(), off, s.k, activeISALevel());
            EXPECT_TRUE(sameBytes(&ref_b, &got_b, 1)) << "one_row BF16 k=" << s.k << " col=" << col;
            const float ref_h = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                a->data(), w_fp16->typed_data(), off, s.k, ISALevel::Scalar);
            const float got_h = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                a->data(), w_fp16->typed_data(), off, s.k, activeISALevel());
            EXPECT_TRUE(sameBytes(&ref_h, &got_h, 1)) << "one_row FP16 k=" << s.k << " col=" << col;
        }

        // Also verify M=2, 3, 4 grouped verifier paths (dot_gpu_aligned_expert_rows_avx512 & 4x4_avx512)
        // match Scalar 0-ULP bit-for-bit across BF16, FP16, FP16_HalfRNE, and FP32.
        if (s.k <= 4096)
        {
            for (const int m_rows : {2, 3, 4})
            {
                auto a_m = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(m_rows), static_cast<size_t>(s.k)}, -1.5f, 1.5f, 19900u + static_cast<uint32_t>(s.k + m_rows));
                auto check_m = [&]<TensorType WT, bool HalfRNE>(const void *b_ptr, const char *label)
                {
                    std::vector<float> ref_m(static_cast<size_t>(m_rows) * s.n, 0.0f);
                    std::vector<float> got_m(static_cast<size_t>(m_rows) * s.n, 0.0f);
                    ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul_isa<WT, ISALevel::Scalar, HalfRNE, false, false>(
                        a_m->data(), b_ptr, ref_m.data(), m_rows, s.n, s.k, 1.0f, 0.0f, nullptr)));
                    ASSERT_TRUE((gemm::run_gpu_aligned_expert_fp32_matmul<WT, HalfRNE, false, false>(
                        a_m->data(), b_ptr, got_m.data(), m_rows, s.n, s.k, 1.0f, 0.0f, nullptr)));
                    EXPECT_TRUE(sameBytes(ref_m.data(), got_m.data(), ref_m.size()))
                        << label << " m=" << m_rows << " k=" << s.k;
                };
                check_m.template operator()<TensorType::BF16, false>(w_bf16->typed_data(), "M_BF16");
                check_m.template operator()<TensorType::FP16, true>(w_fp16->typed_data(), "M_FP16_HalfRNE");
                check_m.template operator()<TensorType::FP32, false>(w_fp32->data(), "M_FP32");
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if (m_rows == 4 && activeISALevel() >= ISALevel::AVX512)
                {
                    alignas(64) float got44[4][4] = {};
                    gemm::dot_gpu_aligned_expert_4x4_avx512<TensorType::BF16, false, false>(
                        a_m->data(), w_bf16->typed_data(), 0u, s.k, got44);
                    for (int r = 0; r < 4; ++r)
                    {
                        for (int c = 0; c < 4; ++c)
                        {
                            const float ref_v = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                                a_m->data() + static_cast<size_t>(r) * s.k,
                                w_bf16->typed_data(), static_cast<size_t>(c) * s.k, s.k, ISALevel::Scalar);
                            EXPECT_TRUE(sameBytes(&ref_v, &got44[r][c], 1))
                                << "4x4 BF16 k=" << s.k << " r=" << r << " c=" << c;
                        }
                    }
                }
#endif
            }
        }
    }
    omp_set_num_threads(saved_threads);
}

/**
 * @test Blocked BF16/FP16 BackendNative prefill (`multiply_tensor`, `multiply_fused_tensor`,
 *       and `multiply_tensor_with_fused_swiglu`) is thread-count deterministic, fused-vs-direct
 *       byte-identical, and accurate against an independent FP64 oracle.
 */
TEST(FusedSkinnyFP32Pooling, BF16FP16BlockedPrefillDeterminismAndFusedByteIdentity)
{
    const int saved_threads = omp_get_max_threads();
    const int high_t = std::min(16, std::max(1, omp_get_num_procs()));
    const std::vector<int> thread_counts = {1, std::min(4, high_t), high_t};

    struct Case { int m; int k; std::vector<int> ns; };
    const std::vector<Case> cases{
        {16,  256,  {32, 49}},
        {19,  137,  {53, 96}},
        {37,  2048, {64, 97, 256}},
        {43,  256,  {432, 95}},
        {131, 256,  {256, 33}},
    };

    uint32_t seed = 23333u;
    for (const bool is_bf16 : {true, false})
    {
        for (const auto &c : cases)
        {
            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(c.m), static_cast<size_t>(c.k)}, -1.0f, 1.0f, ++seed);
            auto up_in = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(c.m), static_cast<size_t>(c.k)}, -1.0f, 1.0f, ++seed);

            std::vector<std::unique_ptr<TensorBase>> weights;
            std::vector<std::unique_ptr<Engine>> engines;
            for (int n : c.ns)
            {
                if (is_bf16)
                    weights.push_back(TestTensorFactory::createBF16Random(
                        {static_cast<size_t>(n), static_cast<size_t>(c.k)}, -0.5f, 0.5f, ++seed));
                else
                    weights.push_back(TestTensorFactory::createFP16Random(
                        {static_cast<size_t>(n), static_cast<size_t>(c.k)}, -0.5f, 0.5f, ++seed));
                engines.push_back(std::make_unique<Engine>(weights.back().get()));
            }

            // Compute independent FP64 oracle for member 0 and fused SwiGLU-down.
            const int n0 = c.ns[0];
            std::vector<float> oracle0(static_cast<size_t>(c.m) * n0, 0.0f);
            std::vector<float> oracle_sw(static_cast<size_t>(c.m) * n0, 0.0f);
            std::vector<float> w0_f32(static_cast<size_t>(n0) * c.k);
            for (size_t i = 0; i < w0_f32.size(); ++i)
            {
                w0_f32[i] = is_bf16
                    ? simd::bf16_to_fp32(static_cast<const BF16Tensor *>(weights[0].get())->typed_data()[i])
                    : fp16_to_fp32(static_cast<const FP16Tensor *>(weights[0].get())->typed_data()[i]);
            }
            for (int r = 0; r < c.m; ++r)
            {
                const float *ar = input->data() + static_cast<size_t>(r) * c.k;
                const float *ur = up_in->data() + static_cast<size_t>(r) * c.k;
                std::vector<float> sw(static_cast<size_t>(c.k));
                primitives::compute_swiglu_serial(ar, ur, sw.data(), c.k);
                for (int col = 0; col < n0; ++col)
                {
                    const float *wr = w0_f32.data() + static_cast<size_t>(col) * c.k;
                    double acc = 0.0, acc_sw = 0.0;
                    for (int j = 0; j < c.k; ++j)
                    {
                        acc += static_cast<double>(ar[j]) * static_cast<double>(wr[j]);
                        acc_sw += static_cast<double>(sw[j]) * static_cast<double>(wr[j]);
                    }
                    oracle0[static_cast<size_t>(r) * n0 + col] = static_cast<float>(acc);
                    oracle_sw[static_cast<size_t>(r) * n0 + col] = static_cast<float>(acc_sw);
                }
            }

            std::vector<std::vector<float>> ref_t1(c.ns.size());
            std::vector<float> ref_sw_t1;
            for (const int threads : thread_counts)
            {
                SCOPED_TRACE(std::string(is_bf16 ? "BF16" : "FP16") + " m=" + std::to_string(c.m) +
                             " k=" + std::to_string(c.k) + " threads=" + std::to_string(threads));
                omp_set_num_threads(threads);

                std::vector<std::unique_ptr<FP32Tensor>> fused_outs, direct_outs;
                std::vector<ITensorGemm::TensorProjectionDesc> descs;
                for (size_t i = 0; i < c.ns.size(); ++i)
                {
                    fused_outs.push_back(TestTensorFactory::createFP32Zeros(
                        {static_cast<size_t>(c.m), static_cast<size_t>(c.ns[i])}));
                    direct_outs.push_back(TestTensorFactory::createFP32Zeros(
                        {static_cast<size_t>(c.m), static_cast<size_t>(c.ns[i])}));
                    descs.emplace_back(engines[i].get(), fused_outs.back().get(), c.ns[i], nullptr, "p");
                }
                ASSERT_TRUE(engines[0]->multiply_fused_tensor(input.get(), descs, c.m, c.k));

                for (size_t i = 0; i < c.ns.size(); ++i)
                {
                    ASSERT_TRUE(engines[i]->multiply_tensor(
                        input.get(), direct_outs[i].get(), c.m, c.ns[i], c.k, true, 1.0f, 0.0f, nullptr));
                    const size_t total = static_cast<size_t>(c.m) * c.ns[i];
                    ASSERT_TRUE(sameBytes(fused_outs[i]->data(), direct_outs[i]->data(), total))
                        << "fused != direct for member " << i;
                    if (threads == 1)
                    {
                        ref_t1[i].assign(direct_outs[i]->data(), direct_outs[i]->data() + total);
                    }
                    else
                    {
                        ASSERT_TRUE(sameBytes(ref_t1[i].data(), direct_outs[i]->data(), total))
                            << "thread-count nondeterminism for member " << i;
                    }
                }

                auto sw_out = TestTensorFactory::createFP32Zeros({static_cast<size_t>(c.m), static_cast<size_t>(n0)});
                llaminar2::test::CPUProjectionTestWorkspace sw_ws(c.m, c.k);
                ASSERT_TRUE(engines[0]->multiply_tensor_with_fused_swiglu(
                    input.get(), up_in.get(), sw_out.get(), c.m, n0, c.k, 1.0f, 0.0f, sw_ws.get()));
                const size_t sw_total = static_cast<size_t>(c.m) * n0;
                if (threads == 1)
                {
                    ref_sw_t1.assign(sw_out->data(), sw_out->data() + sw_total);
                    double err0 = 0.0, ref0_sq = 0.0, err_sw = 0.0, ref_sw_sq = 0.0;
                    for (size_t idx = 0; idx < sw_total; ++idx)
                    {
                        const double d0 = static_cast<double>(direct_outs[0]->data()[idx]) - static_cast<double>(oracle0[idx]);
                        const double ds = static_cast<double>(sw_out->data()[idx]) - static_cast<double>(oracle_sw[idx]);
                        err0 += d0 * d0;
                        ref0_sq += static_cast<double>(oracle0[idx]) * static_cast<double>(oracle0[idx]);
                        err_sw += ds * ds;
                        ref_sw_sq += static_cast<double>(oracle_sw[idx]) * static_cast<double>(oracle_sw[idx]);
                    }
                    EXPECT_LT(std::sqrt(err0 / std::max(ref0_sq, 1e-12)), 1e-4);
                    EXPECT_LT(std::sqrt(err_sw / std::max(ref_sw_sq, 1e-12)), 1e-4);
                }
                else
                {
                    ASSERT_TRUE(sameBytes(ref_sw_t1.data(), sw_out->data(), sw_total))
                        << "thread-count nondeterminism for fused SwiGLU";
                }
            }
        }
    }
    omp_set_num_threads(saved_threads);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
TEST(FusedSkinnyFP32PoolingTest, FloatingMoEFusedFFNExact0ULPReplay)
{
    if (activeISALevel() < ISALevel::AVX512)
        GTEST_SKIP() << "AVX-512 unavailable on this host";

    const int saved_threads = omp_get_max_threads();
    for (const bool is_bf16 : {true, false})
    {
        for (const int intermediate : {256, 512})
        {
            const int d_model = 512;
            const float clamp_limit = (intermediate == 512) ? 7.0f : 0.0f;

            // Build 20 synthetic experts (forces both Regime 2A expert-parallel >= 2*threads
            // and Regime 2B tile-parallel < 2*threads across thread counts {1, 4}).
            constexpr int kNumExperts = 20;
            constexpr int kSeqLen = 37;
            auto input = TestTensorFactory::createFP32Zeros({static_cast<size_t>(kSeqLen), static_cast<size_t>(d_model)});
            for (int i = 0; i < kSeqLen * d_model; ++i)
                input->mutable_data()[i] = std::sin(static_cast<float>(i) * 0.073f + 0.19f) * 1.3f;

            std::vector<std::unique_ptr<TensorBase>> wg_t, wu_t, wd_t;
            std::vector<std::unique_ptr<gemm::FloatingPointGemmKernel>> g_eng, u_eng, d_eng;
            std::vector<const uint16_t *> wg_ptr(kNumExperts), wu_ptr(kNumExperts), wd_ptr(kNumExperts);
            for (int e = 0; e < kNumExperts; ++e)
            {
                auto make_w = [&](int n, int k, int salt) -> std::pair<std::unique_ptr<TensorBase>, const uint16_t *> {
                    std::vector<float> vals(static_cast<size_t>(n) * k);
                    for (size_t i = 0; i < vals.size(); ++i)
                        vals[i] = std::cos(static_cast<float>(i + static_cast<size_t>(e * 97 + salt) * 31u) * 0.041f) * 0.45f;
                    if (is_bf16)
                    {
                        auto t = std::make_unique<BF16Tensor>(std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(k)});
                        t->from_fp32(vals.data(), vals.size());
                        const uint16_t *p = t->typed_data();
                        return {std::move(t), p};
                    }
                    auto t = std::make_unique<FP16Tensor>(std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(k)});
                    t->from_fp32(vals.data(), vals.size());
                    const uint16_t *p = t->typed_data();
                    return {std::move(t), p};
                };
                auto [gt, gp] = make_w(intermediate, d_model, 1);
                auto [ut, up] = make_w(intermediate, d_model, 2);
                auto [dt, dp] = make_w(d_model, intermediate, 3);
                g_eng.push_back(std::make_unique<gemm::FloatingPointGemmKernel>(
                    gt.get(), gemm::FloatingPointGemmKernel::NumericalPolicy::GPUAlignedExpert));
                u_eng.push_back(std::make_unique<gemm::FloatingPointGemmKernel>(
                    ut.get(), gemm::FloatingPointGemmKernel::NumericalPolicy::GPUAlignedExpert));
                d_eng.push_back(std::make_unique<gemm::FloatingPointGemmKernel>(
                    dt.get(), gemm::FloatingPointGemmKernel::NumericalPolicy::GPUAlignedExpert));
                wg_ptr[e] = gp; wu_ptr[e] = up; wd_ptr[e] = dp;
                wg_t.push_back(std::move(gt)); wu_t.push_back(std::move(ut)); wd_t.push_back(std::move(dt));
            }

            // Reference serial M=1 GPUAlignedExpert oracle for any (expert, token_row).
            auto oracle_row = [&](int e, int tok_row, float *dst) {
                auto x = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(d_model)});
                std::memcpy(x->mutable_data(), input->data() + static_cast<size_t>(tok_row) * d_model,
                            static_cast<size_t>(d_model) * sizeof(float));
                auto g_out = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(intermediate)});
                auto u_out = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(intermediate)});
                auto sw = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(intermediate)});
                auto d_out = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(d_model)});
                ASSERT_TRUE(g_eng[e]->multiply_tensor(x.get(), g_out.get(), 1, intermediate, d_model, true, 1.0f, 0.0f, nullptr));
                ASSERT_TRUE(u_eng[e]->multiply_tensor(x.get(), u_out.get(), 1, intermediate, d_model, true, 1.0f, 0.0f, nullptr));
                gemm::bf16_avx512::applyExactGPUAlignedSwiGLURow(
                    g_out->data(), u_out->data(), sw->mutable_data(), intermediate, clamp_limit);
                ASSERT_TRUE(d_eng[e]->multiply_tensor(sw.get(), d_out.get(), 1, d_model, intermediate, true, 1.0f, 0.0f, nullptr));
                std::memcpy(dst, d_out->data(), static_cast<size_t>(d_model) * sizeof(float));
            };

            // 1) M=1 one-row fused FFN (8 active experts, threads = 1 & 4)
            constexpr int kM1Active = 8;
            std::vector<std::vector<float>> m1_ref(kM1Active, std::vector<float>(static_cast<size_t>(d_model)));
            for (int i = 0; i < kM1Active; ++i)
                oracle_row(i, 5, m1_ref[i].data());

            for (const int threads : {1, 4})
            {
                omp_set_num_threads(threads);
                std::vector<std::vector<float>> gbuf(kM1Active, std::vector<float>(static_cast<size_t>(intermediate)));
                std::vector<std::vector<float>> ubuf(kM1Active, std::vector<float>(static_cast<size_t>(intermediate)));
                std::vector<std::vector<float>> dbuf(kM1Active, std::vector<float>(static_cast<size_t>(d_model)));
                std::vector<gemm::bf16_avx512::FloatingMoEOneRowExpertDesc> descs(kM1Active);
                for (int i = 0; i < kM1Active; ++i)
                    descs[i] = {wg_ptr[i], wu_ptr[i], wd_ptr[i], gbuf[i].data(), ubuf[i].data(), dbuf[i].data()};
                const bool ok = is_bf16
                    ? gemm::bf16_avx512::run_floating_moe_one_row_fused_ffn_avx512<TensorType::BF16>(
                          input->data() + 5u * static_cast<size_t>(d_model), descs.data(), kM1Active, d_model, intermediate, clamp_limit)
                    : gemm::bf16_avx512::run_floating_moe_one_row_fused_ffn_avx512<TensorType::FP16>(
                          input->data() + 5u * static_cast<size_t>(d_model), descs.data(), kM1Active, d_model, intermediate, clamp_limit);
                ASSERT_TRUE(ok);
                for (int i = 0; i < kM1Active; ++i)
                    ASSERT_TRUE(sameBytes(m1_ref[i].data(), dbuf[i].data(), static_cast<size_t>(d_model)))
                        << "M=1 0-ULP mismatch expert=" << i << " threads=" << threads;
            }

            // 2) Grouped fused FFN: both Regime 2A (20 experts >= 2*4, covers M_e = 1..7,13,25,48,65 task-split)
            //    and Regime 2B (6 experts < 2*4, verifier tile-parallel M_e = 1,2,3,4,5,6).
            const int counts_2a[kNumExperts] = {1, 2, 3, 4, 5, 6, 7, 13, 25, 65, 1, 3, 6, 8, 12, 18, 48, 2, 4, 9};
            for (const int active_n : {6, kNumExperts})
            {
                std::vector<gemm::bf16_avx512::FloatingMoEGroupedExpertDesc> gdescs;
                std::vector<int> tok_rows;
                int offset = 0;
                for (int e = 0; e < active_n; ++e)
                {
                    const int cnt = counts_2a[e];
                    gdescs.push_back({wg_ptr[e], wu_ptr[e], wd_ptr[e], offset, cnt});
                    for (int r = 0; r < cnt; ++r)
                        tok_rows.push_back((e * 7 + r * 3) % kSeqLen);
                    offset += cnt;
                }
                const int total_routes = offset;
                std::vector<float> ref_flat(static_cast<size_t>(total_routes) * d_model);
                for (int e = 0; e < active_n; ++e)
                {
                    for (int r = 0; r < gdescs[e].row_count; ++r)
                    {
                        const int pos = gdescs[e].row_begin + r;
                        oracle_row(e, tok_rows[pos], ref_flat.data() + static_cast<size_t>(pos) * d_model);
                    }
                }
                for (const int threads : {1, 4})
                {
                    omp_set_num_threads(threads);
                    std::vector<float> out_flat(static_cast<size_t>(total_routes) * d_model, -999.0f);
                    std::vector<float *> dst_ptrs(static_cast<size_t>(total_routes));
                    // Permute destinations to prove arbitrary canonical scatter works.
                    for (int i = 0; i < total_routes; ++i)
                        dst_ptrs[i] = out_flat.data() + static_cast<size_t>(total_routes - 1 - i) * d_model;
                    const bool ok = is_bf16
                        ? gemm::bf16_avx512::run_floating_moe_grouped_fused_ffn_avx512<TensorType::BF16>(
                              input->data(), gdescs.data(), active_n, tok_rows.data(), dst_ptrs.data(),
                              total_routes, d_model, intermediate, clamp_limit)
                        : gemm::bf16_avx512::run_floating_moe_grouped_fused_ffn_avx512<TensorType::FP16>(
                              input->data(), gdescs.data(), active_n, tok_rows.data(), dst_ptrs.data(),
                              total_routes, d_model, intermediate, clamp_limit);
                    ASSERT_TRUE(ok);
                    for (int i = 0; i < total_routes; ++i)
                    {
                        ASSERT_TRUE(sameBytes(ref_flat.data() + static_cast<size_t>(i) * d_model,
                                              dst_ptrs[i], static_cast<size_t>(d_model)))
                            << "Grouped 0-ULP mismatch active_n=" << active_n << " route=" << i
                            << " inter=" << intermediate << " bf16=" << is_bf16 << " threads=" << threads;
                    }
                }
            }
        }
    }
    omp_set_num_threads(saved_threads);
}
#endif
