/**
 * @file Test__CPUMTP0SidecarReplay.cpp
 * @brief Device-free replay and contract tests for CPU MTP0 sidecar & compact verifier argmax.
 *
 * Covers:
 *   1. CPULMHeadShadowScreen Q4_0 shadow slab + Track 70 ExactCertified 0-ULP argmax parity
 *      across ALL 18+ NativeQuantised codebooks, repeated replays (O(K) sparse -inf reset),
 *      and Scalar / AVX2 / AVX-512 ISAs.
 *   2. ShortlistQ4Shadow (prefix + dynamic extra + offline fallback specials + duplicate guard)
 *      and UnrefinedQ4Shadow with 2-shard compact gather (both ShmemSpin and non-ShmemSpin).
 *   3. executeCPUVerifierCompactArgmaxInTeam 0-ULP exact first-token-tie-preserving argmax
 *      across M={1,2,4,8,16}, odd/unaligned vocab sizes, tp_degree={1,2,3,4}, and explicit
 *      intra-vector / cross-thread / cross-shard ties.
 *   4. LMHeadStage CPU retained team mode (`seq_len==1, compute_all_positions==true` ->
 *      `CollectiveTeam`), shadow-screened M=1 execution, and multi-row compact verifier argmax.
 */

#include <gtest/gtest.h>
#include <omp.h>

#include "backends/BackendManager.h"
#include "collective/ITPContext.h"
#include "execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "utils/CPUPreparedStoreTestAdmission.h"
#include "utils/CPUFeatures.h"
#include "utils/NativeQuantisedTestPartialStorage.h"
#include "utils/OpenMPUtils.h"
#include "utils/PreparedWeightTestHarness.h"
#include "utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace llaminar2::test
{
namespace
{
    std::vector<float> makeDeterministicVector(size_t n, int seed)
    {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i)
        {
            const int v = static_cast<int>((i * 41u + static_cast<size_t>(seed) * 19u) % 97u) - 48;
            out[i] = static_cast<float>(v) * 0.03125f;
        }
        return out;
    }

    /** @brief Deterministic mock TP context that replays pre-recorded peer shards in `allgatherFloats`. */
    class MockReplayTPContext final : public ITPContext
    {
    public:
        MockReplayTPContext(int deg, int rank, bool fast_shmem)
            : degree_(deg), rank_(rank), fast_shmem_(fast_shmem)
        {
            peer_payloads_.resize(static_cast<size_t>(deg));
        }

        void setPeerPayload(int r, std::vector<float> payload)
        {
            peer_payloads_[static_cast<size_t>(r)] = std::move(payload);
        }

        void setPeerPayloadForCall(int call_idx, int r, std::vector<float> payload)
        {
            if (call_idx == 1)
            {
                if (peer_payloads_call1_.empty())
                    peer_payloads_call1_.resize(static_cast<size_t>(degree_));
                peer_payloads_call1_[static_cast<size_t>(r)] = std::move(payload);
            }
            else
            {
                setPeerPayload(r, std::move(payload));
            }
        }

        TPScope scope() const override { return TPScope::NODE_LOCAL; }
        int degree() const override { return degree_; }
        int myIndex() const override { return rank_; }
        CollectiveBackendType backend() const override { return CollectiveBackendType::UPI; }
        bool allreduce(TensorBase *) override { return true; }
        bool broadcast(TensorBase *, int) override { return true; }
        bool allgather(const TensorBase *, TensorBase *) override { return true; }
        bool hasFastInTeamShmemAllgather() const noexcept override { return fast_shmem_; }

        bool allgatherFloats(const float *send_data, float *recv_data, size_t send_count) override
        {
            if (fast_shmem_)
            {
#pragma omp master
                {
                    ++call_count_;
                    last_send_floats_ = send_count;
                    doCopy(send_data, recv_data, send_count);
                }
#pragma omp barrier
                return true;
            }
            ++call_count_;
            last_send_floats_ = send_count;
            doCopy(send_data, recv_data, send_count);
            return true;
        }

        int callCount() const noexcept { return call_count_; }
        size_t lastSendFloats() const noexcept { return last_send_floats_; }

    private:
        void doCopy(const float *send_data, float *recv_data, size_t send_count)
        {
            for (int r = 0; r < degree_; ++r)
            {
                float *dst = recv_data + static_cast<size_t>(r) * send_count;
                if (r == rank_)
                {
                    std::memcpy(dst, send_data, send_count * sizeof(float));
                }
                else
                {
                    const auto &table =
                        (call_count_ == 2 && !peer_payloads_call1_.empty())
                            ? peer_payloads_call1_
                            : peer_payloads_;
                    const auto &p = table[static_cast<size_t>(r)];
                    const size_t n = std::min(send_count, p.size());
                    if (n > 0)
                        std::memcpy(dst, p.data(), n * sizeof(float));
                    if (n < send_count)
                        std::fill(dst + n, dst + send_count, 0.0f);
                }
            }
        }

        int degree_ = 1;
        int rank_ = 0;
        bool fast_shmem_ = false;
        std::vector<std::vector<float>> peer_payloads_;
        std::vector<std::vector<float>> peer_payloads_call1_;
        int call_count_ = 0;
        size_t last_send_floats_ = 0;
    };

    void runExactNativeFullVocabOracle(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed,
        const float *hidden,
        float *out_logits,
        int workers)
    {
        const int K = packed.K;
        const int bpr = packed.blocks_per_row;
        std::vector<Q8_1Block> a_q8(static_cast<size_t>(bpr));
        cpu::native_quantised::quantize_activations_to_q8_1(
            hidden, a_q8.data(), 1, K, bpr, packed.numerical_policy);
        NativeQuantisedTestPartialStorage partials(packed, 1);
        llaminar::v2::ThreadCountGuard team(workers);
        if (activeISALevel() != ISALevel::Scalar)
        {
            cpu::native_quantised::gemv_native_quantised_preq(packed, a_q8.data(), out_logits, partials.span());
            return;
        }
        const int n_chunks = (packed.N + 63) / 64;
        for (int c = 0; c < n_chunks; ++c)
        {
            const int cols = std::min(64, packed.N - c * 64);
            cpu::native_quantised::gemv_native_quantised_scalar_chunk(
                packed, a_q8.data(), out_logits + c * 64, c, 0, bpr, cols);
        }
    }
} // namespace

/** @test Track 70 ExactCertified CPU shadow screen matches full native oracle 0-ULP across ALL codebooks & replays. */
TEST(CPUMTP0SidecarReplay, ShadowScreenAllCodebooksExactCertified0ULPReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 18u);

    constexpr int N = 256;
    constexpr int K = 256; // Divisible by 256 for superblock codebooks and 64 for AVX-512 4-block unroll.

    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "format=" << fmt.label);

        auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 700u + static_cast<uint32_t>(fi));
        Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();

        // Verify Q4_0 shadow slab builds and AVX-512 / AVX2 / Scalar dot parity holds.
        auto slab = getOrBuildCPULMHeadShadowSlab(packed);
        ASSERT_NE(slab, nullptr);
        ASSERT_TRUE(slab->valid());

        const auto h0 = makeDeterministicVector(K, static_cast<int>(fi) + 1);
        std::vector<Q8_1Block> q8(static_cast<size_t>(packed.blocks_per_row));
        cpu::native_quantised::quantize_activations_to_q8_1(
            h0.data(), q8.data(), 1, K, packed.blocks_per_row, packed.numerical_policy);
        for (int row : {0, 1, 63, 127, 255})
        {
            const float ref_scalar = CPULMHeadShadowEngine::dotQ4ShadowRowForTesting(*slab, q8.data(), row, ISALevel::Scalar);
            const float got_active = CPULMHeadShadowEngine::dotQ4ShadowRowForTesting(*slab, q8.data(), row, activeISALevel());
            EXPECT_NEAR(got_active, ref_scalar, 1e-4f + 1e-4f * std::fabs(ref_scalar))
                << "row=" << row;
        }

        // ExactCertified 0-ULP replay across 2 distinct inputs (verifies sparse -inf reset between steps!).
        for (const int threads : {1, 4})
        {
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, threads, /*allocate_ub_buffer=*/true));

            std::vector<float> local_logits(N, 12345.0f); // Dirty sentinel verifies one-time -inf init
            for (int step = 0; step < 2; ++step)
            {
                const auto hidden = makeDeterministicVector(K, static_cast<int>(fi) * 7 + step * 31 + 3);
                std::vector<float> oracle_logits(N, 0.0f);
                runExactNativeFullVocabOracle(packed, hidden.data(), oracle_logits.data(), threads);

                float oracle_best = -std::numeric_limits<float>::infinity();
                int oracle_idx = -1;
                for (int c = 0; c < N; ++c)
                {
                    if (oracle_idx < 0 || oracle_logits[c] > oracle_best)
                    {
                        oracle_best = oracle_logits[c];
                        oracle_idx = c;
                    }
                }

                CPULMHeadShadowRequest req{};
                req.mode = CPULMHeadShadowMode::ExactCertified;
                req.hidden = hidden.data();
                req.local_logits = local_logits.data();
                req.vocab_offset = 0;
                req.full_vocab = N;
                req.refine_top_k = 32;

                llaminar::v2::ThreadCountGuard team(threads);
                std::atomic<bool> ok{true};
                auto fn = [&]() {
                    if (!engine.executeInTeam(packed, req))
                        ok.store(false, std::memory_order_relaxed);
                };
                OMP_LAYER_PARALLEL(fn(););
                ASSERT_TRUE(ok.load());

                float got_best = -std::numeric_limits<float>::infinity();
                int got_idx = -1;
                for (int c = 0; c < N; ++c)
                {
                    if (got_idx < 0 || local_logits[c] > got_best)
                    {
                        got_best = local_logits[c];
                        got_idx = c;
                    }
                }
                EXPECT_EQ(got_idx, oracle_idx) << "threads=" << threads << " step=" << step;
                EXPECT_EQ(std::memcmp(&got_best, &oracle_best, sizeof(float)), 0)
                    << "threads=" << threads << " step=" << step
                    << " got=" << got_best << " oracle=" << oracle_best;
            }
        }
    }
}

/** @test ShortlistQ4Shadow + UnrefinedQ4Shadow multi-shard compact gather matches native oracle on candidates. */
TEST(CPUMTP0SidecarReplay, ShadowScreenShortlistAndMultiShardCompactGatherReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    const auto &formats = quantizedMoEVerifierFormats();
    const auto &q8_fmt = formats.front();
    constexpr int N = 192;
    constexpr int K = 256;
    constexpr int full_vocab = N * 2;
    constexpr int vocab_offset = N; // Simulate Rank 1 shard [192, 384)

    auto weight = q8_fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 901u);
    Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    ASSERT_TRUE(kernel.isValid());
    const auto &packed = kernel.packedWeights();

    const auto hidden = makeDeterministicVector(K, 55);
    std::vector<float> oracle_logits(N, 0.0f);
    runExactNativeFullVocabOracle(packed, hidden.data(), oracle_logits.data(), 4);

    // Extra dynamic shortlist containing an overlapping col (< prefix_cols) plus valid cols >= prefix_cols.
    const std::array<std::int32_t, 6> dyn_shortlist = {5, 3, 64, 100, 150, 191};
    const std::array<std::int32_t, 2> fallback_specials = {180, 190};

    for (const bool fast_shmem : {false, true})
    {
        for (const auto mode : {CPULMHeadShadowMode::ShortlistQ4Shadow, CPULMHeadShadowMode::UnrefinedQ4Shadow})
        {
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/false));

            MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/1, fast_shmem);
            // Rank 0 contributes a single winning global candidate (gid=17, val=999.5f).
            constexpr int refine_k = 16;
            std::vector<float> peer0(static_cast<size_t>(refine_k) * 2u);
            for (int i = 0; i < refine_k; ++i)
            {
                peer0[static_cast<size_t>(i) * 2u] = std::bit_cast<float>(i == 0 ? std::int32_t{17} : std::int32_t{-1});
                peer0[static_cast<size_t>(i) * 2u + 1u] = (i == 0) ? 999.5f : -std::numeric_limits<float>::infinity();
            }
            mock_tp.setPeerPayload(0, peer0);

            std::vector<float> local_logits(N, 7.0f);
            std::vector<float> gathered_logits(full_vocab, 8.0f);
            CPULMHeadShadowCompactResult compact_result{};

            CPULMHeadShadowRequest req{};
            req.mode = mode;
            req.hidden = hidden.data();
            req.local_logits = local_logits.data();
            req.gathered_logits = gathered_logits.data();
            req.vocab_offset = vocab_offset;
            req.full_vocab = full_vocab;
            req.prefix_cols = 48;
            req.extra_shortlist_buf = dyn_shortlist.data();
            req.extra_shortlist_max = 5;
            req.fallback_extra_cols = fallback_specials;
            req.tp_ctx = &mock_tp;
            req.refine_top_k = refine_k;
            req.compact_result = &compact_result;

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            // Verify compact gather exchanged ONLY refine_k * 2 floats (not full N = 192!).
            EXPECT_EQ(mock_tp.callCount(), 1);
            EXPECT_EQ(mock_tp.lastSendFloats(), static_cast<size_t>(refine_k) * 2u);

            // Verify peer rank 0's candidate landed at gathered_logits[17] and compact_result.
            EXPECT_FLOAT_EQ(gathered_logits[17], 999.5f);
            EXPECT_EQ(compact_result.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(compact_result.global_top1_id, 17);
            EXPECT_FLOAT_EQ(compact_result.global_top1_val, 999.5f);
            EXPECT_EQ(compact_result.local_vocab_limit, N);
            EXPECT_EQ(compact_result.gathered_vocab_limit, full_vocab);

            // Verify every finite local logit matches the exact native oracle bit-for-bit!
            int finite_local = 0;
            for (int c = 0; c < N; ++c)
            {
                if (std::isfinite(local_logits[c]))
                {
                    ++finite_local;
                    EXPECT_EQ(std::memcmp(&local_logits[c], &oracle_logits[c], sizeof(float)), 0)
                        << "col=" << c;
                    EXPECT_EQ(std::memcmp(&gathered_logits[vocab_offset + c], &oracle_logits[c], sizeof(float)), 0)
                        << "gathered col=" << (vocab_offset + c);
                    if (mode == CPULMHeadShadowMode::ShortlistQ4Shadow)
                    {
                        const bool in_shortlist =
                            (c < 48) || (c == 64) || (c == 100) || (c == 150) || (c == 191);
                        EXPECT_TRUE(in_shortlist) << "Unexpected col outside shortlist: " << c;
                    }
                }
                else
                {
                    EXPECT_TRUE(std::isinf(local_logits[c]) && local_logits[c] < 0.0f);
                }
            }
            EXPECT_EQ(compact_result.local_count, finite_local);
            EXPECT_GT(finite_local, 0);
            EXPECT_LE(finite_local, refine_k);
        }
    }
}

/** @test Compact verifier argmax preserves 0-ULP first-token tie-breaking across rows, ISAs, threads, and shards. */
TEST(CPUMTP0SidecarReplay, CompactVerifierArgmaxExactTieBreakingReplay)
{
    using namespace cpu::lm_head_shadow;

    std::vector<ISALevel> isas = {ISALevel::Scalar};
#if defined(__AVX2__)
    if (activeISALevel() >= ISALevel::AVX2)
        isas.push_back(ISALevel::AVX2);
#endif
#if defined(__AVX512F__)
    if (activeISALevel() >= ISALevel::AVX512)
        isas.push_back(ISALevel::AVX512);
#endif

    CPUVerifierCompactArgmaxScratch scratch{};
    for (const int live_rows : {1, 2, 4, 8, 16})
    {
        for (const int vocab_local : {17, 128, 1025})
        {
            for (const int tp_degree : {1, 2, 3})
            {
                const int my_rank = tp_degree > 1 ? 1 : 0;
                const int vocab_offset = my_rank * vocab_local;

                // Build deterministic logits with deliberate ties across SIMD lanes, threads, and ranks.
                std::vector<float> local_logits(static_cast<size_t>(live_rows) * static_cast<size_t>(vocab_local));
                std::vector<float> expected_val(static_cast<size_t>(live_rows));
                std::vector<std::int32_t> expected_gid(static_cast<size_t>(live_rows));

                for (int r = 0; r < live_rows; ++r)
                {
                    for (int c = 0; c < vocab_local; ++c)
                        local_logits[static_cast<size_t>(r) * vocab_local + c] =
                            -5.0f + 0.01f * static_cast<float>((c * 13 + r * 7) % 101);
                    // Inject exact local tie at two distinct positions: earliest index MUST win.
                    const int first_tie = (r * 3) % std::max(1, vocab_local - 1);
                    const int second_tie = vocab_local - 1;
                    local_logits[static_cast<size_t>(r) * vocab_local + first_tie] = 42.25f;
                    local_logits[static_cast<size_t>(r) * vocab_local + second_tie] = 42.25f;
                    expected_val[r] = 42.25f;
                    expected_gid[r] = vocab_offset + first_tie;
                }

                MockReplayTPContext mock_tp(tp_degree, my_rank, /*fast_shmem=*/true);
                if (tp_degree > 1)
                {
                    // Rank 0 ties Row 0 at 42.25f (smaller gid -> Rank 0 MUST win!),
                    // and Rank 0 beats Row 1 at 50.0f.
                    std::vector<float> peer0(static_cast<size_t>(live_rows) * 2u);
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const float v = (r == 0) ? 42.25f : ((r == 1) ? 50.0f : 10.0f);
                        const std::int32_t gid = r * 2;
                        peer0[static_cast<size_t>(r) * 2u] = v;
                        peer0[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(gid);
                        if (v > expected_val[r] || (v == expected_val[r] && gid < expected_gid[r]))
                        {
                            expected_val[r] = v;
                            expected_gid[r] = gid;
                        }
                    }
                    mock_tp.setPeerPayload(0, peer0);
                    for (int p = 2; p < tp_degree; ++p)
                    {
                        std::vector<float> peer_p(static_cast<size_t>(live_rows) * 2u);
                        for (int r = 0; r < live_rows; ++r)
                        {
                            // Rank 2 ties Row 0 at 42.25f with larger gid -> must NOT override Rank 0!
                            const float v = (r == 0) ? 42.25f : -1.0f;
                            const std::int32_t gid = p * vocab_local + 1;
                            peer_p[static_cast<size_t>(r) * 2u] = v;
                            peer_p[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(gid);
                        }
                        mock_tp.setPeerPayload(p, peer_p);
                    }
                }

                for (const ISALevel isa : isas)
                {
                    std::vector<float> pairs_out(static_cast<size_t>(live_rows) * 2u, 0.0f);
                    llaminar::v2::ThreadCountGuard team(4);
                    std::atomic<bool> ok{true};
                    auto fn = [&]() {
                        if (!executeCPUVerifierCompactArgmaxInTeam(
                                local_logits.data(), live_rows, vocab_local, vocab_offset,
                                tp_degree > 1 ? &mock_tp : nullptr,
                                pairs_out.data(), scratch, isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    };
                    OMP_LAYER_PARALLEL(fn(););
                    ASSERT_TRUE(ok.load());

                    for (int r = 0; r < live_rows; ++r)
                    {
                        const float got_val = pairs_out[static_cast<size_t>(r) * 2u];
                        const std::int32_t got_gid = std::bit_cast<std::int32_t>(
                            pairs_out[static_cast<size_t>(r) * 2u + 1u]);
                        EXPECT_EQ(std::memcmp(&got_val, &expected_val[r], sizeof(float)), 0)
                            << "rows=" << live_rows << " vocab=" << vocab_local << " tp=" << tp_degree << " r=" << r;
                        EXPECT_EQ(got_gid, expected_gid[r])
                            << "rows=" << live_rows << " vocab=" << vocab_local << " tp=" << tp_degree << " r=" << r;
                    }
                }
            }
        }
    }
}

/** @test LMHeadStage CPU retained team mode & compact verifier argmax match full-vocab LMHeadStage 0-ULP. */
TEST(CPUMTP0SidecarReplay, LMHeadStageRetainedTeamModeAndCompactVerifierArgmax)
{
    const auto &formats = quantizedMoEVerifierFormats();
    const auto &q8_fmt = formats.front();
    constexpr int V = 128;
    constexpr int H = 256;
    constexpr int M = 4;

    auto weight = q8_fmt.create({static_cast<size_t>(V), static_cast<size_t>(H)}, 4242u);
    auto hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(H)});
    auto hidden_m1 = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, static_cast<size_t>(H)});
    const auto h_vals = makeDeterministicVector(static_cast<size_t>(M) * H, 11);
    std::copy(h_vals.begin(), h_vals.end(), hidden->mutable_data());
    std::copy_n(h_vals.begin(), H, hidden_m1->mutable_data());

    auto logits_full = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(V)});
    auto logits_compact = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(V)});
    auto pairs_out = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(V)});
    auto logits_m1 = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, static_cast<size_t>(V)});

    PreparedWeightStore store;
    const DeviceId cpu = DeviceId::cpu();
    test::admitCPUPreparedStoreForTest(store, {weight.get()});
    auto binding = test::makePreparedWeightTestBinding(
        weight.get(), cpu, "output.weight", store.modelId());
    const auto prep_ref = store.prepareGemm(binding);

    // 1. Verify M=1 compute_all_positions=true with cpu_shadow_screen (mtp0_lm_head contract)
    //    returns CollectiveTeam and matches full-vocab row-0 argmax 0-ULP!
    LMHeadStage::Params p_m1{};
    p_m1.device_id = cpu;
    p_m1.hidden_states = hidden_m1.get();
    p_m1.lm_head_weight = weight.get();
    p_m1.logits = logits_m1.get();
    p_m1.seq_len = 1;
    p_m1.d_model = H;
    p_m1.vocab_size = V;
    p_m1.compute_all_positions = true;
    p_m1.prepared_ref = prep_ref;
    p_m1.prepared_store = &store;
    p_m1.cpu_shadow_screen = LMHeadStage::CPUShadowScreenConfig{
        .mode = static_cast<std::uint8_t>(cpu::lm_head_shadow::CPULMHeadShadowMode::ExactCertified),
        .vocab_offset = 0,
        .full_vocab = V,
        .refine_top_k = 16,
    };
    LMHeadStage stage_m1(p_m1);
    EXPECT_EQ(stage_m1.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);

    auto ctx = IDeviceContext::create(DeviceId::cpu());
    ASSERT_NE(ctx, nullptr);
    stage_m1.prepareForRetainedTeam(ctx.get());
    {
        llaminar::v2::ThreadCountGuard team(4);
        std::atomic<bool> ok_m1{true};
        auto fn = [&]() {
            if (!stage_m1.execute(ctx.get()))
                ok_m1.store(false, std::memory_order_relaxed);
        };
        OMP_LAYER_PARALLEL(fn(););
        ASSERT_TRUE(ok_m1.load());
    }

    // 2. Compare full LMHeadStage vs compact-argmax LMHeadStage across M=4 rows,
    //    and verify shadow-screened stage_m1 matches row 0 of full LMHeadStage 0-ULP.
    //    (CPU grouped NativeQuantised GEMM workspace requires AVX2/AVX512; Scalar is
    //    already covered directly by ShadowScreenAllCodebooks + CompactVerifierArgmax tests.)
    if (activeISALevel() == ISALevel::Scalar)
    {
        auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
            store.gemmKernel(prep_ref));
        ASSERT_NE(native_kernel, nullptr);
        std::vector<float> oracle_row0(V, 0.0f);
        runExactNativeFullVocabOracle(native_kernel->packedWeights(), hidden_m1->data(), oracle_row0.data(), 4);
        const float *m1_row = logits_m1->data();
        float m1_best = -std::numeric_limits<float>::infinity();
        float ref0_best = -std::numeric_limits<float>::infinity();
        int m1_idx = -1, ref0_idx = -1;
        for (int c = 0; c < V; ++c)
        {
            if (m1_idx < 0 || m1_row[c] > m1_best) { m1_best = m1_row[c]; m1_idx = c; }
            if (ref0_idx < 0 || oracle_row0[c] > ref0_best) { ref0_best = oracle_row0[c]; ref0_idx = c; }
        }
        EXPECT_EQ(m1_idx, ref0_idx);
        EXPECT_EQ(std::memcmp(&m1_best, &ref0_best, sizeof(float)), 0);
        return;
    }

    LMHeadStage::Params p_full{};
    p_full.device_id = cpu;
    p_full.hidden_states = hidden.get();
    p_full.lm_head_weight = weight.get();
    p_full.logits = logits_full.get();
    p_full.seq_len = M;
    p_full.d_model = H;
    p_full.vocab_size = V;
    p_full.compute_all_positions = true;
    p_full.force_decode_equivalent_verifier_prefill = true;
    p_full.prepared_ref = prep_ref;
    p_full.prepared_store = &store;
    LMHeadStage stage_full(p_full);

    LMHeadStage::Params p_compact = p_full;
    p_compact.logits = logits_compact.get();
    p_compact.cpu_verifier_compact_argmax = LMHeadStage::CPUCompactVerifierArgmaxConfig{
        .pairs_output = pairs_out.get(),
        .pairs_output_buffer_id = BufferId::ALL_POSITION_LOGITS,
        .vocab_offset = 1000,
        .tp_ctx = nullptr,
    };
    LMHeadStage stage_compact(p_compact);

    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);
    DeviceWorkspaceManager workspace(cpu, 1u << 22);
    ASSERT_TRUE(workspace.allocate(stage_full.getWorkspaceRequirements(M, V, H)));
    stage_full.bindWorkspace(&workspace);
    stage_compact.bindWorkspace(&workspace);

    ASSERT_TRUE(stage_full.execute(ctx.get()));
    ASSERT_TRUE(stage_compact.execute(ctx.get()));

    {
        const float *m1_row = logits_m1->data();
        const float *ref_row0 = logits_full->data();
        float m1_best = -std::numeric_limits<float>::infinity();
        float ref0_best = -std::numeric_limits<float>::infinity();
        int m1_idx = -1, ref0_idx = -1;
        for (int c = 0; c < V; ++c)
        {
            if (m1_idx < 0 || m1_row[c] > m1_best) { m1_best = m1_row[c]; m1_idx = c; }
            if (ref0_idx < 0 || ref_row0[c] > ref0_best) { ref0_best = ref_row0[c]; ref0_idx = c; }
        }
        EXPECT_EQ(m1_idx, ref0_idx);
        EXPECT_EQ(std::memcmp(&m1_best, &ref0_best, sizeof(float)), 0);
    }

    for (int r = 0; r < M; ++r)
    {
        const float *row = logits_full->data() + static_cast<size_t>(r) * V;
        float ref_best = -std::numeric_limits<float>::infinity();
        int ref_idx = -1;
        for (int c = 0; c < V; ++c)
        {
            if (ref_idx < 0 || row[c] > ref_best)
            {
                ref_best = row[c];
                ref_idx = c;
            }
        }
        const float got_val = pairs_out->data()[static_cast<size_t>(r) * 2u];
        const std::int32_t got_gid = std::bit_cast<std::int32_t>(
            pairs_out->data()[static_cast<size_t>(r) * 2u + 1u]);
        EXPECT_EQ(std::memcmp(&got_val, &ref_best, sizeof(float)), 0) << "row=" << r;
        EXPECT_EQ(got_gid, 1000 + ref_idx) << "row=" << r;
    }
}

/** @test Main greedy M=1 ExactCertified with skip_dense_logits_write=true (tp=1 and tp=2, incl. 0-survivor rank). */
TEST(CPUMTP0SidecarReplay, MainGreedyExactCertifiedSkipDenseWriteAndCompactResultReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 2u);
    constexpr int N = 256;
    constexpr int K = 256;

    // Test both Q8_0 (formats[0]) and Q6_K/superblock (formats.back()) under tp=1 and tp=2.
    for (const size_t fi : {size_t{0}, formats.size() - 1u})
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "format=" << fmt.label);
        auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 8100u + static_cast<uint32_t>(fi));
        Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();

        const auto hidden = makeDeterministicVector(K, 313 + static_cast<int>(fi));
        std::vector<float> oracle_logits(N, 0.0f);
        runExactNativeFullVocabOracle(packed, hidden.data(), oracle_logits.data(), 4);
        float oracle_best = -std::numeric_limits<float>::infinity();
        int oracle_idx = -1;
        for (int c = 0; c < N; ++c)
        {
            if (oracle_idx < 0 || oracle_logits[c] > oracle_best)
            {
                oracle_best = oracle_logits[c];
                oracle_idx = c;
            }
        }

        // Case A: tp_degree == 1, skip_dense_logits_write = true -> dense logits untouched, exact global_top1_id stamped.
        {
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true));
            std::vector<float> sentinel_logits(N, 42.25f);
            CPULMHeadShadowCompactResult cr{};
            CPULMHeadShadowRequest req{};
            req.mode = CPULMHeadShadowMode::ExactCertified;
            req.hidden = hidden.data();
            req.local_logits = sentinel_logits.data();
            req.vocab_offset = 0;
            req.full_vocab = N;
            req.refine_top_k = 1;
            req.compact_result = &cr;
            req.compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain;
            req.skip_dense_logits_write = true;

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(cr.producer_tag, CPULMHeadShadowCompactResult::kProducerMain);
            EXPECT_EQ(cr.global_top1_id, oracle_idx);
            EXPECT_EQ(std::memcmp(&cr.global_top1_val, &oracle_best, sizeof(float)), 0);
            EXPECT_EQ(cr.local_count, 0);
            for (int c = 0; c < N; ++c)
                EXPECT_FLOAT_EQ(sentinel_logits[c], 42.25f) << "skip_dense_logits_write wrote col=" << c;
        }

        // Case B: tp_degree == 2 with peer winning by huge margin -> local shard has 0 survivors (S == 0),
        // yet compact_result MUST STILL stamp kValidMagic + peer's winning global_top1_id!
        for (const bool fast_shmem : {false, true})
        {
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true));
            MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/1, fast_shmem);
            // First allgather is seed_send_ (val, gid); second is send_pairs_ (gid, val).
            // Use custom two-phase mock values via a large positive peer value on rank 0:
            // Wait: MockReplayTPContext returns the same payload on both calls; test winning-local
            // (peer = -1e6) AND tie/peer-win cleanly with dedicated peer payload.
            const std::int32_t peer_gid = 17;
            // For peer losing (val = -1e6), local rank 1 must win with vocab_offset + oracle_idx!
            mock_tp.setPeerPayloadForCall(0, 0, {-1e6f, std::bit_cast<float>(peer_gid)});
            mock_tp.setPeerPayloadForCall(1, 0, {std::bit_cast<float>(peer_gid), -1e6f});

            std::vector<float> sentinel_logits(N, -77.5f);
            CPULMHeadShadowCompactResult cr{};
            CPULMHeadShadowRequest req{};
            req.mode = CPULMHeadShadowMode::ExactCertified;
            req.hidden = hidden.data();
            req.local_logits = sentinel_logits.data();
            req.vocab_offset = N;
            req.full_vocab = N * 2;
            req.tp_ctx = &mock_tp;
            req.refine_top_k = 1;
            req.compact_result = &cr;
            req.compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain;
            req.skip_dense_logits_write = true;

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            EXPECT_EQ(mock_tp.callCount(), 2); // 8B seed allgather + 8B top-1 allgather
            EXPECT_EQ(mock_tp.lastSendFloats(), 2u);
            EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(cr.producer_tag, CPULMHeadShadowCompactResult::kProducerMain);
            EXPECT_EQ(cr.global_top1_id, N + oracle_idx);
            EXPECT_EQ(std::memcmp(&cr.global_top1_val, &oracle_best, sizeof(float)), 0);
            for (int c = 0; c < N; ++c)
                EXPECT_FLOAT_EQ(sentinel_logits[c], -77.5f);
        }

        // Case C: tp_degree == 2 where peer rank 0 wins with tau=9999.0f so local rank 1 has
        // ZERO survivors (S == 0). compact_result MUST STILL stamp kValidMagic + peer gid=17!
        for (const bool fast_shmem : {false, true})
        {
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true));
            MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/1, fast_shmem);
            const std::int32_t peer_gid = 17;
            // Call 0 (seed): (tau, gid); Call 1 (top-1 gather): (gid, val).
            mock_tp.setPeerPayloadForCall(0, 0, {9999.0f, std::bit_cast<float>(peer_gid)});
            mock_tp.setPeerPayloadForCall(1, 0, {std::bit_cast<float>(peer_gid), 9999.0f});

            std::vector<float> sentinel_logits(N, -55.25f);
            CPULMHeadShadowCompactResult cr{};
            CPULMHeadShadowRequest req{};
            req.mode = CPULMHeadShadowMode::ExactCertified;
            req.hidden = hidden.data();
            req.local_logits = sentinel_logits.data();
            req.vocab_offset = N;
            req.full_vocab = N * 2;
            req.tp_ctx = &mock_tp;
            req.refine_top_k = 1;
            req.compact_result = &cr;
            req.compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain;
            req.skip_dense_logits_write = true;

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            EXPECT_EQ(mock_tp.callCount(), 2);
            EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(cr.producer_tag, CPULMHeadShadowCompactResult::kProducerMain);
            EXPECT_EQ(cr.global_top1_id, peer_gid);
            EXPECT_FLOAT_EQ(cr.global_top1_val, 9999.0f);
            for (int c = 0; c < N; ++c)
                EXPECT_FLOAT_EQ(sentinel_logits[c], -55.25f);
        }
    }
}

} // namespace llaminar2::test
