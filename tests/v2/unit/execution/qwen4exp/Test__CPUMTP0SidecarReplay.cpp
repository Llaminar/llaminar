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
            EXPECT_EQ(mock_tp.lastSendFloats(), 2u);
            EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(cr.producer_tag, CPULMHeadShadowCompactResult::kProducerMain);
            EXPECT_EQ(cr.global_top1_id, peer_gid);
            EXPECT_FLOAT_EQ(cr.global_top1_val, 9999.0f);
            for (int c = 0; c < N; ++c)
                EXPECT_FLOAT_EQ(sentinel_logits[c], -55.25f);
        }
    }
}

/** @test Multi-row ExactCertified Q4_0 shadow screen 0-ULP parity across ALL 18+ codebooks and M=1..16. */
TEST(CPUMTP0SidecarReplay, MultiRowExactCertifiedAllCodebooksAndRowsReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_FALSE(formats.empty());
    constexpr int K = 256;

    // 1. Sweep ALL supported NativeQuantised codebooks at M=6 (and odd non-16-aligned vocab N=250).
    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        const int N = (fi % 3u == 0u) ? 250 : 256;
        constexpr int M = 6;
        SCOPED_TRACE(::testing::Message() << "format=" << fmt.label << " N=" << N << " M=" << M);

        auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 9200u + static_cast<uint32_t>(fi));
        Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();

        const auto hidden = makeDeterministicVector(static_cast<size_t>(M) * K, 503 + static_cast<int>(fi));
        std::vector<float> oracle_best(M, -std::numeric_limits<float>::infinity());
        std::vector<int> oracle_idx(M, -1);
        for (int r = 0; r < M; ++r)
        {
            std::vector<float> row_logits(N, 0.0f);
            runExactNativeFullVocabOracle(
                packed, hidden.data() + static_cast<size_t>(r) * K, row_logits.data(), 4);
            for (int c = 0; c < N; ++c)
            {
                if (oracle_idx[r] < 0 || row_logits[c] > oracle_best[r])
                {
                    oracle_best[r] = row_logits[c];
                    oracle_idx[r] = c;
                }
            }
        }

        CPULMHeadShadowEngine engine;
        ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true, /*max_rows=*/M));
        std::vector<float> pairs_out(static_cast<size_t>(M) * 2u, 0.0f);
        CPULMHeadShadowMultiRowRequest req{};
        req.hidden = hidden.data();
        req.live_rows = M;
        req.vocab_offset = 128;
        req.full_vocab = 128 + N;
        req.pairs_output = pairs_out.data();

        llaminar::v2::ThreadCountGuard team(4);
        std::atomic<bool> ok{true};
        auto fn = [&]() {
            if (!engine.executeMultiRowExactInTeam(packed, req))
                ok.store(false, std::memory_order_relaxed);
        };
        OMP_LAYER_PARALLEL(fn(););
        ASSERT_TRUE(ok.load());

        for (int r = 0; r < M; ++r)
        {
            const float got_val = pairs_out[static_cast<size_t>(r) * 2u];
            const std::int32_t got_gid = std::bit_cast<std::int32_t>(pairs_out[static_cast<size_t>(r) * 2u + 1u]);
            EXPECT_EQ(got_gid, 128 + oracle_idx[r]) << "row=" << r;
            EXPECT_EQ(std::memcmp(&got_val, &oracle_best[r], sizeof(float)), 0) << "row=" << r;
        }
    }

    // 2. Sweep full verifier row grid M in {1, 2, 3, 4, 6, 8, 12, 16} (including 2-strip M > 8)
    //    plus repeated dynamic live_rows replay on one prepared M=16 engine (Q8_0 & Q6_K/superblock).
    for (const size_t fi : {size_t{0}, formats.size() - 1u})
    {
        const auto &fmt = formats[fi];
        constexpr int N = 272; // 17 tiles of 16
        auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 9500u + static_cast<uint32_t>(fi));
        Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();

        CPULMHeadShadowEngine engine;
        ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true, /*max_rows=*/16));

        for (const int M : {1, 2, 3, 4, 6, 8, 12, 16, 3, 1})
        {
            SCOPED_TRACE(::testing::Message() << "format=" << fmt.label << " live_rows=" << M);
            const auto hidden = makeDeterministicVector(static_cast<size_t>(M) * K, 701 + M * 13 + static_cast<int>(fi));
            std::vector<float> oracle_best(M, -std::numeric_limits<float>::infinity());
            std::vector<int> oracle_idx(M, -1);
            for (int r = 0; r < M; ++r)
            {
                std::vector<float> row_logits(N, 0.0f);
                runExactNativeFullVocabOracle(
                    packed, hidden.data() + static_cast<size_t>(r) * K, row_logits.data(), 4);
                for (int c = 0; c < N; ++c)
                {
                    if (oracle_idx[r] < 0 || row_logits[c] > oracle_best[r])
                    {
                        oracle_best[r] = row_logits[c];
                        oracle_idx[r] = c;
                    }
                }
            }

            std::vector<float> pairs_out(static_cast<size_t>(M) * 2u, 0.0f);
            CPULMHeadShadowMultiRowRequest req{};
            req.hidden = hidden.data();
            req.live_rows = M;
            req.vocab_offset = 0;
            req.full_vocab = N;
            req.pairs_output = pairs_out.data();

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeMultiRowExactInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            for (int r = 0; r < M; ++r)
            {
                const float got_val = pairs_out[static_cast<size_t>(r) * 2u];
                const std::int32_t got_gid = std::bit_cast<std::int32_t>(pairs_out[static_cast<size_t>(r) * 2u + 1u]);
                EXPECT_EQ(got_gid, oracle_idx[r]) << "row=" << r;
                EXPECT_EQ(std::memcmp(&got_val, &oracle_best[r], sizeof(float)), 0) << "row=" << r;
            }
        }
    }
}

/** @test Multi-row ExactCertified TP=2 (mixed local-win & 0-survivor peer-win) + LMHeadStage zero dense write. */
TEST(CPUMTP0SidecarReplay, MultiRowExactCertifiedTP2AndLMHeadStageZeroDenseWriteReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 2u);
    constexpr int N = 256;
    constexpr int K = 256;
    constexpr int M = 10; // Spans both 8-row strips (8 + 2)!

    // 1. TP=2 with mixed rows: even rows won locally by rank 1, odd rows won by peer rank 0
    //    with huge tau (forcing 0 local survivors on rank 1 for odd rows), plus exact tie-break
    //    where peer rank 0 has smaller gid and equal value on row 2.
    for (const bool fast_shmem : {false, true})
    {
        for (const size_t fi : {size_t{0}, formats.size() - 1u})
        {
            const auto &fmt = formats[fi];
            SCOPED_TRACE(::testing::Message() << "format=" << fmt.label << " fast_shmem=" << fast_shmem);
            auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 9800u + static_cast<uint32_t>(fi));
            Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
            ASSERT_TRUE(kernel.isValid());
            const auto &packed = kernel.packedWeights();

            const auto hidden = makeDeterministicVector(static_cast<size_t>(M) * K, 811 + static_cast<int>(fi));
            std::vector<float> oracle_best(M, -std::numeric_limits<float>::infinity());
            std::vector<int> oracle_idx(M, -1);
            for (int r = 0; r < M; ++r)
            {
                std::vector<float> row_logits(N, 0.0f);
                runExactNativeFullVocabOracle(
                    packed, hidden.data() + static_cast<size_t>(r) * K, row_logits.data(), 4);
                for (int c = 0; c < N; ++c)
                {
                    if (oracle_idx[r] < 0 || row_logits[c] > oracle_best[r])
                    {
                        oracle_best[r] = row_logits[c];
                        oracle_idx[r] = c;
                    }
                }
            }

            MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/1, fast_shmem);
            std::vector<float> peer_seed(static_cast<size_t>(M) * 2u, 0.0f);
            std::vector<float> peer_final(static_cast<size_t>(M) * 2u, 0.0f);
            for (int r = 0; r < M; ++r)
            {
                const std::int32_t peer_gid = 10 + r;
                if (r == 2)
                {
                    // Exact tie with smaller global ID on peer rank 0 -> peer rank 0 MUST win!
                    peer_seed[static_cast<size_t>(r) * 2u] = oracle_best[r];
                    peer_seed[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                    peer_final[static_cast<size_t>(r) * 2u] = oracle_best[r];
                    peer_final[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                }
                else if ((r & 1) != 0)
                {
                    // Peer dominates -> 0 local survivors on rank 1!
                    peer_seed[static_cast<size_t>(r) * 2u] = 9999.0f + static_cast<float>(r);
                    peer_seed[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                    peer_final[static_cast<size_t>(r) * 2u] = 9999.0f + static_cast<float>(r);
                    peer_final[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                }
                else
                {
                    // Local rank 1 wins cleanly.
                    peer_seed[static_cast<size_t>(r) * 2u] = -1e6f;
                    peer_seed[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                    peer_final[static_cast<size_t>(r) * 2u] = -1e6f;
                    peer_final[static_cast<size_t>(r) * 2u + 1u] = std::bit_cast<float>(peer_gid);
                }
            }
            mock_tp.setPeerPayloadForCall(0, 0, peer_seed);
            mock_tp.setPeerPayloadForCall(1, 0, peer_final);

            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true, /*max_rows=*/M));
            std::vector<float> pairs_out(static_cast<size_t>(M) * 2u, 0.0f);
            CPULMHeadShadowMultiRowRequest req{};
            req.hidden = hidden.data();
            req.live_rows = M;
            req.vocab_offset = N;
            req.full_vocab = N * 2;
            req.tp_ctx = &mock_tp;
            req.pairs_output = pairs_out.data();

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            auto fn = [&]() {
                if (!engine.executeMultiRowExactInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(fn(););
            ASSERT_TRUE(ok.load());

            EXPECT_EQ(mock_tp.callCount(), 2); // 1 batched seed AG + 1 batched winner AG
            EXPECT_EQ(mock_tp.lastSendFloats(), static_cast<size_t>(M) * 2u);
            for (int r = 0; r < M; ++r)
            {
                const float got_val = pairs_out[static_cast<size_t>(r) * 2u];
                const std::int32_t got_gid = std::bit_cast<std::int32_t>(pairs_out[static_cast<size_t>(r) * 2u + 1u]);
                if (r == 2)
                {
                    EXPECT_EQ(got_gid, 10 + r) << "tie-break row=" << r;
                    EXPECT_EQ(std::memcmp(&got_val, &oracle_best[r], sizeof(float)), 0);
                }
                else if ((r & 1) != 0)
                {
                    EXPECT_EQ(got_gid, 10 + r) << "peer-win row=" << r;
                    EXPECT_FLOAT_EQ(got_val, 9999.0f + static_cast<float>(r));
                }
                else
                {
                    EXPECT_EQ(got_gid, N + oracle_idx[r]) << "local-win row=" << r;
                    EXPECT_EQ(std::memcmp(&got_val, &oracle_best[r], sizeof(float)), 0);
                }
            }
        }
    }

    // 2. End-to-end LMHeadStage with use_exact_certified_shadow=true:
    //    proves BOTH retained-team (inLexicalWorkshare) AND standalone execute(), partial live_rows,
    //    ZERO dense writes into `logits`, stale compact_result invalidation, and 0-ULP match vs full GEMM!
    {
        const DeviceId cpu = DeviceId::cpu();
        constexpr int V = 256;
        constexpr int H = 256;
        constexpr int PhysM = 8;
        constexpr int LiveM = 5;
        auto weight = formats.back().create({static_cast<size_t>(V), static_cast<size_t>(H)}, 9901u);

        PreparedWeightStore store;
        test::admitCPUPreparedStoreForTest(store, {weight.get()});
        auto binding = test::makePreparedWeightTestBinding(
            weight.get(), cpu, "output.weight", store.modelId());
        const auto prep_ref = store.prepareGemm(binding);

        auto hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{PhysM, H});
        const auto h_vec = makeDeterministicVector(static_cast<size_t>(PhysM) * H, 997);
        std::memcpy(hidden->mutable_data(), h_vec.data(), h_vec.size() * sizeof(float));

        auto logits_full = std::make_unique<FP32Tensor>(std::vector<size_t>{PhysM, V});
        auto logits_sentinel = std::make_unique<FP32Tensor>(std::vector<size_t>{PhysM, V});
        auto pairs_retained = std::make_unique<FP32Tensor>(std::vector<size_t>{PhysM, 2});
        auto pairs_standalone = std::make_unique<FP32Tensor>(std::vector<size_t>{PhysM, 2});
        for (size_t i = 0; i < logits_sentinel->numel(); ++i)
            logits_sentinel->mutable_data()[i] = -33.75f;

        std::int32_t live_count_storage = LiveM;
        const DeviceRowRange partial_range = DeviceRowRange::deviceCounted(PhysM, &live_count_storage);

        LMHeadStage::Params p_full{};
        p_full.device_id = cpu;
        p_full.hidden_states = hidden.get();
        p_full.lm_head_weight = weight.get();
        p_full.logits = logits_full.get();
        p_full.seq_len = PhysM;
        p_full.d_model = H;
        p_full.vocab_size = V;
        p_full.compute_all_positions = true;
        p_full.force_decode_equivalent_verifier_prefill = true;
        p_full.prepared_ref = prep_ref;
        p_full.prepared_store = &store;
        LMHeadStage stage_full(p_full);

        LMHeadStage::Params p_shadow = p_full;
        p_shadow.logits = logits_sentinel.get();
        p_shadow.verifier_row_range = partial_range;
        p_shadow.cpu_verifier_compact_argmax = LMHeadStage::CPUCompactVerifierArgmaxConfig{
            .pairs_output = pairs_retained.get(),
            .pairs_output_buffer_id = BufferId::ALL_POSITION_LOGITS,
            .vocab_offset = 512,
            .full_vocab = 512 + V,
            .tp_ctx = nullptr,
            .use_exact_certified_shadow = true,
        };
        LMHeadStage stage_retained(p_shadow);

        LMHeadStage::Params p_standalone = p_shadow;
        p_standalone.cpu_verifier_compact_argmax->pairs_output = pairs_standalone.get();
        LMHeadStage stage_standalone(p_standalone);

        if (!llaminar2::hasCPUBackend())
            llaminar2::initCPUBackend(-1);
        auto ctx = IDeviceContext::create(cpu);
        ASSERT_NE(ctx, nullptr);

        ASSERT_EQ(stage_retained.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);

        DeviceWorkspaceManager workspace(cpu, 1u << 22);
        WorkspaceRequirements ws_reqs;
        if (activeISALevel() != ISALevel::Scalar)
            ws_reqs = stage_full.getWorkspaceRequirements(PhysM, V, H);
        ws_reqs.buffers.emplace_back(
            kLMHeadCPUShadowCompactResultBufferName,
            sizeof(CPULMHeadShadowCompactResult),
            64,
            true,
            WorkspaceExecutionRegime::Any,
            WorkspaceContentLifetime::SerialGraphFamily);
        ASSERT_TRUE(workspace.allocate(ws_reqs));
        stage_retained.bindWorkspace(&workspace);
        stage_standalone.bindWorkspace(&workspace);

        if (activeISALevel() != ISALevel::Scalar)
        {
            stage_full.bindWorkspace(&workspace);
            ASSERT_TRUE(stage_full.execute(ctx.get()));
        }
        else
        {
            auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
                store.gemmKernel(prep_ref));
            ASSERT_NE(native_kernel, nullptr);
            for (int r = 0; r < LiveM; ++r)
            {
                runExactNativeFullVocabOracle(
                    native_kernel->packedWeights(),
                    hidden->data() + static_cast<size_t>(r) * H,
                    logits_full->mutable_data() + static_cast<size_t>(r) * V,
                    4);
            }
        }

        auto *cr = static_cast<CPULMHeadShadowCompactResult *>(
            workspace.getBuffer(kLMHeadCPUShadowCompactResultBufferName));
        ASSERT_NE(cr, nullptr);
        cr->magic = CPULMHeadShadowCompactResult::kValidMagic;
        cr->producer_tag = CPULMHeadShadowCompactResult::kProducerMain;

        stage_retained.prepareForRetainedTeam(ctx.get());
        {
            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            OMP_LAYER_PARALLEL({
                if (!stage_retained.execute(ctx.get()))
                    ok.store(false, std::memory_order_relaxed);
            });
            ASSERT_TRUE(ok.load());
        }
        EXPECT_EQ(cr->magic, 0u);
        EXPECT_EQ(cr->producer_tag, 0u);

        ASSERT_TRUE(stage_standalone.execute(ctx.get()));

        // Dense logits buffer must be 100% untouched!
        for (size_t i = 0; i < logits_sentinel->numel(); ++i)
            EXPECT_FLOAT_EQ(logits_sentinel->data()[i], -33.75f) << "dense write at idx=" << i;

        for (int r = 0; r < LiveM; ++r)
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
            for (const auto *pairs : {pairs_retained.get(), pairs_standalone.get()})
            {
                const float got_val = pairs->data()[static_cast<size_t>(r) * 2u];
                const std::int32_t got_gid = std::bit_cast<std::int32_t>(
                    pairs->data()[static_cast<size_t>(r) * 2u + 1u]);
                EXPECT_EQ(got_gid, 512 + ref_idx) << "row=" << r;
                EXPECT_EQ(std::memcmp(&got_val, &ref_best, sizeof(float)), 0) << "row=" << r;
            }
        }
    }
}

/**
 * @brief Verify 576B paired-block slab handles odd blocks_per_row (K=96, bpr=3) and
 *        CPURetainedTeamBarrier multi-thread ExactCertified + multi-row replay bit-for-bit.
 */
TEST(CPUMTP0SidecarReplay, Paired576BLayoutOddBprAndRetainedBarrierReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_FALSE(formats.empty());

    constexpr int N = 144; // Non-multiple of 64 (9 tiles16)
    constexpr int LiveM = 5;

    for (int K : {96, 128}) // Odd bpr=3 (576B pair + 288B tail) and even bpr=4 (AVX-512 GPUAligned two-block pack)
    {
        SCOPED_TRACE(::testing::Message() << "K=" << K);
        auto weight = formats[0].create({static_cast<size_t>(N), static_cast<size_t>(K)}, 9001u + static_cast<uint32_t>(K));
        Kernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::GPUAlignedExpert);
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();
        ASSERT_EQ(packed.blocks_per_row, K / 32);

        auto slab = getOrBuildCPULMHeadShadowSlab(packed);
        ASSERT_NE(slab, nullptr);
        ASSERT_TRUE(slab->valid());

        // Verify Scalar vs Active ISA dot parity across every tile boundary on odd/even bpr.
        const auto h_single = makeDeterministicVector(K, 9101 + K);
        std::vector<Q8_1Block> q8(static_cast<size_t>(packed.blocks_per_row));
        cpu::native_quantised::quantize_activations_to_q8_1(
            h_single.data(), q8.data(), 1, K, packed.blocks_per_row, packed.numerical_policy);
        for (int row : {0, 1, 15, 16, 63, 64, 127, 143})
        {
            const float ref_scalar = CPULMHeadShadowEngine::dotQ4ShadowRowForTesting(*slab, q8.data(), row, ISALevel::Scalar);
            const float got_active = CPULMHeadShadowEngine::dotQ4ShadowRowForTesting(*slab, q8.data(), row, activeISALevel());
            EXPECT_NEAR(got_active, ref_scalar, 1e-4f + 1e-4f * std::fabs(ref_scalar)) << "row=" << row;
        }

        // ExactCertified M=1 with skip_dense_logits_write + fast in-team TP gather + retained barrier.
        {
            std::vector<float> oracle_logits(N, 0.0f);
            runExactNativeFullVocabOracle(packed, h_single.data(), oracle_logits.data(), 4);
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

            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true));
            MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/0, /*fast_shmem=*/true);
            mock_tp.setPeerPayloadForCall(0, 1, {-1e6f, std::bit_cast<float>(std::int32_t{N + 3})});
            mock_tp.setPeerPayloadForCall(1, 1, {std::bit_cast<float>(std::int32_t{N + 3}), -1e6f});
            CPULMHeadShadowCompactResult cr{};
            CPULMHeadShadowRequest req{};
            req.mode = CPULMHeadShadowMode::ExactCertified;
            req.hidden = h_single.data();
            req.vocab_offset = 0;
            req.full_vocab = N * 2;
            req.tp_ctx = &mock_tp;
            req.refine_top_k = 1;
            req.compact_result = &cr;
            req.compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain;
            req.skip_dense_logits_write = true;

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            OMP_LAYER_PARALLEL({
                if (!engine.executeInTeam(packed, req))
                    ok.store(false, std::memory_order_relaxed);
            });
            ASSERT_TRUE(ok.load());
            EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
            EXPECT_EQ(cr.global_top1_id, oracle_idx);
            EXPECT_EQ(std::memcmp(&cr.global_top1_val, &oracle_best, sizeof(float)), 0);
        }

        // Multi-row M=5 ExactCertified on odd/even bpr with retained barrier.
        {
            const auto h_multi = makeDeterministicVector(LiveM * K, 9201 + K);
            CPULMHeadShadowEngine engine;
            ASSERT_TRUE(engine.prepare(packed, 4, /*allocate_ub_buffer=*/true, LiveM));
            std::vector<float> pairs(static_cast<size_t>(LiveM) * 2u, 0.0f);
            CPULMHeadShadowMultiRowRequest mreq{};
            mreq.hidden = h_multi.data();
            mreq.live_rows = LiveM;
            mreq.vocab_offset = 100;
            mreq.full_vocab = 100 + N;
            mreq.pairs_output = pairs.data();

            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            OMP_LAYER_PARALLEL({
                if (!engine.executeMultiRowExactInTeam(packed, mreq))
                    ok.store(false, std::memory_order_relaxed);
            });
            ASSERT_TRUE(ok.load());
            for (int r = 0; r < LiveM; ++r)
            {
                std::vector<float> oracle_logits(N, 0.0f);
                runExactNativeFullVocabOracle(packed, h_multi.data() + static_cast<size_t>(r) * K, oracle_logits.data(), 4);
                float best = -std::numeric_limits<float>::infinity();
                int idx = -1;
                for (int c = 0; c < N; ++c)
                {
                    if (idx < 0 || oracle_logits[c] > best)
                    {
                        best = oracle_logits[c];
                        idx = c;
                    }
                }
                const float got_val = pairs[static_cast<size_t>(r) * 2u];
                const std::int32_t got_gid = std::bit_cast<std::int32_t>(pairs[static_cast<size_t>(r) * 2u + 1u]);
                EXPECT_EQ(got_gid, 100 + idx) << "row=" << r;
                EXPECT_EQ(std::memcmp(&got_val, &best, sizeof(float)), 0) << "row=" << r;
            }
        }
    }
}

/**
 * @brief Verify 16-col Q6_K & Q8_0 subchunk exact refinement AND multi-row (chunk, sub_z)
 *        grouped batching (R=1..4) produce 0-ULP bit-identical winners to full native oracle
 *        under both GPUAlignedExpert and BackendNative policies.
 */
TEST(CPUMTP0SidecarReplay, SubchunkQ6KAndQ8MultiRowBatchExact0ULPReplay)
{
    using namespace cpu::lm_head_shadow;
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 2u);

    constexpr int N = 256;
    constexpr int K = 256; // Full Q6_K superblock (8 blocks)
    constexpr int LiveM = 6;

    // Exercise both Q8_0 (formats.front()) and Q6_K superblock (formats.back()) under both policies.
    const std::array<size_t, 2> fmt_indices{0u, formats.size() - 1u};
    const std::array<CPUProjectionNumericalPolicy, 2> policies{
        CPUProjectionNumericalPolicy::GPUAlignedExpert,
        CPUProjectionNumericalPolicy::BackendNative,
    };

    for (size_t fi : fmt_indices)
    {
        const auto &fmt = formats[fi];
        for (CPUProjectionNumericalPolicy pol : policies)
        {
            SCOPED_TRACE(::testing::Message() << "format=" << fmt.label << " policy=" << static_cast<int>(pol));
            auto weight = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 9501u + static_cast<uint32_t>(fi));
            Kernel kernel(weight.get(), 0, -1, pol);
            ASSERT_TRUE(kernel.isValid());
            const auto &packed = kernel.packedWeights();

            // Build 6 verifier rows where rows {0,1,2,3,4} share nearly identical hidden vectors
            // so surviving (chunk, sub_z) units overlap across >= 4 rows, explicitly hitting
            // R=4, R=2, R=1 multi-row subchunk batches!
            const auto base_h = makeDeterministicVector(K, 9601 + static_cast<int>(fi));
            std::vector<float> h_multi(static_cast<size_t>(LiveM) * K);
            for (int r = 0; r < LiveM; ++r)
            {
                float *dst = h_multi.data() + static_cast<size_t>(r) * K;
                if (r < 5)
                {
                    for (int k = 0; k < K; ++k)
                        dst[k] = base_h[static_cast<size_t>(k)] * (1.0f + 0.002f * static_cast<float>(r));
                }
                else
                {
                    const auto alt = makeDeterministicVector(K, 9701 + static_cast<int>(fi));
                    std::memcpy(dst, alt.data(), static_cast<size_t>(K) * sizeof(float));
                }
            }

            // 1) M=1 ExactCertified using 16-col Q6_K/Q8_0 subchunk exact refine.
            {
                CPULMHeadShadowEngine engine_m1;
                ASSERT_TRUE(engine_m1.prepare(packed, 4, /*allocate_ub_buffer=*/true, /*max_rows=*/1));
                std::vector<float> oracle_logits(N, 0.0f);
                runExactNativeFullVocabOracle(packed, h_multi.data(), oracle_logits.data(), 4);
                float best = -std::numeric_limits<float>::infinity();
                int idx = -1;
                for (int c = 0; c < N; ++c)
                {
                    if (idx < 0 || oracle_logits[c] > best)
                    {
                        best = oracle_logits[c];
                        idx = c;
                    }
                }
                CPULMHeadShadowCompactResult cr{};
                CPULMHeadShadowRequest req{};
                req.mode = CPULMHeadShadowMode::ExactCertified;
                req.hidden = h_multi.data();
                req.vocab_offset = 64;
                req.full_vocab = 64 + N;
                req.refine_top_k = 1;
                req.compact_result = &cr;
                req.compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain;
                req.skip_dense_logits_write = true;

                llaminar::v2::ThreadCountGuard team(4);
                std::atomic<bool> ok{true};
                OMP_LAYER_PARALLEL({
                    if (!engine_m1.executeInTeam(packed, req))
                        ok.store(false, std::memory_order_relaxed);
                });
                ASSERT_TRUE(ok.load());
                EXPECT_EQ(cr.magic, CPULMHeadShadowCompactResult::kValidMagic);
                EXPECT_EQ(cr.global_top1_id, 64 + idx);
                EXPECT_EQ(std::memcmp(&cr.global_top1_val, &best, sizeof(float)), 0);
            }

            // 2) M=6 Multi-row ExactCertified using grouped (chunk, sub_z) multi-row batching.
            {
                CPULMHeadShadowEngine engine_mr;
                ASSERT_TRUE(engine_mr.prepare(packed, 4, /*allocate_ub_buffer=*/true, LiveM));
                std::vector<float> pairs(static_cast<size_t>(LiveM) * 2u, 0.0f);
                CPULMHeadShadowMultiRowRequest mreq{};
                mreq.hidden = h_multi.data();
                mreq.live_rows = LiveM;
                mreq.vocab_offset = 128;
                mreq.full_vocab = 128 + N;
                mreq.pairs_output = pairs.data();

                llaminar::v2::ThreadCountGuard team(4);
                std::atomic<bool> ok{true};
                OMP_LAYER_PARALLEL({
                    if (!engine_mr.executeMultiRowExactInTeam(packed, mreq))
                        ok.store(false, std::memory_order_relaxed);
                });
                ASSERT_TRUE(ok.load());
                for (int r = 0; r < LiveM; ++r)
                {
                    std::vector<float> oracle_logits(N, 0.0f);
                    runExactNativeFullVocabOracle(
                        packed, h_multi.data() + static_cast<size_t>(r) * K, oracle_logits.data(), 4);
                    float best = -std::numeric_limits<float>::infinity();
                    int idx = -1;
                    for (int c = 0; c < N; ++c)
                    {
                        if (idx < 0 || oracle_logits[c] > best)
                        {
                            best = oracle_logits[c];
                            idx = c;
                        }
                    }
                    const float got_val = pairs[static_cast<size_t>(r) * 2u];
                    const std::int32_t got_gid = std::bit_cast<std::int32_t>(pairs[static_cast<size_t>(r) * 2u + 1u]);
                    EXPECT_EQ(got_gid, 128 + idx) << "row=" << r;
                    EXPECT_EQ(std::memcmp(&got_val, &best, sizeof(float)), 0) << "row=" << r;
                }
            }
        }
    }
}

/**
 * @test CPU LM-head Q4_0 shadow width gate + NativeCompactArgmax 0-ULP & 8B TP allgather contract.
 * @details Verifies that `isNativeQuantWiderThanQ4Shadow` enables Q4_0 shadow screening ONLY for
 *          formats strictly wider than 18 B / 32 weights (`Q5_*`, `Q6_K`, `Q8_0`), while `Q4_K` and
 *          narrower formats use `NativeCompactArgmax` (0 Q4_0 shadow slab, 0-ULP bit-identical top1,
 *          and fused 8-byte TP argmax allgather in both retained-team and standalone execution).
 */
TEST(CPUMTP0SidecarReplay, NativeCompactArgmaxQ4WidthGateAndZeroULPParity)
{
    using namespace cpu::lm_head_shadow;

    // 1. Width-gate classification across native quantised formats + shadow mode predicates.
    for (const char *narrow : {"Q4_0", "Q4_1", "Q4_K", "IQ4_NL", "IQ4_XS", "MXFP4",
                               "Q3_K", "IQ3_S", "IQ3_XXS", "Q2_K", "IQ2_S", "IQ2_XS", "IQ2_XXS",
                               "IQ1_S", "IQ1_M", "Q2_0"})
    {
        EXPECT_FALSE(isNativeQuantWiderThanQ4Shadow(narrow)) << "format=" << narrow;
    }
    for (const char *wide : {"Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0"})
    {
        EXPECT_TRUE(isNativeQuantWiderThanQ4Shadow(wide)) << "format=" << wide;
    }
    EXPECT_FALSE(isNativeQuantWiderThanQ4Shadow(nullptr));
    EXPECT_FALSE(isNativeQuantWiderThanQ4Shadow("FP32"));

    EXPECT_FALSE(isShadowModeUsingQ4Slab(static_cast<std::uint8_t>(CPULMHeadShadowMode::Disabled)));
    EXPECT_TRUE(isShadowModeUsingQ4Slab(static_cast<std::uint8_t>(CPULMHeadShadowMode::ShortlistQ4Shadow)));
    EXPECT_TRUE(isShadowModeUsingQ4Slab(static_cast<std::uint8_t>(CPULMHeadShadowMode::UnrefinedQ4Shadow)));
    EXPECT_TRUE(isShadowModeUsingQ4Slab(static_cast<std::uint8_t>(CPULMHeadShadowMode::ExactCertified)));
    EXPECT_FALSE(isShadowModeUsingQ4Slab(static_cast<std::uint8_t>(CPULMHeadShadowMode::NativeCompactArgmax)));

    // 2. End-to-end LMHeadStage in NativeCompactArgmax mode on Q4_K (retained-team & standalone, tp=1 & tp=2).
    //    (NativeQuantised GEMM workspace requires AVX2/AVX-512/NEON; Part 1 already covers width-gate logic on Scalar.)
    if (activeISALevel() == ISALevel::Scalar)
        return;

    const auto &formats = quantizedMoEVerifierFormats();
    const auto it = std::find_if(formats.begin(), formats.end(), [](const auto &f) {
        return std::string_view(f.label) == "Q4_K";
    });
    ASSERT_NE(it, formats.end());

    const DeviceId cpu = DeviceId::cpu();
    constexpr int V = 256;
    constexpr int H = 256;
    auto weight = it->create({static_cast<size_t>(V), static_cast<size_t>(H)}, 4242u);

    PreparedWeightStore store;
    test::admitCPUPreparedStoreForTest(store, {weight.get()});
    auto binding = test::makePreparedWeightTestBinding(
        weight.get(), cpu, "output.weight", store.modelId());
    const auto prep_ref = store.prepareGemm(binding);
    auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
        store.gemmKernel(prep_ref));
    ASSERT_NE(native_kernel, nullptr);

    auto hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, static_cast<size_t>(H)});
    const auto h_vec = makeDeterministicVector(H, 733);
    std::memcpy(hidden->mutable_data(), h_vec.data(), h_vec.size() * sizeof(float));

    std::vector<float> oracle_logits(V, 0.0f);
    runExactNativeFullVocabOracle(native_kernel->packedWeights(), hidden->data(), oracle_logits.data(), 4);
    float oracle_best = -std::numeric_limits<float>::infinity();
    int oracle_idx = -1;
    for (int c = 0; c < V; ++c)
    {
        if (oracle_idx < 0 || oracle_logits[c] > oracle_best)
        {
            oracle_best = oracle_logits[c];
            oracle_idx = c;
        }
    }

    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);
    auto ctx = IDeviceContext::create(cpu);
    ASSERT_NE(ctx, nullptr);

    auto logits_buf = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, static_cast<size_t>(V)});
    LMHeadStage::Params base{};
    base.device_id = cpu;
    base.hidden_states = hidden.get();
    base.lm_head_weight = weight.get();
    base.logits = logits_buf.get();
    base.seq_len = 1;
    base.d_model = H;
    base.vocab_size = V;
    base.compute_all_positions = false;
    base.prepared_ref = prep_ref;
    base.prepared_store = &store;
    base.cpu_shadow_screen = LMHeadStage::CPUShadowScreenConfig{
        .mode = static_cast<std::uint8_t>(CPULMHeadShadowMode::NativeCompactArgmax),
        .gathered_logits = nullptr,
        .vocab_offset = 0,
        .full_vocab = V,
        .prefix_cols = 0,
        .refine_top_k = 1,
        .tp_ctx = nullptr,
        .skip_dense_logits_write = true,
        .compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMain,
    };

    LMHeadStage stage_local(base);
    EXPECT_FALSE(stage_local.isCollectiveStage());

    DeviceWorkspaceManager workspace(cpu, 1u << 22);
    WorkspaceRequirements ws_reqs = stage_local.getWorkspaceRequirements(1, V, H);
    if (auto *kconsumer = stage_local.getKernelAsWorkspaceConsumer())
        ws_reqs.merge(kconsumer->getWorkspaceRequirements(1, V, H));
    ASSERT_TRUE(workspace.allocate(ws_reqs));
    stage_local.bindWorkspace(&workspace);

    auto *cr = static_cast<CPULMHeadShadowCompactResult *>(
        workspace.getBuffer(kLMHeadCPUShadowCompactResultBufferName));
    ASSERT_NE(cr, nullptr);

    // 2a) Single-rank retained-team execution matches exact native GEMV 0-ULP.
    EXPECT_EQ(stage_local.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);
    stage_local.prepareForRetainedTeam(ctx.get());
    {
        llaminar::v2::ThreadCountGuard team(4);
        std::atomic<bool> ok{true};
        OMP_LAYER_PARALLEL({
            if (!stage_local.execute(ctx.get()))
                ok.store(false, std::memory_order_relaxed);
        });
        ASSERT_TRUE(ok.load());
    }
    EXPECT_EQ(cr->magic, CPULMHeadShadowCompactResult::kValidMagic);
    EXPECT_EQ(cr->producer_tag, CPULMHeadShadowCompactResult::kProducerMain);
    EXPECT_EQ(cr->global_top1_id, oracle_idx);
    EXPECT_EQ(std::memcmp(&cr->global_top1_val, &oracle_best, sizeof(float)), 0);

    // 2b) TP=2 execution (both retained-team & standalone) uses 8B (2-float) allgather and preserves global argmax.
    for (const bool peer_wins : {false, true})
    {
        MockReplayTPContext mock_tp(/*deg=*/2, /*rank=*/1, /*fast_shmem=*/false);
        const std::int32_t peer_gid = 19;
        const float peer_val = peer_wins ? (oracle_best + 5.0f) : (oracle_best - 5.0f);
        mock_tp.setPeerPayload(0, {peer_val, std::bit_cast<float>(peer_gid)});

        LMHeadStage::Params tp_params = base;
        tp_params.cpu_shadow_screen->vocab_offset = V;
        tp_params.cpu_shadow_screen->full_vocab = V * 2;
        tp_params.cpu_shadow_screen->tp_ctx = &mock_tp;

        LMHeadStage stage_tp(tp_params);
        EXPECT_TRUE(stage_tp.isCollectiveStage());
        stage_tp.bindWorkspace(&workspace);
        stage_tp.prepareForRetainedTeam(ctx.get());
        cr->magic = 0;
        {
            llaminar::v2::ThreadCountGuard team(4);
            std::atomic<bool> ok{true};
            OMP_LAYER_PARALLEL({
                if (!stage_tp.execute(ctx.get()))
                    ok.store(false, std::memory_order_relaxed);
            });
            ASSERT_TRUE(ok.load());
        }
        EXPECT_EQ(mock_tp.callCount(), 1);
        EXPECT_EQ(mock_tp.lastSendFloats(), 2u);
        EXPECT_EQ(cr->magic, CPULMHeadShadowCompactResult::kValidMagic);
        EXPECT_EQ(cr->global_top1_id, peer_wins ? peer_gid : (V + oracle_idx));
        const float want_val = peer_wins ? peer_val : oracle_best;
        EXPECT_EQ(std::memcmp(&cr->global_top1_val, &want_val, sizeof(float)), 0);

        // Standalone non-retained call must match identically.
        cr->magic = 0;
        ASSERT_TRUE(stage_tp.execute(ctx.get()));
        EXPECT_EQ(mock_tp.callCount(), 2);
        EXPECT_EQ(mock_tp.lastSendFloats(), 2u);
        EXPECT_EQ(cr->magic, CPULMHeadShadowCompactResult::kValidMagic);
        EXPECT_EQ(cr->global_top1_id, peer_wins ? peer_gid : (V + oracle_idx));
        EXPECT_EQ(std::memcmp(&cr->global_top1_val, &want_val, sizeof(float)), 0);
    }
}

} // namespace llaminar2::test
