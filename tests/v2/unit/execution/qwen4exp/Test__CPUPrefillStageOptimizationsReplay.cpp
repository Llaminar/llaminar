/**
 * @file Test__CPUPrefillStageOptimizationsReplay.cpp
 * @brief Multi-ISA (Scalar / AVX2 / AVX-512) bit-exact replay proofs for CPU prefill stage optimizations.
 *
 * Covers:
 *   1. Q16_1 block quantization (BLOCK_32 / BLOCK_64 / BLOCK_128, full & partial tails,
 *      exact half-integer & extreme edge values) — 0-ULP bit-exact vs scalar std::round oracle.
 *   2. Direct zero-alloc CPURingKVCache<Q16_1, Q16_1> FP32 append via KVCacheAppendStage
 *      (HEAD_MAJOR & POSITION_MAJOR, ring wrap, rows > capacity, grouped verifier with
 *      position-major & head-major sources, batched multi-request, V_dequant_out, PerfStats).
 *   3. GatedRMSNormStage (norm_dim=128 fast path & general path, gamma_period cycling,
 *      Identity / SiLU / Sigmoid, subtract_one={false,true}, in-place, serial vs grouped bit-exact).
 *   4. CPUMoEKernel::sharedExpertGate & sharedExpertGateAddFromTensors (4-row chunking,
 *      4x-unrolled scale/add, odd seq_len & d_model tails, 0-ULP vs primitives::vec_dot + 2-rounding).
 *   5. CPUQwen4ExpKernels::residualExpand & commitConvHistory across rows={0,1,2,7,437}.
 */

#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "kernels/cpu/primitives/VectorPrimitives.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "tensors/Q16QuantizeSIMD.h"
#include "tensors/Tensors.h"
#include "utils/CPUFeatures.h"
#include "utils/MPIContext.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace llaminar2;

namespace
{
    std::vector<float> makeDeterministicFloats(size_t count, int seed)
    {
        std::vector<float> out(count);
        uint32_t s = static_cast<uint32_t>(seed) * 2654435761u + 17u;
        for (size_t i = 0; i < count; ++i)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            const int32_t centered = static_cast<int32_t>(s & 0xFFFFu) - 32768;
            out[i] = static_cast<float>(centered) / 4096.0f;
        }
        return out;
    }

    template <typename BlockType>
    void verifyQ16BlockBitExact(const std::vector<float> &src, size_t count)
    {
        BlockType ref{};
        BlockType got{};
        std::memset(&ref, 0xA5, sizeof(ref));
        std::memset(&got, 0x5A, sizeof(got));

        q16_detail::quantizeQ16BlockScalar(src.data(), ref, count);
        q16_detail::quantizeQ16Block(src.data(), got, count, activeISALevel());

        EXPECT_EQ(std::memcmp(&ref.d, &got.d, sizeof(float)), 0);
        EXPECT_EQ(ref.sum_qs, got.sum_qs);
        EXPECT_EQ(std::memcmp(ref.qs, got.qs, sizeof(ref.qs)), 0);
    }

    std::unique_ptr<Q16_1Tensor> scalarQuantizeToQ16(
        const float *src, size_t rows, size_t cols, Q16BlockSize block_size)
    {
        auto out = std::make_unique<Q16_1Tensor>(std::vector<size_t>{rows, cols}, block_size);
        const size_t total = rows * cols;
        const size_t bs = q16_block_size_elements(block_size);
        const size_t n_blocks = (total + bs - 1u) / bs;
        auto encode = [&]<typename BlockType>() {
            auto *blocks = static_cast<BlockType *>(out->raw_mutable_data());
            for (size_t b = 0; b < n_blocks; ++b)
            {
                const size_t off = b * bs;
                const size_t cnt = std::min(bs, total - off);
                q16_detail::quantizeQ16BlockScalar(src + off, blocks[b], cnt);
            }
        };
        switch (block_size)
        {
        case Q16BlockSize::BLOCK_32: encode.template operator()<Q16_1Block>(); break;
        case Q16BlockSize::BLOCK_64: encode.template operator()<Q16_1Block_64>(); break;
        case Q16BlockSize::BLOCK_128: encode.template operator()<Q16_1Block_128>(); break;
        }
        return out;
    }
} // namespace

/** @test Q16_1 SIMD block quantization is 0-ULP bit-identical to scalar std::round across all block sizes & edges. */
TEST(CPUPrefillStageOptimizationsReplay, Q16BlockQuantizeBitExactAcrossBlockSizesAndEdgeValues)
{
    auto run_block_type = []<typename BlockType>() {
        constexpr size_t kBS = BlockType::BLOCK_SIZE;
        // 1. Exact half-integer & nextafter boundary probe (d == 1.0f when max_abs == 32767.0f).
        {
            std::vector<float> edge(kBS, 0.0f);
            edge[0] = 32767.0f;
            edge[1] = -32767.0f;
            const float half_down = std::nextafter(0.5f, 0.0f);
            const float half_up = std::nextafter(0.5f, 1.0f);
            const std::vector<float> specials = {
                0.0f, -0.0f, 0.5f, -0.5f, half_down, -half_down, half_up, -half_up,
                1.5f, -1.5f, 2.5f, -2.5f, 3.5f, -3.5f, 32766.5f, -32766.5f,
                std::nextafter(32766.5f, 0.0f), -std::nextafter(32766.5f, 0.0f),
                std::nextafter(1.5f, 0.0f), -std::nextafter(1.5f, 0.0f),
                12345.5f, -12345.5f, 1e-12f, -1e-12f
            };
            for (size_t i = 0; i < specials.size() && (2u + i) < kBS; ++i)
                edge[2u + i] = specials[i];
            verifyQ16BlockBitExact<BlockType>(edge, kBS);
        }

        // 2. All-zero & sub-threshold blocks.
        {
            std::vector<float> zeros(kBS, 0.0f);
            verifyQ16BlockBitExact<BlockType>(zeros, kBS);
            std::vector<float> tiny(kBS, 1e-12f);
            tiny[kBS / 2u] = -5e-11f;
            verifyQ16BlockBitExact<BlockType>(tiny, kBS);
        }

        // 3. Random full & partial blocks across multiple scales.
        for (int seed = 1; seed <= 5; ++seed)
        {
            const auto vals = makeDeterministicFloats(kBS, seed * 101 + static_cast<int>(kBS));
            for (const size_t count : {size_t(1), size_t(7), size_t(15), size_t(16), size_t(17),
                                       kBS - 1u, kBS})
            {
                if (count <= kBS)
                    verifyQ16BlockBitExact<BlockType>(vals, count);
            }
        }
    };

    run_block_type.template operator()<Q16_1Block>();
    run_block_type.template operator()<Q16_1Block_64>();
    run_block_type.template operator()<Q16_1Block_128>();
}

/** @test Direct zero-alloc FP32->Q16_1 ring append matches scalar oracle across layouts, wrap, verifier & batching. */
TEST(CPUPrefillStageOptimizationsReplay, DirectQ16RingAppendBitExactAcrossLayoutsWrapAndVerifier)
{
    MPIContext mpi(0, 1);
    CPUDeviceContext ctx(DeviceId::cpu(), 1);

    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int head_dim : {32, 64, 128, 256})
        {
            const int n_kv_heads = 2;
            const int kv_dim = n_kv_heads * head_dim;
            const int max_seq_len = 48;
            const Q16BlockSize bs = optimal_q16_block_size(head_dim);

            for (const KVCacheLayoutMode layout :
                 {KVCacheLayoutMode::HEAD_MAJOR, KVCacheLayoutMode::POSITION_MAJOR})
            {
                CPURingKVCacheQ16_1 direct_cache(
                    mpi, 1, 1, max_seq_len, n_kv_heads, head_dim, DeviceId::cpu(), layout);
                CPURingKVCacheQ16_1 oracle_cache(
                    mpi, 1, 1, max_seq_len, n_kv_heads, head_dim, DeviceId::cpu(), layout);

                // Exercise M=1, M=19, M=35 (wraps 48-slot ring!), and M=60 (> max_seq_len).
                int seed = head_dim * 13 + (layout == KVCacheLayoutMode::HEAD_MAJOR ? 1 : 2);
                for (const int chunk_rows : {1, 19, 35, 60})
                {
                    const auto k_vals = makeDeterministicFloats(static_cast<size_t>(chunk_rows * kv_dim), ++seed);
                    const auto v_vals = makeDeterministicFloats(static_cast<size_t>(chunk_rows * kv_dim), ++seed);

                    FP32Tensor k_fp32({static_cast<size_t>(chunk_rows), static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                    FP32Tensor v_fp32({static_cast<size_t>(chunk_rows), static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                    std::memcpy(k_fp32.mutable_data(), k_vals.data(), k_vals.size() * sizeof(float));
                    std::memcpy(v_fp32.mutable_data(), v_vals.data(), v_vals.size() * sizeof(float));

                    KVCacheAppendStage::Params params;
                    params.device_id = DeviceId::cpu();
                    params.K = &k_fp32;
                    params.V = &v_fp32;
                    params.kv_cache = &direct_cache;
                    params.layer_idx = 0;
                    params.seq_idx = 0;
                    params.num_tokens = chunk_rows;
                    params.head_dim = head_dim;
                    KVCacheAppendStage stage(params);
                    ASSERT_TRUE(stage.execute(&ctx));

                    auto k_q16 = scalarQuantizeToQ16(k_vals.data(), static_cast<size_t>(chunk_rows),
                                                     static_cast<size_t>(kv_dim), bs);
                    auto v_q16 = scalarQuantizeToQ16(v_vals.data(), static_cast<size_t>(chunk_rows),
                                                     static_cast<size_t>(kv_dim), bs);
                    ASSERT_TRUE(oracle_cache.append_kv(0, 0, k_q16.get(), v_q16.get(), chunk_rows));

                    ASSERT_EQ(direct_cache.get_cached_tokens(0, 0), oracle_cache.get_cached_tokens(0, 0));
                    ASSERT_EQ(direct_cache.ring_head(0, 0), oracle_cache.ring_head(0, 0));

                    const ITensor *dk = direct_cache.get_k(0, 0);
                    const ITensor *dv = direct_cache.get_v(0, 0);
                    const ITensor *ok = oracle_cache.get_k(0, 0);
                    const ITensor *ov = oracle_cache.get_v(0, 0);
                    ASSERT_EQ(dk->size_bytes(), ok->size_bytes());
                    ASSERT_EQ(dv->size_bytes(), ov->size_bytes());
                    EXPECT_EQ(std::memcmp(dk->raw_data(), ok->raw_data(), dk->size_bytes()), 0)
                        << "K mismatch threads=" << threads << " head_dim=" << head_dim
                        << " layout=" << static_cast<int>(layout) << " rows=" << chunk_rows;
                    EXPECT_EQ(std::memcmp(dv->raw_data(), ov->raw_data(), dv->size_bytes()), 0)
                        << "V mismatch threads=" << threads << " head_dim=" << head_dim
                        << " layout=" << static_cast<int>(layout) << " rows=" << chunk_rows;
                }

                // Grouped decode-equivalent verifier append (both position-major and head-major FP32)
                // across a ring wrap boundary must be bit-identical to serial M=1 decode appends.
                for (const bool src_head_major : {false, true})
                {
                    for (const int verifier_rows : {2, 7})
                    {
                        CPURingKVCacheQ16_1 grouped_cache(
                            mpi, 1, 1, 10, n_kv_heads, head_dim, DeviceId::cpu(), layout);
                        CPURingKVCacheQ16_1 serial_cache(
                            mpi, 1, 1, 10, n_kv_heads, head_dim, DeviceId::cpu(), layout);

                        // Prime 6 prefix rows so appending 7 rows wraps capacity=10.
                        const auto pk = makeDeterministicFloats(static_cast<size_t>(6 * kv_dim), ++seed);
                        const auto pv = makeDeterministicFloats(static_cast<size_t>(6 * kv_dim), ++seed);
                        FP32Tensor pk_t({6u, static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                        FP32Tensor pv_t({6u, static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                        std::memcpy(pk_t.mutable_data(), pk.data(), pk.size() * sizeof(float));
                        std::memcpy(pv_t.mutable_data(), pv.data(), pv.size() * sizeof(float));
                        ASSERT_TRUE(grouped_cache.append_kv(0, 0, &pk_t, &pv_t, 6));
                        ASSERT_TRUE(serial_cache.append_kv(0, 0, &pk_t, &pv_t, 6));

                        const auto vk = makeDeterministicFloats(static_cast<size_t>(verifier_rows * kv_dim), ++seed);
                        const auto vv = makeDeterministicFloats(static_cast<size_t>(verifier_rows * kv_dim), ++seed);

                        std::unique_ptr<FP32Tensor> vk_t, vv_t;
                        if (src_head_major)
                        {
                            vk_t = std::make_unique<FP32Tensor>(
                                std::vector<size_t>{static_cast<size_t>(n_kv_heads * verifier_rows),
                                                    static_cast<size_t>(head_dim)}, DeviceId::cpu());
                            vv_t = std::make_unique<FP32Tensor>(
                                std::vector<size_t>{static_cast<size_t>(n_kv_heads * verifier_rows),
                                                    static_cast<size_t>(head_dim)}, DeviceId::cpu());
                            for (int r = 0; r < verifier_rows; ++r)
                            {
                                for (int h = 0; h < n_kv_heads; ++h)
                                {
                                    std::memcpy(vk_t->mutable_data() + (static_cast<size_t>(h) * verifier_rows + r) * head_dim,
                                                vk.data() + (static_cast<size_t>(r) * n_kv_heads + h) * head_dim,
                                                static_cast<size_t>(head_dim) * sizeof(float));
                                    std::memcpy(vv_t->mutable_data() + (static_cast<size_t>(h) * verifier_rows + r) * head_dim,
                                                vv.data() + (static_cast<size_t>(r) * n_kv_heads + h) * head_dim,
                                                static_cast<size_t>(head_dim) * sizeof(float));
                                }
                            }
                        }
                        else
                        {
                            vk_t = std::make_unique<FP32Tensor>(
                                std::vector<size_t>{static_cast<size_t>(verifier_rows),
                                                    static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                            vv_t = std::make_unique<FP32Tensor>(
                                std::vector<size_t>{static_cast<size_t>(verifier_rows),
                                                    static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                            std::memcpy(vk_t->mutable_data(), vk.data(), vk.size() * sizeof(float));
                            std::memcpy(vv_t->mutable_data(), vv.data(), vv.size() * sizeof(float));
                        }

                        if (!src_head_major)
                        {
                            KVCacheAppendStage::Params vp;
                            vp.device_id = DeviceId::cpu();
                            vp.K = vk_t.get();
                            vp.V = vv_t.get();
                            vp.kv_cache = &grouped_cache;
                            vp.layer_idx = 0;
                            vp.seq_idx = 0;
                            vp.num_tokens = verifier_rows;
                            vp.head_dim = head_dim;
                            vp.append_semantics = KVCacheAppendSemantics::DecodeEquivalentVerifier;
                            KVCacheAppendStage vstage(vp);
                            ASSERT_TRUE(vstage.execute(&ctx));
                        }
                        else
                        {
                            ASSERT_TRUE(grouped_cache.appendVerifierRowsDecodeEquivalent(
                                0, 0, vk_t.get(), vv_t.get(), verifier_rows, nullptr));
                        }

                        for (int r = 0; r < verifier_rows; ++r)
                        {
                            FP32Tensor rk({1u, static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                            FP32Tensor rv({1u, static_cast<size_t>(kv_dim)}, DeviceId::cpu());
                            std::memcpy(rk.mutable_data(), vk.data() + static_cast<size_t>(r) * kv_dim,
                                        static_cast<size_t>(kv_dim) * sizeof(float));
                            std::memcpy(rv.mutable_data(), vv.data() + static_cast<size_t>(r) * kv_dim,
                                        static_cast<size_t>(kv_dim) * sizeof(float));
                            ASSERT_TRUE(serial_cache.append_kv(0, 0, &rk, &rv, 1));
                        }

                        ASSERT_EQ(grouped_cache.get_cached_tokens(0, 0), serial_cache.get_cached_tokens(0, 0));
                        ASSERT_EQ(grouped_cache.ring_head(0, 0), serial_cache.ring_head(0, 0));
                        EXPECT_EQ(std::memcmp(grouped_cache.get_k(0, 0)->raw_data(),
                                              serial_cache.get_k(0, 0)->raw_data(),
                                              grouped_cache.get_k(0, 0)->size_bytes()), 0);
                        EXPECT_EQ(std::memcmp(grouped_cache.get_v(0, 0)->raw_data(),
                                              serial_cache.get_v(0, 0)->raw_data(),
                                              grouped_cache.get_v(0, 0)->size_bytes()), 0);
                    }
                }
            }
        }
    }

    // Also verify persistent stage scratch reuse across batched multi-request + V_dequant_out.
    {
        constexpr int head_dim = 128, n_kv_heads = 2, kv_dim = 256, batch = 3, seq = 5;
        CPURingKVCacheQ16_1 batch_cache(
            mpi, 1, batch, 32, n_kv_heads, head_dim, DeviceId::cpu(), KVCacheLayoutMode::HEAD_MAJOR);
        const auto k_vals = makeDeterministicFloats(static_cast<size_t>(batch * seq * kv_dim), 701);
        const auto v_vals = makeDeterministicFloats(static_cast<size_t>(batch * seq * kv_dim), 702);
        FP32Tensor k_t({static_cast<size_t>(batch * seq), static_cast<size_t>(kv_dim)}, DeviceId::cpu());
        FP32Tensor v_t({static_cast<size_t>(batch * seq), static_cast<size_t>(kv_dim)}, DeviceId::cpu());
        FP32Tensor v_deq({static_cast<size_t>(batch * seq), static_cast<size_t>(kv_dim)}, DeviceId::cpu());
        std::memcpy(k_t.mutable_data(), k_vals.data(), k_vals.size() * sizeof(float));
        std::memcpy(v_t.mutable_data(), v_vals.data(), v_vals.size() * sizeof(float));

        KVCacheAppendStage::Params bp;
        bp.device_id = DeviceId::cpu();
        bp.K = &k_t;
        bp.V = &v_t;
        bp.V_dequant_out = &v_deq;
        bp.kv_cache = &batch_cache;
        bp.layer_idx = 0;
        bp.seq_idx = 0;
        bp.batch_size = batch;
        bp.seq_len = seq;
        bp.num_tokens = batch * seq;
        bp.head_dim = head_dim;
        KVCacheAppendStage bstage(bp);
        ASSERT_TRUE(bstage.execute(&ctx));
        ASSERT_TRUE(bstage.execute(&ctx)); // Second call exercises reused persistent scratch.
        for (int b = 0; b < batch; ++b)
            EXPECT_EQ(batch_cache.get_cached_tokens(0, b), 2 * seq);
    }
}

/** @test GatedRMSNormStage fast-path (norm_dim=128) & general path are serial/grouped bit-exact and accurate. */
TEST(CPUPrefillStageOptimizationsReplay, GatedRMSNormBitExactSerialVsGroupedAndMathOracle)
{
    CPUDeviceContext ctx(DeviceId::cpu(), 1);
    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        struct Geom
        {
            size_t norm_dim;
            size_t n_groups;
            size_t gamma_period;
        };
        const std::vector<Geom> geoms = {
            {128u, 32u, 128u}, // Qwen4-35B-A3B GDN hot path
            {128u, 4u, 32u},   // gamma_period aligned wrap
            {70u, 3u, 70u},    // non-multiple-of-16 scalar tail
        };
        for (const auto &g : geoms)
        {
            const size_t d_model = g.norm_dim * g.n_groups;
            FP32Tensor gamma({g.gamma_period}, DeviceId::cpu());
            const auto g_vals = makeDeterministicFloats(g.gamma_period, static_cast<int>(g.norm_dim + g.gamma_period));
            std::memcpy(gamma.mutable_data(), g_vals.data(), g_vals.size() * sizeof(float));

            for (const GatedNormActivation act :
                 {GatedNormActivation::Identity, GatedNormActivation::SiLU, GatedNormActivation::Sigmoid})
            {
                for (const bool subtract_one : {false, true})
                {
                    constexpr size_t rows = 19u;
                    const auto inp_vals = makeDeterministicFloats(rows * d_model, 301 + static_cast<int>(act));
                    const auto gate_vals = makeDeterministicFloats(rows * d_model, 401 + static_cast<int>(subtract_one));

                    FP32Tensor inp({rows, d_model}, DeviceId::cpu());
                    FP32Tensor gate({rows, d_model}, DeviceId::cpu());
                    FP32Tensor out({rows, d_model}, DeviceId::cpu());
                    FP32Tensor inplace({rows, d_model}, DeviceId::cpu());
                    std::memcpy(inp.mutable_data(), inp_vals.data(), inp_vals.size() * sizeof(float));
                    std::memcpy(inplace.mutable_data(), inp_vals.data(), inp_vals.size() * sizeof(float));
                    std::memcpy(gate.mutable_data(), gate_vals.data(), gate_vals.size() * sizeof(float));

                    GatedRMSNormStage::Params p;
                    p.device_id = DeviceId::cpu();
                    p.input = &inp;
                    p.gate = &gate;
                    p.output = &out;
                    p.gamma = &gamma;
                    p.eps = 1e-6f;
                    p.subtract_one = subtract_one;
                    p.seq_len = static_cast<int>(rows);
                    p.feature_dim = static_cast<int>(d_model);
                    p.norm_dim = static_cast<int>(g.norm_dim);
                    p.gate_activation = act;
                    GatedRMSNormStage stage(p);
                    ASSERT_TRUE(stage.execute(&ctx));

                    // In-place must be bit-identical to out-of-place.
                    p.input = &inplace;
                    p.output = &inplace;
                    GatedRMSNormStage inplace_stage(p);
                    ASSERT_TRUE(inplace_stage.execute(&ctx));
                    EXPECT_EQ(std::memcmp(out.data(), inplace.data(), rows * d_model * sizeof(float)), 0);

                    // Bit-exact vs serial applyCPUGatedRMSNormGroup & accurate vs FP64 equation.
                    std::vector<float> serial_out(rows * d_model);
                    for (size_t idx = 0; idx < rows * g.n_groups; ++idx)
                    {
                        const size_t off = idx * g.norm_dim;
                        applyCPUGatedRMSNormGroup(
                            inp.data(), gate.data(), gamma.data(), serial_out.data(),
                            off, g.norm_dim, g.gamma_period, p.eps, subtract_one, act);
                    }
                    EXPECT_EQ(std::memcmp(out.data(), serial_out.data(), rows * d_model * sizeof(float)), 0);

                    for (size_t idx = 0; idx < rows * g.n_groups; ++idx)
                    {
                        const size_t off = idx * g.norm_dim;
                        double sq = 0.0;
                        for (size_t j = 0; j < g.norm_dim; ++j)
                            sq += static_cast<double>(inp_vals[off + j]) * inp_vals[off + j];
                        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(g.norm_dim) + p.eps);
                        for (size_t j = 0; j < g.norm_dim; ++j)
                        {
                            const double ge = subtract_one
                                ? (1.0 + static_cast<double>(g_vals[j % g.gamma_period]))
                                : static_cast<double>(g_vals[j % g.gamma_period]);
                            const double gv = static_cast<double>(gate_vals[off + j]);
                            const double ga = act == GatedNormActivation::Identity ? gv
                                : (act == GatedNormActivation::SiLU ? gv : 1.0) / (1.0 + std::exp(-gv));
                            const double expected = static_cast<double>(inp_vals[off + j]) * inv * ge * ga;
                            EXPECT_NEAR(out.data()[off + j], expected, 1e-5 * std::max(1.0, std::abs(expected)));
                        }
                    }
                }
            }
        }
    }
}

/** @test CPUMoEKernel::sharedExpertGate & sharedExpertGateAddFromTensors are 0-ULP bit-exact vs serial oracle. */
TEST(CPUPrefillStageOptimizationsReplay, SharedExpertGateAndAddBitExactAcrossChunkSizesAndTails)
{
    CPUMoEKernel moe;
    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int seq : {1, 2, 3, 4, 7, 64, 73, 131})
        {
            for (const int d : {19, 64, 129, 2048, 2053})
            {
                const auto inp_vals = makeDeterministicFloats(static_cast<size_t>(seq) * d, seq * 17 + d);
                const auto gate_vals = makeDeterministicFloats(static_cast<size_t>(d), d + 31);
                const auto sh_vals = makeDeterministicFloats(static_cast<size_t>(seq) * d, seq * 19 + d);
                const auto rt_vals = makeDeterministicFloats(static_cast<size_t>(seq) * d, seq * 23 + d);

                // Oracle using serial primitives::vec_dot + exact two-rounding IEEE-754 multiply-then-add.
                std::vector<float> ref_sh = sh_vals;
                std::vector<float> ref_out(static_cast<size_t>(seq) * d);
                for (int t = 0; t < seq; ++t)
                {
                    const size_t off = static_cast<size_t>(t) * d;
                    const float dot = primitives::vec_dot(gate_vals.data(), inp_vals.data() + off, d);
                    const float g = 1.0f / (1.0f + std::exp(-dot));
                    for (int j = 0; j < d; ++j)
                    {
                        const float gated = g * ref_sh[off + j];
                        ref_sh[off + j] = gated;
                        ref_out[off + j] = rt_vals[off + j] + gated;
                    }
                }

                // 1. Standalone sharedExpertGate
                std::vector<float> got_sh_only = sh_vals;
                moe.sharedExpertGate(inp_vals.data(), gate_vals.data(), got_sh_only.data(), seq, d);
                EXPECT_EQ(std::memcmp(got_sh_only.data(), ref_sh.data(), ref_sh.size() * sizeof(float)), 0)
                    << "sharedExpertGate mismatch threads=" << threads << " seq=" << seq << " d=" << d;

                // 2. Fused sharedExpertGateAddFromTensors
                FP32Tensor t_inp({static_cast<size_t>(seq), static_cast<size_t>(d)}, DeviceId::cpu());
                FP32Tensor t_gate({1u, static_cast<size_t>(d)}, DeviceId::cpu());
                FP32Tensor t_sh({static_cast<size_t>(seq), static_cast<size_t>(d)}, DeviceId::cpu());
                FP32Tensor t_rt({static_cast<size_t>(seq), static_cast<size_t>(d)}, DeviceId::cpu());
                FP32Tensor t_out({static_cast<size_t>(seq), static_cast<size_t>(d)}, DeviceId::cpu());
                std::memcpy(t_inp.mutable_data(), inp_vals.data(), inp_vals.size() * sizeof(float));
                std::memcpy(t_gate.mutable_data(), gate_vals.data(), gate_vals.size() * sizeof(float));
                std::memcpy(t_sh.mutable_data(), sh_vals.data(), sh_vals.size() * sizeof(float));
                std::memcpy(t_rt.mutable_data(), rt_vals.data(), rt_vals.size() * sizeof(float));

                moe.sharedExpertGateAddFromTensors(&t_inp, &t_gate, &t_sh, &t_rt, &t_out, seq, d);
                EXPECT_EQ(std::memcmp(t_sh.data(), ref_sh.data(), ref_sh.size() * sizeof(float)), 0)
                    << "sharedExpertGateAddFromTensors shared_output mismatch seq=" << seq << " d=" << d;
                EXPECT_EQ(std::memcmp(t_out.data(), ref_out.data(), ref_out.size() * sizeof(float)), 0)
                    << "sharedExpertGateAddFromTensors combined_output mismatch seq=" << seq << " d=" << d;
            }
        }
    }
}

/** @test CPUQwen4ExpKernels::residualExpand & commitConvHistory match scalar oracle across prefill & decode rows. */
TEST(CPUPrefillStageOptimizationsReplay, ResidualExpandAndCommitConvHistoryBitExact)
{
    auto kernel = qwen4exp::createCPUQwen4ExpKernels();
    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int rows : {0, 1, 2, 7, 437})
        {
            for (const int hidden : {1, 19, 2048})
            {
                const int capacity = std::max(1, rows);
                const int live = rows;
                const auto inp = makeDeterministicFloats(static_cast<size_t>(capacity) * hidden, rows + hidden);
                std::vector<float> out(static_cast<size_t>(capacity) * 4u * hidden, -99.0f);
                const qwen4exp::RowExtent ext{capacity, (rows == 0) ? &live : nullptr};
                kernel->residualExpand({ext, hidden, inp.data(), out.data()}, nullptr);
                if (rows == 0)
                {
                    for (float v : out)
                        EXPECT_EQ(v, -99.0f);
                }
                for (int r = 0; r < rows; ++r)
                {
                    for (int b = 0; b < 4; ++b)
                    {
                        const float *got_row = out.data() + (static_cast<size_t>(r) * 4u + b) * hidden;
                        const float *ref_row = inp.data() + static_cast<size_t>(r) * hidden;
                        ASSERT_EQ(std::memcmp(got_row, ref_row, static_cast<size_t>(hidden) * sizeof(float)), 0)
                            << "rows=" << rows << " hidden=" << hidden << " r=" << r << " b=" << b;
                    }
                }
            }
        }

        // Verify commitConvHistory across partial & full history windows.
        constexpr int channels = 128;
        const auto prior = makeDeterministicFloats(9u * channels, 901);
        const auto cands = makeDeterministicFloats(25u * channels, 902);
        for (const int accepted : {0, 1, 5, 9, 23})
        {
            std::vector<float> out(9u * channels, -55.0f);
            qwen4exp::AcceptedPrefix prefix{{25}, nullptr, accepted};
            kernel->commitConvHistory({prefix, channels, prior.data(), cands.data(), out.data()}, nullptr);
            for (int row = 0; row < 9; ++row)
            {
                const int src = accepted - 9 + row;
                const float *expected = src < 0 ? prior.data() + static_cast<size_t>(src + 9) * channels
                                                : cands.data() + static_cast<size_t>(src) * channels;
                ASSERT_EQ(std::memcmp(out.data() + static_cast<size_t>(row) * channels,
                                      expected, static_cast<size_t>(channels) * sizeof(float)), 0)
                    << "accepted=" << accepted << " row=" << row;
            }
        }
    }
}
