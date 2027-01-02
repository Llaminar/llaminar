/**
 * @file Test__RetainedCPUMegakernelReplay.cpp
 * @brief Device-free replay and contract regressions for QFN CPU megakernels and kernels.
 *
 * Covers every new/modified CPU execution path across Scalar, AVX2, AVX-512 and
 * AArch64 NEON/DotProd/I8MM runtime ISAs (`LLAMINAR_ISA_LEVEL`), all 18+
 * NativeQuantised codebooks,
 * arbitrary topology participant counts, and multi-thread scaling:
 *   - FloatingPointGemmKernel 4x4 AVX-512 prefill, M=1 one-row, and FP16-RNE helper
 *   - RMSNormPrimitives::rmsnorm_fused_vectorized_row and CPUQwen4Exp non-temporal residualRead
 *   - CPUMoEKernel::sharedExpertGateAddFromTensors and CPUQ8ResidualCorrection M=1 staging
 *   - StandaloneMoEOneRowInTeam across all codebooks, intermediate={256,320,640}, mixed policies
 *   - Split-K standalone one-row MoE (two- and four-way gate/up K splits) on both standalone entries
 *   - Grouped fused MoE FFN with 32-column tail chunks and three-row tail strips
 *   - Grouped fused MoE FFN of wide experts and few rows on both sides of the schedule boundary
 *   - DeepSeek-V4 SwiGLU clamp on standalone (complete and split-K) and grouped MoE megakernels
 *   - GroupedMoE execute_moe_grouped_fused_ffn across all codebooks and shrinking replay
 *   - NativeCPUCollectiveProgram same-node AUTO -> UPI topology flexibility
 *   - CPUNativeQuantisedTileConfig floor-K-tiles across physical-core counts
 *   - RetainedCPUMegakernel policy and Q16_1 serial quantization inside OMP_SINGLE (ON6 deadlock fix)
 *   - CPUGatedDeltaNet core-private L1d value-slice prefill (`runValueSlicePrecomputed` + `finalizeValueSliceState`)
 *     including non-zero initial phase and IEEE subnormal preservation (ON16b)
 *   - UnsignedInt8 L1d-resident `3row x 4z` strip prefill and `6row x 2z` SumPairs (ON16)
 *   - GroupedMoE `6row x 2z` / `3row x 4z`, `kStripMaxRows = 64` boundary (`rows = 65`), and `bpt == 1` (ON16)
 *   - StageRunnerRegistry PP=1 MTP capability delegation (ON12)
 *   - Pure-CPU retained OpenMP team stage mode contract (ON14)
 */

#include <gtest/gtest.h>
#include <omp.h>

#include "backends/BackendManager.h"
#include "collective/NativeCPUCollectiveProgram.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUGroupedVerifierStages.h"
#include "execution/global/GlobalOrchestrator.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/qwen4exp/Qwen4ExpAuxiliaryState.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "kernels/cpu/gdn/CPUFixedEpochGDN.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTileConfig.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "kernels/cpu/gemm/CPUQ8ResidualCorrection.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "kernels/cpu/primitives/RMSNormPrimitives.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "kernels/cpu/primitives/VectorPrimitives.h"
#include "kernels/cpu/qwen4exp/CPUHCCompactInject.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "loaders/PreparedWeightStore.h"
#include "mocks/MockRankOrchestrator.h"
#include "models/GraphTypes.h"
#include "models/qwen4exp/Qwen4ExpRetainedGDNPreAttentionPolicy.h"
#include "tensors/FP16Utils.h"
#include "tensors/SIMDHelpers.h"
#include "tensors/TensorClasses.h"
#include "utils/CPUPreparedStoreTestAdmission.h"
#include "utils/CPUProjectionTestWorkspace.h"
#include "utils/MPIContext.h"
#include "utils/NativeQuantisedTestPartialStorage.h"
#include "utils/DebugEnv.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"
#include "utils/PreparedWeightTestHarness.h"
#include "utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>
#include "models/qwen4exp/Qwen4ExpBufferId.h"

namespace llaminar2::test
{
namespace
{
    std::vector<float> makeDeterministicFloats(size_t n, int seed = 0)
    {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i)
        {
            const int v = static_cast<int>((i * 37u + static_cast<size_t>(seed) * 13u) % 97u) - 48;
            out[i] = static_cast<float>(v) * 0.03125f;
        }
        return out;
    }

    std::unique_ptr<FP32Tensor> makeFP32Tensor(size_t rows, size_t cols, const std::vector<float> &vals)
    {
        auto t = std::make_unique<FP32Tensor>(std::vector<size_t>{rows, cols});
        std::copy_n(vals.data(), rows * cols, t->mutable_data());
        return t;
    }

    uint16_t floatToBF16(float f) noexcept
    {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return static_cast<uint16_t>(u >> 16);
    }

    float bf16ToFloat(uint16_t h) noexcept
    {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    void runGemvOracle(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *in_q8,
        float *out,
        std::span<float> partial_storage,
        int workers)
    {
        if (activeISALevel() != ISALevel::Scalar)
        {
            cpu::native_quantised::gemv_native_quantised_preq(packed, in_q8, out, partial_storage);
            return;
        }
        const auto &cache = CPUExecutionGeometry::local().cache;
        const int k_tiles = std::max(
            1,
            cpu::native_quantised::serialTileConfigForPreparedProjection(
                packed.preparedFootprint(), packed.codebook_id, packed.numerical_policy,
                packed.N, packed.K, std::max(1, workers), cache).k_tiles);
        const int k_blocks = packed.blocks_per_row;
        const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
        const int n_chunks = (packed.N + 63) / 64;
        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const int cols = std::min(64, packed.N - chunk * 64);
            float *dst = out + chunk * 64;
            alignas(64) float part[64];
            for (int p = 0; p < k_tiles; ++p)
            {
                const int kb_start = p * bpt;
                if (kb_start >= k_blocks)
                    break;
                const int kb_end = std::min(kb_start + bpt, k_blocks);
                cpu::native_quantised::gemv_native_quantised_scalar_chunk(
                    packed, in_q8, (p == 0) ? dst : part, chunk, kb_start, kb_end, cols);
                if (p > 0)
                {
                    for (int c = 0; c < cols; ++c)
                        dst[c] = device_fp32_contract::add(dst[c], part[c]);
                }
            }
        }
    }

    /** @brief Exact serial Q16_1 block quantization mirroring RetainedCPUQSAAttentionStage (ON6). */
    void quantizeFP32ToQ16Serial(const float *src_data, Q16_1Block *blocks, size_t total_elements) noexcept
    {
        constexpr size_t BLOCK_SIZE = Q16_1Block::BLOCK_SIZE;
        const size_t n_blocks = (total_elements + BLOCK_SIZE - 1u) / BLOCK_SIZE;
        for (size_t block_idx = 0; block_idx < n_blocks; ++block_idx)
        {
            const size_t offset = block_idx * BLOCK_SIZE;
            const size_t count = std::min(BLOCK_SIZE, total_elements - offset);
            Q16_1Block &block = blocks[block_idx];
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
                max_abs = std::max(max_abs, std::abs(src_data[offset + i]));
            const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
            block.d = d;
            int64_t sum_i64 = 0;
            if (d > 1e-10f)
            {
                const float inv_d = 1.0f / d;
                for (size_t i = 0; i < count; ++i)
                {
                    const float scaled = src_data[offset + i] * inv_d;
                    const float clamped = std::max(-32767.0f, std::min(32767.0f, scaled));
                    const int16_t quantized = static_cast<int16_t>(std::round(clamped));
                    block.qs[i] = quantized;
                    sum_i64 += static_cast<int64_t>(quantized);
                }
            }
            else
            {
                for (size_t i = 0; i < count; ++i)
                    block.qs[i] = 0;
            }
            for (size_t i = count; i < BLOCK_SIZE; ++i)
                block.qs[i] = 0;
            block.sum_qs = static_cast<int32_t>(sum_i64);
        }
    }

    /** @brief Collect counters for the lifetime of the object and restore the caller's environment afterwards. */
    class ScopedPerfStats
    {
    public:
        ScopedPerfStats()
        {
            if (const char *value = std::getenv("LLAMINAR_PERF_STATS_SUMMARY")) previous_ = value;
            setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }
        ~ScopedPerfStats()
        {
            if (previous_) setenv("LLAMINAR_PERF_STATS_SUMMARY", previous_->c_str(), 1);
            else unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }
        ScopedPerfStats(const ScopedPerfStats &) = delete;
        ScopedPerfStats &operator=(const ScopedPerfStats &) = delete;

        /** @return The tag's value if exactly one record of @p counter exists. */
        [[nodiscard]] std::string tag(const std::string &counter, const std::string &name) const
        {
            const auto records = PerfStatsCollector::snapshot({counter});
            if (records.size() != 1u) return std::to_string(records.size()) + " records";
            const auto found = records.front().tags.find(name);
            return found == records.front().tags.end() ? "no tag" : found->second;
        }

    private:
        std::optional<std::string> previous_;
    };
} // namespace

/** @test FP16/BF16/FP32 4x4 AVX-512 prefill, M=1 one-row, and HalfRNE match scalar tree byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, FP16GPUAligned4x4AndOneRowMatchScalarOracle)
{
    using namespace llaminar2::gemm;
    const ISALevel isa = activeISALevel();

    for (const int k : {32, 64, 256, 512})
    {
        const auto a_fp32 = makeDeterministicFloats(static_cast<size_t>(19 * k), k + 1);
        std::vector<float> a_half_rne(static_cast<size_t>(k));
        round_fp32_to_fp16_rne_as_fp32_range(a_fp32.data(), a_half_rne.data(), 0, k, isa);
        for (int i = 0; i < k; ++i)
        {
            const float ref = roundFloatingOperandHalfRNE(a_fp32[static_cast<size_t>(i)]);
            EXPECT_EQ(std::memcmp(&a_half_rne[static_cast<size_t>(i)], &ref, sizeof(float)), 0)
                << "k=" << k << " i=" << i;
        }

        const int n = 17;
        const auto w_fp32 = makeDeterministicFloats(static_cast<size_t>(n * k), k + 7);
        std::vector<uint16_t> w_fp16(static_cast<size_t>(n * k));
        std::vector<uint16_t> w_bf16(static_cast<size_t>(n * k));
        for (size_t i = 0; i < w_fp32.size(); ++i)
        {
            w_fp16[i] = fp32_to_fp16(w_fp32[i]);
            w_bf16[i] = floatToBF16(w_fp32[i]);
        }

        // Verify M=1 dot_gpu_aligned_expert_one_row across FP16, BF16, FP32
        for (int col = 0; col < n; ++col)
        {
            const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(k);
            // FP16 with pre-rounded HalfRNE activation
            const float got16 = dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                a_half_rne.data(), w_fp16.data(), w_off, k, isa);
            std::array<float, 1> ref16{};
            floating_expert_numerical_contract::dotRows<1>(
                1, k,
                [&](int, int idx) { return roundFloatingOperandHalfRNE(a_fp32[static_cast<size_t>(idx)]); },
                [&](int idx) { return fp16_to_fp32(w_fp16[w_off + static_cast<size_t>(idx)]); },
                ref16);
            EXPECT_EQ(std::memcmp(&got16, &ref16[0], sizeof(float)), 0) << "FP16 k=" << k << " col=" << col;

            // BF16
            const float gotbf = dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                a_fp32.data(), w_bf16.data(), w_off, k, isa);
            std::array<float, 1> refbf{};
            floating_expert_numerical_contract::dotRows<1>(
                1, k,
                [&](int, int idx) { return a_fp32[static_cast<size_t>(idx)]; },
                [&](int idx) { return bf16ToFloat(w_bf16[w_off + static_cast<size_t>(idx)]); },
                refbf);
            EXPECT_EQ(std::memcmp(&gotbf, &refbf[0], sizeof(float)), 0) << "BF16 k=" << k << " col=" << col;

            // FP32
            const float got32 = dot_gpu_aligned_expert_one_row<TensorType::FP32>(
                a_fp32.data(), w_fp32.data(), w_off, k, isa);
            std::array<float, 1> ref32{};
            floating_expert_numerical_contract::dotRows<1>(
                1, k,
                [&](int, int idx) { return a_fp32[static_cast<size_t>(idx)]; },
                [&](int idx) { return w_fp32[w_off + static_cast<size_t>(idx)]; },
                ref32);
            EXPECT_EQ(std::memcmp(&got32, &ref32[0], sizeof(float)), 0) << "FP32 k=" << k << " col=" << col;
        }

#if defined(__AVX512F__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            float out4x4[4][4]{};
            dot_gpu_aligned_expert_4x4_avx512<TensorType::FP16, true, false>(
                a_fp32.data(), w_fp16.data(), static_cast<size_t>(4) * static_cast<size_t>(k), k, out4x4);
            for (int c = 0; c < 4; ++c)
            {
                std::array<float, 4> ref_col{};
                const size_t w_off = static_cast<size_t>(4 + c) * static_cast<size_t>(k);
                floating_expert_numerical_contract::dotRows<4>(
                    4, k,
                    [&](int r, int idx) {
                        return roundFloatingOperandHalfRNE(
                            a_fp32[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(idx)]);
                    },
                    [&](int idx) { return fp16_to_fp32(w_fp16[w_off + static_cast<size_t>(idx)]); },
                    ref_col);
                for (int r = 0; r < 4; ++r)
                {
                    EXPECT_EQ(std::memcmp(&out4x4[r][c], &ref_col[static_cast<size_t>(r)], sizeof(float)), 0)
                        << "4x4 FP16 k=" << k << " r=" << r << " c=" << c;
                }
            }
        }
#endif
    }
}

/** @test RMSNorm single-row primitive and aligned non-temporal residualRead match scalar oracle byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, RMSNormFusedRowAndNonTemporalResidualReadMatchScalar)
{
    auto qfn = qwen4exp::createCPUQwen4ExpKernels();
    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int hidden : {19, 64, 256, 2560})
        {
            const auto src = makeDeterministicFloats(static_cast<size_t>(hidden), hidden + 3);
            const auto gamma = makeDeterministicFloats(static_cast<size_t>(hidden), hidden + 11);
            std::vector<float> full(static_cast<size_t>(hidden), -77.0f);
            std::vector<float> row_out(static_cast<size_t>(hidden), -88.0f);
            primitives::rmsnorm_fused_vectorized(
                src.data(), gamma.data(), full.data(), 1u, static_cast<size_t>(hidden), 1e-6f);
            primitives::rmsnorm_fused_vectorized_row(
                src.data(), gamma.data(), row_out.data(), static_cast<size_t>(hidden), 1e-6f);
            EXPECT_EQ(std::memcmp(full.data(), row_out.data(), full.size() * sizeof(float)), 0)
                << "threads=" << threads << " hidden=" << hidden;

            // Exercise both 64B-aligned (non-temporal M=1 path) and unaligned destinations for residualRead
            const int channels = hidden * 4;
            const auto branches = makeDeterministicFloats(static_cast<size_t>(5 * channels), hidden + 5);
            const auto logits = makeDeterministicFloats(static_cast<size_t>(5 * channels), hidden + 9);
            std::vector<float> aligned_out(static_cast<size_t>(hidden + 32), -99.0f);
            std::vector<float> grouped_out(static_cast<size_t>(5 * hidden), -99.0f);
            qfn->residualRead({{5}, hidden, branches.data(), logits.data(), grouped_out.data()}, nullptr);
            // Offset aligned_out to an exact 64B boundary and also test an unaligned +1 float offset.
            float *aligned_ptr = aligned_out.data();
            while ((reinterpret_cast<uintptr_t>(aligned_ptr) & 63u) != 0u)
                ++aligned_ptr;
            qfn->residualRead({{1}, hidden, branches.data(), logits.data(), aligned_ptr}, nullptr);
            EXPECT_EQ(std::memcmp(aligned_ptr, grouped_out.data(), static_cast<size_t>(hidden) * sizeof(float)), 0)
                << "aligned M=1 residualRead threads=" << threads << " hidden=" << hidden;
            qfn->residualRead({{1}, hidden, branches.data(), logits.data(), aligned_ptr + 1}, nullptr);
            EXPECT_EQ(std::memcmp(aligned_ptr + 1, grouped_out.data(), static_cast<size_t>(hidden) * sizeof(float)), 0)
                << "unaligned M=1 residualRead threads=" << threads << " hidden=" << hidden;
        }
    }
}

/** @test CPUMoEKernel::sharedExpertGateAddFromTensors matches scalar sigmoid-gate + residual add byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, SharedExpertGateAddFromTensorsMatchesScalarOracle)
{
    CPUMoEKernel moe;
    for (const int threads : {1, 4})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int seq : {1, 4, 9})
        {
            for (const int d : {32, 256, 512})
            {
                const auto inp_vals = makeDeterministicFloats(static_cast<size_t>(seq * d), d + 1);
                const auto gate_vals = makeDeterministicFloats(static_cast<size_t>(d), d + 2);
                const auto sh_vals = makeDeterministicFloats(static_cast<size_t>(seq * d), d + 3);
                const auto rt_vals = makeDeterministicFloats(static_cast<size_t>(seq * d), d + 4);

                auto t_inp = makeFP32Tensor(static_cast<size_t>(seq), static_cast<size_t>(d), inp_vals);
                auto t_gate = makeFP32Tensor(1u, static_cast<size_t>(d), gate_vals);
                auto t_sh = makeFP32Tensor(static_cast<size_t>(seq), static_cast<size_t>(d), sh_vals);
                auto t_rt = makeFP32Tensor(static_cast<size_t>(seq), static_cast<size_t>(d), rt_vals);
                auto t_out = makeFP32Tensor(
                    static_cast<size_t>(seq), static_cast<size_t>(d),
                    std::vector<float>(static_cast<size_t>(seq * d), -77.0f));

                moe.sharedExpertGateAddFromTensors(t_inp.get(), t_gate.get(), t_sh.get(), t_rt.get(), t_out.get(), seq, d);

                // Compare against sequential sharedExpertGate + residual add oracle
                auto ref_sh = makeFP32Tensor(static_cast<size_t>(seq), static_cast<size_t>(d), sh_vals);
                moe.sharedExpertGate(t_inp->data(), t_gate->data(), ref_sh->mutable_data(), seq, d);
                for (int i = 0; i < seq * d; ++i)
                {
                    const float expected = ref_sh->data()[i] + rt_vals[static_cast<size_t>(i)];
                    EXPECT_NEAR(t_out->data()[i], expected, 1e-6f)
                        << "threads=" << threads << " seq=" << seq << " d=" << d << " i=" << i;
                }
            }
        }
    }
}

/** @test StandaloneMoEOneRowInTeam covers all 18+ codebooks, intermediate={256,320,640}, and mixed policies. */
TEST(RetainedCPUMegakernelReplay, StandaloneMoEOneRowInTeamAllCodebooksAndGeometriesReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using Plan = Kernel::StandaloneMoEOneRowPlan;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 18u);

    constexpr int hidden = 256; // Divisible by both 64 and 256 superblock width
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const auto base_input = makeDeterministicFloats(static_cast<size_t>(hidden), 41);

    for (const int intermediate : {256, 320, 640})
    {
        const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
        // Cycle through every format (for superblock formats, skip non-256-divisible Down K).
        for (size_t fi = 0; fi < formats.size(); ++fi)
        {
            const auto &fmt = formats[fi];
            if (fmt.source_is_superblock && (intermediate % 256) != 0)
                continue;
            SCOPED_TRACE(::testing::Message() << "format=" << fmt.label << " inter=" << intermediate);

            const auto policy = (fi % 2 == 0)
                ? CPUProjectionNumericalPolicy::GPUAlignedExpert
                : CPUProjectionNumericalPolicy::BackendNative;

            auto w_gate = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 100u + static_cast<uint32_t>(fi));
            auto w_up = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 200u + static_cast<uint32_t>(fi));
            auto w_down = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 300u + static_cast<uint32_t>(fi));

            const float scale = composedMoEVerifierInputMultiplier(*w_gate, *w_up, 1.5f);
            std::vector<float> input_fp32(static_cast<size_t>(hidden));
            for (int i = 0; i < hidden; ++i)
                input_fp32[static_cast<size_t>(i)] = base_input[static_cast<size_t>(i)] * scale;

            Kernel k_gate(w_gate.get(), 0, -1, policy);
            Kernel k_up(w_up.get(), 0, -1, policy);
            Kernel k_down(w_down.get(), 0, -1, policy);
            ASSERT_TRUE(k_gate.isValid());
            ASSERT_TRUE(k_up.isValid());
            ASSERT_TRUE(k_down.isValid());

            std::vector<Q8_1Block> in_q8(static_cast<size_t>(hidden_blocks));
            cpu::native_quantised::quantize_activations_to_q8_1(
                input_fp32.data(), in_q8.data(), 1, hidden, hidden_blocks, policy);

            std::vector<float> splitk_buf(Kernel::kStandaloneMoESplitKScratchFloats, 0.0f);
            for (const int threads : {1, 4})
            {
                llaminar::v2::ThreadCountGuard team(threads);

                // Ground-truth oracle under the active worker count (exact K-partition contract)
                NativeQuantisedTestPartialStorage p_gate(k_gate.packedWeights(), 1);
                NativeQuantisedTestPartialStorage p_up(k_up.packedWeights(), 1);
                NativeQuantisedTestPartialStorage p_down(k_down.packedWeights(), 1);
                std::vector<float> ref_gate(static_cast<size_t>(intermediate));
                std::vector<float> ref_up(static_cast<size_t>(intermediate));
                std::vector<float> ref_act(static_cast<size_t>(intermediate));
                std::vector<Q8_1Block> ref_act_q8(static_cast<size_t>(inter_blocks));
                std::vector<float> ref_down(static_cast<size_t>(hidden));
                runGemvOracle(k_gate.packedWeights(), in_q8.data(), ref_gate.data(), p_gate.span(), threads);
                runGemvOracle(k_up.packedWeights(), in_q8.data(), ref_up.data(), p_up.span(), threads);
                if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    primitives::compute_swiglu_gpu_aligned_expert_serial(ref_gate.data(), ref_up.data(), ref_act.data(), intermediate);
                else
                    primitives::compute_swiglu_serial(ref_gate.data(), ref_up.data(), ref_act.data(), intermediate);
                cpu::native_quantised::quantize_activations_to_q8_1(
                    ref_act.data(), ref_act_q8.data(), 1, intermediate, inter_blocks, policy);
                runGemvOracle(k_down.packedWeights(), ref_act_q8.data(), ref_down.data(), p_down.span(), threads);

                for (const size_t routes : {size_t{1}, size_t{3}})
                {
                    ASSERT_TRUE(Kernel::supportsStandaloneMoEOneRowInTeam(hidden, intermediate, routes));
                    std::vector<float> gate_out(routes * static_cast<size_t>(intermediate), -71.0f);
                    std::vector<float> up_out(routes * static_cast<size_t>(intermediate), -72.0f);
                    std::vector<float> down_out(routes * static_cast<size_t>(hidden), -73.0f);
                    std::vector<Q8_1Block> act_q8(routes * static_cast<size_t>(inter_blocks));

                    std::vector<Desc> gate_descs(2 * routes);
                    std::vector<Desc> down_descs(routes);
                    for (size_t r = 0; r < routes; ++r)
                    {
                        gate_descs[2 * r] = {.kernel = &k_gate, .input_q8 = in_q8.data(),
                            .output = gate_out.data() + r * static_cast<size_t>(intermediate),
                            .rows = 1, .n = intermediate, .ldc = intermediate};
                        gate_descs[2 * r + 1] = {.kernel = &k_up, .input_q8 = in_q8.data(),
                            .output = up_out.data() + r * static_cast<size_t>(intermediate),
                            .rows = 1, .n = intermediate, .ldc = intermediate};
                        down_descs[r] = {.kernel = &k_down, .input_q8 = act_q8.data() + r * static_cast<size_t>(inter_blocks),
                            .output = down_out.data() + r * static_cast<size_t>(hidden),
                            .rows = 1, .n = hidden, .ldc = hidden};
                    }

                    // Test both prepareStandaloneMoEOneRowPlan AND cached prepareStandaloneMoEOneRowEntry + finalize
                    Plan plan{};
                    ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowPlan(
                        plan, gate_descs, down_descs, hidden, intermediate,
                        threads, activeISALevel(), splitk_buf.size()));
                    std::atomic<bool> ok{true};
                    auto run = [&]() {
                        if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(
                                plan, act_q8, splitk_buf.data(), splitk_buf.size()))
                            ok.store(false, std::memory_order_relaxed);
                    };
                    OMP_LAYER_PARALLEL(run(););
                    ASSERT_TRUE(ok.load());
                    for (size_t r = 0; r < routes; ++r)
                    {
                        EXPECT_EQ(std::memcmp(down_out.data() + r * static_cast<size_t>(hidden),
                                              ref_down.data(), static_cast<size_t>(hidden) * sizeof(float)), 0);
                    }

                    // Cached-entry assembly path (used by RetainedCPUFFNStage!)
                    Plan::RowEntry e_gate{}, e_up{}, e_down{};
                    ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowEntry(e_gate, &k_gate, intermediate, hidden, threads, activeISALevel()));
                    ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowEntry(e_up, &k_up, intermediate, hidden, threads, activeISALevel()));
                    ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowEntry(e_down, &k_down, hidden, intermediate, threads, activeISALevel()));
                    Plan cached_plan{};
                    for (size_t r = 0; r < routes; ++r)
                    {
                        cached_plan.gate_plans[2 * r] = e_gate;
                        cached_plan.gate_plans[2 * r].input = in_q8.data();
                        cached_plan.gate_plans[2 * r].output = gate_out.data() + r * static_cast<size_t>(intermediate);
                        cached_plan.gate_plans[2 * r + 1] = e_up;
                        cached_plan.gate_plans[2 * r + 1].input = in_q8.data();
                        cached_plan.gate_plans[2 * r + 1].output = up_out.data() + r * static_cast<size_t>(intermediate);
                        cached_plan.down_plans[r] = e_down;
                        cached_plan.down_plans[r].input = act_q8.data() + r * static_cast<size_t>(inter_blocks);
                        cached_plan.down_plans[r].output = down_out.data() + r * static_cast<size_t>(hidden);
                    }
                    ASSERT_TRUE(Kernel::finalizeStandaloneMoEOneRowPlan(
                        cached_plan, routes, hidden, intermediate, threads, activeISALevel(), splitk_buf.size()));
                    std::fill(down_out.begin(), down_out.end(), -81.0f);
                    ok.store(true);
                    auto run_cached = [&]() {
                        if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(
                                cached_plan, act_q8, splitk_buf.data(), splitk_buf.size()))
                            ok.store(false, std::memory_order_relaxed);
                    };
                    OMP_LAYER_PARALLEL(run_cached(););
                    ASSERT_TRUE(ok.load());
                    for (size_t r = 0; r < routes; ++r)
                    {
                        EXPECT_EQ(std::memcmp(down_out.data() + r * static_cast<size_t>(hidden),
                                              ref_down.data(), static_cast<size_t>(hidden) * sizeof(float)), 0);
                    }
                }
            }
        }
    }
}

/** @test execute_moe_grouped_fused_ffn matches serial decode-equivalent oracle across all formats and M. */
TEST(RetainedCPUMegakernelReplay, GroupedMoEFusedFFNAllFormatsReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;

    const auto &formats = quantizedMoEVerifierFormats();
    constexpr int hidden = 256;
    constexpr int intermediate = 256;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;

    constexpr int unique_rows = 5;
    const auto base_hidden = makeDeterministicFloats(static_cast<size_t>(unique_rows * hidden), 77);

    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "grouped_ffn format=" << fmt.label);
        auto w_gate = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 500u + static_cast<uint32_t>(fi));
        auto w_up = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 600u + static_cast<uint32_t>(fi));
        auto w_down = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 700u + static_cast<uint32_t>(fi));

        const float scale = composedMoEVerifierInputMultiplier(*w_gate, *w_up, 1.5f);
        std::vector<float> hidden_fp32(static_cast<size_t>(unique_rows * hidden));
        for (size_t i = 0; i < hidden_fp32.size(); ++i)
            hidden_fp32[i] = base_hidden[i] * scale;

        std::vector<Q8_1Block> unique_q8(static_cast<size_t>(unique_rows * hidden_blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            hidden_fp32.data(), unique_q8.data(), unique_rows, hidden, hidden_blocks, policy);

        Kernel k_gate(w_gate.get(), 0, -1, policy);
        Kernel k_up(w_up.get(), 0, -1, policy);
        Kernel k_down(w_down.get(), 0, -1, policy);
        ASSERT_TRUE(k_gate.isValid());
        ASSERT_TRUE(k_up.isValid());
        ASSERT_TRUE(k_down.isValid());

        // Serial per-row oracle for each unique row
        NativeQuantisedTestPartialStorage p_g(k_gate.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_u(k_up.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_d(k_down.packedWeights(), 1);
        std::vector<float> ref_down(static_cast<size_t>(unique_rows * hidden));
        std::vector<float> tmp_g(intermediate), tmp_u(intermediate), tmp_act(intermediate);
        std::vector<Q8_1Block> tmp_q8(static_cast<size_t>(inter_blocks));
        for (int r = 0; r < unique_rows; ++r)
        {
            const Q8_1Block *rq = unique_q8.data() + static_cast<size_t>(r * hidden_blocks);
            runGemvOracle(k_gate.packedWeights(), rq, tmp_g.data(), p_g.span(), 1);
            runGemvOracle(k_up.packedWeights(), rq, tmp_u.data(), p_u.span(), 1);
            primitives::compute_swiglu_gpu_aligned_expert_serial(tmp_g.data(), tmp_u.data(), tmp_act.data(), intermediate);
            cpu::native_quantised::quantize_activations_to_q8_1(tmp_act.data(), tmp_q8.data(), 1, intermediate, inter_blocks, policy);
            runGemvOracle(k_down.packedWeights(), tmp_q8.data(), ref_down.data() + static_cast<size_t>(r * hidden), p_d.span(), 1);
        }

        // MXFP4 covers two full resident tiles plus a tail, then shrinks
        // across the eight-row cut. The independent single-row oracle below
        // still checks the exact route permutation and all output columns.
        const auto row_cases = fmt.tensor_type == TensorType::MXFP4
            ? std::vector{17, 9, 8, 7, 5, 1} : std::vector{5, 1};
        for (const int threads : {1, 4})
        {
            llaminar::v2::ThreadCountGuard team(threads);
            for (const int route_rows : row_cases)
            {
                SCOPED_TRACE(route_rows);
                std::vector<int> row_map(static_cast<size_t>(route_rows));
                for (int i = 0; i < route_rows; ++i)
                    row_map[static_cast<size_t>(i)] = (i * 2) % unique_rows;
                std::vector<float> gate_buf(static_cast<size_t>(route_rows * intermediate));
                std::vector<float> up_buf(static_cast<size_t>(route_rows * intermediate));
                std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows * inter_blocks));
                std::vector<float> down_out(static_cast<size_t>(route_rows * hidden), -91.0f);
                std::array<Desc, 2> gu_descs{{
                    {.kernel = &k_gate, .input_q8 = unique_q8.data(), .output = gate_buf.data(),
                     .rows = route_rows, .n = intermediate, .ldc = intermediate,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                    {.kernel = &k_up, .input_q8 = unique_q8.data(), .output = up_buf.data(),
                     .rows = route_rows, .n = intermediate, .ldc = intermediate,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                }};
                std::array<Desc, 1> d_descs{{
                    {.kernel = &k_down, .input_q8 = act_q8.data(), .output = down_out.data(),
                     .rows = route_rows, .n = hidden, .ldc = hidden,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                }};
                ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(
                    gu_descs, unique_q8.data(), unique_rows, hidden_blocks, row_map,
                    hidden, act_q8.data(), route_rows, intermediate, inter_blocks, d_descs));
                for (int i = 0; i < route_rows; ++i)
                {
                    const int src_row = row_map[static_cast<size_t>(i)];
                    EXPECT_EQ(std::memcmp(down_out.data() + static_cast<size_t>(i * hidden),
                                          ref_down.data() + static_cast<size_t>(src_row * hidden),
                                          static_cast<size_t>(hidden) * sizeof(float)), 0);
                }
            }
        }
    }
}

/**
 * @test Few rows of wide experts give the serial bytes on both sides of the schedule boundary.
 * @details Three experts of 1,024 columns are 48 fused tasks. One and three workers run them fused, sixteen workers fall below
 * four tasks each and split Gate from Up. The routes are those of a verifier: some rows share an expert. Then one row per
 * expert reuses the dirty buffers through the standalone engine. The counter proves which schedule ran.
 */
TEST(RetainedCPUMegakernelReplay, GroupedMoEWideExpertsFewRowsReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using cpu::native_quantised::ProjectionRowsPurpose;
    constexpr int hidden = 256, intermediate = 1024, uniqueRows = 4, experts = 3;
    constexpr int hiddenBlocks = hidden / Q8_1Block::BLOCK_SIZE, interBlocks = intermediate / Q8_1Block::BLOCK_SIZE;
    constexpr auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    const std::vector<std::vector<int>> verifier{{0, 1, 2, 3}, {1, 3}, {2}}, decode{{0}, {0}, {0}};
    const auto base = makeDeterministicFloats(uniqueRows * hidden, 91);

    /** @brief The three prepared matrices of one expert and its serial results. */
    struct Expert
    {
        std::unique_ptr<TensorBase> source[3];
        std::unique_ptr<Kernel> gate, up, down;
        std::vector<float> expected;
    };
    const auto &formats = quantizedMoEVerifierFormats();
    for (std::size_t f = 0; f < formats.size(); ++f)
    {
        SCOPED_TRACE(formats[f].label);
        std::vector<Expert> bank(experts);
        std::vector<Q8_1Block> input;
        for (int e = 0; e < experts; ++e)
        {
            auto &x = bank[e];
            const auto seed = 1300u + 40u * static_cast<std::uint32_t>(f) + 4u * e;
            x.source[0] = formats[f].create({intermediate, hidden}, seed);
            x.source[1] = formats[f].create({intermediate, hidden}, seed + 1);
            x.source[2] = formats[f].create({hidden, intermediate}, seed + 2);
            x.gate = std::make_unique<Kernel>(x.source[0].get(), 0, -1, policy);
            x.up = std::make_unique<Kernel>(x.source[1].get(), 0, -1, policy);
            x.down = std::make_unique<Kernel>(x.source[2].get(), 0, -1, policy);
            ASSERT_TRUE(x.gate->isValid() && x.up->isValid() && x.down->isValid());
            if (e == 0)
            {
                auto scaled = base;
                const float scale = composedMoEVerifierInputMultiplier(*x.source[0], *x.source[1], 1.5f);
                for (auto &value : scaled) value *= scale;
                input.resize(uniqueRows * hiddenBlocks);
                cpu::native_quantised::quantize_activations_to_q8_1(scaled.data(), input.data(), uniqueRows, hidden, hiddenBlocks, policy);
            }
            NativeQuantisedTestPartialStorage pg(x.gate->packedWeights(), 1), pu(x.up->packedWeights(), 1), pd(x.down->packedWeights(), 1);
            std::vector<float> g(intermediate), u(intermediate), a(intermediate);
            std::vector<Q8_1Block> packed(interBlocks);
            x.expected.resize(uniqueRows * hidden);
            for (int r = 0; r < uniqueRows; ++r)
            {
                runGemvOracle(x.gate->packedWeights(), input.data() + r * hiddenBlocks, g.data(), pg.span(), 1);
                runGemvOracle(x.up->packedWeights(), input.data() + r * hiddenBlocks, u.data(), pu.span(), 1);
                primitives::compute_swiglu_gpu_aligned_expert_serial(g.data(), u.data(), a.data(), intermediate);
                cpu::native_quantised::quantize_activations_to_q8_1(a.data(), packed.data(), 1, intermediate, interBlocks, policy);
                runGemvOracle(x.down->packedWeights(), packed.data(), x.expected.data() + r * hidden, pd.span(), 1);
            }
        }
        constexpr int capacity = 7;
        std::vector<float> gate(capacity * intermediate), up(gate.size()), down(capacity * hidden);
        std::vector<Q8_1Block> packed(capacity * interBlocks);
        for (const auto &[threads, schedule] : {std::pair{1, "fused_columns"}, std::pair{3, "fused_columns"}, std::pair{16, "balanced_columns"}})
            for (const auto *routes : {&verifier, &decode})
            {
                SCOPED_TRACE(::testing::Message() << threads << " threads, " << (routes == &verifier ? "verifier" : "decode"));
                llaminar::v2::ThreadCountGuard team(threads);
                std::ranges::fill(down, -91.0f);
                std::vector<int> rows;
                std::vector<Desc> first, last;
                for (int e = 0; e < experts; ++e)
                {
                    const auto &own = (*routes)[e];
                    const int begin = static_cast<int>(rows.size()), count = static_cast<int>(own.size());
                    const auto purpose = routes == &verifier ? ProjectionRowsPurpose::MTPVerifier : ProjectionRowsPurpose::Decode;
                    first.push_back({.kernel = bank[e].gate.get(), .input_q8 = input.data(), .output = gate.data() + begin * intermediate,
                        .rows = count, .n = intermediate, .ldc = intermediate, .purpose = purpose});
                    first.push_back({.kernel = bank[e].up.get(), .input_q8 = input.data(), .output = up.data() + begin * intermediate,
                        .rows = count, .n = intermediate, .ldc = intermediate, .purpose = purpose});
                    last.push_back({.kernel = bank[e].down.get(), .input_q8 = packed.data() + begin * interBlocks,
                        .output = down.data() + begin * hidden, .rows = count, .n = hidden, .ldc = hidden, .purpose = purpose});
                    rows.insert(rows.end(), own.begin(), own.end());
                }
                const auto run = [&] {
                    return Kernel::execute_moe_grouped_fused_ffn(first, input.data(), uniqueRows, hiddenBlocks, rows, hidden, packed.data(),
                        static_cast<int>(rows.size()), intermediate, interBlocks, last);
                };
                if (f == 0)
                {
                    const ScopedPerfStats stats;
                    ASSERT_TRUE(run());
                    EXPECT_EQ(stats.tag("kernel.cpu_native_quantised_grouped_moe_fused_ffn_calls", "schedule"),
                        routes == &decode ? "standalone_rows" : schedule);
                }
                else ASSERT_TRUE(run());
                for (int e = 0, route = 0; e < experts; ++e)
                    for (const int row : (*routes)[e])
                        EXPECT_EQ(std::memcmp(down.data() + hidden * route++, bank[e].expected.data() + row * hidden, hidden * sizeof(float)), 0)
                            << "expert " << e << ", row " << row;
            }
    }
}

/**
 * @test Split-K standalone one-row MoE matches native serial decode on every ISA.
 *
 * hidden=512 gives sixteen ordered expert K partitions; one route of
 * intermediate=256 leaves eight gate tiles, so sixteen workers select a two-way
 * and thirty-two workers a four-way gate/up K split. Both standalone entries
 * (the invocation-owned prepared tiles and the in-team plan) must publish the
 * serial projection bytes for every codebook, including the split ranges and
 * their in-order fold.
 */
TEST(RetainedCPUMegakernelReplay, StandaloneMoESplitKAllCodebooksReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using Plan = Kernel::StandaloneMoEOneRowPlan;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 18u);
    constexpr int hidden = 512;
    constexpr int intermediate = 256;
    constexpr size_t routes = 1;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    const auto base_input = makeDeterministicFloats(static_cast<size_t>(hidden), 53);

    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "split-k format=" << fmt.label);
        auto w_gate = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 900u + static_cast<uint32_t>(fi));
        auto w_up = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1000u + static_cast<uint32_t>(fi));
        auto w_down = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 1100u + static_cast<uint32_t>(fi));
        const float scale = composedMoEVerifierInputMultiplier(*w_gate, *w_up, 1.5f);
        std::vector<float> input_fp32(static_cast<size_t>(hidden));
        for (int i = 0; i < hidden; ++i)
            input_fp32[static_cast<size_t>(i)] = base_input[static_cast<size_t>(i)] * scale;

        Kernel k_gate(w_gate.get(), 0, -1, policy);
        Kernel k_up(w_up.get(), 0, -1, policy);
        Kernel k_down(w_down.get(), 0, -1, policy);
        ASSERT_TRUE(k_gate.isValid() && k_up.isValid() && k_down.isValid());
        std::vector<Q8_1Block> in_q8(static_cast<size_t>(hidden_blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            input_fp32.data(), in_q8.data(), 1, hidden, hidden_blocks, policy);

        // Serial oracle: each projection alone, then the canonical SwiGLU and Q8 publication.
        NativeQuantisedTestPartialStorage p_gate(k_gate.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_up(k_up.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_down(k_down.packedWeights(), 1);
        std::vector<float> ref_gate(static_cast<size_t>(intermediate)), ref_up(static_cast<size_t>(intermediate));
        std::vector<float> ref_act(static_cast<size_t>(intermediate)), ref_down(static_cast<size_t>(hidden));
        std::vector<Q8_1Block> ref_act_q8(static_cast<size_t>(inter_blocks));
        runGemvOracle(k_gate.packedWeights(), in_q8.data(), ref_gate.data(), p_gate.span(), 1);
        runGemvOracle(k_up.packedWeights(), in_q8.data(), ref_up.data(), p_up.span(), 1);
        primitives::compute_swiglu_gpu_aligned_expert_serial(ref_gate.data(), ref_up.data(), ref_act.data(), intermediate);
        cpu::native_quantised::quantize_activations_to_q8_1(
            ref_act.data(), ref_act_q8.data(), 1, intermediate, inter_blocks, policy);
        runGemvOracle(k_down.packedWeights(), ref_act_q8.data(), ref_down.data(), p_down.span(), 1);

        // This public entry borrows float storage, not a SIMD-aligned bank.
        // Force a valid offset that used to fault in the AVX2/AVX-512 fold.
        std::vector<float> splitk_storage(Kernel::kStandaloneMoESplitKScratchFloats + 1, 0.0f);
        const auto offset = (reinterpret_cast<std::uintptr_t>(splitk_storage.data()) & 31u) == 0 ? 1u : 0u;
        const auto splitk_buf = std::span(splitk_storage).subspan(offset, Kernel::kStandaloneMoESplitKScratchFloats);
        ASSERT_NE(reinterpret_cast<std::uintptr_t>(splitk_buf.data()) & 31u, 0u);
        for (const auto [threads, expected_split] : {std::pair{16, 2}, std::pair{32, 4}})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> gate_out(routes * intermediate, -71.0f), up_out(routes * intermediate, -72.0f);
            std::vector<float> down_out(routes * hidden, -73.0f);
            std::vector<Q8_1Block> act_q8(routes * static_cast<size_t>(inter_blocks));
            std::vector<Desc> gate_descs{
                {.kernel = &k_gate, .input_q8 = in_q8.data(), .output = gate_out.data(),
                 .rows = 1, .n = intermediate, .ldc = intermediate},
                {.kernel = &k_up, .input_q8 = in_q8.data(), .output = up_out.data(),
                 .rows = 1, .n = intermediate, .ldc = intermediate}};
            std::vector<Desc> down_descs{
                {.kernel = &k_down, .input_q8 = act_q8.data(), .output = down_out.data(),
                 .rows = 1, .n = hidden, .ldc = hidden}};

            Plan plan{};
            ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowPlan(
                plan, gate_descs, down_descs, hidden, intermediate, threads, activeISALevel(), splitk_buf.size()));
            EXPECT_EQ(plan.k_split, expected_split);
            std::atomic<bool> ok{true};
            auto run = [&]() {
                if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(plan, act_q8, splitk_buf.data(), splitk_buf.size()))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(run(););
            ASSERT_TRUE(ok.load());
            EXPECT_EQ(std::memcmp(gate_out.data(), ref_gate.data(), intermediate * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(up_out.data(), ref_up.data(), intermediate * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(act_q8.data(), ref_act_q8.data(), inter_blocks * sizeof(Q8_1Block)), 0);
            EXPECT_EQ(std::memcmp(down_out.data(), ref_down.data(), hidden * sizeof(float)), 0);

            // The invocation-owned prepared tiles select the same split from the team width.
            std::fill(gate_out.begin(), gate_out.end(), -81.0f);
            std::fill(up_out.begin(), up_out.end(), -82.0f);
            std::fill(down_out.begin(), down_out.end(), -83.0f);
            const auto prepared = Kernel::tryExecuteStandaloneMoEOneRow(
                std::span(gate_descs), std::span(down_descs), std::span(act_q8), hidden, intermediate);
            ASSERT_TRUE(prepared.has_value());
            ASSERT_TRUE(*prepared);
            EXPECT_EQ(std::memcmp(gate_out.data(), ref_gate.data(), intermediate * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(up_out.data(), ref_up.data(), intermediate * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(down_out.data(), ref_down.data(), hidden * sizeof(float)), 0);
        }
    }
}

/**
 * @test Grouped fused MoE FFN publishes serial bytes with column and row tails.
 *
 * hidden=288 and intermediate=352 leave a 32-column tail chunk in every
 * projection; two experts own 4 and 3 route rows, so strips end in a native
 * four-row tile and a three-row tail tile. Superblock sources need K % 256 and
 * are covered by GroupedMoEFusedFFNAllFormatsReplay.
 */
TEST(RetainedCPUMegakernelReplay, GroupedMoEFusedFFNColumnAndRowTailsReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;

    const auto &formats = quantizedMoEVerifierFormats();
    constexpr int hidden = 288;
    constexpr int intermediate = 352;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    constexpr int unique_rows = 5;
    constexpr std::array<int, 2> expert_rows{4, 3};
    constexpr int route_rows = expert_rows[0] + expert_rows[1];
    const auto base_hidden = makeDeterministicFloats(static_cast<size_t>(unique_rows * hidden), 91);

    size_t covered = 0;
    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        if (fmt.source_is_superblock)
            continue;
        ++covered;
        SCOPED_TRACE(::testing::Message() << "tails format=" << fmt.label);
        std::array<std::unique_ptr<TensorBase>, 6> weights;
        std::vector<std::unique_ptr<Kernel>> kernels;
        for (int e = 0; e < 2; ++e)
        {
            weights[3 * e] = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1200u + 10u * e + fi);
            weights[3 * e + 1] = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1300u + 10u * e + fi);
            weights[3 * e + 2] = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 1400u + 10u * e + fi);
            for (int m = 0; m < 3; ++m)
            {
                kernels.push_back(std::make_unique<Kernel>(weights[3 * e + m].get(), 0, -1, policy));
                ASSERT_TRUE(kernels.back()->isValid());
            }
        }
        const float scale = composedMoEVerifierInputMultiplier(*weights[0], *weights[1], 1.5f);
        std::vector<float> hidden_fp32(static_cast<size_t>(unique_rows * hidden));
        for (size_t i = 0; i < hidden_fp32.size(); ++i)
            hidden_fp32[i] = base_hidden[i] * scale;
        std::vector<Q8_1Block> unique_q8(static_cast<size_t>(unique_rows * hidden_blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            hidden_fp32.data(), unique_q8.data(), unique_rows, hidden, hidden_blocks, policy);

        std::array<int, route_rows> row_map{};
        for (int i = 0; i < route_rows; ++i)
            row_map[static_cast<size_t>(i)] = (i * 3) % unique_rows;

        // Serial oracle per route row and owning expert.
        std::vector<float> ref_down(static_cast<size_t>(route_rows * hidden));
        std::vector<float> tmp_g(intermediate), tmp_u(intermediate), tmp_act(intermediate);
        std::vector<Q8_1Block> tmp_q8(static_cast<size_t>(inter_blocks));
        for (int i = 0; i < route_rows; ++i)
        {
            const int e = i < expert_rows[0] ? 0 : 1;
            const Q8_1Block *rq = unique_q8.data() + static_cast<size_t>(row_map[static_cast<size_t>(i)] * hidden_blocks);
            NativeQuantisedTestPartialStorage pg(kernels[3 * e]->packedWeights(), 1);
            NativeQuantisedTestPartialStorage pu(kernels[3 * e + 1]->packedWeights(), 1);
            NativeQuantisedTestPartialStorage pd(kernels[3 * e + 2]->packedWeights(), 1);
            runGemvOracle(kernels[3 * e]->packedWeights(), rq, tmp_g.data(), pg.span(), 1);
            runGemvOracle(kernels[3 * e + 1]->packedWeights(), rq, tmp_u.data(), pu.span(), 1);
            primitives::compute_swiglu_gpu_aligned_expert_serial(tmp_g.data(), tmp_u.data(), tmp_act.data(), intermediate);
            cpu::native_quantised::quantize_activations_to_q8_1(tmp_act.data(), tmp_q8.data(), 1, intermediate, inter_blocks, policy);
            runGemvOracle(kernels[3 * e + 2]->packedWeights(), tmp_q8.data(),
                          ref_down.data() + static_cast<size_t>(i * hidden), pd.span(), 1);
        }

        for (const int threads : {1, 3, 4})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows * inter_blocks));
            std::vector<float> down_out(static_cast<size_t>(route_rows * hidden), -91.0f);
            std::vector<float> gate_buf(static_cast<size_t>(route_rows * intermediate));
            std::vector<float> up_buf(static_cast<size_t>(route_rows * intermediate));
            std::array<Desc, 4> gu_descs{};
            std::array<Desc, 2> d_descs{};
            int row_begin = 0;
            for (int e = 0; e < 2; ++e)
            {
                const int rows = expert_rows[static_cast<size_t>(e)];
                gu_descs[2 * e] = {.kernel = kernels[3 * e].get(), .input_q8 = unique_q8.data(),
                    .output = gate_buf.data() + static_cast<size_t>(row_begin * intermediate),
                    .rows = rows, .n = intermediate, .ldc = intermediate,
                    .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill};
                gu_descs[2 * e + 1] = {.kernel = kernels[3 * e + 1].get(), .input_q8 = unique_q8.data(),
                    .output = up_buf.data() + static_cast<size_t>(row_begin * intermediate),
                    .rows = rows, .n = intermediate, .ldc = intermediate,
                    .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill};
                d_descs[e] = {.kernel = kernels[3 * e + 2].get(),
                    .input_q8 = act_q8.data() + static_cast<size_t>(row_begin * inter_blocks),
                    .output = down_out.data() + static_cast<size_t>(row_begin * hidden),
                    .rows = rows, .n = hidden, .ldc = hidden,
                    .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill};
                row_begin += rows;
            }
            ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(
                gu_descs, unique_q8.data(), unique_rows, hidden_blocks, row_map,
                hidden, act_q8.data(), route_rows, intermediate, inter_blocks, d_descs));
            for (int i = 0; i < route_rows; ++i)
                EXPECT_EQ(std::memcmp(down_out.data() + static_cast<size_t>(i * hidden),
                                      ref_down.data() + static_cast<size_t>(i * hidden),
                                      static_cast<size_t>(hidden) * sizeof(float)), 0) << "route row " << i;
        }
    }
    EXPECT_GE(covered, 9u);
}

namespace
{
    /**
     * @brief Serial DeepSeek-V4 clamped SwiGLU publication oracle.
     * @details Exact min/max on operand copies, then the canonical GPU-aligned
     * SwiGLU and Q8_1 publication; cross-checked against the production serial
     * authority swiglu_quantize_activations_to_q8_1(..., swiglu_limit).
     */
    std::vector<Q8_1Block> clampedSwiGLUQ8Oracle(const std::vector<float> &gate, const std::vector<float> &up,
                                                 int width, float limit, bool *clamped_any)
    {
        std::vector<float> g = gate, u = up, act(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i)
        {
            const float before_g = g[static_cast<size_t>(i)], before_u = u[static_cast<size_t>(i)];
            device_swiglu_contract::clampOperands(g[static_cast<size_t>(i)], u[static_cast<size_t>(i)], limit);
            if (before_g != g[static_cast<size_t>(i)] || before_u != u[static_cast<size_t>(i)])
                *clamped_any = true;
        }
        primitives::compute_swiglu_gpu_aligned_expert_serial(g.data(), u.data(), act.data(), width);
        const int blocks = width / static_cast<int>(Q8_1Block::BLOCK_SIZE);
        std::vector<Q8_1Block> q8(static_cast<size_t>(blocks)), authority(static_cast<size_t>(blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            act.data(), q8.data(), 1, width, blocks, CPUProjectionNumericalPolicy::GPUAlignedExpert);
        cpu::native_quantised::swiglu_quantize_activations_to_q8_1(
            gate.data(), up.data(), authority.data(), 1, width, blocks,
            CPUProjectionNumericalPolicy::GPUAlignedExpert, limit);
        EXPECT_EQ(std::memcmp(q8.data(), authority.data(), q8.size() * sizeof(Q8_1Block)), 0)
            << "clamp oracle differs from the serial publication authority";
        return q8;
    }
} // namespace

/**
 * @test The DeepSeek-V4 SwiGLU clamp on the standalone (split-K and complete)
 * and grouped CPU megakernels publishes the serial clamped bytes.
 */
TEST(RetainedCPUMegakernelReplay, MoEMegakernelsModelClampReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using Plan = Kernel::StandaloneMoEOneRowPlan;

    const auto &formats = quantizedMoEVerifierFormats();
    constexpr int hidden = 512;
    constexpr int intermediate = 256;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    const auto base_input = makeDeterministicFloats(static_cast<size_t>(3 * hidden), 67);

    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "clamp format=" << fmt.label);
        auto w_gate = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1500u + static_cast<uint32_t>(fi));
        auto w_up = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1600u + static_cast<uint32_t>(fi));
        auto w_down = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 1700u + static_cast<uint32_t>(fi));
        const float scale = composedMoEVerifierInputMultiplier(*w_gate, *w_up, 1.5f);
        Kernel k_gate(w_gate.get(), 0, -1, policy);
        Kernel k_up(w_up.get(), 0, -1, policy);
        Kernel k_down(w_down.get(), 0, -1, policy);
        ASSERT_TRUE(k_gate.isValid() && k_up.isValid() && k_down.isValid());

        constexpr int unique_rows = 3;
        std::vector<float> input_fp32(static_cast<size_t>(unique_rows * hidden));
        for (size_t i = 0; i < input_fp32.size(); ++i)
            input_fp32[i] = base_input[i] * scale;
        std::vector<Q8_1Block> in_q8(static_cast<size_t>(unique_rows * hidden_blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            input_fp32.data(), in_q8.data(), unique_rows, hidden, hidden_blocks, policy);

        // Serial projections per unique row; the limit clamps a real share of operands.
        NativeQuantisedTestPartialStorage pg(k_gate.packedWeights(), 1), pu(k_up.packedWeights(), 1),
            pd(k_down.packedWeights(), 1);
        std::vector<std::vector<float>> gate(unique_rows), up(unique_rows);
        float magnitude = 0.0f;
        for (int r = 0; r < unique_rows; ++r)
        {
            gate[r].resize(intermediate);
            up[r].resize(intermediate);
            runGemvOracle(k_gate.packedWeights(), in_q8.data() + r * hidden_blocks, gate[r].data(), pg.span(), 1);
            runGemvOracle(k_up.packedWeights(), in_q8.data() + r * hidden_blocks, up[r].data(), pu.span(), 1);
            for (int i = 0; i < intermediate; ++i)
                magnitude = std::max({magnitude, std::abs(gate[r][i]), std::abs(up[r][i])});
        }
        ASSERT_GT(magnitude, 0.0f);
        const float limit = 0.25f * magnitude;
        bool clamped_any = false;
        std::vector<std::vector<Q8_1Block>> act(unique_rows);
        std::vector<float> ref_down(static_cast<size_t>(unique_rows * hidden));
        for (int r = 0; r < unique_rows; ++r)
        {
            act[r] = clampedSwiGLUQ8Oracle(gate[r], up[r], intermediate, limit, &clamped_any);
            runGemvOracle(k_down.packedWeights(), act[r].data(), ref_down.data() + r * hidden, pd.span(), 1);
        }
        ASSERT_TRUE(clamped_any) << "the limit must clamp at least one operand";

        // Standalone one-row: complete tiles (4 workers) and two-/four-way split-K (16/32 workers).
        std::vector<float> splitk_buf(Kernel::kStandaloneMoESplitKScratchFloats, 0.0f);
        for (const auto [threads, expected_split] : {std::pair{4, 1}, std::pair{16, 2}, std::pair{32, 4}})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> gate_out(intermediate), up_out(intermediate), down_out(hidden, -73.0f);
            std::vector<Q8_1Block> act_q8(static_cast<size_t>(inter_blocks));
            std::vector<Desc> gate_descs{
                {.kernel = &k_gate, .input_q8 = in_q8.data(), .output = gate_out.data(),
                 .rows = 1, .n = intermediate, .ldc = intermediate},
                {.kernel = &k_up, .input_q8 = in_q8.data(), .output = up_out.data(),
                 .rows = 1, .n = intermediate, .ldc = intermediate}};
            std::vector<Desc> down_descs{
                {.kernel = &k_down, .input_q8 = act_q8.data(), .output = down_out.data(),
                 .rows = 1, .n = hidden, .ldc = hidden}};
            Plan plan{};
            ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowPlan(plan, gate_descs, down_descs, hidden, intermediate,
                threads, activeISALevel(), splitk_buf.size(), limit));
            EXPECT_EQ(plan.k_split, expected_split);
            std::atomic<bool> ok{true};
            auto run = [&]() {
                if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(plan, act_q8, splitk_buf.data(), splitk_buf.size()))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(run(););
            ASSERT_TRUE(ok.load());
            EXPECT_EQ(std::memcmp(act_q8.data(), act[0].data(), inter_blocks * sizeof(Q8_1Block)), 0);
            EXPECT_EQ(std::memcmp(down_out.data(), ref_down.data(), hidden * sizeof(float)), 0);

            std::fill(down_out.begin(), down_out.end(), -83.0f);
            const auto prepared = Kernel::tryExecuteStandaloneMoEOneRow(
                std::span(gate_descs), std::span(down_descs), std::span(act_q8), hidden, intermediate, limit);
            ASSERT_TRUE(prepared.has_value());
            ASSERT_TRUE(*prepared);
            EXPECT_EQ(std::memcmp(act_q8.data(), act[0].data(), inter_blocks * sizeof(Q8_1Block)), 0);
            EXPECT_EQ(std::memcmp(down_out.data(), ref_down.data(), hidden * sizeof(float)), 0);
        }

        // Grouped fused FFN over five route rows (one four-row tile plus a tail row).
        constexpr int route_rows = 5;
        const std::array<int, route_rows> row_map{0, 2, 1, 2, 0};
        for (const int threads : {1, 4})
        {
            SCOPED_TRACE(::testing::Message() << "grouped threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> gate_buf(static_cast<size_t>(route_rows * intermediate));
            std::vector<float> up_buf(static_cast<size_t>(route_rows * intermediate));
            std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows * inter_blocks));
            std::vector<float> down_out(static_cast<size_t>(route_rows * hidden), -91.0f);
            std::array<Desc, 2> gu{{
                {.kernel = &k_gate, .input_q8 = in_q8.data(), .output = gate_buf.data(), .rows = route_rows,
                 .n = intermediate, .ldc = intermediate, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                {.kernel = &k_up, .input_q8 = in_q8.data(), .output = up_buf.data(), .rows = route_rows,
                 .n = intermediate, .ldc = intermediate, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill}}};
            std::array<Desc, 1> dd{{
                {.kernel = &k_down, .input_q8 = act_q8.data(), .output = down_out.data(), .rows = route_rows,
                 .n = hidden, .ldc = hidden, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill}}};
            ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(gu, in_q8.data(), unique_rows, hidden_blocks, row_map,
                hidden, act_q8.data(), route_rows, intermediate, inter_blocks, dd, std::nullopt, limit));
            for (int i = 0; i < route_rows; ++i)
            {
                const int src = row_map[static_cast<size_t>(i)];
                EXPECT_EQ(std::memcmp(act_q8.data() + i * inter_blocks, act[src].data(),
                                      inter_blocks * sizeof(Q8_1Block)), 0) << "route row " << i;
                EXPECT_EQ(std::memcmp(down_out.data() + i * hidden, ref_down.data() + src * hidden,
                                      hidden * sizeof(float)), 0) << "route row " << i;
            }
        }
    }
}

/**
 * @test Skewed prefill splits whole-expert ownership only at native row tiles.
 * @details Replay a 67-row hot expert plus sparse peers on an odd three-worker
 * team. Reuse dirty Q8 scratch and an indexed Down bank across shrink/regrowth.
 * The original per-row projection trees and clamped SwiGLU are the oracle.
 */
TEST(RetainedCPUMegakernelReplay, GroupedMoESkewedWholeExpertStripReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using cpu::native_quantised::CPUProjectionOutputRows;
    constexpr int width = 256, blocks = width / Q8_1Block::BLOCK_SIZE;
    constexpr int experts = 6, uniqueRows = 7, capacity = 82, stride = width + 1;
    constexpr float guard = -1409.125f, clamp = 0.125f;
    constexpr auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    const auto &gateFormat = quantizedVerifierFormat("IQ2_S");
    const auto &downFormat = quantizedVerifierFormat("IQ3_XXS");
    const auto g = gateFormat.create({width, width}, 17019u);
    const auto u = gateFormat.create({width, width}, 17033u);
    const auto d = downFormat.create({width, width}, 17047u);
    Kernel gate(g.get(), 0, -1, policy), up(u.get(), 0, -1, policy), down(d.get(), 0, -1, policy);
    ASSERT_TRUE(gate.isValid() && up.isValid() && down.isValid());

    auto input = makeDeterministicFloats(uniqueRows * width, 5019u);
    const auto multiplier = composedMoEVerifierInputMultiplier(*g, *u, 1.5f);
    for (auto &x : input) x *= multiplier;
    std::vector<Q8_1Block> original(uniqueRows * blocks);
    cpu::native_quantised::quantize_activations_to_q8_1(input.data(), original.data(), uniqueRows, width, blocks, policy);
    NativeQuantisedTestPartialStorage pg(gate.packedWeights(), 1), pu(up.packedWeights(), 1), pd(down.packedWeights(), 1);
    std::vector<float> gRow(width), uRow(width), expectedDown(uniqueRows * width);
    std::array<std::vector<Q8_1Block>, uniqueRows> expectedPack;
    bool didClamp = false;
    for (int i = 0; i < uniqueRows; ++i)
    {
        runGemvOracle(gate.packedWeights(), original.data() + i * blocks, gRow.data(), pg.span(), 1);
        runGemvOracle(up.packedWeights(), original.data() + i * blocks, uRow.data(), pu.span(), 1);
        expectedPack[i] = clampedSwiGLUQ8Oracle(gRow, uRow, width, clamp, &didClamp);
        runGemvOracle(down.packedWeights(), expectedPack[i].data(), expectedDown.data() + i * width, pd.span(), 1);
    }
    ASSERT_TRUE(didClamp);

    llaminar::v2::ThreadCountGuard team(3);
    std::vector<float> gateScratch(capacity * width), upScratch(capacity * width);
    std::vector<float> bank(2 * capacity * stride, guard);
    std::vector<Q8_1Block> activation(capacity * blocks);
    constexpr std::array large{67, 5, 4, 3, 2, 1};
    constexpr std::array small{3, 1, 1, 1, 1, 1};
    static_assert(67 + 5 + 4 + 3 + 2 + 1 == capacity);
    for (const auto &roster : {large, small, large})
    {
        std::fill(bank.begin(), bank.end(), guard);
        const auto initialPack = activation;
        auto expectedBank = bank;
        auto pack = initialPack;
        std::array<int, capacity> slots{}, map{};
        std::array<Desc, 2 * experts> gu{};
        std::array<Desc, experts> dd{};
        int offset = 0;
        for (int e = 0; e < experts; ++e)
        {
            for (int r = 0; r < roster[e]; ++r)
            {
                const int flat = offset + r;
                const int slot = 2 * flat;
                const int src = (r * 3 + e) % uniqueRows;
                slots[flat] = slot;
                map[flat] = src;
                std::copy_n(expectedDown.data() + src * width, width, expectedBank.data() + slot * stride);
                std::copy_n(expectedPack[src].data(), blocks, pack.data() + flat * blocks);
            }
            constexpr auto prefill = cpu::native_quantised::ProjectionRowsPurpose::Prefill;
            gu[2 * e] = {.kernel = &gate, .input_q8 = original.data(), .output = gateScratch.data() + offset * width,
                .rows = roster[e], .n = width, .ldc = width, .purpose = prefill};
            gu[2 * e + 1] = {.kernel = &up, .input_q8 = original.data(), .output = upScratch.data() + offset * width,
                .rows = roster[e], .n = width, .ldc = width, .purpose = prefill};
            dd[e] = {.kernel = &down, .input_q8 = activation.data() + offset * blocks, .output = bank.data(),
                .rows = roster[e], .n = width, .ldc = stride, .purpose = prefill,
                .output_rows = CPUProjectionOutputRows::indexed(bank, stride, width, std::span(slots).subspan(offset, roster[e]))};
            offset += roster[e];
        }
        ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(gu, original.data(), uniqueRows, blocks, std::span(map).first(offset),
            width, activation.data(), offset, width, blocks, dd, std::nullopt, clamp));
        EXPECT_EQ(std::memcmp(bank.data(), expectedBank.data(), bank.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(activation.data(), pack.data(), activation.size() * sizeof(Q8_1Block)), 0);
    }
}

/** @test NativeCPUCollectiveProgram AUTO selects UPI for arbitrary same-node counts and MPI cross-node. */
TEST(RetainedCPUMegakernelReplay, NativeCPUCollectiveProgramAutoSelectsUPIOnSameNode)
{
    for (const int degree : {2, 3, 4, 5, 8})
    {
        std::vector<NativeCPUCollectiveProgram::Participant> same_node;
        for (int r = 0; r < degree; ++r)
        {
            same_node.push_back({
                .world_rank = r,
                .address = {.hostname = "node0", .numa_node = r,
                            .device_type = DeviceType::CPU, .device_ordinal = 0},
            });
        }
        const auto prog = NativeCPUCollectiveProgram::forBoundExpertShardDomain(
            10 + degree, CollectiveBackendType::AUTO, same_node);
        EXPECT_EQ(prog.backend(), CollectiveBackendType::UPI) << "degree=" << degree;
        EXPECT_EQ(prog.participants().size(), static_cast<size_t>(degree));
    }

    // Cross-node must not select UPI
    std::vector<NativeCPUCollectiveProgram::Participant> cross_node{
        {.world_rank = 0, .address = {.hostname = "node0", .numa_node = 0, .device_type = DeviceType::CPU, .device_ordinal = 0}},
        {.world_rank = 1, .address = {.hostname = "node1", .numa_node = 0, .device_type = DeviceType::CPU, .device_ordinal = 0}},
    };
    const auto cross_prog = NativeCPUCollectiveProgram::forBoundExpertShardDomain(
        99, CollectiveBackendType::AUTO, cross_node);
    EXPECT_EQ(cross_prog.backend(), CollectiveBackendType::MPI);
}

/** @test CPUNativeQuantisedTileConfig floor-K-tiles stays positive and covers all K-blocks across thread counts. */
TEST(RetainedCPUMegakernelReplay, CPUNativeQuantisedTileConfigFloorKTilesContract)
{
    using namespace cpu::native_quantised;
    // An explicit server-class geometry keeps this arithmetic contract
    // independent of the host's cache observation (some VMs publish none).
    const CPUCacheGeometry cache{.private_l2_bytes = 2u << 20, .shared_l3_bytes = 32u << 20,
                                 .private_l2_ways = 16, .shared_l3_ways = 16};
    ASSERT_TRUE(cache.isValid());
    const NativeQuantisedPreparedFootprint fp{
        .encoding = CPUNativeQuantisedEncoding::NibbleLUT,
        .is_asymmetric = false,
        .weight_bytes_per_n_chunk_k_block = 512u,
        .activation_bytes_per_row_k_block = 36u,
        .output_bytes_per_row_n_chunk = 128u,
    };
    ASSERT_TRUE(fp.isValid());
    for (const int workers : {1, 4, 8, 14, 28})
    {
        for (const int n : {64, 320, 640, 2560, 10240})
        {
            for (const int k : {256, 320, 640, 2560})
            {
                const auto cfg = serialTileConfigForPreparedProjection(
                    fp, /*codebook_id=*/5, CPUProjectionNumericalPolicy::BackendNative,
                    n, k, workers, cache);
                // Check cache tiling independently: ARMRegisterK does not use
                // cache-derived N chunks for its serial projection tree.
                const auto tiled = computeTileConfig(n, k, 1, fp, workers, cache);
                EXPECT_GE(tiled.n_block_chunks, 1);
                EXPECT_GE(tiled.k_tiles, 0);
                EXPECT_LE(tiled.k_tiles, k / 32);
#if defined(__aarch64__)
                EXPECT_EQ(cfg.n_block_chunks, 0);
                EXPECT_EQ(cfg.k_tiles, 1);
#else
                EXPECT_EQ(cfg.n_block_chunks, tiled.n_block_chunks);
                EXPECT_EQ(cfg.k_tiles, tiled.k_tiles);
#endif
            }
        }
    }
}

/** @test Q8ResidualCorrection M=1 staggered stack copy matches single-thread oracle byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, Q8ResidualCorrectionSingleRowStaggeredMatchesOracle)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    constexpr int n = 256, k = 320;
    const int bpr = k / Q8_1Block::BLOCK_SIZE;
    auto w = TestTensorFactory::createQ8_0Random({static_cast<size_t>(n), static_cast<size_t>(k)}, 9123u);
    Kernel gemm(w.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    ASSERT_TRUE(gemm.isValid());

    const auto x = makeDeterministicFloats(static_cast<size_t>(4 * k), 19);
    std::vector<float> act1(static_cast<size_t>(k)), out_ref(static_cast<size_t>(n));
    std::vector<Q8_1Block> p_ref(static_cast<size_t>(bpr)), r_ref(static_cast<size_t>(bpr));
    {
        llaminar::v2::ThreadCountGuard team(1);
        cpu::native_quantised::cpuHCResidualDownQ8Projection(
            gemm.packedWeights(), x.data(), act1.data(), out_ref.data(),
            DeviceRowRange::fullyActive(1), p_ref, r_ref);
    }
    for (const int threads : {1, 4, 8})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        std::vector<float> act_mt(static_cast<size_t>(k)), out_mt(static_cast<size_t>(n), -99.0f);
        std::vector<Q8_1Block> p_mt(static_cast<size_t>(bpr)), r_mt(static_cast<size_t>(bpr));
        cpu::native_quantised::cpuHCResidualDownQ8Projection(
            gemm.packedWeights(), x.data(), act_mt.data(), out_mt.data(),
            DeviceRowRange::fullyActive(1), p_mt, r_mt);
        EXPECT_EQ(std::memcmp(out_mt.data(), out_ref.data(), out_ref.size() * sizeof(float)), 0)
            << "threads=" << threads;
    }
}

/** @test CPU megakernel policy gates CPU-only and Q16 serial quantize inside OMP_SINGLE never deadlocks (ON6). */
TEST(RetainedCPUMegakernelReplay, PolicySelectionAndQ16SerialInsideOMPSingleNoDeadlock)
{
    EXPECT_TRUE(usesRetainedCPUMegakernels(
        true, DeviceId::cpu(), ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, 1));
    EXPECT_FALSE(usesRetainedCPUMegakernels(
        false, DeviceId::cpu(), ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, 1));
    EXPECT_FALSE(usesRetainedCPUMegakernels(
        true, DeviceId::cuda(0), ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, 1));
    EXPECT_FALSE(usesRetainedCPUMegakernels(
        true, DeviceId::rocm(0), ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, 1));
    EXPECT_FALSE(usesRetainedCPUMegakernels(
        true, DeviceId::cpu(), ForwardExecutionPhase::Prefill, ForwardExecutionRole::MainInference, 64, 1));

    // ON6 deadlock regression: serial Q16_1 quantization inside OMP_LAYER_PARALLEL + OMP_SINGLE
    // must complete without entering OMP_WORKSHARE_REGION and match Q16_1Tensor::copyFrom_fp32.
    constexpr int cols = 512;
    const auto src = makeDeterministicFloats(static_cast<size_t>(cols), 55);
    Q16_1Tensor ref_q16({1u, static_cast<size_t>(cols)});
    ASSERT_TRUE(ref_q16.copyFrom_fp32(src.data()));

    for (const int threads : {1, 4, 8})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        Q16_1Tensor single_q16({1u, static_cast<size_t>(cols)});
        auto *dst_blocks = reinterpret_cast<Q16_1Block *>(single_q16.raw_mutable_data());
        auto run = [&]() {
            auto quantize_fn = [&]() {
                quantizeFP32ToQ16Serial(src.data(), dst_blocks, static_cast<size_t>(cols));
            };
            OMP_SINGLE(quantize_fn);
        };
        OMP_LAYER_PARALLEL(run(););
        EXPECT_EQ(std::memcmp(single_q16.raw_data(), ref_q16.raw_data(),
                              static_cast<size_t>(cols / Q16_1Block::BLOCK_SIZE) * sizeof(Q16_1Block)), 0)
            << "Q16 serial parity threads=" << threads;
    }
}

/** @test Core-private L1d value-slice GDN prefill matches single-slice oracle byte-for-byte with subnormals and non-zero phase. */
TEST(RetainedCPUMegakernelReplay, GDNValueSlicePrefillMatchesSingleSliceReplay)
{
    constexpr int d_k = 128;
    constexpr int d_v = 128;
    const CPUGDNStateLayout layout(1, d_k, d_v);

    // Part 1: Direct epoch primitive check across all 3 finalizeValueSliceState branches:
    //   initial_phase = 3 with rows = {3 (no flush), 5 (exact flush -> phase 0), 41 (multi-flush -> phase 4)}.
    for (const int rows : {3, 5, 41})
    {
        std::vector<float> init_state(static_cast<size_t>(layout.headFloats()), 0.0f);
        // Seed checkpoint matrix with deterministic floats + IEEE subnormal entries.
        auto mat_seed = makeDeterministicFloats(static_cast<size_t>(d_k * d_v), rows + 17);
        for (size_t i = 0; i < mat_seed.size(); ++i)
            init_state[1u + i] = ((i % 19u) == 0u) ? 1.5e-40f : (((i % 23u) == 0u) ? -3.0e-41f : mat_seed[i] * 0.05f);
        // Establish a canonical initial_phase = 3 state via 3 single-row runs.
        const auto pre_q = makeDeterministicFloats(static_cast<size_t>(3 * d_k), 21);
        const auto pre_k = makeDeterministicFloats(static_cast<size_t>(3 * d_k), 22);
        const auto pre_v = makeDeterministicFloats(static_cast<size_t>(3 * d_v), 23);
        const std::vector<float> pre_decay = {0.91f, 0.87f, 0.94f};
        const std::vector<float> pre_beta = {0.25f, 0.40f, 0.31f};
        std::vector<float> pre_out(static_cast<size_t>(3 * d_v), 0.0f);
        cpu_gdn_epoch::run(layout, init_state.data(), init_state.data(),
            pre_q.data(), pre_k.data(), pre_v.data(), pre_decay.data(), pre_beta.data(),
            3, d_k, d_v, 1, pre_out.data(), d_v);
        ASSERT_EQ(static_cast<int>(init_state[0]), 3);

        const auto q = makeDeterministicFloats(static_cast<size_t>(rows * d_k), rows + 31);
        const auto k = makeDeterministicFloats(static_cast<size_t>(rows * d_k), rows + 37);
        const auto v = makeDeterministicFloats(static_cast<size_t>(rows * d_v), rows + 41);
        std::vector<float> decay(static_cast<size_t>(rows)), beta(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r)
        {
            decay[static_cast<size_t>(r)] = 0.75f + 0.01f * static_cast<float>(r % 20);
            beta[static_cast<size_t>(r)] = 0.15f + 0.02f * static_cast<float>(r % 15);
        }

        std::vector<float> ref_state = init_state;
        std::vector<float> ref_out(static_cast<size_t>(rows * d_v), -77.0f);
        cpu_gdn_epoch::run(layout, ref_state.data(), ref_state.data(),
            q.data(), k.data(), v.data(), decay.data(), beta.data(),
            rows, d_k, d_v, 1, ref_out.data(), d_v);

        std::vector<float> slice_state = init_state;
        std::vector<float> slice_out(static_cast<size_t>(rows * d_v), -88.0f);
        const int init_phase = static_cast<int>(slice_state[0]);
        const int max_epochs = (rows + CPUGDNStateLayout::kPeriod - 1) / CPUGDNStateLayout::kPeriod + 1;
        std::vector<float> pre_x(static_cast<size_t>(rows * d_k), 0.0f);
        std::vector<float> pre_c(static_cast<size_t>(rows * CPUGDNStateLayout::kPeriod), 0.0f);
        std::vector<uint8_t> pre_f(static_cast<size_t>(max_epochs), 0u);
        for (int e = 0; e < max_epochs; ++e)
        {
            const int first_cap = CPUGDNStateLayout::kPeriod - init_phase;
            const int epoch_first = (e == 0) ? 0 : (first_cap + (e - 1) * CPUGDNStateLayout::kPeriod);
            if (epoch_first >= rows)
                break;
            const int epoch_phase = (e == 0) ? init_phase : 0;
            const int epoch_len = std::min(rows - epoch_first, CPUGDNStateLayout::kPeriod - epoch_phase);
            const float *k_rows[CPUGDNStateLayout::kPeriod];
            float d_arr[CPUGDNStateLayout::kPeriod];
            float b_arr[CPUGDNStateLayout::kPeriod];
            for (int p = 0; p < epoch_phase; ++p)
            {
                const float *rec = layout.record(slice_state.data(), p);
                k_rows[p] = rec;
                d_arr[p] = rec[d_k + d_v];
                b_arr[p] = rec[d_k + d_v + 1];
            }
            for (int r = 0; r < epoch_len; ++r)
            {
                const int row = epoch_first + r;
                k_rows[epoch_phase + r] = k.data() + static_cast<size_t>(row) * d_k;
                d_arr[epoch_phase + r] = decay[static_cast<size_t>(row)];
                b_arr[epoch_phase + r] = beta[static_cast<size_t>(row)];
            }
            cpu_gdn_epoch::contractEpochQueries(
                d_k, k_rows, d_arr, b_arr,
                q.data() + static_cast<size_t>(epoch_first) * d_k, d_k,
                epoch_phase, epoch_len,
                pre_x.data() + static_cast<size_t>(epoch_first) * d_k,
                pre_c.data() + static_cast<size_t>(epoch_first) * CPUGDNStateLayout::kPeriod,
                /*subnormal_risk=*/false);
        }
        cpu_gdn_epoch::runValueSlicePrecomputed(layout, slice_state.data(), slice_state.data(),
            k.data(), v.data(), decay.data(), beta.data(),
            pre_x.data(), pre_c.data(), pre_f.data(),
            rows, d_k, d_v, 1, slice_out.data(), d_v, 0, 64);
        cpu_gdn_epoch::runValueSlicePrecomputed(layout, slice_state.data(), slice_state.data(),
            k.data(), v.data(), decay.data(), beta.data(),
            pre_x.data(), pre_c.data(), pre_f.data(),
            rows, d_k, d_v, 1, slice_out.data(), d_v, 64, 128);
        cpu_gdn_epoch::finalizeValueSliceState(layout, slice_state.data(),
            k.data(), v.data(), decay.data(), beta.data(), rows, d_k, d_v, 1);

        EXPECT_EQ(std::memcmp(slice_out.data(), ref_out.data(), ref_out.size() * sizeof(float)), 0)
            << "runValueSlicePrecomputed output mismatch rows=" << rows;
        EXPECT_EQ(std::memcmp(slice_state.data(), ref_state.data(), ref_state.size() * sizeof(float)), 0)
            << "runValueSlicePrecomputed terminal state mismatch rows=" << rows;
    }

    // Part 2: End-to-end CPUGatedDeltaNet::chunk_forward with n_heads = 4 < 8 workers
    // (triggers use_v_slice_parallel = true at 8 threads, false at 1 thread) + subnormal state.
    constexpr int n_heads = 4;
    constexpr int seq_len = 37;
    const CPUGDNStateLayout full_layout(n_heads, d_k, d_v);
    std::vector<float> base_state(static_cast<size_t>(n_heads) * static_cast<size_t>(full_layout.headFloats()), 0.0f);
    for (int h = 0; h < n_heads; ++h)
    {
        float *hs = base_state.data() + static_cast<size_t>(h) * full_layout.headFloats();
        for (int i = 0; i < d_k * d_v; ++i)
            hs[1 + i] = ((i + h) % 17 == 0) ? 1.25e-40f : 0.001f * static_cast<float>((i % 13) - 6);
    }
    const auto Q = makeDeterministicFloats(static_cast<size_t>(seq_len * n_heads * d_k), 101);
    const auto K = makeDeterministicFloats(static_cast<size_t>(seq_len * n_heads * d_k), 102);
    const auto V = makeDeterministicFloats(static_cast<size_t>(seq_len * n_heads * d_v), 103);
    const auto alpha = makeDeterministicFloats(static_cast<size_t>(seq_len * n_heads), 104);
    const auto beta_raw = makeDeterministicFloats(static_cast<size_t>(seq_len * n_heads), 105);
    const std::vector<float> A_log(static_cast<size_t>(n_heads), -0.5f);
    const std::vector<float> dt_bias(static_cast<size_t>(n_heads), 0.1f);

    CPUGatedDeltaNet gdn;
    std::vector<float> state_1t = base_state;
    std::vector<float> out_1t(static_cast<size_t>(seq_len * n_heads * d_v), -55.0f);
    {
        llaminar::v2::ThreadCountGuard team(1);
        ASSERT_TRUE(gdn.chunk_forward(Q.data(), K.data(), V.data(), alpha.data(), beta_raw.data(),
            A_log.data(), dt_bias.data(), out_1t.data(), state_1t.data(),
            seq_len, n_heads, d_k, d_v, /*chunk_size=*/64, /*use_qk_l2norm=*/true));
    }
    for (const int threads : {4, 8})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        std::vector<float> state_mt = base_state;
        std::vector<float> out_mt(static_cast<size_t>(seq_len * n_heads * d_v), -66.0f);
        ASSERT_TRUE(gdn.chunk_forward(Q.data(), K.data(), V.data(), alpha.data(), beta_raw.data(),
            A_log.data(), dt_bias.data(), out_mt.data(), state_mt.data(),
            seq_len, n_heads, d_k, d_v, /*chunk_size=*/64, /*use_qk_l2norm=*/true));
        EXPECT_EQ(std::memcmp(out_mt.data(), out_1t.data(), out_1t.size() * sizeof(float)), 0)
            << "chunk_forward output mismatch threads=" << threads;
        EXPECT_EQ(std::memcmp(state_mt.data(), state_1t.data(), state_1t.size() * sizeof(float)), 0)
            << "chunk_forward state mismatch threads=" << threads;
    }
}

/** @test UnsignedInt8 L1d 3row x 4z strip prefill and 6row x 2z SumPairs match serial M=1 oracle byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, UnsignedInt8L1StripAndSumPairsReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    struct Shape { int n; int k; };
    for (const Shape shape : {Shape{256, 256}, Shape{290, 1024}})
    {
        const int bpr = shape.k / Q8_1Block::BLOCK_SIZE;
        auto w = TestTensorFactory::createQ8_0Random(
            {static_cast<size_t>(shape.n), static_cast<size_t>(shape.k)},
            static_cast<uint32_t>(7000 + shape.n + shape.k));
        Kernel gemm(w.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(gemm.isValid());
        const auto &packed = gemm.packedWeights();

        for (const int threads : {1, 8})
        {
            llaminar::v2::ThreadCountGuard team(threads);
            for (const int M : {12, 13, 49, 83})
            {
                const auto x = makeDeterministicFloats(static_cast<size_t>(M * shape.k), M + shape.n);
                std::vector<Q8_1Block> a_q8(static_cast<size_t>(M * bpr));
                cpu::native_quantised::quantize_activations_to_q8_1(
                    x.data(), a_q8.data(), M, shape.k, bpr, CPUProjectionNumericalPolicy::BackendNative);

                NativeQuantisedTestPartialStorage partials_batch(packed, M);
                std::vector<float> got(static_cast<size_t>(M * shape.n), -99.0f);
                if (activeISALevel() == ISALevel::Scalar)
                {
                    // Grouped TwoRowPairGrid/KPart verifier routes fail fast on Scalar ISA.
                    EXPECT_THROW(
                        cpu::native_quantised::gemm_native_quantised_preq(
                            packed, a_q8.data(), got.data(), partials_batch.span(), M, shape.n,
                            cpu::native_quantised::ISAPath::AUTO,
                            cpu::native_quantised::VerifierRowsPolicy::Auto,
                            cpu::native_quantised::PrefillSchedulePolicy::TwoRowPairGrid),
                        std::runtime_error);
                    continue;
                }
                cpu::native_quantised::gemm_native_quantised_preq(
                    packed, a_q8.data(), got.data(), partials_batch.span(), M, shape.n);

                NativeQuantisedTestPartialStorage partials_one(packed, 1);
                std::vector<float> ref_row(static_cast<size_t>(shape.n), -88.0f);
                for (int r = 0; r < M; ++r)
                {
                    runGemvOracle(packed, a_q8.data() + static_cast<size_t>(r * bpr),
                        ref_row.data(), partials_one.span(), threads);
                    EXPECT_EQ(std::memcmp(got.data() + static_cast<size_t>(r * shape.n),
                                          ref_row.data(), static_cast<size_t>(shape.n) * sizeof(float)), 0)
                        << "L1Strip n=" << shape.n << " k=" << shape.k << " threads=" << threads << " M=" << M << " r=" << r;
                }
            }
        }
    }

    // Exercise 6row x 2z SumPairs (`gemm_6row_unsigned_int8_2z_sum_pairs`) at M = {6, 7, 8, 15}.
    constexpr int n_hc = 320;
    constexpr int k_hc = 320;
    const int bpr_hc = k_hc / Q8_1Block::BLOCK_SIZE;
    auto w_hc = TestTensorFactory::createQ8_0Random({static_cast<size_t>(n_hc), static_cast<size_t>(k_hc)}, 8811u);
    Kernel gemm_hc(w_hc.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    ASSERT_TRUE(gemm_hc.isValid());
    for (const int threads : {1, 4, 8})
    {
        llaminar::v2::ThreadCountGuard team(threads);
        for (const int M : {6, 7, 8, 15})
        {
            const auto x = makeDeterministicFloats(static_cast<size_t>(M * k_hc), 300 + M);
            std::vector<float> got(static_cast<size_t>(M * n_hc), -77.0f);
            std::vector<Q8_1Block> p(static_cast<size_t>(M * bpr_hc)), r(static_cast<size_t>(M * bpr_hc));
            cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                gemm_hc.packedWeights(), x.data(), got.data(), DeviceRowRange::fullyActive(M), p, r);

            std::vector<float> ref_row(static_cast<size_t>(n_hc));
            std::vector<Q8_1Block> p1(static_cast<size_t>(bpr_hc)), r1(static_cast<size_t>(bpr_hc));
            for (int row = 0; row < M; ++row)
            {
                cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                    gemm_hc.packedWeights(), x.data() + static_cast<size_t>(row * k_hc), ref_row.data(),
                    DeviceRowRange::fullyActive(1), p1, r1);
                EXPECT_EQ(std::memcmp(got.data() + static_cast<size_t>(row * n_hc),
                                      ref_row.data(), static_cast<size_t>(n_hc) * sizeof(float)), 0)
                    << "SumPairs threads=" << threads << " M=" << M << " row=" << row;
            }
        }
    }
}

/** @test GroupedMoE 6row x 2z / 3row x 4z kernels and kStripMaxRows=64 boundary match serial decode byte-for-byte. */
TEST(RetainedCPUMegakernelReplay, GroupedMoE2z4zAndLargeStripReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;

    const auto &formats = quantizedMoEVerifierFormats();
    constexpr int hidden = 256;
    constexpr int intermediate = 256;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    constexpr int unique_rows = 11;
    const auto base_hidden = makeDeterministicFloats(static_cast<size_t>(unique_rows * hidden), 93);

    // Exercise UnsignedNibble (Q4_K, Q4_0), CompactFiveBit (Q5_1), and UnsignedInt8 (Q8_0)
    // across rows = {3, 6, 7, 9, 65} (crossing 6row x 2z, 3row x 4z, and kStripMaxRows=64!).
    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        const std::string lbl(fmt.label);
        if (lbl != "Q4_K" && lbl != "Q4_0" && lbl != "Q5_1" && lbl != "Q8_0")
            continue;
        SCOPED_TRACE(::testing::Message() << "grouped_2z4z format=" << lbl);

        auto w_gate = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 900u + static_cast<uint32_t>(fi));
        auto w_up = fmt.create({static_cast<size_t>(intermediate), static_cast<size_t>(hidden)}, 1000u + static_cast<uint32_t>(fi));
        auto w_down = fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(intermediate)}, 1100u + static_cast<uint32_t>(fi));

        const float scale = composedMoEVerifierInputMultiplier(*w_gate, *w_up, 1.5f);
        std::vector<float> hidden_fp32(static_cast<size_t>(unique_rows * hidden));
        for (size_t i = 0; i < hidden_fp32.size(); ++i)
            hidden_fp32[i] = base_hidden[i] * scale;

        std::vector<Q8_1Block> unique_q8(static_cast<size_t>(unique_rows * hidden_blocks));
        cpu::native_quantised::quantize_activations_to_q8_1(
            hidden_fp32.data(), unique_q8.data(), unique_rows, hidden, hidden_blocks, policy);

        Kernel k_gate(w_gate.get(), 0, -1, policy);
        Kernel k_up(w_up.get(), 0, -1, policy);
        Kernel k_down(w_down.get(), 0, -1, policy);
        ASSERT_TRUE(k_gate.isValid() && k_up.isValid() && k_down.isValid());

        NativeQuantisedTestPartialStorage p_g(k_gate.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_u(k_up.packedWeights(), 1);
        NativeQuantisedTestPartialStorage p_d(k_down.packedWeights(), 1);
        std::vector<float> ref_down(static_cast<size_t>(unique_rows * hidden));
        std::vector<float> tmp_g(intermediate), tmp_u(intermediate), tmp_act(intermediate);
        std::vector<Q8_1Block> tmp_q8(static_cast<size_t>(inter_blocks));
        for (int r = 0; r < unique_rows; ++r)
        {
            const Q8_1Block *rq = unique_q8.data() + static_cast<size_t>(r * hidden_blocks);
            runGemvOracle(k_gate.packedWeights(), rq, tmp_g.data(), p_g.span(), 1);
            runGemvOracle(k_up.packedWeights(), rq, tmp_u.data(), p_u.span(), 1);
            primitives::compute_swiglu_gpu_aligned_expert_serial(tmp_g.data(), tmp_u.data(), tmp_act.data(), intermediate);
            cpu::native_quantised::quantize_activations_to_q8_1(tmp_act.data(), tmp_q8.data(), 1, intermediate, inter_blocks, policy);
            runGemvOracle(k_down.packedWeights(), tmp_q8.data(), ref_down.data() + static_cast<size_t>(r * hidden), p_d.span(), 1);
        }

        for (const int threads : {1, 8})
        {
            llaminar::v2::ThreadCountGuard team(threads);
            for (const int route_rows : {3, 6, 7, 9, 65})
            {
                std::vector<int> row_map(static_cast<size_t>(route_rows));
                for (int i = 0; i < route_rows; ++i)
                    row_map[static_cast<size_t>(i)] = i % unique_rows;
                std::vector<float> gate_buf(static_cast<size_t>(route_rows * intermediate));
                std::vector<float> up_buf(static_cast<size_t>(route_rows * intermediate));
                std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows * inter_blocks));
                std::vector<float> down_out(static_cast<size_t>(route_rows * hidden), -91.0f);
                std::array<Desc, 2> gu_descs{{
                    {.kernel = &k_gate, .input_q8 = unique_q8.data(), .output = gate_buf.data(),
                     .rows = route_rows, .n = intermediate, .ldc = intermediate,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                    {.kernel = &k_up, .input_q8 = unique_q8.data(), .output = up_buf.data(),
                     .rows = route_rows, .n = intermediate, .ldc = intermediate,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                }};
                std::array<Desc, 1> d_descs{{
                    {.kernel = &k_down, .input_q8 = act_q8.data(), .output = down_out.data(),
                     .rows = route_rows, .n = hidden, .ldc = hidden,
                     .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                }};
                ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(
                    gu_descs, unique_q8.data(), unique_rows, hidden_blocks, row_map,
                    hidden, act_q8.data(), route_rows, intermediate, inter_blocks, d_descs));
                for (int i = 0; i < route_rows; ++i)
                {
                    const int src_row = row_map[static_cast<size_t>(i)];
                    EXPECT_EQ(std::memcmp(down_out.data() + static_cast<size_t>(i * hidden),
                                          ref_down.data() + static_cast<size_t>(src_row * hidden),
                                          static_cast<size_t>(hidden) * sizeof(float)), 0)
                        << "format=" << lbl << " threads=" << threads << " route_rows=" << route_rows << " i=" << i;
                }
            }
        }
    }
}

/** @test StageRunnerRegistry PP=1 MTP capability delegation enforces exact conjunction/disjunction semantics (ON12). */
TEST(RetainedCPUMegakernelReplay, StageRunnerRegistryMTPDelegationContract)
{
    class CapabilityStubRunner final : public MockDeviceRunner
    {
    public:
        bool preserves_main = false;
        bool logical_base = false;
        bool shifted_reuse = false;
        bool requires_replay = false;
        bool spec_pub = false;
        bool supportsMTPSidecarPreservesMainState() const override { return preserves_main; }
        bool supportsLogicalMTPVerifierBaseCheckpoint() const override { return logical_base; }
        bool supportsMTPShiftedRowReuseFromSidecar() const override { return shifted_reuse; }
        bool requiresMTPDecodeEquivalentVerifierReplay() const override { return requires_replay; }
        bool supportsMTPSpecStatePublication() const override { return spec_pub; }
    };

    // Empty registry returns false for every capability query.
    StageRunnerRegistry empty_reg;
    EXPECT_FALSE(empty_reg.supportsMTPSidecarPreservesMainStateAll());
    EXPECT_FALSE(empty_reg.supportsLogicalMTPVerifierBaseCheckpointAll());
    EXPECT_FALSE(empty_reg.supportsMTPShiftedRowReuseFromSidecarAll());
    EXPECT_FALSE(empty_reg.requiresMTPDecodeEquivalentVerifierReplayAny());
    EXPECT_FALSE(empty_reg.supportsMTPSpecStatePublicationAll());

    auto make_entry = [](int stage_id, const std::string &domain, std::unique_ptr<IInferenceRunner> runner) {
        StageRunnerEntry entry;
        entry.stage_id = stage_id;
        entry.domain_name = domain;
        entry.action.stage_id = stage_id;
        entry.action.domain_name = domain;
        entry.runner = std::move(runner);
        return entry;
    };

    // Single capable stage delegates every positive flag.
    StageRunnerRegistry single_reg;
    auto r0 = std::make_unique<CapabilityStubRunner>();
    r0->preserves_main = true;
    r0->logical_base = true;
    r0->shifted_reuse = true;
    r0->requires_replay = true;
    r0->spec_pub = true;
    single_reg.add(make_entry(0, "cpu_tp", std::move(r0)));
    EXPECT_TRUE(single_reg.supportsMTPSidecarPreservesMainStateAll());
    EXPECT_TRUE(single_reg.supportsLogicalMTPVerifierBaseCheckpointAll());
    EXPECT_TRUE(single_reg.supportsMTPShiftedRowReuseFromSidecarAll());
    EXPECT_TRUE(single_reg.requiresMTPDecodeEquivalentVerifierReplayAny());
    EXPECT_TRUE(single_reg.supportsMTPSpecStatePublicationAll());

    // Mixed stages: All() requires every stage; Any() triggers if any stage requires it.
    StageRunnerRegistry mixed_reg;
    auto m0 = std::make_unique<CapabilityStubRunner>();
    m0->preserves_main = true;
    m0->logical_base = true;
    m0->shifted_reuse = true;
    m0->requires_replay = false;
    m0->spec_pub = true;
    auto m1 = std::make_unique<CapabilityStubRunner>();
    m1->preserves_main = true;
    m1->logical_base = false;
    m1->shifted_reuse = true;
    m1->requires_replay = true;
    m1->spec_pub = false;
    mixed_reg.add(make_entry(0, "stage0", std::move(m0)));
    mixed_reg.add(make_entry(1, "stage1", std::move(m1)));
    EXPECT_TRUE(mixed_reg.supportsMTPSidecarPreservesMainStateAll());
    EXPECT_FALSE(mixed_reg.supportsLogicalMTPVerifierBaseCheckpointAll());
    EXPECT_TRUE(mixed_reg.supportsMTPShiftedRowReuseFromSidecarAll());
    EXPECT_TRUE(mixed_reg.requiresMTPDecodeEquivalentVerifierReplayAny());
    EXPECT_FALSE(mixed_reg.supportsMTPSpecStatePublicationAll());
}

/** @test Small-batch CPU FP32 RMSNorm (M<=16) opts into RetainedTeam MasterSingle lane while M>16 stays None. */
TEST(RetainedCPUMegakernelReplay, CPURetainedTeamModeStageContract)
{
    constexpr size_t hidden = 256;
    const auto vals = makeDeterministicFloats(17u * hidden, 61);
    const auto gamma_vals = makeDeterministicFloats(hidden, 62);
    auto in1 = makeFP32Tensor(1u, hidden, std::vector<float>(vals.begin(), vals.begin() + hidden));
    auto out1 = makeFP32Tensor(1u, hidden, std::vector<float>(hidden, 0.0f));
    auto in4 = makeFP32Tensor(4u, hidden, std::vector<float>(vals.begin(), vals.begin() + 4u * hidden));
    auto out4 = makeFP32Tensor(4u, hidden, std::vector<float>(4u * hidden, 0.0f));
    auto in17 = makeFP32Tensor(17u, hidden, vals);
    auto out17 = makeFP32Tensor(17u, hidden, std::vector<float>(17u * hidden, 0.0f));
    auto gamma = makeFP32Tensor(1u, hidden, gamma_vals);

    RMSNormStage::Params p_m1;
    p_m1.device_id = DeviceId::cpu();
    p_m1.input = in1.get();
    p_m1.output = out1.get();
    p_m1.gamma = gamma.get();
    p_m1.seq_len = 1;
    p_m1.subtract_one = true;
    RMSNormStage stage_m1(p_m1);
    EXPECT_EQ(stage_m1.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::MasterSingle);

    RMSNormStage::Params p_m4 = p_m1;
    p_m4.input = in4.get();
    p_m4.output = out4.get();
    p_m4.seq_len = 4;
    RMSNormStage stage_m4(p_m4);
    EXPECT_EQ(stage_m4.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::MasterSingle);

    RMSNormStage::Params p_m17 = p_m1;
    p_m17.input = in17.get();
    p_m17.output = out17.get();
    p_m17.seq_len = 17;
    RMSNormStage stage_m17(p_m17);
    EXPECT_EQ(stage_m17.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::None);

    // Prepare & execute inside a single retained OpenMP team for M=1 and M=4 and verify bit-exact match.
    std::vector<float> ref_out(4u * hidden, -99.0f);
    std::vector<float> eff_gamma(hidden);
    for (size_t i = 0; i < hidden; ++i) eff_gamma[i] = 1.0f + gamma_vals[i];
    for (size_t r = 0; r < 4u; ++r)
        primitives::rmsnorm_fused_vectorized_row(
            in4->data() + r * hidden, eff_gamma.data(), ref_out.data() + r * hidden, hidden, 1e-6f);

    llaminar::v2::ThreadCountGuard team(4);
    stage_m1.prepareForRetainedTeam(nullptr);
    stage_m4.prepareForRetainedTeam(nullptr);
    std::atomic<bool> ok{true};
    auto body = [&]() {
        if (omp_get_thread_num() == 0)
        {
            if (!stage_m1.execute(nullptr) || !stage_m4.execute(nullptr))
                ok.store(false, std::memory_order_relaxed);
        }
    };
    OMP_LAYER_PARALLEL(body(););
    ASSERT_TRUE(ok.load());
    EXPECT_EQ(std::memcmp(out1->data(), ref_out.data(), hidden * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(out4->data(), ref_out.data(), 4u * hidden * sizeof(float)), 0);
}

/**
 * @test L227: Eliminating duplicate CPU TwoTermQ8 primary Q8_1 encoding and using the
 *       zero-barrier shared failure epoch preserves 0-ULP bit identity across policies,
 *       codebooks, and thread counts {1, 4, 28}, while rejecting nonfinite/overflow inputs.
 */
TEST(RetainedCPUMegakernelReplay, TwoTermQ8PrimaryReuseAndSharedFailureEpochBitExact)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    constexpr int k = 2560; // Exact QFN GDN hidden width (80 K32 blocks = 10,240 B read + 2,880 B write)
    constexpr int n_qkv = 256;
    constexpr int n_z = 256;
    constexpr int bpr = k / Q8_1Block::BLOCK_SIZE;
    static_assert(bpr == 80);

    const auto x_valid = makeDeterministicFloats(k, 227);
    auto w_qkv = TestTensorFactory::createQ8_0Random({static_cast<size_t>(n_qkv), static_cast<size_t>(k)}, 22701u);
    auto w_z_q8 = TestTensorFactory::createQ8_0Random({static_cast<size_t>(n_z), static_cast<size_t>(k)}, 22702u);
    auto w_z_q4k = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(n_z), static_cast<size_t>(k)}, 22703u);

    for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                              CPUProjectionNumericalPolicy::GPUAlignedExpert})
    {
        SCOPED_TRACE(::testing::Message() << "policy=" << static_cast<int>(policy));
        Kernel gemm_qkv(w_qkv.get(), 0, -1, policy);
        Kernel gemm_z_q8(w_z_q8.get(), 0, -1, policy);
        Kernel gemm_z_q4k(w_z_q4k.get(), 0, -1, policy);
        ASSERT_TRUE(gemm_qkv.isValid() && gemm_z_q8.isValid() && gemm_z_q4k.isValid());

        // 1. Canonical baseline: independent quantizeTwoActivationBlocks for Z + standalone TwoTermQ8 for QKV.
        std::vector<Q8_1Block> ref_z_q8(bpr);
        for (int p = 0; p < bpr / 2; ++p)
        {
            cpu::native_quantised::quantizeTwoActivationBlocks(
                x_valid.data() + static_cast<size_t>(p * 64),
                ref_z_q8[static_cast<size_t>(p * 2)],
                ref_z_q8[static_cast<size_t>(p * 2 + 1)],
                policy);
        }

        if (policy != CPUProjectionNumericalPolicy::BackendNative)
        {
            // Verify checked-primary quantization still matches quantizeTwoActivationBlocks bit-for-bit,
            // while TwoTermQ8 execution rejects non-BackendNative policies as required.
            std::vector<Q8_1Block> chk_primary(bpr), chk_residual(bpr);
            const bool use_avx512 = (activeISALevel() >= ISALevel::AVX512);
            for (int kb = 0; kb < bpr; ++kb)
            {
                ASSERT_TRUE(cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                    x_valid.data() + static_cast<size_t>(kb * 32),
                    chk_primary[static_cast<size_t>(kb)],
                    chk_residual[static_cast<size_t>(kb)],
                    policy, use_avx512));
            }
            EXPECT_EQ(std::memcmp(chk_primary.data(), ref_z_q8.data(), bpr * sizeof(Q8_1Block)), 0);
            std::vector<float> dummy_out(n_qkv, 0.0f);
            EXPECT_THROW(
                cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                    gemm_qkv.packedWeights(), x_valid.data(), dummy_out.data(),
                    DeviceRowRange::fullyActive(1), chk_primary, chk_residual),
                std::invalid_argument);
            continue;
        }

        std::vector<Q8_1Block> ref_primary(bpr), ref_residual(bpr);
        std::vector<float> ref_qkv_out(n_qkv, -77.0f), ref_z8_out(n_z, -77.0f), ref_z4_out(n_z, -77.0f);
        {
            llaminar::v2::ThreadCountGuard single(1);
            cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                gemm_qkv.packedWeights(), x_valid.data(), ref_qkv_out.data(),
                DeviceRowRange::fullyActive(1), ref_primary, ref_residual);
            NativeQuantisedTestPartialStorage partials_z8(gemm_z_q8.packedWeights(), 1);
            NativeQuantisedTestPartialStorage partials_z4(gemm_z_q4k.packedWeights(), 1);
            runGemvOracle(gemm_z_q8.packedWeights(), ref_z_q8.data(), ref_z8_out.data(), partials_z8.span(), 1);
            runGemvOracle(gemm_z_q4k.packedWeights(), ref_z_q8.data(), ref_z4_out.data(), partials_z4.span(), 1);
        }

        // Primary Q8_1 blocks from TwoTermQ8 must be 100% bit-identical to quantizeTwoActivationBlocks!
        ASSERT_EQ(std::memcmp(ref_primary.data(), ref_z_q8.data(), bpr * sizeof(Q8_1Block)), 0);

        // 2. Test BOTH fused L1d checked quantization + primary reuse AND shared_failed_epoch inside
        //    a retained lexical OpenMP team across P in {1, 4, 28}.
        std::atomic<std::uint64_t> shared_failed_epoch{0};
        std::uint64_t epoch_counter = 100u;
        for (const int threads : {1, 4, 28})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            const auto isa = activeISALevel();
#if defined(__aarch64__) && defined(__ARM_NEON)
            const auto q8_isa = cpu::native_quantised::neon_execution::instruction(cpu::native_quantised::ISAPath::AUTO);
            constexpr bool use_avx512_finite = false;
#else
            const bool q8_isa = (isa >= ISALevel::AVX512);
            const bool use_avx512_finite = (isa >= ISALevel::AVX512);
#endif

            // (a) Fused ResidualRead-style checked TwoTermQ8 quantization + reused primary for Z (Q8_0 & Q4_K)
            std::vector<Q8_1Block> fused_primary(bpr), fused_residual(bpr);
            std::vector<float> fused_qkv_out(n_qkv, -55.0f), reused_z8_out(n_z, -55.0f), reused_z4_out(n_z, -55.0f);
            NativeQuantisedTestPartialStorage partials_z8(gemm_z_q8.packedWeights(), 1);
            NativeQuantisedTestPartialStorage partials_z4(gemm_z_q4k.packedWeights(), 1);
            std::atomic<bool> fused_failed{false};
            OMP_LAYER_PARALLEL({
                _Pragma("omp for schedule(static)")
                for (int blk64 = 0; blk64 < bpr / 2; ++blk64)
                {
                    bool blk_bad = false;
                    for (int b = 0; b < 2; ++b)
                    {
                        const int kb = blk64 * 2 + b;
                        if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                x_valid.data() + static_cast<size_t>(kb * 32),
                                fused_primary[static_cast<size_t>(kb)],
                                fused_residual[static_cast<size_t>(kb)],
                                policy, use_avx512_finite))
                        {
                            blk_bad = true;
                        }
                    }
                    if (blk_bad)
                        fused_failed.store(true, std::memory_order_relaxed);
                }
                if (!fused_failed.load(std::memory_order_relaxed))
                {
                    cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                        gemm_qkv.packedWeights(), fused_qkv_out.data(), 1,
                        std::span<const Q8_1Block>(fused_primary.data(), bpr),
                        std::span<const Q8_1Block>(fused_residual.data(), bpr),
                        q8_isa);
                    if (isa != ISALevel::Scalar)
                    {
                        cpu::native_quantised::gemv_native_quantised_preq(
                            gemm_z_q8.packedWeights(), fused_primary.data(), reused_z8_out.data(), partials_z8.span());
                        cpu::native_quantised::gemv_native_quantised_preq(
                            gemm_z_q4k.packedWeights(), fused_primary.data(), reused_z4_out.data(), partials_z4.span());
                    }
                }
            });
            ASSERT_FALSE(fused_failed.load());
            if (isa == ISALevel::Scalar)
            {
                runGemvOracle(gemm_z_q8.packedWeights(), fused_primary.data(), reused_z8_out.data(), partials_z8.span(), 1);
                runGemvOracle(gemm_z_q4k.packedWeights(), fused_primary.data(), reused_z4_out.data(), partials_z4.span(), 1);
            }
            EXPECT_EQ(std::memcmp(fused_primary.data(), ref_z_q8.data(), bpr * sizeof(Q8_1Block)), 0);
            EXPECT_EQ(std::memcmp(fused_qkv_out.data(), ref_qkv_out.data(), n_qkv * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(reused_z8_out.data(), ref_z8_out.data(), n_z * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(reused_z4_out.data(), ref_z4_out.data(), n_z * sizeof(float)), 0);

            // (b) Shared failure-epoch path inside lexical workshare: valid -> bad NaN -> bad FP16 overflow -> valid recovery!
            std::vector<Q8_1Block> ep_primary(bpr), ep_residual(bpr);
            std::vector<float> ep_out(n_qkv, -33.0f);
            const std::uint64_t tag_ok1 = ++epoch_counter;
            OMP_LAYER_PARALLEL({
                cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                    gemm_qkv.packedWeights(), x_valid.data(), ep_out.data(),
                    DeviceRowRange::fullyActive(1), ep_primary, ep_residual,
                    &shared_failed_epoch, tag_ok1);
            });
            EXPECT_EQ(std::memcmp(ep_primary.data(), ref_z_q8.data(), bpr * sizeof(Q8_1Block)), 0);
            EXPECT_EQ(std::memcmp(ep_out.data(), ref_qkv_out.data(), n_qkv * sizeof(float)), 0);

            for (const float bad_val : {std::numeric_limits<float>::quiet_NaN(), 1.0e30f})
            {
                auto x_bad = x_valid;
                x_bad[1731] = bad_val;
                const std::uint64_t tag_bad = ++epoch_counter;
                std::atomic<int> threw_count{0};
                OMP_LAYER_PARALLEL({
                    try
                    {
                        cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                            gemm_qkv.packedWeights(), x_bad.data(), ep_out.data(),
                            DeviceRowRange::fullyActive(1), ep_primary, ep_residual,
                            &shared_failed_epoch, tag_bad);
                    }
                    catch (const std::invalid_argument &)
                    {
                        threw_count.fetch_add(1, std::memory_order_relaxed);
                    }
                });
                EXPECT_EQ(threw_count.load(), threads) << "every worker must observe shared epoch failure";
                EXPECT_EQ(shared_failed_epoch.load(std::memory_order_relaxed), tag_bad);
            }

            // Next valid call with incremented tag recovers cleanly with ZERO stale failure state!
            std::fill(ep_out.begin(), ep_out.end(), -44.0f);
            const std::uint64_t tag_ok2 = ++epoch_counter;
            OMP_LAYER_PARALLEL({
                cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                    gemm_qkv.packedWeights(), x_valid.data(), ep_out.data(),
                    DeviceRowRange::fullyActive(1), ep_primary, ep_residual,
                    &shared_failed_epoch, tag_ok2);
            });
            EXPECT_EQ(std::memcmp(ep_out.data(), ref_qkv_out.data(), n_qkv * sizeof(float)), 0);
        }
    }
}

/**
 * @test Qwen4 CPU Wave 1-5: 16x16 L1d-blocked BF16/FP16 skinny GEMM and 4x2 FP32 router
 *       primitives match exact single-row / scalar oracles across shapes and ISAs.
 */
TEST(RetainedCPUMegakernelReplay, Qwen4SkinnyBF16FP16AndFourRowRouterReplay)
{
    const auto isa = activeISALevel();
    // 1. 4x2 FP32 router dot primitive matches exact per-row vec_dot across K={256, 2048}.
    for (const int k : {256, 2048})
    {
        const auto a = makeDeterministicFloats(static_cast<size_t>(4 * k), 301 + k);
        const auto b = makeDeterministicFloats(static_cast<size_t>(2 * k), 401 + k);
        float out[8] = {};
        primitives::vec_dot_four_rows_two_weights(
            b.data(), b.data() + k, a.data(), k, static_cast<size_t>(k), out, 2u);
        for (int r = 0; r < 4; ++r)
        {
            for (int w = 0; w < 2; ++w)
            {
                const float ref = primitives::vec_dot(a.data() + r * k, b.data() + w * k, k);
                EXPECT_NEAR(out[r * 2 + w], ref, 1.0e-4f) << "k=" << k << " r=" << r << " w=" << w;
            }
        }
    }

    // 2. Generalized 16x16 L1d-blocked BF16/FP16 skinny GEMM vs exact dot_gpu_aligned_expert_one_row.
    for (const int m : {1, 7, 19, 35})
    {
        for (const int n : {16, 128})
        {
            constexpr int k = 256;
            const auto a = makeDeterministicFloats(static_cast<size_t>(m * k), 500 + m * 17 + n);
            const auto wf = makeDeterministicFloats(static_cast<size_t>(n * k), 700 + m * 13 + n);
            std::vector<uint16_t> w_bf16(wf.size()), w_fp16(wf.size());
            for (size_t i = 0; i < wf.size(); ++i)
            {
                w_bf16[i] = simd::fp32_to_bf16(wf[i]);
                w_fp16[i] = fp32_to_fp16(wf[i]);
            }
            std::vector<float> out_bf16(static_cast<size_t>(m * n), -1.0f);
            std::vector<float> out_fp16(static_cast<size_t>(m * n), -1.0f);
            ASSERT_TRUE(gemm::run_fp32xbf16_skinny_matmul(a.data(), w_bf16.data(), out_bf16.data(), m, n, k, true, 1.0f, 0.0f));
            ASSERT_TRUE(gemm::run_fp32xfp16_skinny_matmul(a.data(), w_fp16.data(), out_fp16.data(), m, n, k, true, 1.0f, 0.0f));
            for (int r = 0; r < m; ++r)
            {
                for (int c = 0; c < n; ++c)
                {
                    const float ref_bf = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                        a.data() + static_cast<size_t>(r) * k, w_bf16.data(),
                        static_cast<size_t>(c) * k, k, isa);
                    const float ref_fp = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                        a.data() + static_cast<size_t>(r) * k, w_fp16.data(),
                        static_cast<size_t>(c) * k, k, isa);
                    EXPECT_NEAR(out_bf16[static_cast<size_t>(r) * n + c], ref_bf, 2.0e-4f)
                        << "BF16 m=" << m << " n=" << n << " r=" << r << " c=" << c;
                    EXPECT_NEAR(out_fp16[static_cast<size_t>(r) * n + c], ref_fp, 2.0e-4f)
                        << "FP16 m=" << m << " n=" << n << " r=" << r << " c=" << c;
                }
            }
        }
    }
}

/**
 * @test Qwen4 CPU Wave 1-5: GroupedMoE indexed strip panels (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL) and
 *       M=1 EP=2 standalone split-K fused-fold + coalesced subchunk Down match exact 0-ULP oracle.
 */
TEST(RetainedCPUMegakernelReplay, Qwen4GroupedMoEIndexedPanelAndM1StandaloneSubchunkReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    constexpr int hidden = 256;
    constexpr int inter = 128;
    constexpr int h_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    constexpr int i_blocks = inter / Q8_1Block::BLOCK_SIZE;
    const auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;

    const auto &all_formats = quantizedMoEVerifierFormats();
    for (size_t fi = 0; fi < all_formats.size(); ++fi)
    {
        const auto &fmt = all_formats[fi];
        if (fmt.tensor_type != TensorType::Q4_K &&
            fmt.tensor_type != TensorType::Q5_K &&
            fmt.tensor_type != TensorType::Q6_K &&
            fmt.tensor_type != TensorType::Q8_0 &&
            fmt.tensor_type != TensorType::IQ4_NL)
            continue;
        SCOPED_TRACE(::testing::Message() << "fmt=" << fmt.label);
        // Build 5 distinct experts to test E in {1, 3, 4, 5} M=1 EP=2 wave tails AND M=18 prefill strips.
        constexpr size_t kMaxE = 5;
        std::vector<std::unique_ptr<TensorBase>> wg, wu, wd;
        std::vector<std::unique_ptr<Kernel>> kg, ku, kd;
        for (size_t e = 0; e < kMaxE; ++e)
        {
            wg.push_back(fmt.create({static_cast<size_t>(inter), static_cast<size_t>(hidden)}, 9001u + static_cast<uint32_t>(fi * 31u + e * 3u)));
            wu.push_back(fmt.create({static_cast<size_t>(inter), static_cast<size_t>(hidden)}, 9002u + static_cast<uint32_t>(fi * 31u + e * 3u)));
            wd.push_back(fmt.create({static_cast<size_t>(hidden), static_cast<size_t>(inter)}, 9003u + static_cast<uint32_t>(fi * 31u + e * 3u)));
            kg.push_back(std::make_unique<Kernel>(wg.back().get(), 0, -1, policy));
            ku.push_back(std::make_unique<Kernel>(wu.back().get(), 0, -1, policy));
            kd.push_back(std::make_unique<Kernel>(wd.back().get(), 0, -1, policy));
            ASSERT_TRUE(kg.back()->isValid() && ku.back()->isValid() && kd.back()->isValid());
        }

        // (a) M=1 EP=2 standalone split-K + fused fold/SwiGLU + coalesced Down subchunks across E={1,3,4,5} & P={1,4,28}
        const auto x_m1 = makeDeterministicFloats(hidden, 611);
        std::vector<Q8_1Block> x_m1_q8(h_blocks);
        for (int p = 0; p < h_blocks / 2; ++p)
            cpu::native_quantised::quantizeTwoActivationBlocks(x_m1.data() + p * 64, x_m1_q8[p * 2], x_m1_q8[p * 2 + 1], policy);

        for (const size_t n_exp : {size_t{1}, size_t{3}, size_t{4}, size_t{5}})
        {
            std::vector<float> ref_out(n_exp * hidden, -9.0f);
            {
                llaminar::v2::ThreadCountGuard single(1);
                for (size_t e = 0; e < n_exp; ++e)
                {
                    std::vector<float> g_out(inter), u_out(inter), sw(inter);
                    NativeQuantisedTestPartialStorage pg(kg[e]->packedWeights(), 1);
                    NativeQuantisedTestPartialStorage pu(ku[e]->packedWeights(), 1);
                    NativeQuantisedTestPartialStorage pd(kd[e]->packedWeights(), 1);
                    runGemvOracle(kg[e]->packedWeights(), x_m1_q8.data(), g_out.data(), pg.span(), 1);
                    runGemvOracle(ku[e]->packedWeights(), x_m1_q8.data(), u_out.data(), pu.span(), 1);
                    primitives::compute_swiglu_gpu_aligned_expert_serial(g_out.data(), u_out.data(), sw.data(), inter);
                    std::vector<Q8_1Block> sw_q8(i_blocks);
                    for (int p = 0; p < i_blocks / 2; ++p)
                        cpu::native_quantised::quantizeTwoActivationBlocks(sw.data() + p * 64, sw_q8[p * 2], sw_q8[p * 2 + 1], policy);
                    runGemvOracle(kd[e]->packedWeights(), sw_q8.data(), ref_out.data() + e * hidden, pd.span(), 1);
                }
            }

            for (const int threads : {1, 4, 28})
            {
                llaminar::v2::ThreadCountGuard team(threads);
                std::vector<Desc> gu_descs(2 * n_exp);
                std::vector<Desc> d_descs(n_exp);
                std::vector<int> row_idx(n_exp, 0);
                std::vector<float> g_buf(n_exp * inter), u_buf(n_exp * inter);
                std::vector<Q8_1Block> act_q8(n_exp * i_blocks);
                std::vector<float> got_out(n_exp * hidden, -7.0f);
                for (size_t e = 0; e < n_exp; ++e)
                {
                    gu_descs[2 * e] = {.kernel = kg[e].get(), .input_q8 = x_m1_q8.data(), .output = g_buf.data() + e * inter, .rows = 1, .n = inter, .ldc = inter};
                    gu_descs[2 * e + 1] = {.kernel = ku[e].get(), .input_q8 = x_m1_q8.data(), .output = u_buf.data() + e * inter, .rows = 1, .n = inter, .ldc = inter};
                    d_descs[e] = {.kernel = kd[e].get(), .input_q8 = act_q8.data() + e * i_blocks, .output = got_out.data() + e * hidden, .rows = 1, .n = hidden, .ldc = hidden};
                }
                ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(
                    gu_descs, x_m1_q8.data(), 1, h_blocks, row_idx,
                    hidden, act_q8.data(), static_cast<int>(n_exp), inter, i_blocks, d_descs));
                EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), n_exp * hidden * sizeof(float)), 0)
                    << "M=1 EP=2 mismatch n_exp=" << n_exp << " threads=" << threads;
            }
        }

        // (b) Prefill indexed strip panel (18 rows on 2 experts -> exercises Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL panels)
        constexpr int n_pf_rows = 18;
        const auto x_pf = makeDeterministicFloats(static_cast<size_t>(n_pf_rows * hidden), 733);
        std::vector<Q8_1Block> x_pf_q8(static_cast<size_t>(n_pf_rows * h_blocks));
        for (int r = 0; r < n_pf_rows; ++r)
            for (int p = 0; p < h_blocks / 2; ++p)
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    x_pf.data() + static_cast<size_t>(r) * hidden + p * 64,
                    x_pf_q8[static_cast<size_t>(r) * h_blocks + p * 2],
                    x_pf_q8[static_cast<size_t>(r) * h_blocks + p * 2 + 1], policy);

        std::vector<int> pf_idx = {0, 2, 5, 7, 9, 11, 13, 15, 17, 1, 3, 4, 6, 8, 10, 12, 14, 16};
        std::vector<float> ref_pf(static_cast<size_t>(n_pf_rows * hidden), 0.0f);
        {
            llaminar::v2::ThreadCountGuard single(1);
            for (int r = 0; r < n_pf_rows; ++r)
            {
                const size_t e = (r < 9) ? 0u : 1u;
                const Q8_1Block *in_row = x_pf_q8.data() + static_cast<size_t>(pf_idx[static_cast<size_t>(r)]) * h_blocks;
                std::vector<float> g_out(inter), u_out(inter), sw(inter);
                NativeQuantisedTestPartialStorage pg(kg[e]->packedWeights(), 1);
                NativeQuantisedTestPartialStorage pu(ku[e]->packedWeights(), 1);
                NativeQuantisedTestPartialStorage pd(kd[e]->packedWeights(), 1);
                runGemvOracle(kg[e]->packedWeights(), in_row, g_out.data(), pg.span(), 1);
                runGemvOracle(ku[e]->packedWeights(), in_row, u_out.data(), pu.span(), 1);
                primitives::compute_swiglu_gpu_aligned_expert_serial(g_out.data(), u_out.data(), sw.data(), inter);
                std::vector<Q8_1Block> sw_q8(i_blocks);
                for (int p = 0; p < i_blocks / 2; ++p)
                    cpu::native_quantised::quantizeTwoActivationBlocks(sw.data() + p * 64, sw_q8[p * 2], sw_q8[p * 2 + 1], policy);
                runGemvOracle(kd[e]->packedWeights(), sw_q8.data(), ref_pf.data() + static_cast<size_t>(r) * hidden, pd.span(), 1);
            }
        }
        {
            llaminar::v2::ThreadCountGuard team(8);
            std::vector<float> g_buf(static_cast<size_t>(n_pf_rows * inter));
            std::vector<float> u_buf(static_cast<size_t>(n_pf_rows * inter));
            std::vector<Q8_1Block> act_q8(static_cast<size_t>(n_pf_rows * i_blocks));
            std::vector<float> got_pf(static_cast<size_t>(n_pf_rows * hidden), -3.0f);
            std::array<Desc, 4> gu_descs{{
                {.kernel = kg[0].get(), .input_q8 = x_pf_q8.data(), .output = g_buf.data(), .rows = 9, .n = inter, .ldc = inter, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                {.kernel = ku[0].get(), .input_q8 = x_pf_q8.data(), .output = u_buf.data(), .rows = 9, .n = inter, .ldc = inter, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                {.kernel = kg[1].get(), .input_q8 = x_pf_q8.data(), .output = g_buf.data() + 9 * inter, .rows = 9, .n = inter, .ldc = inter, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                {.kernel = ku[1].get(), .input_q8 = x_pf_q8.data(), .output = u_buf.data() + 9 * inter, .rows = 9, .n = inter, .ldc = inter, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
            }};
            std::array<Desc, 2> d_descs{{
                {.kernel = kd[0].get(), .input_q8 = act_q8.data(), .output = got_pf.data(), .rows = 9, .n = hidden, .ldc = hidden, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
                {.kernel = kd[1].get(), .input_q8 = act_q8.data() + 9 * i_blocks, .output = got_pf.data() + 9 * hidden, .rows = 9, .n = hidden, .ldc = hidden, .purpose = cpu::native_quantised::ProjectionRowsPurpose::Prefill},
            }};
            ASSERT_TRUE(Kernel::execute_moe_grouped_fused_ffn(
                gu_descs, x_pf_q8.data(), n_pf_rows, h_blocks, pf_idx,
                hidden, act_q8.data(), n_pf_rows, inter, i_blocks, d_descs));
            EXPECT_EQ(std::memcmp(got_pf.data(), ref_pf.data(), static_cast<size_t>(n_pf_rows * hidden) * sizeof(float)), 0)
                << "Prefill indexed strip panel mismatch";
        }
    }
}

/**
 * @test Qwen4 CPU Wave 2-5: 6-row direct Q8_0 prefill (including N=260 partial tail & K-par)
 *       and coalesced halfchunk Q8_0 GEMV/TwoTermQ8 match exact serial oracles bit-for-bit.
 */
TEST(RetainedCPUMegakernelReplay, Qwen4CoalescedQ8HalfchunkAndSixRowDirectReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    constexpr int k = 1024;
    constexpr int bpr = k / Q8_1Block::BLOCK_SIZE;
    constexpr int m = 17;

    for (const int n : {260, 512})
    {
        auto w = TestTensorFactory::createQ8_0Random({static_cast<size_t>(n), static_cast<size_t>(k)}, 8100u + static_cast<uint32_t>(n));
        Kernel gemm(w.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(gemm.isValid());
        const auto &packed = gemm.packedWeights();

        const auto x = makeDeterministicFloats(static_cast<size_t>(m * k), 8200 + n);
        std::vector<Q8_1Block> x_q8(static_cast<size_t>(m * bpr));
        for (int r = 0; r < m; ++r)
            for (int p = 0; p < bpr / 2; ++p)
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    x.data() + static_cast<size_t>(r) * k + p * 64,
                    x_q8[static_cast<size_t>(r) * bpr + p * 2],
                    x_q8[static_cast<size_t>(r) * bpr + p * 2 + 1],
                    CPUProjectionNumericalPolicy::BackendNative);

        std::vector<float> ref_out(static_cast<size_t>(m * n), -11.0f);
        {
            llaminar::v2::ThreadCountGuard single(1);
            NativeQuantisedTestPartialStorage partials(packed, 1);
            for (int r = 0; r < m; ++r)
                runGemvOracle(packed, x_q8.data() + static_cast<size_t>(r) * bpr,
                              ref_out.data() + static_cast<size_t>(r) * n, partials.span(), 1);
        }

        for (const int threads : {1, 8})
        {
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> got_out(static_cast<size_t>(m * n), -5.0f);
            NativeQuantisedTestPartialStorage partials(packed, m);
            if (activeISALevel() == ISALevel::Scalar)
            {
                // Grouped TwoRowPairGrid/KPart verifier routes fail fast on Scalar ISA.
                EXPECT_THROW(
                    cpu::native_quantised::gemm_native_quantised_preq(
                        packed, x_q8.data(), got_out.data(), partials.span(), m, n,
                        cpu::native_quantised::ISAPath::AUTO,
                        cpu::native_quantised::VerifierRowsPolicy::Auto,
                        cpu::native_quantised::PrefillSchedulePolicy::TwoRowPairGrid),
                    std::runtime_error);
                continue;
            }
            cpu::native_quantised::gemm_native_quantised_preq(
                packed, x_q8.data(), got_out.data(), partials.span(), m, n);
            EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), static_cast<size_t>(m * n) * sizeof(float)), 0)
                << "6-row Q8_0 prefill mismatch n=" << n << " threads=" << threads;
        }
    }
}

/**
 * @test Qwen4 CPU Wave 16-23: Compact skinny-N Q8_0 (N in {1..4}, K in {320, 2048, 8192},
 *       covering 4-block VNNI groups AND trailing K-blocks) matches exact serial GEMV
 *       with 0-ULP bit identity under both BackendNative and GPUAlignedExpert.
 */
TEST(RetainedCPUMegakernelReplay, CPUCompactQ8SmallNZeroUlpReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Compact = cpu::qwen4exp::CPUCompactQ8SmallN;

    for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                              CPUProjectionNumericalPolicy::GPUAlignedExpert})
    {
        for (const int k : {320, 2048, 8192})
        {
            const int bpr = k / Q8_1Block::BLOCK_SIZE;
            const auto x = makeDeterministicFloats(static_cast<size_t>(k), 9100 + k + static_cast<int>(policy));
            std::vector<Q8_1Block> x_q8(static_cast<size_t>(bpr));
            for (int p = 0; p < bpr / 2; ++p)
            {
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    x.data() + static_cast<size_t>(p * 64),
                    x_q8[static_cast<size_t>(p * 2)],
                    x_q8[static_cast<size_t>(p * 2 + 1)],
                    policy);
            }

            for (const int n : {1, 2, 3, 4})
            {
                SCOPED_TRACE(::testing::Message() << "policy=" << static_cast<int>(policy) << " k=" << k << " n=" << n);
                auto w = TestTensorFactory::createQ8_0Random(
                    {static_cast<size_t>(n), static_cast<size_t>(k)},
                    9200u + static_cast<uint32_t>(k) + static_cast<uint32_t>(n));
                Kernel gemm(w.get(), 0, -1, policy);
                ASSERT_TRUE(gemm.isValid());
                const auto &packed = gemm.packedWeights();

                Compact compact;
                ASSERT_TRUE(compact.prepare(packed, n));
                EXPECT_TRUE(compact.matches(packed, n));
                EXPECT_FALSE(compact.matches(packed, (n % 4) + 1));

                std::vector<float> ref_out(static_cast<size_t>(n), -13.0f);
                {
                    llaminar::v2::ThreadCountGuard single(1);
                    if (policy == CPUProjectionNumericalPolicy::BackendNative &&
                        activeISALevel() != ISALevel::Scalar)
                    {
                        NativeQuantisedTestPartialStorage partials(packed, 1);
                        runGemvOracle(packed, x_q8.data(), ref_out.data(), partials.span(), 1);
                    }
                    else if (policy == CPUProjectionNumericalPolicy::BackendNative)
                    {
                        // Under LLAMINAR_ISA_LEVEL=scalar, gemv_native_quantised_scalar_chunk uses
                        // non-FMA `(dot * a_scale) * b_scale + acc`, whereas CPUCompactQ8SmallN
                        // follows CPUNativeQuantisedContributionContract (`fma(dot, a_scale*w_scale, acc)`)
                        // so Scalar, AVX2, and AVX-512 stay bit-identical to one another.
                        for (int col = 0; col < n; ++col)
                        {
                            float acc = 0.0f;
                            for (int kb = 0; kb < bpr; ++kb)
                            {
                                const Q8_1Block &a = x_q8[static_cast<size_t>(kb)];
                                const float a_scale =
                                    cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a.d);
                                int32_t dot = 0;
                                for (int group = 0; group < 8; ++group)
                                {
                                    const uint8_t *const g =
                                        packed.interleavedB(0, kb, group, col / 16) +
                                        static_cast<size_t>(col % 16) * 4u;
                                    for (int j = 0; j < 4; ++j)
                                    {
                                        const int w_s = static_cast<int>(static_cast<int8_t>(g[j]));
                                        dot += w_s * static_cast<int>(a.qs[group * 4 + j]);
                                    }
                                }
                                const float combined = a_scale * packed.blockScale(0, kb, col);
                                acc = std::fma(static_cast<float>(dot), combined, acc);
                            }
                            ref_out[static_cast<size_t>(col)] = acc;
                        }
                    }
                    else
                    {
                        // CPUCompactQ8SmallN is admitted exclusively for single-partition (k_tiles == 1)
                        // skinny projections; verify exact 0-ULP parity vs single-partition scalar GEMV.
                        cpu::native_quantised::gemv_native_quantised_scalar_chunk(
                            packed, x_q8.data(), ref_out.data(), 0, 0, bpr, n);
                    }
                }

                std::vector<float> got_active(static_cast<size_t>(n), -7.0f);
                std::vector<float> got_scalar(static_cast<size_t>(n), -9.0f);
                compact.execute(x_q8.data(), got_active.data(), activeISALevel());
                compact.execute(x_q8.data(), got_scalar.data(), ISALevel::Scalar);

                EXPECT_EQ(std::memcmp(got_active.data(), ref_out.data(), static_cast<size_t>(n) * sizeof(float)), 0)
                    << "CPUCompactQ8SmallN active ISA mismatch";
                EXPECT_EQ(std::memcmp(got_scalar.data(), ref_out.data(), static_cast<size_t>(n) * sizeof(float)), 0)
                    << "CPUCompactQ8SmallN scalar ISA mismatch";
            }
        }
    }
}

/**
 * @test Qwen4 CPU Wave 16-23: Fused single-pass AVX-512 `quantizeTwoTermQ8BlockChecked`
 *       matches fallback `quantizeActivationBlock + quantizeResidualBlock` bit-for-bit across
 *       normal, zero, subnormal, threshold, FP16-overflow, Inf, and NaN inputs under both policies.
 */
TEST(RetainedCPUMegakernelReplay, QuantizeTwoTermQ8BlockCheckedFusedAVX512Replay)
{
    struct Case
    {
        const char *name;
        std::array<float, 32> vals;
        bool expect_finite;
    };

    std::vector<Case> cases;
    {
        Case c{"deterministic_normal", {}, true};
        const auto d = makeDeterministicFloats(32, 9301);
        std::copy_n(d.data(), 32, c.vals.begin());
        cases.push_back(c);
    }
    {
        Case c{"all_zero", {}, true};
        c.vals.fill(0.0f);
        cases.push_back(c);
    }
    {
        Case c{"below_min_scale_threshold", {}, true};
        c.vals.fill(1e-12f);
        c.vals[7] = -5e-11f;
        cases.push_back(c);
    }
    {
        Case c{"subnormal_inputs", {}, true};
        c.vals.fill(1.5e-40f);
        c.vals[19] = -3.0e-41f;
        cases.push_back(c);
    }
    {
        Case c{"near_exact_quant_zero_residual", {}, true};
        for (int i = 0; i < 32; ++i)
            c.vals[static_cast<size_t>(i)] = static_cast<float>(i - 16) * 0.125f;
        cases.push_back(c);
    }
    {
        Case c{"large_valid_fp16_scale", {}, true};
        for (int i = 0; i < 32; ++i)
            c.vals[static_cast<size_t>(i)] = static_cast<float>((i % 7) - 3) * 18000.0f;
        cases.push_back(c);
    }
    {
        Case c{"fp16_scale_overflow", {}, false};
        c.vals.fill(1.0f);
        c.vals[29] = 1.0e7f; // 1e7 / 127 > 65504 -> FP16 Inf
        cases.push_back(c);
    }
    {
        Case c{"pos_inf", {}, false};
        c.vals.fill(0.5f);
        c.vals[3] = std::numeric_limits<float>::infinity();
        cases.push_back(c);
    }
    {
        Case c{"neg_inf", {}, false};
        c.vals.fill(0.5f);
        c.vals[18] = -std::numeric_limits<float>::infinity();
        cases.push_back(c);
    }
    {
        Case c{"quiet_nan", {}, false};
        c.vals.fill(0.5f);
        c.vals[31] = std::numeric_limits<float>::quiet_NaN();
        cases.push_back(c);
    }

    const bool can_avx512 = (activeISALevel() >= ISALevel::AVX512);
    for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                              CPUProjectionNumericalPolicy::GPUAlignedExpert})
    {
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(::testing::Message() << "policy=" << static_cast<int>(policy) << " case=" << tc.name);
            Q8_1Block ref_p{}, ref_r{}, got_p{}, got_r{};
            std::memset(&ref_p, 0xA5, sizeof(ref_p));
            std::memset(&ref_r, 0x5A, sizeof(ref_r));
            std::memset(&got_p, 0x3C, sizeof(got_p));
            std::memset(&got_r, 0xC3, sizeof(got_r));

            const bool ref_ok = cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                tc.vals.data(), ref_p, ref_r, policy, /*use_avx512=*/false);
            const bool got_ok = cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                tc.vals.data(), got_p, got_r, policy, /*use_avx512=*/can_avx512);

            const bool expect_ok = (std::strcmp(tc.name, "fp16_scale_overflow") == 0 &&
                                    policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                       ? true
                                       : tc.expect_finite;
            EXPECT_EQ(ref_ok, expect_ok);
            EXPECT_EQ(got_ok, ref_ok);
            if (ref_ok)
            {
                EXPECT_EQ(std::memcmp(&got_p, &ref_p, sizeof(Q8_1Block)), 0) << "primary Q8_1 mismatch";
                EXPECT_EQ(std::memcmp(&got_r, &ref_r, sizeof(Q8_1Block)), 0) << "residual Q8_1 mismatch";
            }
            else
            {
                EXPECT_EQ(got_p.d & 0x7c00u, 0x7c00u);
                EXPECT_EQ(ref_p.d & 0x7c00u, 0x7c00u);
            }
        }
    }
}

/**
 * @test Qwen4 CPU Wave 19-21: `CPUGatedDeltaNet::executeMergedDecodeInTeam` (clean fused
 *       `projectAndFlushCleanTileAVX512`, `c_tail_fp64`, Magic-RNE 8-col subnormal flush, and
 *       2-phase LPT dynamic flush) matches serial `chunkForwardMergedQKV` bit-for-bit across
 *       16 consecutive decode tokens (2 complete 8-token epoch flushes) + reset replay on
 *       Qwen4 TP=2 geometry (`n_k_heads=8, n_heads=16, d_k=128, d_v=128`).
 */
TEST(RetainedCPUMegakernelReplay, GDNMergedDecodeEpochFlushAndSubnormalMagicRNEReplay)
{
    constexpr int n_k_heads = 8;
    constexpr int n_heads = 16;
    constexpr int d_k = 128;
    constexpr int d_v = 128;
    constexpr int global_v_head_offset = 4;
    constexpr int qkv_stride = (n_k_heads * 2 + n_heads) * d_k;
    constexpr int num_tokens = 16;

    const CPUGDNStateLayout layout(n_heads, d_k, d_v);
    const size_t total_state_floats = static_cast<size_t>(n_heads) * static_cast<size_t>(layout.headFloats());
    std::vector<float> init_state(total_state_floats, 0.0f);

    for (int h = 0; h < n_heads; ++h)
    {
        float *hs = init_state.data() + static_cast<size_t>(h) * static_cast<size_t>(layout.headFloats());
        const auto seed_mat = makeDeterministicFloats(static_cast<size_t>(d_k * d_v), 9400 + h);
        for (int i = 0; i < d_k * d_v; ++i)
        {
            if (h >= 4 && h < 8)
            {
                // Subnormal + tiny matrix entries -> exercises Magic-RNE 8-col flush + 2-phase LPT
                hs[1 + i] = ((i % 7) == 0) ? 1.5e-40f : (((i % 11) == 0) ? -3.0e-41f : seed_mat[static_cast<size_t>(i)] * 1e-26f);
            }
            else if (h >= 12)
            {
                // Mixed subnormal + exact half-way FP32 values
                hs[1 + i] = ((i % 13) == 0) ? 2.5e-42f : (seed_mat[static_cast<size_t>(i)] * 0.05f);
            }
            else
            {
                // Clean normal regime (h in 0..3 clean flush; h in 8..11 triggers c_tail_fp64 via tiny decay)
                hs[1 + i] = seed_mat[static_cast<size_t>(i)] * 0.05f;
            }
        }
    }

    std::vector<float> A_log(n_heads, -0.5f);
    std::vector<float> dt_bias(n_heads, 0.1f);
    for (int h = 4; h < 8; ++h)
    {
        A_log[static_cast<size_t>(h)] = 1.6f; // Strong epoch decay into subnormals
        dt_bias[static_cast<size_t>(h)] = 0.4f;
    }
    for (int h = 8; h < 12; ++h)
    {
        A_log[static_cast<size_t>(h)] = 3.2f; // Extreme single-step decay -> c_tail_fp64
        dt_bias[static_cast<size_t>(h)] = 0.0f;
    }

    std::vector<std::vector<float>> qkv_steps(num_tokens);
    std::vector<std::vector<float>> alpha_steps(num_tokens);
    std::vector<std::vector<float>> beta_steps(num_tokens);
    for (int t = 0; t < num_tokens; ++t)
    {
        qkv_steps[static_cast<size_t>(t)] = makeDeterministicFloats(static_cast<size_t>(qkv_stride), 9500 + t * 3);
        alpha_steps[static_cast<size_t>(t)] = makeDeterministicFloats(static_cast<size_t>(n_heads), 9501 + t * 3);
        beta_steps[static_cast<size_t>(t)] = makeDeterministicFloats(static_cast<size_t>(n_heads), 9502 + t * 3);
        for (int h = 4; h < 8; ++h)
            alpha_steps[static_cast<size_t>(t)][static_cast<size_t>(h)] = 2.2f + 0.1f * static_cast<float>(t % 4);
        for (int h = 8; h < 12; ++h)
            alpha_steps[static_cast<size_t>(t)][static_cast<size_t>(h)] = (t == 2 || t == 10) ? 4.2f : -1.0f;
        for (int h = 12; h < 16; ++h)
            beta_steps[static_cast<size_t>(t)][static_cast<size_t>(h)] = (t % 3 == 0) ? -32.0f : 0.3f;
    }

    // Serial 1-thread reference via chunkForwardMergedQKV(seq_len=1)
    CPUGatedDeltaNet gdn_ref;
    std::vector<float> ref_state = init_state;
    std::vector<std::vector<float>> ref_outs(num_tokens, std::vector<float>(static_cast<size_t>(n_heads * d_v), -19.0f));
    {
        llaminar::v2::ThreadCountGuard single(1);
        for (int t = 0; t < num_tokens; ++t)
        {
            ASSERT_TRUE(gdn_ref.chunkForwardMergedQKV(
                qkv_steps[static_cast<size_t>(t)].data(), qkv_stride,
                alpha_steps[static_cast<size_t>(t)].data(),
                beta_steps[static_cast<size_t>(t)].data(),
                A_log.data(), dt_bias.data(),
                ref_outs[static_cast<size_t>(t)].data(), ref_state.data(),
                /*seq_len=*/1, n_k_heads, n_heads, d_k, d_v,
                global_v_head_offset, /*chunk_size=*/64, /*use_qk_l2norm=*/true));
        }
    }

    CPUGatedDeltaNet gdn_team;
    for (const int threads : {1, 8, 28})
    {
        SCOPED_TRACE(::testing::Message() << "threads=" << threads);
        llaminar::v2::ThreadCountGuard team(threads);
        // Run twice from init_state to verify stripe-exponent cache invalidation on reset replay!
        for (int pass = 0; pass < 2; ++pass)
        {
            std::vector<float> state = init_state;
            for (int t = 0; t < num_tokens; ++t)
            {
                std::vector<float> out(static_cast<size_t>(n_heads * d_v), -23.0f);
                std::array<std::atomic<int>, n_heads> head_hits{};
                for (auto &a : head_hits) a.store(0, std::memory_order_relaxed);
                auto post_head = [](int h, void *ctx) {
                    auto *arr = static_cast<std::array<std::atomic<int>, n_heads> *>(ctx);
                    (*arr)[static_cast<size_t>(h)].fetch_add(1, std::memory_order_relaxed);
                };

                gdn_team.prepareMergedDecodeScratch(n_k_heads, n_heads, d_k, state.data());
                std::atomic<bool> ok{true};
                auto body = [&]() {
                    if (!gdn_team.executeMergedDecodeInTeam(
                            qkv_steps[static_cast<size_t>(t)].data(), qkv_stride,
                            alpha_steps[static_cast<size_t>(t)].data(),
                            beta_steps[static_cast<size_t>(t)].data(),
                            A_log.data(), dt_bias.data(),
                            out.data(), state.data(),
                            n_k_heads, n_heads, d_k, d_v,
                            global_v_head_offset, /*use_qk_l2norm=*/true,
                            post_head, &head_hits))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                };
                OMP_LAYER_PARALLEL(body(););
                ASSERT_TRUE(ok.load());
                for (int h = 0; h < n_heads; ++h)
                    EXPECT_EQ(head_hits[static_cast<size_t>(h)].load(), 1) << "pass=" << pass << " t=" << t << " h=" << h;
                EXPECT_EQ(std::memcmp(out.data(), ref_outs[static_cast<size_t>(t)].data(),
                                      out.size() * sizeof(float)), 0)
                    << "GDN merged decode output mismatch pass=" << pass << " t=" << t;
            }
            EXPECT_EQ(std::memcmp(state.data(), ref_state.data(), state.size() * sizeof(float)), 0)
                << "GDN merged decode terminal state mismatch pass=" << pass;
        }
    }
}

/**
 * @test Qwen4 CPU Wave 22: StandaloneMoE coalesced single-block Down (`K=256 -> blocks=8 == partitions`)
 *       and Phase-1 Gate+Up `next_chunk_data` prefetch across mixed Q4_K/Q5_K/Q6_K/Q8_0 (9 routes,
 *       exact Qwen4 TP=2 geometry `hidden=2048, inter=256`) AND pure-Q8_0 9-route geometry match
 *       the 1-thread serial oracle bit-for-bit across `threads={1, 7, 16, 28}`.
 */
TEST(RetainedCPUMegakernelReplay, StandaloneMoECoalescedNextChunkDownAndGateUpReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    using Plan = Kernel::StandaloneMoEOneRowPlan;

    constexpr int hidden = 2048;
    constexpr int intermediate = 256;
    constexpr size_t routes = 9;
    const int hidden_blocks = hidden / Q8_1Block::BLOCK_SIZE;
    const int inter_blocks = intermediate / Q8_1Block::BLOCK_SIZE;

    const auto x_fp32 = makeDeterministicFloats(static_cast<size_t>(hidden), 9601);
    std::vector<Q8_1Block> x_q8_gpu(static_cast<size_t>(hidden_blocks));
    std::vector<Q8_1Block> x_q8_native(static_cast<size_t>(hidden_blocks));
    cpu::native_quantised::quantize_activations_to_q8_1(
        x_fp32.data(), x_q8_gpu.data(), 1, hidden, hidden_blocks, CPUProjectionNumericalPolicy::GPUAlignedExpert);
    cpu::native_quantised::quantize_activations_to_q8_1(
        x_fp32.data(), x_q8_native.data(), 1, hidden, hidden_blocks, CPUProjectionNumericalPolicy::BackendNative);

    for (const bool pure_q8 : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "pure_q8=" << pure_q8);
        std::vector<std::unique_ptr<TensorBase>> w_storage;
        std::vector<std::unique_ptr<Kernel>> kg(routes), ku(routes), kd(routes);
        std::vector<std::vector<float>> ref_down(routes, std::vector<float>(static_cast<size_t>(hidden), 0.0f));

        auto makeWeight = [&](size_t r, int role, size_t rows, size_t cols) -> TensorBase * {
            const uint32_t seed = 9700u + (pure_q8 ? 500u : 0u) + static_cast<uint32_t>(r * 10 + role);
            std::unique_ptr<TensorBase> t;
            if (pure_q8 || r == 8)
                t = TestTensorFactory::createQ8_0Random({rows, cols}, seed);
            else if (r < 2)
                t = TestTensorFactory::createQ4_KRandom({rows, cols}, seed);
            else if (r < 4)
                t = TestTensorFactory::createQ5_KRandom({rows, cols}, seed);
            else if (r < 6)
                t = TestTensorFactory::createQ6_KRandom({rows, cols}, seed);
            else
                t = TestTensorFactory::createQ8_0Random({rows, cols}, seed);
            TensorBase *ptr = t.get();
            w_storage.push_back(std::move(t));
            return ptr;
        };

        for (size_t r = 0; r < routes; ++r)
        {
            const auto pol = (r == 8 && !pure_q8)
                ? CPUProjectionNumericalPolicy::BackendNative
                : CPUProjectionNumericalPolicy::GPUAlignedExpert;
            const Q8_1Block *in_q8 = (pol == CPUProjectionNumericalPolicy::BackendNative)
                ? x_q8_native.data() : x_q8_gpu.data();
            kg[r] = std::make_unique<Kernel>(makeWeight(r, 0, intermediate, hidden), 0, -1, pol);
            ku[r] = std::make_unique<Kernel>(makeWeight(r, 1, intermediate, hidden), 0, -1, pol);
            kd[r] = std::make_unique<Kernel>(makeWeight(r, 2, hidden, intermediate), 0, -1, pol);
            ASSERT_TRUE(kg[r]->isValid() && ku[r]->isValid() && kd[r]->isValid());

            llaminar::v2::ThreadCountGuard single(1);
            NativeQuantisedTestPartialStorage pg(kg[r]->packedWeights(), 1);
            NativeQuantisedTestPartialStorage pu(ku[r]->packedWeights(), 1);
            NativeQuantisedTestPartialStorage pd(kd[r]->packedWeights(), 1);
            std::vector<float> g_out(intermediate), u_out(intermediate), sw(intermediate);
            std::vector<Q8_1Block> sw_q8(static_cast<size_t>(inter_blocks));
            runGemvOracle(kg[r]->packedWeights(), in_q8, g_out.data(), pg.span(), 1);
            runGemvOracle(ku[r]->packedWeights(), in_q8, u_out.data(), pu.span(), 1);
            if (pol == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                primitives::compute_swiglu_gpu_aligned_expert_serial(g_out.data(), u_out.data(), sw.data(), intermediate);
            else
                primitives::compute_swiglu(g_out.data(), u_out.data(), sw.data(), intermediate);
            cpu::native_quantised::quantize_activations_to_q8_1(
                sw.data(), sw_q8.data(), 1, intermediate, inter_blocks, pol);
            runGemvOracle(kd[r]->packedWeights(), sw_q8.data(), ref_down[r].data(), pd.span(), 1);
        }

        for (const int threads : {1, 7, 16, 28})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> gate_out(routes * static_cast<size_t>(intermediate), -11.0f);
            std::vector<float> up_out(routes * static_cast<size_t>(intermediate), -12.0f);
            std::vector<float> down_out(routes * static_cast<size_t>(hidden), -13.0f);
            std::vector<Q8_1Block> act_q8(routes * static_cast<size_t>(inter_blocks));
            std::vector<float> splitk_buf(routes * 2u * static_cast<size_t>(intermediate) * 8u, 0.0f);

            std::vector<Desc> gate_descs(2u * routes), down_descs(routes);
            for (size_t r = 0; r < routes; ++r)
            {
                const Q8_1Block *in_q8 = (r == 8 && !pure_q8) ? x_q8_native.data() : x_q8_gpu.data();
                gate_descs[2u * r] = {.kernel = kg[r].get(), .input_q8 = in_q8,
                    .output = gate_out.data() + r * static_cast<size_t>(intermediate),
                    .rows = 1, .n = intermediate, .ldc = intermediate};
                gate_descs[2u * r + 1u] = {.kernel = ku[r].get(), .input_q8 = in_q8,
                    .output = up_out.data() + r * static_cast<size_t>(intermediate),
                    .rows = 1, .n = intermediate, .ldc = intermediate};
                down_descs[r] = {.kernel = kd[r].get(),
                    .input_q8 = act_q8.data() + r * static_cast<size_t>(inter_blocks),
                    .output = down_out.data() + r * static_cast<size_t>(hidden),
                    .rows = 1, .n = hidden, .ldc = hidden};
            }

            Plan plan{};
            ASSERT_TRUE(Kernel::prepareStandaloneMoEOneRowPlan(
                plan, gate_descs, down_descs, hidden, intermediate,
                threads, activeISALevel(), splitk_buf.size()));
            std::atomic<bool> ok{true};
            auto body = [&]() {
                if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(
                        plan, act_q8, splitk_buf.data(), splitk_buf.size()))
                    ok.store(false, std::memory_order_relaxed);
            };
            OMP_LAYER_PARALLEL(body(););
            ASSERT_TRUE(ok.load());
            for (size_t r = 0; r < routes; ++r)
            {
                EXPECT_EQ(std::memcmp(down_out.data() + r * static_cast<size_t>(hidden),
                                      ref_down[r].data(), static_cast<size_t>(hidden) * sizeof(float)), 0)
                    << "StandaloneMoE mismatch route=" << r << " threads=" << threads;
            }
        }
    }
}

/**
 * @test Qwen4 CPU Wave 20-23: Cached `HCDownPrefetchPlan` and adaptive `done_gen`-checked
 *       `TPAllreduce` idle L2/L3 preloaders validate slice bounds across `nt={1, 4, 8, 28}`
 *       and exit immediately when `done_gen == target_gen`.
 */
TEST(RetainedCPUMegakernelReplay, HCDownPrefetchPlanAndIdlePreloadContract)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;

    // Qwen4 TP=2 HC geometry: hc_down (N=256, K=8192), hc_up (N=8192 = 4 branches * 32 chunks, K=256)
    auto w_down = TestTensorFactory::createQ8_0Random({256u, 8192u}, 9801u);
    auto w_up = TestTensorFactory::createQ8_0Random({8192u, 256u}, 9802u);
    Kernel k_down(w_down.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    Kernel k_up(w_up.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    ASSERT_TRUE(k_down.isValid() && k_up.isValid());

    const auto &down_packed = k_down.packedWeights();
    const auto &up_packed = k_up.packedWeights();

    // nt=1 must yield an invalid plan (no idle sibling workers exist).
    const auto plan_1 = cpu::qwen4exp::buildHCDownPrefetchPlan(down_packed, 256, true, 0, 2, 1);
    EXPECT_FALSE(plan_1.valid);

    for (const bool tp_sharded : {false, true})
    {
        for (const int tp_rank : {0, 1})
        {
            if (!tp_sharded && tp_rank != 0)
                continue;
            const int tp_degree = tp_sharded ? 2 : 1;
            const int branch_chunks = 32;
            const int local_chunks_per_branch = tp_sharded ? 16 : 32;
            const int chunk_offset = tp_rank * local_chunks_per_branch;

            for (const int nt : {4, 8, 28})
            {
                const auto plan = cpu::qwen4exp::buildHCDownPrefetchPlan(
                    down_packed, 256, tp_sharded, tp_rank, tp_degree, nt);
#if defined(__x86_64__) || defined(__i386__)
                // `down_policy_n = 256` has 4 chunks, so nt=4 saturates all workers with k_tiles=1
                // (no K-partitioning needed -> plan.valid == false); nt>=8 uses k_tiles>1.
                const bool expect_plan_valid = (nt > 4);
                ASSERT_EQ(plan.valid, expect_plan_valid) << "tp_sharded=" << tp_sharded << " nt=" << nt;
                if (expect_plan_valid)
                {
                    EXPECT_GT(plan.total_down_tasks, 0);
                    EXPECT_FALSE(plan.sliceForTask(-1).valid);
                    EXPECT_FALSE(plan.sliceForTask(plan.total_down_tasks).valid);
                    for (int t = 0; t < plan.total_down_tasks; ++t)
                    {
                        const auto s = plan.sliceForTask(t);
                        EXPECT_TRUE(s.valid);
                        EXPECT_GE(s.kb_start, 0);
                        EXPECT_LT(s.kb_start, s.kb_end);
                        EXPECT_LE(s.kb_end, down_packed.blocks_per_row);
                        EXPECT_NE(s.base, nullptr);
                        EXPECT_GT(s.stride, 0u);
                    }
                }
#endif
                // Immediate early-exit when done_gen == target_gen
                std::atomic<std::uint64_t> done_gen{42u};
                for (int tid = 1; tid < nt; ++tid)
                {
                    EXPECT_FALSE(cpu::qwen4exp::prefetchIdleWorkerHCDownTasksUntilDone(
                        plan, tid, nt, done_gen, 42u));
                    EXPECT_FALSE(cpu::qwen4exp::prefetchIdleWorkerHCUpChunksUntilDone(
                        plan, up_packed, branch_chunks, chunk_offset, local_chunks_per_branch,
                        tid, nt, done_gen, 42u));
                }

                // Full traversal when done_gen != target_gen (exercises L2 worker preload + L3 Thread-0 preload on nt-1..nt-3)
                std::atomic<std::uint64_t> busy_gen{41u};
                for (int tid = 1; tid < nt; ++tid)
                {
                    const bool d_still = cpu::qwen4exp::prefetchIdleWorkerHCDownTasksUntilDone(
                        plan, tid, nt, busy_gen, 42u);
                    const bool u_still = cpu::qwen4exp::prefetchIdleWorkerHCUpChunksUntilDone(
                        plan, up_packed, branch_chunks, chunk_offset, local_chunks_per_branch,
                        tid, nt, busy_gen, 42u);
#if defined(__x86_64__) || defined(__i386__)
                    EXPECT_TRUE(d_still);
                    EXPECT_TRUE(u_still);
#else
                    EXPECT_FALSE(d_still);
                    EXPECT_FALSE(u_still);
#endif
                }
            }
        }
    }
}

/**
 * @test Qwen4 CPU Wave 24: `parallelExactSoftmaxRowFP32InTeam` matches `primitives::softmax_row_fp32`
 *       with 0-ULP bit identity across `num_experts={64, 256, 300}` and `threads={1, 7, 28}`.
 */
TEST(RetainedCPUMegakernelReplay, ParallelExactSoftmaxRowFP32ZeroUlpReplay)
{
    for (const int n : {64, 256, 300})
    {
        auto logits = makeDeterministicFloats(static_cast<size_t>(n), 9900 + n);
        logits[0] = 12.5f;
        logits[static_cast<size_t>(n - 1)] = -40.0f;
        std::vector<float> ref = logits;
        primitives::softmax_row_fp32(ref.data(), n);

        for (const int threads : {1, 7, 28})
        {
            SCOPED_TRACE(::testing::Message() << "n=" << n << " threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> exp_buf(static_cast<size_t>(n), -9.0f);
            std::vector<std::vector<float>> per_tid(static_cast<size_t>(threads), std::vector<float>(static_cast<size_t>(n), -7.0f));
            auto body = [&]() {
                const int tid = omp_get_thread_num();
                const int nt = std::max(1, omp_get_num_threads());
                cpu::qwen4exp::parallelExactSoftmaxRowFP32InTeam(
                    logits.data(), exp_buf.data(), per_tid[static_cast<size_t>(tid)].data(), n, tid, nt);
            };
            OMP_LAYER_PARALLEL(body(););
            for (int t = 0; t < threads; ++t)
            {
                EXPECT_EQ(std::memcmp(per_tid[static_cast<size_t>(t)].data(), ref.data(),
                                      static_cast<size_t>(n) * sizeof(float)), 0)
                    << "softmax mismatch tid=" << t;
            }
        }
    }
}

/**
 * @test Qwen4 CPU P0 Regression (`CPUQwenSparseExecution.h`): `executeHeadGroupMultiRowAVX512`
 *       with `selected_count` in `{2049, 2050, 2051}` (`stride = 2064 > QwenSparseSelected = 2051`,
 *       context > 2,048 tokens) must NEVER overflow `logits_buf` and must match serial single-row
 *       `cpuQwenSparseAttention` with 0-ULP bit identity across both `<8, 4>` (Qwen4-35B TP=2) and
 *       `<12, 2>` (QFN) GQA shapes.
 */
TEST(RetainedCPUMegakernelReplay, CPUQwenSparseMultiRowMaxSelected2051ZeroUlpReplay)
{
    if (activeISALevel() == ISALevel::Scalar)
        GTEST_SKIP() << "QSA native CPU attention requires AVX2/AVX-512/NEON";
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);

    struct ShapeCase
    {
        int query_heads;
        int kv_heads;
        int gqa;
        int live_rows;
    };
    // Case 1 triggers executeHeadGroupMultiRowAVX512<8, 4> (threads=1, ((8+3)/4)*1 = 2 >= 2*1).
    // Case 2 triggers executeHeadGroupMultiRowAVX512<12, 2> (threads=1, ((4+1)/2)*1 = 2 >= 1).
    const std::array<ShapeCase, 2> cases = {{
        {8, 1, 8, 8},
        {12, 1, 12, 4},
    }};

    constexpr int kPrefix = 2060;
    constexpr int kHeadDim = qwen4exp::QwenSparseHeadDim;
    constexpr int kSelStride = qwen4exp::QwenSparseSelected; // 2051
    constexpr std::size_t kRowBytes = static_cast<std::size_t>(kHeadDim) * sizeof(float);

    for (const auto &sc : cases)
    {
        SCOPED_TRACE(::testing::Message()
                     << "q_heads=" << sc.query_heads << " gqa=" << sc.gqa << " live_rows=" << sc.live_rows);
        const int total_tokens = kPrefix + sc.live_rows;
        const std::size_t kv_floats =
            static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(sc.kv_heads) * kHeadDim;
        std::vector<float> k_bank = makeDeterministicFloats(kv_floats, 10100 + sc.query_heads);
        std::vector<float> v_bank = makeDeterministicFloats(kv_floats, 10200 + sc.query_heads);
        const std::size_t q_floats =
            static_cast<std::size_t>(sc.live_rows) * static_cast<std::size_t>(sc.query_heads) * kHeadDim;
        std::vector<float> query = makeDeterministicFloats(q_floats, 10300 + sc.query_heads);

        std::vector<std::int32_t> selected(static_cast<std::size_t>(sc.live_rows) * kSelStride, -1);
        std::vector<std::int32_t> counts(static_cast<std::size_t>(sc.live_rows), 0);
        // Share a common 2048-token prefix across all rows and test counts in {2049, 2050, 2051}
        // so `stride = (max_count + 15) & ~15 = 2064 > QwenSparseSelected = 2051`!
        const std::array<int, 4> row_counts = {2049, 2050, 2051, 2051};
        for (int r = 0; r < sc.live_rows; ++r)
        {
            const int cnt = row_counts[static_cast<std::size_t>(r % 4)];
            counts[static_cast<std::size_t>(r)] = cnt;
            std::int32_t *dst = selected.data() + static_cast<std::size_t>(r) * kSelStride;
            for (int i = 0; i < 2048; ++i)
                dst[i] = i;
            for (int i = 2048; i < cnt; ++i)
                dst[i] = kPrefix + r - (cnt - 1 - i);
        }

        const auto make_bank = [&](const std::vector<float> &buf) {
            return qwen4exp::QwenSparseNativeBank{
                .data = buf.data(),
                .token_stride_bytes = static_cast<std::size_t>(sc.kv_heads) * kRowBytes,
                .head_stride_bytes = kRowBytes,
                .codec = TensorType::FP32,
                .centroids = nullptr,
                .rotations = {nullptr, nullptr},
            };
        };
        const qwen4exp::QwenSparseKV kv_view{
            .keys = make_bank(k_bank),
            .values = make_bank(v_bank),
            .addressing = qwen4exp::QwenSparseKVAddressing::FixedLogicalView,
            .logical_view = {.logical_row_origin = 0, .physical_row_capacity = total_tokens},
        };

        // Serial 1-row-at-a-time oracle (never enters executeHeadGroupMultiRowAVX512).
        std::vector<float> ref_out(q_floats, -11.0f);
        {
            llaminar::v2::ThreadCountGuard single(1);
            for (int r = 0; r < sc.live_rows; ++r)
            {
                const qwen4exp::QwenSparseReplay r1{kPrefix + r, 1, 0};
                const qwen4exp::QwenSparseAttention p1{
                    .replay = &r1,
                    .query = query.data() + static_cast<std::size_t>(r) * sc.query_heads * kHeadDim,
                    .kv = kv_view,
                    .selected = selected.data() + static_cast<std::size_t>(r) * kSelStride,
                    .selected_count = counts.data() + r,
                    .gate = nullptr,
                    .output = ref_out.data() + static_cast<std::size_t>(r) * sc.query_heads * kHeadDim,
                    .gpu_partials = nullptr,
                    .observations = nullptr,
                    .row_capacity = 1,
                    .token_capacity = total_tokens,
                    .query_heads = sc.query_heads,
                    .kv_heads = sc.kv_heads,
                    .query_head_start = 0,
                    .kv_head_start = 0,
                    .gqa_group_size = sc.gqa,
                };
                qwen4exp::cpuQwenSparseAttention(p1);
            }
        }

        // Multi-row production execution on threads={1, 4} (threads=1 triggers multi-row AVX-512!).
        for (const int threads : {1, 4})
        {
            llaminar::v2::ThreadCountGuard team(threads);
            std::vector<float> got_out(q_floats, -17.0f);
            const qwen4exp::QwenSparseReplay rm{kPrefix, sc.live_rows, 0};
            const qwen4exp::QwenSparseAttention pm{
                .replay = &rm,
                .query = query.data(),
                .kv = kv_view,
                .selected = selected.data(),
                .selected_count = counts.data(),
                .gate = nullptr,
                .output = got_out.data(),
                .gpu_partials = nullptr,
                .observations = nullptr,
                .row_capacity = sc.live_rows,
                .token_capacity = total_tokens,
                .query_heads = sc.query_heads,
                .kv_heads = sc.kv_heads,
                .query_head_start = 0,
                .kv_head_start = 0,
                .gqa_group_size = sc.gqa,
            };
            qwen4exp::cpuQwenSparseAttention(pm);
            EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), q_floats * sizeof(float)), 0)
                << "QSA multi-row selected_count=2049..2051 mismatch threads=" << threads;
        }
    }
}

/**
 * @test Qwen4 CPU P0 Regression (`RetainedCPUGroupedVerifierQSAStage`): deferred-verifier QSA
 *       (`query_demand == RankingOnly`, `snapshot_stage != null`, `context > 2,048`) binds
 *       `query_proj_row_work_` to `transactionPrior.storage` (written by `snapshotPrior`), NOT
 *       `QFN_QSA_REPLAY`. Verifies:
 *         1. `query_proj_row_work_` is prepared before execution (even without `bindWorkspace`),
 *         2. `snapshotPrior` runs BEFORE `query_proj_row_work_` observes `transactionPrior.storage`
 *            (with `0x5a`-poisoned prior storage before each replay),
 *         3. Lowered `RetainedCPUGroupedVerifierQSAStage` matches the unlowered reference graph
 *            byte-for-byte (0-ULP) across both mid-batch 2048 crossing (`prefix=2046, M=4`) and
 *            all-ranking `selected_count=2049..2051` (`prefix=2052, M=4`).
 */
TEST(RetainedCPUMegakernelReplay, CPUGroupedVerifierQSAQueryRowWorkAfterSnapshotPriorReplay)
{
    if (activeISALevel() == ISALevel::Scalar)
        GTEST_SKIP() << "QSA native CPU attention requires AVX2/AVX-512/NEON";
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);

    constexpr int kM = 4;
    constexpr int kH = 64;
    constexpr int kR = 64;
    constexpr int kHeads = 2;
    constexpr int kKvHeads = 1;
    constexpr int kHeadDim = qwen4exp::QwenSparseHeadDim; // 256
    constexpr int kTokenCap = 2064;
    constexpr int kBlockCap = kTokenCap / 4; // 516 > 512
    constexpr int kPosCap = 4096;

    using Float = Qwen4ExpFloatBinding;
    using Int = Qwen4ExpIntBinding;
    using Weight = Qwen4ExpImmutableWeightBinding;

    // Shared deterministic immutable weights (PreparedWeightStore CPU-admitted).
    FP32Tensor hc_norm_gain{{4 * kH}};
    FP32Tensor hc_down_w{{kR, 4 * kH}}, hc_up_w{{4 * kH, kR}}, hc_inj_w{{4, 4 * kH}};
    FP32Tensor wq{{kHeads * 2 * kHeadDim, kH}}, wk{{kKvHeads * kHeadDim, kH}}, wv{{kKvHeads * kHeadDim, kH}};
    FP32Tensor qsa_q_w{{512, kH}}, qsa_k_w{{128, kH}}, qsa_q_gain{{128}}, qsa_k_gain{{128}};
    FP32Tensor wo{{kH, kHeads * kHeadDim}};
    auto fill_t = [](FP32Tensor &t, int seed, float scale = 0.25f) {
        const auto v = makeDeterministicFloats(t.numel(), seed);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.mutable_data()[i] = v[i] * scale;
    };
    fill_t(hc_norm_gain, 11, 1.0f);
    for (std::size_t i = 0; i < hc_norm_gain.numel(); ++i)
        hc_norm_gain.mutable_data()[i] = 1.0f + 0.05f * hc_norm_gain.data()[i];
    fill_t(hc_down_w, 12);
    fill_t(hc_up_w, 13);
    fill_t(hc_inj_w, 14);
    fill_t(wq, 15);
    fill_t(wk, 16);
    fill_t(wv, 17);
    fill_t(qsa_q_w, 18);
    fill_t(qsa_k_w, 19);
    fill_t(wo, 20);
    std::fill_n(qsa_q_gain.mutable_data(), qsa_q_gain.numel(), 1.0f);
    std::fill_n(qsa_k_gain.mutable_data(), qsa_k_gain.numel(), 1.0f);

    PreparedWeightStore store{ModelContextId{99401}};
    admitCPUPreparedStoreForTest(
        store,
        {&hc_down_w, &hc_up_w, &hc_inj_w, &wq, &wk, &wv, &qsa_q_w, &qsa_k_w, &wo});
    auto prep = [&](TensorBase &t, const char *name) {
        auto b = makePreparedWeightTestBinding(&t, DeviceId::cpu(), name, store.modelId());
        b.prepared = store.prepareGemm(b);
        return b;
    };
    const auto b_down = prep(hc_down_w, "blk.0.hc_down.weight");
    const auto b_up = prep(hc_up_w, "blk.0.hc_up.weight");
    const auto b_inj = prep(hc_inj_w, "blk.0.hc_inj.weight");
    const auto b_wq = prep(wq, "blk.0.attn_q.weight");
    const auto b_wk = prep(wk, "blk.0.attn_k.weight");
    const auto b_wv = prep(wv, "blk.0.attn_v.weight");
    const auto b_qsa_q = prep(qsa_q_w, "blk.0.indexer.q_proj.weight");
    const auto b_qsa_k = prep(qsa_k_w, "blk.0.indexer.k_proj.weight");
    const auto b_wo = prep(wo, "blk.0.attn_output.weight");

    // Pre-generate deterministic prefix KV history & pooled keys up to 2052 tokens.
    const auto prefix_k_vals = makeDeterministicFloats(static_cast<std::size_t>(2052 * kKvHeads * kHeadDim), 501);
    const auto prefix_v_vals = makeDeterministicFloats(static_cast<std::size_t>(2052 * kKvHeads * kHeadDim), 502);
    const auto init_pools = makeDeterministicFloats(static_cast<std::size_t>(kBlockCap * 128), 503);
    const auto init_partial = makeDeterministicFloats(static_cast<std::size_t>(4 * 128), 504);
    const auto trunk_vals = makeDeterministicFloats(static_cast<std::size_t>(kM * 4 * kH), 505);

    struct Lane
    {
        MPIContext mpi{0, 1, MPI_COMM_WORLD};
        std::shared_ptr<IKVCache> cache;
        Qwen4ExpAuxiliaryState *aux = nullptr;
        LayerWeights lw;
        FP32Tensor trunk{{kM, 4 * kH}}, norm{{kM, 4 * kH}}, down{{kM, kR}}, act{{kM, kR}},
            read_logits{{kM, 4 * kH}}, mixed{{kM, kH}};
        FP32Tensor q_raw{{kM, kHeads * 2 * kHeadDim}}, q_split{{kM, kHeads * kHeadDim}},
            gate_split{{kM, kHeads * kHeadDim}}, k_proj{{kM, kKvHeads * kHeadDim}},
            v_proj{{kM, kKvHeads * kHeadDim}}, attn_out{{kM, kHeads * kHeadDim}}, wo_out{{kM, kH}};
        FP32Tensor qsa_q{{kM, 512}}, qsa_raw_k{{kM, 128}}, qsa_ret_k{{kM, 128}},
            qsa_partial{{4, 128}}, qsa_pools{{kBlockCap, 128}},
            qsa_prep_q{{kM, 512}}, qsa_scores{{kM, kBlockCap}};
        INT32Tensor replay{{3}}, prior{{388}}, traffic{{2}}, copied{{2}},
            selected{{kM, qwen4exp::QwenSparseSelected}}, selected_count{{kM}};
        ComputeGraph graph;
    };

    auto build_lane = [&](Lane &ln, int prefix_tokens, bool lower) {
        ln.cache = createCPURingKVCache(
            ActivationPrecision::FP32, ln.mpi, 1, 1, kTokenCap, kKvHeads, kHeadDim, DeviceId::cpu());
        FP32Tensor pk{{static_cast<std::size_t>(prefix_tokens), static_cast<std::size_t>(kKvHeads * kHeadDim)}};
        FP32Tensor pv{{static_cast<std::size_t>(prefix_tokens), static_cast<std::size_t>(kKvHeads * kHeadDim)}};
        std::copy_n(prefix_k_vals.data(), pk.numel(), pk.mutable_data());
        std::copy_n(prefix_v_vals.data(), pv.numel(), pv.mutable_data());
        ASSERT_TRUE(ln.cache->append(0, 0, &pk, &pv, prefix_tokens));

        std::copy_n(init_pools.data(), ln.qsa_pools.numel(), ln.qsa_pools.mutable_data());
        std::copy_n(init_partial.data(), ln.qsa_partial.numel(), ln.qsa_partial.mutable_data());
        std::copy_n(trunk_vals.data(), ln.trunk.numel(), ln.trunk.mutable_data());
        std::fill_n(ln.wo_out.mutable_data(), ln.wo_out.numel(), -77.0f);
        // Explicitly poison prior storage with 0x5a so reading query_proj_row_work_ BEFORE
        // snapshotPrior deterministically throws "Projection work native publication exceeds admitted bounds"!
        std::memset(ln.prior.raw_mutable_data(), 0x5a, ln.prior.size_bytes());
        std::memset(ln.traffic.raw_mutable_data(), 0x6b, ln.traffic.size_bytes());

        Qwen4ExpAuxiliaryState::Params aux_p{
            .cache = *ln.cache, .device = DeviceId::cpu(), .requestCapacity = 1, .eosToken = 42};
        aux_p.sparseLayers.push_back({
            0, 0, 0, kTokenCap,
            Float(ln.qsa_pools, qwen4exp::QFN_QSA_POOLED_KEYS),
            Float(ln.qsa_partial, qwen4exp::QFN_QSA_PARTIAL_KEYS),
            Qwen4ExpAuxiliaryState::SparseVerifierStorage{
                kM,
                Float(ln.qsa_ret_k, qwen4exp::QFN_QSA_CANDIDATE_RAW_KEYS),
                Int(ln.copied, qwen4exp::QFN_QSA_CANDIDATE_COPY_BYTES),
                {Int(ln.prior, qwen4exp::QFN_QSA_TRANSACTION_PRIOR)},
                Int(ln.traffic, qwen4exp::QFN_QSA_TRANSACTION_PRIOR_TRAFFIC)}});
        auto aux_uptr = std::make_unique<Qwen4ExpAuxiliaryState>(std::move(aux_p));
        ln.aux = aux_uptr.get();
        ln.cache->attachAuxiliaryState(std::move(aux_uptr), nullptr);

        const std::string pfx = "layer0.";
        // 1. HC read prefix
        auto hc_read = Qwen4ExpHyperconnectionBuilder::appendRead(
            ln.graph,
            Qwen4ExpHyperconnectionContext{
                .device = DeviceId::cpu(),
                .mpi = &ln.mpi,
                .prefix = pfx + "attn_hc_",
                .rows = {kM, {}},
                .hidden = kH,
                .lowRank = kR,
                .epsilon = 1e-6f,
                .arithmetic = Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier},
            Qwen4ExpHyperconnectionBlockWeights{
                .read = {Weight(hc_norm_gain),
                         Qwen4ExpPreparedProjection(b_down, store, DeviceId::cpu()),
                         Qwen4ExpPreparedProjection(b_up, store, DeviceId::cpu())},
                .inject = Qwen4ExpPreparedProjection(b_inj, store, DeviceId::cpu())},
            Qwen4ExpHyperconnectionReadBuffers{
                .trunk = Float(ln.trunk, BufferId::HIDDEN_STATE),
                .normalized = Float(ln.norm, qwen4exp::QFN_HC_NORMALIZED),
                .down = Float(ln.down, qwen4exp::QFN_HC_DOWN),
                .activatedDown = Float(ln.down, qwen4exp::QFN_HC_DOWN),
                .readLogits = Float(ln.read_logits, qwen4exp::QFN_HC_READ_LOGITS),
                .mixed = Float(ln.mixed, BufferId::NORMALIZED)},
            {});
        const std::string mixed_node = hc_read.terminal();

        // 2. QKV + QGateSplit + RoPE + PrepareReplay + SnapshotPrior + KVCacheAppend
        FusedQKVGEMMStage::Params qkv_p;
        qkv_p.device_id = DeviceId::cpu();
        qkv_p.mpi_ctx = &ln.mpi;
        qkv_p.input = &ln.mixed;
        qkv_p.m = kM;
        qkv_p.k = kH;
        qkv_p.wq = &wq;
        qkv_p.output_q = &ln.q_raw;
        qkv_p.n_q = kHeads * 2 * kHeadDim;
        qkv_p.wk = &wk;
        qkv_p.output_k = &ln.k_proj;
        qkv_p.n_k = kKvHeads * kHeadDim;
        qkv_p.wv = &wv;
        qkv_p.output_v = &ln.v_proj;
        qkv_p.n_v = kKvHeads * kHeadDim;
        qkv_p.input_buffer_id = BufferId::NORMALIZED;
        qkv_p.output_q_buffer_id = BufferId::Q_PROJ;
        qkv_p.output_k_buffer_id = BufferId::K_PROJ;
        qkv_p.output_v_buffer_id = BufferId::V_PROJ;
        qkv_p.force_decode_equivalent_verifier_prefill = true;
        qkv_p.prepared_ref_q = b_wq.prepared;
        qkv_p.prepared_ref_k = b_wk.prepared;
        qkv_p.prepared_ref_v = b_wv.prepared;
        qkv_p.prepared_store = &store;
        ln.graph.addNode(pfx + "qkv_proj", std::make_unique<FusedQKVGEMMStage>(qkv_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "qkv_proj", mixed_node);

        QGateSplitStage::Params split_p;
        split_p.device_id = DeviceId::cpu();
        split_p.mpi_ctx = &ln.mpi;
        split_p.input = &ln.q_raw;
        split_p.output_q = &ln.q_split;
        split_p.output_gate = &ln.gate_split;
        split_p.seq_len = kM;
        split_p.n_heads = kHeads;
        split_p.head_dim = kHeadDim;
        split_p.input_buffer_id = BufferId::Q_PROJ;
        split_p.output_q_buffer_id = BufferId::MTP_Q_PROJ;
        split_p.output_gate_buffer_id = BufferId::ATTN_OUTPUT_GATE;
        ln.graph.addNode(pfx + "q_gate_split", std::make_unique<QGateSplitStage>(split_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "q_gate_split", pfx + "qkv_proj");

        RoPEStage::Params rope_p;
        rope_p.device_id = DeviceId::cpu();
        rope_p.mpi_ctx = &ln.mpi;
        rope_p.Q = &ln.q_split;
        rope_p.K = &ln.k_proj;
        rope_p.n_heads = kHeads;
        rope_p.n_kv_heads = kKvHeads;
        rope_p.head_dim = kHeadDim;
        rope_p.pos_offset = prefix_tokens;
        rope_p.theta_base = 10000.0f;
        rope_p.seq_len = kM;
        rope_p.partial_rotary_factor = 0.25f;
        rope_p.force_decode_equivalent_verifier_prefill = true;
        rope_p.q_buffer_id = BufferId::MTP_Q_PROJ;
        rope_p.k_buffer_id = BufferId::K_PROJ;
        ln.graph.addNode(pfx + "rope", std::make_unique<RoPEStage>(rope_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "rope", pfx + "q_gate_split");

        using QSAStage = QwenSparseAttentionStage;
        ln.graph.addNode(
            pfx + "qsa_prepare_replay",
            std::make_unique<QSAStage>(QSAStage::Params{
                .device_id = DeviceId::cpu(),
                .mpi_ctx = &ln.mpi,
                .rowCapacity = kM,
                .tokenCapacity = kTokenCap,
                .replay = Int(ln.replay, qwen4exp::QFN_QSA_REPLAY),
                .operation = QSAStage::PrepareReplay{
                    *ln.cache, 0, 0, std::nullopt,
                    QSAStage::PrepareReplay::ContiguousPositions{prefix_tokens}, std::nullopt}}),
            DeviceId::cpu());
        ln.graph.addDependency(pfx + "qsa_prepare_replay", pfx + "rope");

        auto prior_cap = ln.aux->appendSparseVerifierPrior(
            ln.graph, pfx, 0, 0, kM,
            Int(ln.replay, qwen4exp::QFN_QSA_REPLAY), {pfx + "qsa_prepare_replay"});

        KVCacheAppendStage::Params kva_p;
        kva_p.device_id = DeviceId::cpu();
        kva_p.mpi_ctx = &ln.mpi;
        kva_p.K = &ln.k_proj;
        kva_p.V = &ln.v_proj;
        kva_p.kv_cache = ln.cache.get();
        kva_p.layer_idx = 0;
        kva_p.seq_idx = 0;
        kva_p.num_tokens = kM;
        kva_p.batch_size = 1;
        kva_p.seq_len = kM;
        kva_p.append_semantics = KVCacheAppendSemantics::DecodeEquivalentVerifier;
        ln.graph.addNode(pfx + "kv_append", std::make_unique<KVCacheAppendStage>(kva_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "kv_append", pfx + "rope");
        prior_cap.orderBefore(ln.graph, pfx + "kv_append");

        const auto &pool = ln.aux->sparse(0, 0);
        AttentionConsumerBinding consumer{
            FullAttentionLayerIdentity::main(
                LayerGraphSourceIdentity::main(0, 1, 0, GraphCacheLayerIndex::ModelGlobal),
                GraphAttentionConsumer::Selected),
            ln.lw, pfx, DeviceId::cpu(),
            {ln.mixed, BufferId::NORMALIZED},
            {ln.q_split, BufferId::MTP_Q_PROJ},
            {ln.attn_out, BufferId::ATTN_OUTPUT},
            ln.cache.get(), 0, 0, kM, 1, kHeads, kKvHeads, 0, 0, {},
            mixed_node, pfx + "rope", pfx + "kv_append"};
        Qwen4ExpSparseAttentionPolicy pol{
            .hidden = kH,
            .tokenCapacity = kTokenCap,
            .blockCapacity = kBlockCap,
            .positionCapacity = kPosCap,
            .rotaryDimension = 64,
            .epsilon = 1e-6f,
            .representation = qwen4exp::QwenSparseScalar::FP32,
            .projectionArithmetic = Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier,
            .projectionRows = std::nullopt,
            .mpi = &ln.mpi,
            .rotarySource = qwen4exp::QwenSparseRotarySource::AnalyticTheta,
            .ropeTheta = 10000.0f,
            .publication = Qwen4ExpSparsePublication::DeferredVerifierAcceptance,
            .poolSelection = qwen4exp::QwenSparsePoolSelection::Installed,
            .attentionArithmetic = qwen4exp::QwenSparseAttentionArithmetic::FixedFP32,
            .executionPhase = ForwardExecutionPhase::Decode,
            .retainedMtpCandidateRows = kM,
            .queryExecutionProgram = SparseQueryExecutionProgram::RankingPossible,
            .prefillQueryProof = std::nullopt,
            .submissionIntent = ForwardGraphSubmissionIntent::Execute,
            .gqaGroupSize = kHeads};
        Qwen4ExpSparseAttentionWeights qsa_w{
            Qwen4ExpPreparedProjection(b_qsa_q, store, DeviceId::cpu()),
            Qwen4ExpPreparedProjection(b_qsa_k, store, DeviceId::cpu()),
            Weight(qsa_q_gain), Weight(qsa_k_gain), std::nullopt, std::nullopt};
        Qwen4ExpSparseAttentionBuffers qsa_b{
            .replay = pool.verifier->prior.storage,
            .query = Float(ln.qsa_q, qwen4exp::QFN_QSA_QUERY),
            .rawKey = Float(ln.qsa_raw_k, qwen4exp::QFN_QSA_RAW_KEY),
            .priorPartial = Float(ln.qsa_partial, qwen4exp::QFN_QSA_PARTIAL_KEYS),
            .pooledKeys = Float(ln.qsa_pools, qwen4exp::QFN_QSA_POOLED_KEYS),
            .preparedQuery = Float(ln.qsa_prep_q, qwen4exp::QFN_QSA_PREPARED_QUERY),
            .scores = Float(ln.qsa_scores, qwen4exp::QFN_QSA_SCORES),
            .selected = Int(ln.selected, qwen4exp::QFN_QSA_SELECTED),
            .selectedCount = Int(ln.selected_count, qwen4exp::QFN_QSA_SELECTED_COUNT),
            .rowParameters = std::nullopt,
            .gpuPartials = std::nullopt,
            .observations = std::nullopt,
            .replayReady = prior_cap.snapshotProducer(),
            .rowParametersReady = {},
            .retained = Qwen4ExpSparseAttentionRetention{
                pool.verifier->rawKeys,
                pool.verifier->candidateCopyBytes,
                RequestRowOrigins::fixedStride(0, kM),
                pool.verifier->prior,
                std::nullopt}};
        const std::string attn_term = Qwen4ExpSparseAttentionBuilder::append(
            ln.graph, consumer, pol, qsa_w, qsa_b);
        std::move(prior_cap).retainForPublication(ln.graph, pfx + "qsa_retain_candidates");

        AttentionOutputGateStage::Params gate_p;
        gate_p.device_id = DeviceId::cpu();
        gate_p.mpi_ctx = &ln.mpi;
        gate_p.input = &ln.attn_out;
        gate_p.gate = &ln.gate_split;
        gate_p.output = &ln.attn_out;
        gate_p.seq_len = kM;
        gate_p.feature_dim = kHeads * kHeadDim;
        gate_p.input_buffer_id = BufferId::ATTN_OUTPUT;
        gate_p.gate_buffer_id = BufferId::ATTN_OUTPUT_GATE;
        gate_p.output_buffer_id = BufferId::ATTN_OUTPUT;
        ln.graph.addNode(pfx + "attn_output_gate", std::make_unique<AttentionOutputGateStage>(gate_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "attn_output_gate", attn_term);
        ln.graph.addDependency(pfx + "attn_output_gate", pfx + "q_gate_split");

        GEMMStage::Params wo_p;
        wo_p.device_id = DeviceId::cpu();
        wo_p.mpi_ctx = &ln.mpi;
        wo_p.A = &ln.attn_out;
        wo_p.B = &wo;
        wo_p.C = &ln.wo_out;
        wo_p.m = kM;
        wo_p.n = kH;
        wo_p.k = kHeads * kHeadDim;
        wo_p.alpha = 1.0f;
        wo_p.beta = 0.0f;
        wo_p.transpose_B = false;
        wo_p.a_buffer_id = BufferId::ATTN_OUTPUT;
        wo_p.c_buffer_id = BufferId::ATTN_PROJ;
        wo_p.force_decode_equivalent_verifier_prefill = true;
        wo_p.prepared_ref = b_wo.prepared;
        wo_p.prepared_store = &store;
        ln.graph.addNode(pfx + "wo_proj", std::make_unique<GEMMStage>(wo_p), DeviceId::cpu());
        ln.graph.addDependency(pfx + "wo_proj", pfx + "attn_output_gate");

        if (lower)
        {
            ASSERT_TRUE(lowerRetainedCPUGroupedVerifierQSA(ln.graph, pfx, "", nullptr));
            const auto *node = ln.graph.getNode(pfx + "wo_proj");
            ASSERT_NE(node, nullptr);
            ASSERT_NE(node->stage, nullptr);
            EXPECT_EQ(node->stage->name(), "retained_cpu_grouped_verifier_qsa_megakernel");
        }
    };

    for (const int prefix_tokens : {2046, 2052})
    {
        for (const int threads : {1, 4})
        {
            SCOPED_TRACE(::testing::Message() << "prefix_tokens=" << prefix_tokens << " threads=" << threads);
            llaminar::v2::ThreadCountGuard team(threads);
            CPUDeviceContext ctx(DeviceId::cpu(), threads);

            Lane ref_lane, low_lane;
            build_lane(ref_lane, prefix_tokens, false);
            build_lane(low_lane, prefix_tokens, true);

            // Bind admitted workspace to unlowered reference graph stages (RoPE, GEMM, etc.).
            DeviceWorkspaceManager ref_ws(DeviceId::cpu(), 1u << 22);
            WorkspaceRequirements ref_reqs;
            for (auto *stage : ref_lane.graph.getExecutionStages())
                if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                    ref_reqs.merge(wc->getWorkspaceRequirements(kM, 0, 0));
            ASSERT_TRUE(ref_ws.allocate(ref_reqs));
            for (auto *stage : ref_lane.graph.getExecutionStages())
            {
                if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                    wc->bindWorkspace(&ref_ws);
                if (auto *gemm = dynamic_cast<GEMMStage *>(stage))
                    ASSERT_TRUE(gemm->prepareGraphLaunch(&ctx, nullptr));
                ASSERT_TRUE(stage->execute(&ctx));
            }

            // Exercise BOTH bindWorkspace preparation (prefix_tokens==2052) AND
            // prepareForRetainedTeam fallback without bindWorkspace (prefix_tokens==2046)
            // on RetainedCPUGroupedVerifierQSAStage!
            DeviceWorkspaceManager low_ws(DeviceId::cpu(), 1u << 22);
            if (prefix_tokens == 2052)
            {
                WorkspaceRequirements low_reqs;
                for (auto *stage : low_lane.graph.getExecutionStages())
                    if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                        low_reqs.merge(wc->getWorkspaceRequirements(kM, 0, 0));
                ASSERT_TRUE(low_ws.allocate(low_reqs));
                for (auto *stage : low_lane.graph.getExecutionStages())
                    if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                        wc->bindWorkspace(&low_ws);
            }
            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                for (auto *stage : low_lane.graph.getExecutionStages())
                {
                    ASSERT_TRUE(stage->execute(&ctx));
                }
                EXPECT_LE(scope.forks(), 1u)
                    << "RetainedCPUGroupedVerifierQSAStage must execute in <= 1 OpenMP team fork";
            }
            EXPECT_EQ(std::memcmp(low_lane.wo_out.data(), ref_lane.wo_out.data(),
                                  low_lane.wo_out.numel() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(low_lane.selected_count.raw_data(), ref_lane.selected_count.raw_data(),
                                  low_lane.selected_count.size_bytes()), 0);
            EXPECT_EQ(std::memcmp(low_lane.prior.raw_data(), ref_lane.prior.raw_data(),
                                  low_lane.prior.size_bytes()), 0);
        }
    }
}

/**
 * @test Pure-CPU DeviceGraphExecutor::execute(StageRunPolicy::full()) coalesces a full
 *       multi-stage prefill wave (RMSNorm, QGateSplit, RoPE, QSA PrepareReplay + SnapshotPrior +
 *       CommitPartial, KVCacheAppend, ShortConv1d, GDNRecurrence, GEMM) into ONE single OpenMP
 *       team fork with zero deadlocks and 0-ULP bit identity vs 1-thread execution.
 */
TEST(RetainedCPUMegakernelReplay, PureCPUFullPolicyRetainedTeamSingleForkWaveReplay)
{
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);

    constexpr int kM = 16;
    constexpr int kH = 256;
    constexpr int kHeads = 2;
    constexpr int kKvHeads = 1;
    constexpr int kHeadDim = 128;
    constexpr int kGdnHeads = 2;
    constexpr int kGdnDim = 64;
    constexpr int kConvChannels = kGdnHeads * kGdnDim;
    constexpr int kConvKernel = 4;
    constexpr int kTokenCap = 64;

    using Float = Qwen4ExpFloatBinding;
    using Int = Qwen4ExpIntBinding;

    const auto x_vals = makeDeterministicFloats(static_cast<size_t>(kM * kH), 1201);
    const auto gamma_vals = makeDeterministicFloats(kH, 1202);
    const auto q_raw_vals = makeDeterministicFloats(static_cast<size_t>(kM * kHeads * 2 * kHeadDim), 1203);
    const auto k_vals = makeDeterministicFloats(static_cast<size_t>(kM * kKvHeads * kHeadDim), 1204);
    const auto v_vals = makeDeterministicFloats(static_cast<size_t>(kM * kKvHeads * kHeadDim), 1205);
    const auto qsa_raw_k_vals = makeDeterministicFloats(static_cast<size_t>(kM * 128), 1206);
    const auto qsa_partial_vals = makeDeterministicFloats(4u * 128u, 1207);
    const auto conv_in_vals = makeDeterministicFloats(static_cast<size_t>(kM * kConvChannels), 1208);
    const auto conv_w_vals = makeDeterministicFloats(static_cast<size_t>(kConvChannels * kConvKernel), 1209);
    const auto gdn_q_vals = makeDeterministicFloats(static_cast<size_t>(kM * kGdnHeads * kGdnDim), 1210);
    const auto gdn_v_vals = makeDeterministicFloats(static_cast<size_t>(kM * kGdnHeads * kGdnDim), 1211);
    const auto gdn_alpha_vals = makeDeterministicFloats(static_cast<size_t>(kM * kGdnHeads), 1212);
    const auto gdn_beta_vals = makeDeterministicFloats(static_cast<size_t>(kM * kGdnHeads), 1213);

    FP32Tensor gamma{{kH}};
    for (int i = 0; i < kH; ++i)
        gamma.mutable_data()[i] = 1.0f + 0.1f * gamma_vals[static_cast<size_t>(i)];
    FP32Tensor conv_weight{{static_cast<size_t>(kConvChannels), static_cast<size_t>(kConvKernel)}};
    std::copy_n(conv_w_vals.data(), conv_weight.numel(), conv_weight.mutable_data());
    FP32Tensor a_log{{kGdnHeads}}, dt_bias{{kGdnHeads}};
    std::fill_n(a_log.mutable_data(), kGdnHeads, -0.5f);
    std::fill_n(dt_bias.mutable_data(), kGdnHeads, 0.1f);

    std::unique_ptr<TensorBase> gemm_w;
    if (activeISALevel() != ISALevel::Scalar)
        gemm_w = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(kH), static_cast<size_t>(kH)}, 1299u);
    else
        gemm_w = makeFP32Tensor(kH, kH, makeDeterministicFloats(static_cast<size_t>(kH * kH), 1299));
    PreparedWeightStore store{ModelContextId{99501}};
    admitCPUPreparedStoreForTest(store, {gemm_w.get()});
    auto w_binding = makePreparedWeightTestBinding(gemm_w.get(), DeviceId::cpu(), "blk.0.wave_gemm.weight", store.modelId());
    w_binding.prepared = store.prepareGemm(w_binding);

    struct WaveLane
    {
        MPIContext mpi{0, 1, MPI_COMM_WORLD};
        std::shared_ptr<IKVCache> kv_cache;
        CPUShortConvolution short_conv_kernel;
        CPUGatedDeltaNet gdn_kernel;
        FP32Tensor x{{kM, kH}}, normed{{kM, kH}}, gemm_out{{kM, kH}};
        FP32Tensor q_raw{{kM, kHeads * 2 * kHeadDim}}, q_split{{kM, kHeads * kHeadDim}},
            gate_split{{kM, kHeads * kHeadDim}}, k_proj{{kM, kKvHeads * kHeadDim}},
            v_proj{{kM, kKvHeads * kHeadDim}};
        FP32Tensor qsa_raw_k{{kM, 128}}, qsa_partial{{4, 128}};
        INT32Tensor replay{{3}}, prior{{388}}, traffic{{2}};
        FP32Tensor conv_in{{kM, kConvChannels}}, conv_out{{kM, kConvChannels}};
        std::vector<float> conv_state;
        FP32Tensor gdn_q{{kM, kGdnHeads * kGdnDim}}, gdn_v{{kM, kGdnHeads * kGdnDim}},
            gdn_alpha{{kM, kGdnHeads}}, gdn_beta{{kM, kGdnHeads}},
            gdn_out{{kM, kGdnHeads * kGdnDim}};
        std::vector<float> gdn_state;
        ComputeGraph graph;
        DeviceWorkspaceManager workspace{DeviceId::cpu(), 1u << 22};
    };

    const CPUGDNStateLayout gdn_layout(kGdnHeads, kGdnDim, kGdnDim);
    auto init_and_build = [&](WaveLane &ln) {
        ln.kv_cache = createCPURingKVCache(
            ActivationPrecision::FP32, ln.mpi, 1, 1, kTokenCap, kKvHeads, kHeadDim, DeviceId::cpu());
        std::copy_n(x_vals.data(), ln.x.numel(), ln.x.mutable_data());
        std::copy_n(q_raw_vals.data(), ln.q_raw.numel(), ln.q_raw.mutable_data());
        std::copy_n(k_vals.data(), ln.k_proj.numel(), ln.k_proj.mutable_data());
        std::copy_n(v_vals.data(), ln.v_proj.numel(), ln.v_proj.mutable_data());
        std::copy_n(qsa_raw_k_vals.data(), ln.qsa_raw_k.numel(), ln.qsa_raw_k.mutable_data());
        std::copy_n(qsa_partial_vals.data(), ln.qsa_partial.numel(), ln.qsa_partial.mutable_data());
        std::copy_n(conv_in_vals.data(), ln.conv_in.numel(), ln.conv_in.mutable_data());
        std::copy_n(gdn_q_vals.data(), ln.gdn_q.numel(), ln.gdn_q.mutable_data());
        std::copy_n(gdn_v_vals.data(), ln.gdn_v.numel(), ln.gdn_v.mutable_data());
        std::copy_n(gdn_alpha_vals.data(), ln.gdn_alpha.numel(), ln.gdn_alpha.mutable_data());
        std::copy_n(gdn_beta_vals.data(), ln.gdn_beta.numel(), ln.gdn_beta.mutable_data());
        ln.conv_state.assign(static_cast<size_t>(kConvChannels * (kConvKernel - 1)), 0.0f);
        ln.gdn_state.assign(static_cast<size_t>(kGdnHeads) * static_cast<size_t>(gdn_layout.headFloats()), 0.0f);
        std::fill_n(ln.gemm_out.mutable_data(), ln.gemm_out.numel(), -55.0f);
        std::fill_n(ln.gdn_out.mutable_data(), ln.gdn_out.numel(), -66.0f);

        RMSNormStage::Params norm_p;
        norm_p.device_id = DeviceId::cpu();
        norm_p.mpi_ctx = &ln.mpi;
        norm_p.input = &ln.x;
        norm_p.output = &ln.normed;
        norm_p.gamma = &gamma;
        norm_p.seq_len = kM;
        ln.graph.addNode("w_rmsnorm", std::make_unique<RMSNormStage>(norm_p), DeviceId::cpu());

        QGateSplitStage::Params split_p;
        split_p.device_id = DeviceId::cpu();
        split_p.mpi_ctx = &ln.mpi;
        split_p.input = &ln.q_raw;
        split_p.output_q = &ln.q_split;
        split_p.output_gate = &ln.gate_split;
        split_p.seq_len = kM;
        split_p.n_heads = kHeads;
        split_p.head_dim = kHeadDim;
        ln.graph.addNode("w_q_split", std::make_unique<QGateSplitStage>(split_p), DeviceId::cpu());
        ln.graph.addDependency("w_q_split", "w_rmsnorm");

        RoPEStage::Params rope_p;
        rope_p.device_id = DeviceId::cpu();
        rope_p.mpi_ctx = &ln.mpi;
        rope_p.Q = &ln.q_split;
        rope_p.K = &ln.k_proj;
        rope_p.n_heads = kHeads;
        rope_p.n_kv_heads = kKvHeads;
        rope_p.head_dim = kHeadDim;
        rope_p.pos_offset = 0;
        rope_p.theta_base = 10000.0f;
        rope_p.seq_len = kM;
        rope_p.partial_rotary_factor = 0.5f;
        ln.graph.addNode("w_rope", std::make_unique<RoPEStage>(rope_p), DeviceId::cpu());
        ln.graph.addDependency("w_rope", "w_q_split");

        using QSAStage = QwenSparseAttentionStage;
        const Int replay_b(ln.replay, qwen4exp::QFN_QSA_REPLAY);
        ln.graph.addNode("w_qsa_prepare",
            std::make_unique<QSAStage>(QSAStage::Params{
                .device_id = DeviceId::cpu(),
                .mpi_ctx = &ln.mpi,
                .rowCapacity = kM,
                .tokenCapacity = kTokenCap,
                .replay = replay_b,
                .operation = QSAStage::PrepareReplay{
                    *ln.kv_cache, 0, 0, std::nullopt,
                    QSAStage::PrepareReplay::ContiguousPositions{0}, std::nullopt}}),
            DeviceId::cpu());
        ln.graph.addDependency("w_qsa_prepare", "w_rope");

        ln.graph.addNode("w_qsa_snapshot_prior",
            std::make_unique<QSAStage>(QSAStage::Params{
                .device_id = DeviceId::cpu(),
                .mpi_ctx = &ln.mpi,
                .rowCapacity = kM,
                .tokenCapacity = kTokenCap,
                .replay = replay_b,
                .operation = QSAStage::SnapshotPrior{
                    Float(ln.qsa_partial, qwen4exp::QFN_QSA_PARTIAL_KEYS),
                    {Int(ln.prior, qwen4exp::QFN_QSA_TRANSACTION_PRIOR)},
                    Int(ln.traffic, qwen4exp::QFN_QSA_TRANSACTION_PRIOR_TRAFFIC),
                    std::nullopt}}),
            DeviceId::cpu());
        ln.graph.addDependency("w_qsa_snapshot_prior", "w_qsa_prepare");

        KVCacheAppendStage::Params kva_p;
        kva_p.device_id = DeviceId::cpu();
        kva_p.mpi_ctx = &ln.mpi;
        kva_p.K = &ln.k_proj;
        kva_p.V = &ln.v_proj;
        kva_p.kv_cache = ln.kv_cache.get();
        kva_p.layer_idx = 0;
        kva_p.seq_idx = 0;
        kva_p.num_tokens = kM;
        kva_p.batch_size = 1;
        kva_p.seq_len = kM;
        ln.graph.addNode("w_kv_append", std::make_unique<KVCacheAppendStage>(kva_p), DeviceId::cpu());
        ln.graph.addDependency("w_kv_append", "w_qsa_snapshot_prior");

        Int live_rows_b = replay_b;
        live_rows_b.byteOffset += sizeof(int);
        ln.graph.addNode("w_qsa_commit_partial",
            std::make_unique<QSAStage>(QSAStage::Params{
                .device_id = DeviceId::cpu(),
                .mpi_ctx = &ln.mpi,
                .rowCapacity = kM,
                .tokenCapacity = kTokenCap,
                .replay = replay_b,
                .operation = QSAStage::CommitPartial{
                    Float(ln.qsa_partial, qwen4exp::QFN_QSA_PARTIAL_KEYS),
                    Float(ln.qsa_raw_k, qwen4exp::QFN_QSA_RAW_KEY),
                    live_rows_b,
                    Float(ln.qsa_partial, qwen4exp::QFN_QSA_PARTIAL_KEYS)}}),
            DeviceId::cpu());
        ln.graph.addDependency("w_qsa_commit_partial", "w_kv_append");

        ShortConv1dStage::Params sc_p;
        sc_p.device_id = DeviceId::cpu();
        sc_p.mpi_ctx = &ln.mpi;
        sc_p.input = &ln.conv_in;
        sc_p.output = &ln.conv_out;
        sc_p.weight = &conv_weight;
        sc_p.conv_state = ln.conv_state.data();
        sc_p.seq_len = kM;
        sc_p.channels = kConvChannels;
        sc_p.kernel_size = kConvKernel;
        sc_p.layer_idx = 0;
        sc_p.kernel = &ln.short_conv_kernel;
        ln.graph.addNode("w_short_conv", std::make_unique<ShortConv1dStage>(sc_p), DeviceId::cpu());
        ln.graph.addDependency("w_short_conv", "w_qsa_commit_partial");

        GDNRecurrenceStage::Params gdn_p;
        gdn_p.device_id = DeviceId::cpu();
        gdn_p.mpi_ctx = &ln.mpi;
        gdn_p.Q = &ln.gdn_q;
        gdn_p.K = &ln.conv_out;
        gdn_p.V = &ln.gdn_v;
        gdn_p.alpha = &ln.gdn_alpha;
        gdn_p.beta = &ln.gdn_beta;
        gdn_p.A_log = &a_log;
        gdn_p.dt_bias = &dt_bias;
        gdn_p.output = &ln.gdn_out;
        gdn_p.recurrence_state = ln.gdn_state.data();
        gdn_p.seq_len = kM;
        gdn_p.n_heads = kGdnHeads;
        gdn_p.n_k_heads = kGdnHeads;
        gdn_p.d_k = kGdnDim;
        gdn_p.d_v = kGdnDim;
        gdn_p.chunk_size = 64;
        gdn_p.use_qk_l2norm = true;
        gdn_p.layer_idx = 0;
        gdn_p.kernel = &ln.gdn_kernel;
        ln.graph.addNode("w_gdn", std::make_unique<GDNRecurrenceStage>(gdn_p), DeviceId::cpu());
        ln.graph.addDependency("w_gdn", "w_short_conv");

        GEMMStage::Params gemm_p;
        gemm_p.device_id = DeviceId::cpu();
        gemm_p.mpi_ctx = &ln.mpi;
        gemm_p.A = &ln.normed;
        gemm_p.B = gemm_w.get();
        gemm_p.C = &ln.gemm_out;
        gemm_p.m = kM;
        gemm_p.n = kH;
        gemm_p.k = kH;
        gemm_p.alpha = 1.0f;
        gemm_p.beta = 0.0f;
        gemm_p.transpose_B = (gemm_w->native_type() == TensorType::FP32);
        gemm_p.prepared_ref = w_binding.prepared;
        gemm_p.prepared_store = &store;
        ln.graph.addNode("w_gemm", std::make_unique<GEMMStage>(gemm_p), DeviceId::cpu());
        ln.graph.addDependency("w_gemm", "w_gdn");

        ln.graph.buildFastSchedule();
        WorkspaceRequirements reqs;
        for (auto *stage : ln.graph.getExecutionStages())
            if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                reqs.merge(wc->getWorkspaceRequirements(kM, kH, kH));
        ASSERT_TRUE(ln.workspace.allocate(reqs));
        for (auto *stage : ln.graph.getExecutionStages())
            if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(stage))
                wc->bindWorkspace(&ln.workspace);
    };

    WaveLane ref_lane, mt_lane;
    {
        llaminar::v2::ThreadCountGuard single(1);
        init_and_build(ref_lane);
    }
    {
        llaminar::v2::ThreadCountGuard team(4);
        init_and_build(mt_lane);
    }

    // Every stage in this 10-stage pure-CPU prefill wave must participate in the retained team.
    for (auto *stage : mt_lane.graph.getExecutionStages())
        EXPECT_NE(stage->cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::None)
            << "Stage " << stage->name() << " broke retained CPU team wave";

    struct ScopedDisableBufferValidation
    {
        bool prev_buffers;
        bool prev_inputs;
        ScopedDisableBufferValidation()
            : prev_buffers(mutableDebugEnv().validation.validate_buffers),
              prev_inputs(mutableDebugEnv().validation.validate_inputs)
        {
            mutableDebugEnv().validation.validate_buffers = false;
            mutableDebugEnv().validation.validate_inputs = false;
        }
        ~ScopedDisableBufferValidation()
        {
            mutableDebugEnv().validation.validate_buffers = prev_buffers;
            mutableDebugEnv().validation.validate_inputs = prev_inputs;
        }
    } disable_validation;

    GraphExecutorConfig exec_cfg;
    exec_cfg.enable_profiling = false;
    exec_cfg.enable_validation = false;

    {
        llaminar::v2::ThreadCountGuard single(1);
        CPUDeviceContext ctx(DeviceId::cpu(), 1);
        DeviceGraphExecutor exec(exec_cfg);
        ASSERT_TRUE(exec.execute(ref_lane.graph, &ctx));
    }
    {
        llaminar::v2::ThreadCountGuard team(4);
        CPUDeviceContext ctx(DeviceId::cpu(), 4);
        DeviceGraphExecutor exec(exec_cfg);
        const llaminar::v2::OpenMPTeamForkScope scope;
        ASSERT_TRUE(exec.execute(mt_lane.graph, &ctx));
        if (!PerfStatsCollector::cpuStageTimingEnabled())
        {
            EXPECT_EQ(scope.forks(), 1u)
                << "Entire 10-stage pure-CPU full-policy prefill wave must execute in 1 OpenMP fork";
        }
    }

    EXPECT_EQ(std::memcmp(mt_lane.normed.data(), ref_lane.normed.data(), ref_lane.normed.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.q_split.data(), ref_lane.q_split.data(), ref_lane.q_split.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.gate_split.data(), ref_lane.gate_split.data(), ref_lane.gate_split.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.k_proj.data(), ref_lane.k_proj.data(), ref_lane.k_proj.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.prior.raw_data(), ref_lane.prior.raw_data(), ref_lane.prior.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.qsa_partial.data(), ref_lane.qsa_partial.data(), ref_lane.qsa_partial.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.conv_out.data(), ref_lane.conv_out.data(), ref_lane.conv_out.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.conv_state.data(), ref_lane.conv_state.data(), ref_lane.conv_state.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(mt_lane.gdn_out.data(), ref_lane.gdn_out.data(), ref_lane.gdn_out.size_bytes()), 0);
    EXPECT_EQ(std::memcmp(mt_lane.gdn_state.data(), ref_lane.gdn_state.data(), ref_lane.gdn_state.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(mt_lane.gemm_out.data(), ref_lane.gemm_out.data(), ref_lane.gemm_out.size_bytes()), 0);
}

/**
 * @test Every Unsloth codebook executes TwoTermQ8 (`cpuQ8ResidualCorrectedProjection`) across
 *       M={1, 4, 16} with 0-ULP bit identity vs serial M=1 and <= 1 OpenMP team fork.
 */
TEST(RetainedCPUMegakernelReplay, AllUnslothCodebooksTwoTermQ8SingleForkBitExactReplay)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    constexpr int kN = 128;
    constexpr int kK = 256;
    constexpr int kBpr = kK / Q8_1Block::BLOCK_SIZE;

    const auto &formats = quantizedMoEVerifierFormats();
    ASSERT_GE(formats.size(), 18u);

    for (size_t fi = 0; fi < formats.size(); ++fi)
    {
        const auto &fmt = formats[fi];
        SCOPED_TRACE(::testing::Message() << "TwoTermQ8 format=" << fmt.label);
        auto w = fmt.create({static_cast<size_t>(kN), static_cast<size_t>(kK)},
                            14000u + static_cast<uint32_t>(fi) * 19u);
        Kernel gemm(w.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_TRUE(gemm.isValid());
        const auto &packed = gemm.packedWeights();

        for (const int M : {1, 4, 16})
        {
            const auto x = makeDeterministicFloats(static_cast<size_t>(M * kK), 1400 + static_cast<int>(fi) * 13 + M);
            std::vector<float> ref(static_cast<size_t>(M * kN), -77.0f);
            {
                llaminar::v2::ThreadCountGuard single(1);
                std::vector<Q8_1Block> p1(kBpr), r1(kBpr);
                for (int r = 0; r < M; ++r)
                {
                    cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                        packed, x.data() + static_cast<size_t>(r * kK),
                        ref.data() + static_cast<size_t>(r * kN),
                        DeviceRowRange::fullyActive(1), p1, r1);
                }
            }

            llaminar::v2::ThreadCountGuard team(4);
            std::vector<float> got(static_cast<size_t>(M * kN), -88.0f);
            std::vector<Q8_1Block> pm(static_cast<size_t>(M * kBpr)), rm(static_cast<size_t>(M * kBpr));
            const llaminar::v2::OpenMPTeamForkScope scope;
            cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                packed, x.data(), got.data(), DeviceRowRange::fullyActive(M), pm, rm);
            EXPECT_LE(scope.forks(), 1u)
                << "TwoTermQ8 must execute in <= 1 OpenMP fork for " << fmt.label << " M=" << M;
            EXPECT_EQ(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)), 0)
                << "TwoTermQ8 0-ULP mismatch for " << fmt.label << " M=" << M;
        }
    }
}

/**
 * @test Single-rank fused CPU MoERoutingStage (FP16 & BF16 gate weights, M=16) matches
 *       CPUMoEKernel::routeWithTensors 0-ULP bit-exact and runs in <= 1 OpenMP fork both
 *       standalone and coalesced with RMSNormStage inside DeviceGraphExecutor::execute.
 */
TEST(RetainedCPUMegakernelReplay, SingleRankFusedMoERoutingZeroUlpAndSingleForkReplay)
{
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);

    constexpr int kM = 16;
    constexpr int kD = 256;
    constexpr int kExperts = 16;
    constexpr int kTopK = 4;

    const auto x_vals = makeDeterministicFloats(static_cast<size_t>(kM * kD), 1501);
    const auto g_vals = makeDeterministicFloats(static_cast<size_t>(kExperts * kD), 1502);
    const auto gamma_vals = makeDeterministicFloats(kD, 1503);

    FP32Tensor hidden{{kM, kD}};
    std::copy_n(x_vals.data(), hidden.numel(), hidden.mutable_data());
    FP32Tensor gamma{{kD}};
    for (int i = 0; i < kD; ++i)
        gamma.mutable_data()[i] = 1.0f + 0.05f * gamma_vals[static_cast<size_t>(i)];

    FP16Tensor gate_fp16{{kExperts, kD}};
    BF16Tensor gate_bf16{{kExperts, kD}};
    for (size_t i = 0; i < g_vals.size(); ++i)
    {
        static_cast<uint16_t *>(gate_fp16.raw_mutable_data())[i] = fp32_to_fp16(g_vals[i]);
        static_cast<uint16_t *>(gate_bf16.raw_mutable_data())[i] = floatToBF16(g_vals[i]);
    }

    const std::array<TensorBase *, 2> gates = {&gate_fp16, &gate_bf16};
    for (TensorBase *gate : gates)
    {
        for (const bool norm_topk : {true, false})
        {
            SCOPED_TRACE(::testing::Message()
                         << "gate=" << (gate == &gate_fp16 ? "FP16" : "BF16")
                         << " norm_topk=" << norm_topk);

            FP32Tensor ref_idx{{static_cast<size_t>(kM * kTopK)}};
            FP32Tensor ref_wt{{static_cast<size_t>(kM * kTopK)}};
            const size_t q8_blocks = static_cast<size_t>(kM) * static_cast<size_t>(kD / Q8_1Block::BLOCK_SIZE);
            CPUMoEKernel oracle;
            oracle.bindRouterQ8HiddenStorage(AlignedVector<Q8_1Block>(q8_blocks));
            {
                llaminar::v2::ThreadCountGuard single(1);
                MoERoutingResult oracle_res;
                ASSERT_TRUE(oracle.routeWithTensors(
                    &hidden, gate, kM, kD, kExperts, kTopK, norm_topk,
                    &ref_idx, &ref_wt, oracle_res));
            }
            const Q8_1Block *ref_q8 = oracle.publishedRouterQ8Hidden(hidden.data(), kM, kD);
            ASSERT_NE(ref_q8, nullptr);

            FP32Tensor got_idx{{static_cast<size_t>(kM * kTopK)}};
            FP32Tensor got_wt{{static_cast<size_t>(kM * kTopK)}};
            std::fill_n(got_idx.mutable_data(), got_idx.numel(), -1.0f);
            std::fill_n(got_wt.mutable_data(), got_wt.numel(), -1.0f);

            MPIContext mpi{0, 1, MPI_COMM_WORLD};
            auto owner = std::make_shared<MoERoutedPipelineKernelOwner>();
            MoERoutingStage::Params rp;
            rp.device_id = DeviceId::cpu();
            rp.mpi_ctx = &mpi;
            rp.input = &hidden;
            rp.seq_len = kM;
            rp.d_model = kD;
            rp.gate_weights = gate;
            rp.num_experts = kExperts;
            rp.top_k = kTopK;
            rp.norm_topk_prob = norm_topk;
            rp.layer_idx = 0;
            rp.routed_pipeline_kernel_owner = owner;
            rp.output_indices = &got_idx;
            rp.output_weights = &got_wt;
            MoERoutingStage stage(rp);
            EXPECT_EQ(stage.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);

            CPUProjectionTestWorkspace ws(stage.getWorkspaceRequirements(kM, kD, 0));
            stage.bindWorkspace(ws.get());

            {
                llaminar::v2::ThreadCountGuard team(4);
                CPUDeviceContext ctx(DeviceId::cpu(), 4);
                stage.prepareForRetainedTeam(&ctx);
                const llaminar::v2::OpenMPTeamForkScope scope;
                ASSERT_TRUE(stage.execute(&ctx));
                EXPECT_LE(scope.forks(), 1u)
                    << "Single-rank MoERoutingStage must execute in <= 1 OpenMP fork";
            }

            EXPECT_EQ(std::memcmp(got_idx.data(), ref_idx.data(), ref_idx.size_bytes()), 0);
            EXPECT_EQ(std::memcmp(got_wt.data(), ref_wt.data(), ref_wt.size_bytes()), 0);
            auto *stage_kernel = dynamic_cast<CPUMoEKernel *>(owner->kernel.get());
            ASSERT_NE(stage_kernel, nullptr);
            const Q8_1Block *got_q8 = stage_kernel->publishedRouterQ8Hidden(hidden.data(), kM, kD);
            ASSERT_NE(got_q8, nullptr);
            EXPECT_EQ(std::memcmp(got_q8, ref_q8, q8_blocks * sizeof(Q8_1Block)), 0);
        }
    }

    // Coalesced RMSNormStage + MoERoutingStage retained wave via DeviceGraphExecutor::execute.
    FP32Tensor normed{{kM, kD}};
    FP32Tensor wave_idx{{static_cast<size_t>(kM * kTopK)}}, wave_wt{{static_cast<size_t>(kM * kTopK)}};
    MPIContext mpi{0, 1, MPI_COMM_WORLD};
    ComputeGraph graph;
    RMSNormStage::Params np;
    np.device_id = DeviceId::cpu();
    np.mpi_ctx = &mpi;
    np.input = &hidden;
    np.output = &normed;
    np.gamma = &gamma;
    np.seq_len = kM;
    graph.addNode("r_norm", std::make_unique<RMSNormStage>(np), DeviceId::cpu());

    MoERoutingStage::Params rp;
    rp.device_id = DeviceId::cpu();
    rp.mpi_ctx = &mpi;
    rp.input = &normed;
    rp.seq_len = kM;
    rp.d_model = kD;
    rp.gate_weights = &gate_bf16;
    rp.num_experts = kExperts;
    rp.top_k = kTopK;
    rp.norm_topk_prob = true;
    rp.layer_idx = 0;
    rp.output_indices = &wave_idx;
    rp.output_weights = &wave_wt;
    graph.addNode("r_route", std::make_unique<MoERoutingStage>(rp), DeviceId::cpu());
    graph.addDependency("r_route", "r_norm");
    graph.buildFastSchedule();

    WorkspaceRequirements wave_reqs;
    for (auto *s : graph.getExecutionStages())
        if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(s))
            wave_reqs.merge(wc->getWorkspaceRequirements(kM, kD, 0));
    CPUProjectionTestWorkspace wave_ws(wave_reqs);
    for (auto *s : graph.getExecutionStages())
        if (auto *wc = dynamic_cast<IWorkspaceConsumer *>(s))
            wc->bindWorkspace(wave_ws.get());

    struct ScopedDisableBufferValidation
    {
        bool prev_buffers;
        bool prev_inputs;
        ScopedDisableBufferValidation()
            : prev_buffers(mutableDebugEnv().validation.validate_buffers),
              prev_inputs(mutableDebugEnv().validation.validate_inputs)
        {
            mutableDebugEnv().validation.validate_buffers = false;
            mutableDebugEnv().validation.validate_inputs = false;
        }
        ~ScopedDisableBufferValidation()
        {
            mutableDebugEnv().validation.validate_buffers = prev_buffers;
            mutableDebugEnv().validation.validate_inputs = prev_inputs;
        }
    } disable_validation;

    GraphExecutorConfig cfg;
    cfg.enable_profiling = false;
    cfg.enable_validation = false;
    {
        llaminar::v2::ThreadCountGuard team(4);
        CPUDeviceContext ctx(DeviceId::cpu(), 4);
        DeviceGraphExecutor exec(cfg);
        const llaminar::v2::OpenMPTeamForkScope scope;
        ASSERT_TRUE(exec.execute(graph, &ctx));
        if (!PerfStatsCollector::cpuStageTimingEnabled())
            EXPECT_EQ(scope.forks(), 1u);
    }
}

TEST(RetainedCPUMegakernelReplay, FloatingPointOneDNNRetainedTeamDeterminismAndBarrierContract)
{
    // Regression: calling FloatingPointGemmKernel oneDNN paths (e.g. M=176 > 64 FP32 w_a/w_b
    // or MoE router projections) or SwiGLU scratch materialization inside a retained OpenMP team
    // must be 100% deterministic, race-free, fork-free inside the wave, and synchronized on a
    // full team barrier before any downstream consumer reads the output buffer.
    constexpr int kM = 176;
    constexpr int kK = 256;
    constexpr int kNAlpha = 32;
    constexpr int kNRouter = 96;

    const auto x_vals = makeDeterministicFloats(static_cast<size_t>(kM * kK), 1701);
    const auto wa_vals = makeDeterministicFloats(static_cast<size_t>(kNAlpha * kK), 1702);
    const auto wb_vals = makeDeterministicFloats(static_cast<size_t>(kNAlpha * kK), 1703);
    const auto wr_vals = makeDeterministicFloats(static_cast<size_t>(kNRouter * kK), 1704);
    const auto ba_vals = makeDeterministicFloats(kNAlpha, 1705);
    const auto sw_up_vals = makeDeterministicFloats(static_cast<size_t>(kM * kK), 1706);

    auto x = makeFP32Tensor(kM, kK, x_vals);
    auto sw_up = makeFP32Tensor(kM, kK, sw_up_vals);
    auto wa = makeFP32Tensor(kNAlpha, kK, wa_vals);
    auto wb = makeFP32Tensor(kNAlpha, kK, wb_vals);
    auto wr = makeFP32Tensor(kNRouter, kK, wr_vals);
    auto ba = makeFP32Tensor(1, kNAlpha, ba_vals);

    gemm::FloatingPointGemmKernel k_a(wa.get());
    gemm::FloatingPointGemmKernel k_b(wb.get());
    gemm::FloatingPointGemmKernel k_r(wr.get());

    // Reference outputs computed standalone on 1 thread.
    FP32Tensor ref_a{{kM, kNAlpha}}, ref_b{{kM, kNAlpha}}, ref_r{{kM, kNRouter}}, ref_sw{{kM, kNAlpha}};
    FP32Tensor ref_sw1{{1, kNAlpha}};
    FP32Tensor x1{{1, kK}}, up1{{1, kK}};
    std::copy_n(x->data(), kK, x1.mutable_data());
    std::copy_n(sw_up->data(), kK, up1.mutable_data());

    CPUProjectionTestWorkspace ws(kM, kK);

    {
        llaminar::v2::ThreadCountGuard single(1);
        std::vector<ITensorGemm::TensorProjectionDesc> fused = {
            ITensorGemm::TensorProjectionDesc{&k_a, &ref_a, kNAlpha, ba.get(), "alpha"},
            ITensorGemm::TensorProjectionDesc{&k_b, &ref_b, kNAlpha, nullptr, "beta"},
        };
        ASSERT_TRUE(k_a.multiply_fused_tensor(x.get(), fused, kM, kK, nullptr, ws.get()));
        ASSERT_TRUE(k_r.multiply_tensor(x.get(), &ref_r, kM, kNRouter, kK, true, 1.0f, 0.0f, nullptr, nullptr, -1, ws.get()));
        ASSERT_TRUE(k_a.multiply_tensor_with_fused_swiglu(x.get(), sw_up.get(), &ref_sw, kM, kNAlpha, kK, 1.0f, 0.0f, ws.get()));
        ASSERT_TRUE(k_a.multiply_tensor_with_fused_swiglu(&x1, &up1, &ref_sw1, 1, kNAlpha, kK, 1.0f, 0.0f, ws.get()));
    }

    // Run 8 repeated iterations inside a 4-thread retained team, immediately consuming outputs
    // in the same parallel region (with NO external barrier between producer and consumer).
    FP32Tensor first_a{{kM, kNAlpha}}, first_b{{kM, kNAlpha}}, first_r{{kM, kNRouter}};
    FP32Tensor first_sw{{kM, kNAlpha}}, first_sw1{{1, kNAlpha}};
    for (int iter = 0; iter < 8; ++iter)
    {
        FP32Tensor out_a{{kM, kNAlpha}}, out_b{{kM, kNAlpha}}, out_r{{kM, kNRouter}};
        FP32Tensor out_sw{{kM, kNAlpha}}, out_sw1{{1, kNAlpha}};
        std::fill_n(out_a.mutable_data(), out_a.numel(), -999.0f);
        std::fill_n(out_b.mutable_data(), out_b.numel(), -999.0f);
        std::fill_n(out_r.mutable_data(), out_r.numel(), -999.0f);
        std::fill_n(out_sw.mutable_data(), out_sw.numel(), -999.0f);
        std::fill_n(out_sw1.mutable_data(), out_sw1.numel(), -999.0f);

        // Consumer array populated immediately after each GEMM on cross-thread rows to expose
        // any missing barrier inside FloatingPointGemmKernel.
        std::vector<float> cross_a(static_cast<size_t>(kM * kNAlpha), 0.0f);
        std::vector<float> cross_r(static_cast<size_t>(kM * kNRouter), 0.0f);
        std::atomic<bool> all_ok{true};

        llaminar::v2::ThreadCountGuard team(4);
        const llaminar::v2::OpenMPTeamForkScope scope;
        auto wave_body = [&]()
        {
            std::vector<ITensorGemm::TensorProjectionDesc> fused = {
                ITensorGemm::TensorProjectionDesc{&k_a, &out_a, kNAlpha, ba.get(), "alpha"},
                ITensorGemm::TensorProjectionDesc{&k_b, &out_b, kNAlpha, nullptr, "beta"},
            };
            if (!k_a.multiply_fused_tensor(x.get(), fused, kM, kK, nullptr, ws.get()))
                all_ok.store(false, std::memory_order_relaxed);
            // Reverse-row consumer immediately reads rows written by other threads.
#pragma omp for schedule(static)
            for (int r = 0; r < kM; ++r)
            {
                const int src_r = kM - 1 - r;
                std::copy_n(out_a.data() + static_cast<size_t>(src_r) * kNAlpha,
                            kNAlpha,
                            cross_a.data() + static_cast<size_t>(src_r) * kNAlpha);
            }

            if (!k_r.multiply_tensor(x.get(), &out_r, kM, kNRouter, kK, true, 1.0f, 0.0f, nullptr, nullptr, -1, ws.get()))
                all_ok.store(false, std::memory_order_relaxed);
#pragma omp for schedule(static)
            for (int r = 0; r < kM; ++r)
            {
                const int src_r = kM - 1 - r;
                std::copy_n(out_r.data() + static_cast<size_t>(src_r) * kNRouter,
                            kNRouter,
                            cross_r.data() + static_cast<size_t>(src_r) * kNRouter);
            }

            if (!k_a.multiply_tensor_with_fused_swiglu(x.get(), sw_up.get(), &out_sw, kM, kNAlpha, kK, 1.0f, 0.0f, ws.get()))
                all_ok.store(false, std::memory_order_relaxed);
            if (!k_a.multiply_tensor_with_fused_swiglu(&x1, &up1, &out_sw1, 1, kNAlpha, kK, 1.0f, 0.0f, ws.get()))
                all_ok.store(false, std::memory_order_relaxed);
        };
        OMP_LAYER_PARALLEL(wave_body(););

        ASSERT_TRUE(all_ok.load());
        EXPECT_EQ(scope.forks(), 1u) << "Retained oneDNN + SwiGLU wave must execute in 1 OpenMP fork";
        EXPECT_EQ(std::memcmp(cross_a.data(), out_a.data(), out_a.size_bytes()), 0)
            << "Downstream consumer observed incomplete multiply_fused_tensor output at iter=" << iter;
        EXPECT_EQ(std::memcmp(cross_r.data(), out_r.data(), out_r.size_bytes()), 0)
            << "Downstream consumer observed incomplete multiply_tensor output at iter=" << iter;

        if (iter == 0)
        {
            std::copy_n(out_a.data(), out_a.numel(), first_a.mutable_data());
            std::copy_n(out_b.data(), out_b.numel(), first_b.mutable_data());
            std::copy_n(out_r.data(), out_r.numel(), first_r.mutable_data());
            std::copy_n(out_sw.data(), out_sw.numel(), first_sw.mutable_data());
            std::copy_n(out_sw1.data(), out_sw1.numel(), first_sw1.mutable_data());
        }
        else
        {
            EXPECT_EQ(std::memcmp(out_a.data(), first_a.data(), first_a.size_bytes()), 0) << "iter=" << iter;
            EXPECT_EQ(std::memcmp(out_b.data(), first_b.data(), first_b.size_bytes()), 0) << "iter=" << iter;
            EXPECT_EQ(std::memcmp(out_r.data(), first_r.data(), first_r.size_bytes()), 0) << "iter=" << iter;
            EXPECT_EQ(std::memcmp(out_sw.data(), first_sw.data(), first_sw.size_bytes()), 0) << "iter=" << iter;
            EXPECT_EQ(std::memcmp(out_sw1.data(), first_sw1.data(), first_sw1.size_bytes()), 0) << "iter=" << iter;
        }

        for (size_t i = 0; i < out_a.numel(); ++i)
            ASSERT_NEAR(out_a.data()[i], ref_a.data()[i], 1e-4f) << "alpha idx=" << i;
        for (size_t i = 0; i < out_b.numel(); ++i)
            ASSERT_NEAR(out_b.data()[i], ref_b.data()[i], 1e-4f) << "beta idx=" << i;
        for (size_t i = 0; i < out_r.numel(); ++i)
            ASSERT_NEAR(out_r.data()[i], ref_r.data()[i], 1e-4f) << "router idx=" << i;
        for (size_t i = 0; i < out_sw.numel(); ++i)
            ASSERT_NEAR(out_sw.data()[i], ref_sw.data()[i], 1e-4f) << "swiglu idx=" << i;
        EXPECT_EQ(std::memcmp(out_sw1.data(), ref_sw1.data(), ref_sw1.size_bytes()), 0);
    }

    // Small-M (M=2 < nt=4) serialized oneDNN fallback + strided matmul inside retained team.
    constexpr int kSmallM = 2;
    FP32Tensor x2{{kSmallM, kK}}, ref_r2{{kSmallM, kNRouter}}, out_r2{{kSmallM, kNRouter}};
    std::copy_n(x->data(), static_cast<size_t>(kSmallM * kK), x2.mutable_data());
    {
        llaminar::v2::ThreadCountGuard single(1);
        ASSERT_TRUE(k_r.multiply_tensor(&x2, &ref_r2, kSmallM, kNRouter, kK, true));
    }
    {
        llaminar::v2::ThreadCountGuard team(4);
        std::atomic<bool> ok2{true};
        const llaminar::v2::OpenMPTeamForkScope scope;
        auto small_body = [&]()
        {
            if (!k_r.multiply_tensor(&x2, &out_r2, kSmallM, kNRouter, kK, true))
                ok2.store(false, std::memory_order_relaxed);
        };
        OMP_LAYER_PARALLEL(small_body(););
        ASSERT_TRUE(ok2.load());
        EXPECT_EQ(scope.forks(), 1u);
        EXPECT_EQ(std::memcmp(out_r2.data(), ref_r2.data(), ref_r2.size_bytes()), 0);
    }
}

} // namespace llaminar2::test
