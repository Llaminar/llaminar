/**
 * @file RetainedCPUPrefillSPHCStage.cpp
 * @brief Sequence-Parallel HyperConnections stage and cold lowering for multi-rank CPU prefill.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUPrefillSPHCStage.h"

#include "collective/ITPContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/IWorkspaceConsumerStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUQ8ResidualCorrection.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "loaders/PreparedWeightStore.h"
#include "models/qwen4exp/Qwen4ExpBufferId.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "tensors/Tensors.h"
#include "tensors/TensorKernels.h"
#include "utils/CPUFeatures.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace llaminar2
{
    namespace
    {
        using cpu::native_quantised::CPUNativeQuantisedGemmKernel;

        Qwen4ExpSequenceParallelHCMode parseCPUSPHCMode()
        {
            return qfnSequenceParallelHCMode();
        }

        bool effectiveTransposeBForFloatingWeight(const TensorBase *weight, int n, int k, bool requested) noexcept
        {
            if (requested || !weight)
                return requested;
            const TensorType t = weight->native_type();
            if (t != TensorType::FP32 && t != TensorType::FP16 && t != TensorType::BF16)
                return requested;
            const auto &shape = weight->shape();
            if (shape.size() >= 2 && shape[0] == static_cast<size_t>(n) && shape[1] == static_cast<size_t>(k))
                return true;
            return requested;
        }

        bool stageTouchesBuffer(const IComputeStage *stage, BufferId id)
        {
            if (!stage)
                return false;
            const auto c = stage->bufferContract();
            const auto has = [&](const auto &vec) {
                return std::any_of(vec.begin(), vec.end(),
                                   [id](const auto &b) { return b.id == id; });
            };
            return has(c.inputs) || has(c.outputs) || has(c.inouts);
        }

        bool stageTouchesHCBuffers(const IComputeStage *stage)
        {
            return stageTouchesBuffer(stage, BufferId::HIDDEN_STATE) ||
                   stageTouchesBuffer(stage, qwen4exp::QFN_HC_WRITE_LOGITS);
        }

        struct CPUPrefillHCSiteDesc
        {
            std::string ar_name;
            TensorBase *ar_tensor = nullptr;
            std::string write_name;
            std::string norm_name;
            std::string down_name;
            std::string inject_name;
            std::string act_name;
            std::string up_name;
            std::string read_name;
            std::size_t read_order_idx = 0;

            bool fused_write_norm = false;
            std::optional<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm> write_norm_op;
            std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> write_op;
            std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_op;
            GEMMStage::Params down_params{};
            std::optional<GEMMStage::Params> inject_params;
            std::optional<Qwen4ExpPrimitiveStage::ResidualDown> act_op;
            GEMMStage::Params up_params{};
            std::optional<Qwen4ExpPrimitiveStage::ResidualRead> read_op;

            bool read_global_write_logits = false;
            bool broadcast_last_row_at_exit = false;
            bool allgather_trunk_at_exit = false;
            bool norm_out_private = false;
        };

        struct ContractedCPUSPHCMetadata
        {
            StageBufferContract contract;
            StageBufferRequirements buffer_reqs;
            WorkspaceRequirements workspace_reqs;
            size_t estimated_flops = 0;
            size_t estimated_mem_bytes = 0;

            void absorb(const ComputeGraph &graph, const std::vector<std::string> &member_names)
            {
                std::unordered_set<BufferId> produced;
                std::unordered_set<BufferId> seen_in;
                std::unordered_set<BufferId> seen_out;
                std::unordered_set<BufferId> seen_inout;
                std::unordered_set<const ITensor *> seen_weights;
                for (const auto &name : member_names)
                {
                    const auto *node = graph.getNode(name);
                    if (!node || !node->stage)
                        continue;
                    const auto *st = node->stage.get();
                    estimated_flops += st->estimatedFlops();
                    estimated_mem_bytes += st->estimatedMemoryBytes();
                    const auto c = st->bufferContract();
                    for (const auto &in : c.inputs)
                    {
                        if (!produced.count(in.id) && seen_in.insert(in.id).second)
                            contract.addInput(in.id);
                    }
                    for (const auto &io : c.inouts)
                    {
                        if (seen_inout.insert(io.id).second)
                            contract.addPreallocatedInOut(io.id);
                        produced.insert(io.id);
                    }
                    for (const auto &out : c.outputs)
                    {
                        if (seen_out.insert(out.id).second)
                            contract.addOutput(out.id);
                        produced.insert(out.id);
                    }
                    for (auto *w : c.weight_tensors)
                    {
                        if (seen_weights.insert(w).second)
                            contract.addWeight(w);
                    }
                    for (const auto &pw : c.prepared_weights)
                    {
                        if (seen_weights.insert(pw.source_tensor).second)
                            contract.addPreparedWeight(pw.source_tensor, pw.store, pw.ref);
                    }
                    if (const auto *ws = dynamic_cast<const IWorkspaceConsumerStage *>(st))
                    {
                        const auto req = ws->getWorkspaceRequirements(0, 0, 0);
                        for (const auto &buf : req.buffers)
                        {
                            auto it = std::find_if(
                                workspace_reqs.buffers.begin(), workspace_reqs.buffers.end(),
                                [&](const WorkspaceDescriptor &d) { return d.name == buf.name; });
                            if (it == workspace_reqs.buffers.end())
                                workspace_reqs.buffers.push_back(buf);
                            else
                            {
                                it->size_bytes = std::max(it->size_bytes, buf.size_bytes);
                                it->alignment = std::max(it->alignment, buf.alignment);
                            }
                        }
                    }
                }
            }
        };

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        static constexpr int kSPHCQ8DownTileBlocks = 4;
        static constexpr int kSPHCQ8UpTileBlocks = 8;
        static constexpr int kSPHCStripMaxRows = 36;
        static constexpr int kSPHCUpRunBufRows = 256;

        [[gnu::always_inline]] static inline void unpackQ8ChunkBlocksAVX512(
            const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int kb_start,
            int kb_end,
            uint8_t *__restrict u8_dst,
            float *__restrict sc_dst) noexcept
        {
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const __m512i sign_bit = _mm512_set1_epi8(-128);
            const int nb = kb_end - kb_start;
            for (int t = 0; t < nb; ++t)
            {
                const uint8_t *const unit =
                    base + (chunk_origin + static_cast<size_t>(kb_start + t)) * block_stride;
                uint8_t *const wd = u8_dst + static_cast<size_t>(t) * 2048u;
                for (int off = 0; off < 2048; off += 256)
                {
                    _mm512_store_si512(wd + off + 0, _mm512_xor_si512(_mm512_load_si512(unit + off + 0), sign_bit));
                    _mm512_store_si512(wd + off + 64, _mm512_xor_si512(_mm512_load_si512(unit + off + 64), sign_bit));
                    _mm512_store_si512(wd + off + 128, _mm512_xor_si512(_mm512_load_si512(unit + off + 128), sign_bit));
                    _mm512_store_si512(wd + off + 192, _mm512_xor_si512(_mm512_load_si512(unit + off + 192), sign_bit));
                }
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride);
                float *const sd = sc_dst + static_cast<size_t>(t) * 64u;
                _mm512_store_ps(sd + 0, cpu::native_quantised::loadScales512(packed, sc_ptr + 0));
                _mm512_store_ps(sd + 16, cpu::native_quantised::loadScales512(packed, sc_ptr + 16));
                _mm512_store_ps(sd + 32, cpu::native_quantised::loadScales512(packed, sc_ptr + 32));
                _mm512_store_ps(sd + 48, cpu::native_quantised::loadScales512(packed, sc_ptr + 48));
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        [[gnu::always_inline]] static inline void accumStrip4zU8TileAVX512(
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            int kb0,
            int nb,
            const uint8_t *__restrict u8_w,
            const float *__restrict f32_sc,
            bool zero_init,
            float (*__restrict tile)[64]) noexcept
        {
            using namespace cpu::native_quantised;
            int rr = 0;
            for (; rr + 3 <= strip_rows; rr += 3)
            {
                if (rr + 5 < strip_rows)
                {
                    const char *p3 = reinterpret_cast<const char *>(row_ptrs[rr + 3] + kb0);
                    const char *p4 = reinterpret_cast<const char *>(row_ptrs[rr + 4] + kb0);
                    const char *p5 = reinterpret_cast<const char *>(row_ptrs[rr + 5] + kb0);
                    _mm_prefetch(p3 + 0, _MM_HINT_T0); _mm_prefetch(p3 + 64, _MM_HINT_T0); _mm_prefetch(p3 + 128, _MM_HINT_T0);
                    _mm_prefetch(p4 + 0, _MM_HINT_T0); _mm_prefetch(p4 + 64, _MM_HINT_T0); _mm_prefetch(p4 + 128, _MM_HINT_T0);
                    _mm_prefetch(p5 + 0, _MM_HINT_T0); _mm_prefetch(p5 + 64, _MM_HINT_T0); _mm_prefetch(p5 + 128, _MM_HINT_T0);
                }
                const Q8_1Block *const r0 = row_ptrs[rr + 0] + kb0;
                const Q8_1Block *const r1 = row_ptrs[rr + 1] + kb0;
                const Q8_1Block *const r2 = row_ptrs[rr + 2] + kb0;
                __m512 fp00 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 0);
                __m512 fp01 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 16);
                __m512 fp02 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 32);
                __m512 fp03 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 48);
                __m512 fp10 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 0);
                __m512 fp11 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 16);
                __m512 fp12 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 32);
                __m512 fp13 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 48);
                __m512 fp20 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 0);
                __m512 fp21 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 16);
                __m512 fp22 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 32);
                __m512 fp23 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 48);
                for (int t = 0; t < nb; ++t)
                {
                    const Q8_1Block &a0 = r0[t], &a1 = r1[t], &a2 = r2[t];
                    const uint8_t *const unit = u8_w + static_cast<size_t>(t) * 2048u;
                    __m512i i00 = _mm512_set1_epi32(-static_cast<int32_t>(a0.sum_qs) * 128);
                    __m512i i01 = i00, i02 = i00, i03 = i00;
                    __m512i i10 = _mm512_set1_epi32(-static_cast<int32_t>(a1.sum_qs) * 128);
                    __m512i i11 = i10, i12 = i10, i13 = i10;
                    __m512i i20 = _mm512_set1_epi32(-static_cast<int32_t>(a2.sum_qs) * 128);
                    __m512i i21 = i20, i22 = i20, i23 = i20;
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0, w1, w2;
                        std::memcpy(&w0, a0.qs + g * 4, 4);
                        std::memcpy(&w1, a1.qs + g * 4, 4);
                        std::memcpy(&w2, a2.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0);
                        const __m512i a1_bc = _mm512_set1_epi32(w1);
                        const __m512i a2_bc = _mm512_set1_epi32(w2);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                        __m512i b = _mm512_load_si512(gp + 0);
                        i00 = _mm512_dpbusd_epi32(i00, b, a0_bc);
                        i10 = _mm512_dpbusd_epi32(i10, b, a1_bc);
                        i20 = _mm512_dpbusd_epi32(i20, b, a2_bc);
                        b = _mm512_load_si512(gp + 64);
                        i01 = _mm512_dpbusd_epi32(i01, b, a0_bc);
                        i11 = _mm512_dpbusd_epi32(i11, b, a1_bc);
                        i21 = _mm512_dpbusd_epi32(i21, b, a2_bc);
                        b = _mm512_load_si512(gp + 128);
                        i02 = _mm512_dpbusd_epi32(i02, b, a0_bc);
                        i12 = _mm512_dpbusd_epi32(i12, b, a1_bc);
                        i22 = _mm512_dpbusd_epi32(i22, b, a2_bc);
                        b = _mm512_load_si512(gp + 192);
                        i03 = _mm512_dpbusd_epi32(i03, b, a0_bc);
                        i13 = _mm512_dpbusd_epi32(i13, b, a1_bc);
                        i23 = _mm512_dpbusd_epi32(i23, b, a2_bc);
                    }
                    const float *const sc = f32_sc + static_cast<size_t>(t) * 64u;
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                    const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d);
                    const __m512 s0 = _mm512_load_ps(sc + 0);
                    fp00 = accumulateSingleScaleBlockAVX512(fp00, i00, s0, d0, Policy);
                    fp10 = accumulateSingleScaleBlockAVX512(fp10, i10, s0, d1, Policy);
                    fp20 = accumulateSingleScaleBlockAVX512(fp20, i20, s0, d2, Policy);
                    const __m512 s1 = _mm512_load_ps(sc + 16);
                    fp01 = accumulateSingleScaleBlockAVX512(fp01, i01, s1, d0, Policy);
                    fp11 = accumulateSingleScaleBlockAVX512(fp11, i11, s1, d1, Policy);
                    fp21 = accumulateSingleScaleBlockAVX512(fp21, i21, s1, d2, Policy);
                    const __m512 s2 = _mm512_load_ps(sc + 32);
                    fp02 = accumulateSingleScaleBlockAVX512(fp02, i02, s2, d0, Policy);
                    fp12 = accumulateSingleScaleBlockAVX512(fp12, i12, s2, d1, Policy);
                    fp22 = accumulateSingleScaleBlockAVX512(fp22, i22, s2, d2, Policy);
                    const __m512 s3 = _mm512_load_ps(sc + 48);
                    fp03 = accumulateSingleScaleBlockAVX512(fp03, i03, s3, d0, Policy);
                    fp13 = accumulateSingleScaleBlockAVX512(fp13, i13, s3, d1, Policy);
                    fp23 = accumulateSingleScaleBlockAVX512(fp23, i23, s3, d2, Policy);
                }
                _mm512_store_ps(tile[rr + 0] + 0, fp00); _mm512_store_ps(tile[rr + 0] + 16, fp01);
                _mm512_store_ps(tile[rr + 0] + 32, fp02); _mm512_store_ps(tile[rr + 0] + 48, fp03);
                _mm512_store_ps(tile[rr + 1] + 0, fp10); _mm512_store_ps(tile[rr + 1] + 16, fp11);
                _mm512_store_ps(tile[rr + 1] + 32, fp12); _mm512_store_ps(tile[rr + 1] + 48, fp13);
                _mm512_store_ps(tile[rr + 2] + 0, fp20); _mm512_store_ps(tile[rr + 2] + 16, fp21);
                _mm512_store_ps(tile[rr + 2] + 32, fp22); _mm512_store_ps(tile[rr + 2] + 48, fp23);
            }
            if (rr + 2 <= strip_rows)
            {
                const Q8_1Block *const r0 = row_ptrs[rr + 0] + kb0;
                const Q8_1Block *const r1 = row_ptrs[rr + 1] + kb0;
                __m512 fp00 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 0);
                __m512 fp01 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 16);
                __m512 fp02 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 32);
                __m512 fp03 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 48);
                __m512 fp10 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 0);
                __m512 fp11 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 16);
                __m512 fp12 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 32);
                __m512 fp13 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 48);
                for (int t = 0; t < nb; ++t)
                {
                    const Q8_1Block &a0 = r0[t], &a1 = r1[t];
                    const uint8_t *const unit = u8_w + static_cast<size_t>(t) * 2048u;
                    __m512i i00 = _mm512_set1_epi32(-static_cast<int32_t>(a0.sum_qs) * 128);
                    __m512i i01 = i00, i02 = i00, i03 = i00;
                    __m512i i10 = _mm512_set1_epi32(-static_cast<int32_t>(a1.sum_qs) * 128);
                    __m512i i11 = i10, i12 = i10, i13 = i10;
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0, w1;
                        std::memcpy(&w0, a0.qs + g * 4, 4);
                        std::memcpy(&w1, a1.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0);
                        const __m512i a1_bc = _mm512_set1_epi32(w1);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                        __m512i b = _mm512_load_si512(gp + 0);
                        i00 = _mm512_dpbusd_epi32(i00, b, a0_bc); i10 = _mm512_dpbusd_epi32(i10, b, a1_bc);
                        b = _mm512_load_si512(gp + 64);
                        i01 = _mm512_dpbusd_epi32(i01, b, a0_bc); i11 = _mm512_dpbusd_epi32(i11, b, a1_bc);
                        b = _mm512_load_si512(gp + 128);
                        i02 = _mm512_dpbusd_epi32(i02, b, a0_bc); i12 = _mm512_dpbusd_epi32(i12, b, a1_bc);
                        b = _mm512_load_si512(gp + 192);
                        i03 = _mm512_dpbusd_epi32(i03, b, a0_bc); i13 = _mm512_dpbusd_epi32(i13, b, a1_bc);
                    }
                    const float *const sc = f32_sc + static_cast<size_t>(t) * 64u;
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                    const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    const __m512 s0 = _mm512_load_ps(sc + 0);
                    fp00 = accumulateSingleScaleBlockAVX512(fp00, i00, s0, d0, Policy);
                    fp10 = accumulateSingleScaleBlockAVX512(fp10, i10, s0, d1, Policy);
                    const __m512 s1 = _mm512_load_ps(sc + 16);
                    fp01 = accumulateSingleScaleBlockAVX512(fp01, i01, s1, d0, Policy);
                    fp11 = accumulateSingleScaleBlockAVX512(fp11, i11, s1, d1, Policy);
                    const __m512 s2 = _mm512_load_ps(sc + 32);
                    fp02 = accumulateSingleScaleBlockAVX512(fp02, i02, s2, d0, Policy);
                    fp12 = accumulateSingleScaleBlockAVX512(fp12, i12, s2, d1, Policy);
                    const __m512 s3 = _mm512_load_ps(sc + 48);
                    fp03 = accumulateSingleScaleBlockAVX512(fp03, i03, s3, d0, Policy);
                    fp13 = accumulateSingleScaleBlockAVX512(fp13, i13, s3, d1, Policy);
                }
                _mm512_store_ps(tile[rr + 0] + 0, fp00); _mm512_store_ps(tile[rr + 0] + 16, fp01);
                _mm512_store_ps(tile[rr + 0] + 32, fp02); _mm512_store_ps(tile[rr + 0] + 48, fp03);
                _mm512_store_ps(tile[rr + 1] + 0, fp10); _mm512_store_ps(tile[rr + 1] + 16, fp11);
                _mm512_store_ps(tile[rr + 1] + 32, fp12); _mm512_store_ps(tile[rr + 1] + 48, fp13);
                rr += 2;
            }
            if (rr < strip_rows)
            {
                const Q8_1Block *const r0 = row_ptrs[rr] + kb0;
                __m512 fp00 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 0);
                __m512 fp01 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 16);
                __m512 fp02 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 32);
                __m512 fp03 = zero_init ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 48);
                for (int t = 0; t < nb; ++t)
                {
                    const Q8_1Block &a0 = r0[t];
                    const uint8_t *const unit = u8_w + static_cast<size_t>(t) * 2048u;
                    __m512i i00 = _mm512_set1_epi32(-static_cast<int32_t>(a0.sum_qs) * 128);
                    __m512i i01 = i00, i02 = i00, i03 = i00;
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0;
                        std::memcpy(&w0, a0.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                        i00 = _mm512_dpbusd_epi32(i00, _mm512_load_si512(gp + 0), a0_bc);
                        i01 = _mm512_dpbusd_epi32(i01, _mm512_load_si512(gp + 64), a0_bc);
                        i02 = _mm512_dpbusd_epi32(i02, _mm512_load_si512(gp + 128), a0_bc);
                        i03 = _mm512_dpbusd_epi32(i03, _mm512_load_si512(gp + 192), a0_bc);
                    }
                    const float *const sc = f32_sc + static_cast<size_t>(t) * 64u;
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                    fp00 = accumulateSingleScaleBlockAVX512(fp00, i00, _mm512_load_ps(sc + 0), d0, Policy);
                    fp01 = accumulateSingleScaleBlockAVX512(fp01, i01, _mm512_load_ps(sc + 16), d0, Policy);
                    fp02 = accumulateSingleScaleBlockAVX512(fp02, i02, _mm512_load_ps(sc + 32), d0, Policy);
                    fp03 = accumulateSingleScaleBlockAVX512(fp03, i03, _mm512_load_ps(sc + 48), d0, Policy);
                }
                _mm512_store_ps(tile[rr] + 0, fp00); _mm512_store_ps(tile[rr] + 16, fp01);
                _mm512_store_ps(tile[rr] + 32, fp02); _mm512_store_ps(tile[rr] + 48, fp03);
            }
        }

        [[gnu::always_inline]] static inline float finiteFP16ScaleToFP32Fast(uint16_t bits) noexcept
        {
#if defined(__F16C__)
            return _cvtsh_ss(bits);
#else
            return cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(bits);
#endif
        }

        [[gnu::always_inline]] static inline void computeTwoTermSingle4zU8AVX512(
            const Q8_1Block *__restrict p0,
            const Q8_1Block *__restrict r0,
            int nb,
            const uint8_t *__restrict u8_w,
            const float *__restrict f32_sc,
            __m512 &g00, __m512 &g01, __m512 &g02, __m512 &g03) noexcept
        {
            __m512 fp00 = _mm512_setzero_ps(), fp01 = _mm512_setzero_ps();
            __m512 fp02 = _mm512_setzero_ps(), fp03 = _mm512_setzero_ps();
            __m512 fp10 = _mm512_setzero_ps(), fp11 = _mm512_setzero_ps();
            __m512 fp12 = _mm512_setzero_ps(), fp13 = _mm512_setzero_ps();
            for (int t = 0; t < nb; ++t)
            {
                const Q8_1Block &a0 = p0[t], &a1 = r0[t];
                const uint8_t *const unit = u8_w + static_cast<size_t>(t) * 2048u;
                __m512i i00 = _mm512_set1_epi32(-static_cast<int32_t>(a0.sum_qs) * 128);
                __m512i i01 = i00, i02 = i00, i03 = i00;
                __m512i i10 = _mm512_set1_epi32(-static_cast<int32_t>(a1.sum_qs) * 128);
                __m512i i11 = i10, i12 = i10, i13 = i10;
                for (int g = 0; g < 8; ++g)
                {
                    int32_t w0, w1;
                    std::memcpy(&w0, a0.qs + g * 4, 4);
                    std::memcpy(&w1, a1.qs + g * 4, 4);
                    const __m512i a0_bc = _mm512_set1_epi32(w0);
                    const __m512i a1_bc = _mm512_set1_epi32(w1);
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                    __m512i b = _mm512_load_si512(gp + 0);
                    i00 = _mm512_dpbusd_epi32(i00, b, a0_bc); i10 = _mm512_dpbusd_epi32(i10, b, a1_bc);
                    b = _mm512_load_si512(gp + 64);
                    i01 = _mm512_dpbusd_epi32(i01, b, a0_bc); i11 = _mm512_dpbusd_epi32(i11, b, a1_bc);
                    b = _mm512_load_si512(gp + 128);
                    i02 = _mm512_dpbusd_epi32(i02, b, a0_bc); i12 = _mm512_dpbusd_epi32(i12, b, a1_bc);
                    b = _mm512_load_si512(gp + 192);
                    i03 = _mm512_dpbusd_epi32(i03, b, a0_bc); i13 = _mm512_dpbusd_epi32(i13, b, a1_bc);
                }
                const float *const sc = f32_sc + static_cast<size_t>(t) * 64u;
                const __m512 d0 = _mm512_set1_ps(finiteFP16ScaleToFP32Fast(a0.d));
                const __m512 d1 = _mm512_set1_ps(finiteFP16ScaleToFP32Fast(a1.d));
                const __m512 s0 = _mm512_load_ps(sc + 0);
                const __m512 s1 = _mm512_load_ps(sc + 16);
                const __m512 s2 = _mm512_load_ps(sc + 32);
                const __m512 s3 = _mm512_load_ps(sc + 48);
                fp00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i00), _mm512_mul_ps(d0, s0), fp00);
                fp01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i01), _mm512_mul_ps(d0, s1), fp01);
                fp02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i02), _mm512_mul_ps(d0, s2), fp02);
                fp03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i03), _mm512_mul_ps(d0, s3), fp03);
                fp10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i10), _mm512_mul_ps(d1, s0), fp10);
                fp11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i11), _mm512_mul_ps(d1, s1), fp11);
                fp12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i12), _mm512_mul_ps(d1, s2), fp12);
                fp13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i13), _mm512_mul_ps(d1, s3), fp13);
            }
            g00 = _mm512_add_ps(fp00, fp10);
            g01 = _mm512_add_ps(fp01, fp11);
            g02 = _mm512_add_ps(fp02, fp12);
            g03 = _mm512_add_ps(fp03, fp13);
        }

        static inline int chooseBalancedStripCount(int chunks, int rc, int nt) noexcept
        {
            if (rc <= 0 || chunks <= 0)
                return 1;
            const int min_strips = std::max(1, (rc + kSPHCStripMaxRows - 1) / kSPHCStripMaxRows);
            const int max_strips = std::max(min_strips, std::min(rc, std::max(min_strips, (rc + 11) / 12)));
            int best_s = min_strips;
            double best_cost = 1e9;
            for (int s = min_strips; s <= max_strips; ++s)
            {
                const int total_tasks = chunks * s;
                const int max_per_thread = (total_tasks + nt - 1) / nt;
                const double avg = static_cast<double>(total_tasks) / static_cast<double>(nt);
                const double imb = static_cast<double>(max_per_thread) / std::max(avg, 1e-9);
                const double cost = imb + 0.008 * static_cast<double>(s - min_strips);
                if (cost < best_cost)
                {
                    best_cost = cost;
                    best_s = s;
                }
            }
            return best_s;
        }

        /**
         * @brief Zero-call, zero-vzeroupper AVX-512 GPU-aligned Q8_1 quantization of two 32-float blocks.
         *
         * Bit-identical to `cpu::gpu_aligned_expert_q8::quantizeTwoBlocks` (eliminating non-inlined
         * `quantizeBlock` calls, `fmaxf`/`fminf` PLT calls, `vzeroupper` stalls, and second source loads).
         */
        [[gnu::always_inline]] inline void quantizeGPUAlignedTwoBlocksAVX512(
            const float *__restrict__ src,
            Q8_1Block &first,
            Q8_1Block &second) noexcept
        {
            const __m512 v0 = _mm512_loadu_ps(src +  0);
            const __m512 v1 = _mm512_loadu_ps(src + 16);
            const __m512 v2 = _mm512_loadu_ps(src + 32);
            const __m512 v3 = _mm512_loadu_ps(src + 48);

            const float max0 = _mm512_reduce_max_ps(
                _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
            const float max1 = _mm512_reduce_max_ps(
                _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3)));

            uint32_t mb0 = 0, mb1 = 0;
            std::memcpy(&mb0, &max0, sizeof(mb0));
            std::memcpy(&mb1, &max1, sizeof(mb1));
            const float raw0 = ((mb0 & 0x7fffffffu) != 0u)
                ? (max0 * MoEProjectionNumericalContract::q8_scale_multiplier)
                : 1.0f;
            const float raw1 = ((mb1 & 0x7fffffffu) != 0u)
                ? (max1 * MoEProjectionNumericalContract::q8_scale_multiplier)
                : 1.0f;

            const __m128 raw_pair = _mm_set_ps(1.0f, 1.0f, raw1, raw0);
            const __m128 clamped_pair = _mm_min_ps(
                _mm_max_ps(raw_pair, _mm_set1_ps(0x1p-24f)),
                _mm_set1_ps(65504.0f));
            const uint32_t d_packed = static_cast<uint32_t>(_mm_cvtsi128_si32(
                _mm_cvtps_ph(clamped_pair, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const uint16_t d0 = static_cast<uint16_t>(d_packed & 0xffffu);
            const uint16_t d1 = static_cast<uint16_t>(d_packed >> 16u);

            const float inv0 = cpu::prepared_half_reciprocal::reciprocal(d0);
            const float inv1 = cpu::prepared_half_reciprocal::reciprocal(d1);

            const __m512 vmin = _mm512_set1_ps(-127.0f);
            const __m512 vmax = _mm512_set1_ps(127.0f);
            const __m512 vinv0 = _mm512_set1_ps(inv0);
            const __m512 vinv1 = _mm512_set1_ps(inv1);

            const __m512i q0 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v0, vinv0))),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m512i q1 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v1, vinv0))),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m512i q2 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v2, vinv1))),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m512i q3 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v3, vinv1))),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

            first.d = d0;
            _mm_storeu_si128(reinterpret_cast<__m128i *>(first.qs), _mm512_cvtepi32_epi8(q0));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(first.qs + 16), _mm512_cvtepi32_epi8(q1));
            first.sum_qs = static_cast<std::int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1)));

            second.d = d1;
            _mm_storeu_si128(reinterpret_cast<__m128i *>(second.qs), _mm512_cvtepi32_epi8(q2));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(second.qs + 16), _mm512_cvtepi32_epi8(q3));
            second.sum_qs = static_cast<std::int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q2, q3)));
        }
#endif

        class RetainedCPUPrefillSPHCStage final : public IComputeStage, public IWorkspaceConsumerStage
        {
        public:
            RetainedCPUPrefillSPHCStage(
                DeviceId device,
                ITPContext *tp_ctx,
                int rank,
                int participants,
                int total_rows,
                int hidden,
                CPUPrefillHCSiteDesc desc,
                ContractedCPUSPHCMetadata meta)
                : IComputeStage(device),
                  tp_ctx_(tp_ctx),
                  rank_(rank),
                  participants_(participants),
                  total_rows_(total_rows),
                  hidden_(hidden),
                  desc_(std::move(desc)),
                  meta_(std::move(meta))
            {
                qwen4exp_kernels_ = llaminar::v2::kernels::KernelFactory::createQwen4Exp(device);
                down_gemm_ = resolveGemm(desc_.down_params);
                up_gemm_ = resolveGemm(desc_.up_params);
                if (desc_.inject_params)
                    inject_gemm_ = resolveGemm(*desc_.inject_params);
                down_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.down_params.B),
                    desc_.down_params.n, desc_.down_params.k, desc_.down_params.transpose_B);
                up_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.up_params.B),
                    desc_.up_params.n, desc_.up_params.k, desc_.up_params.transpose_B);
                if (desc_.inject_params)
                {
                    inject_transpose_b_ = effectiveTransposeBForFloatingWeight(
                        dynamic_cast<const TensorBase *>(desc_.inject_params->B),
                        desc_.inject_params->n, desc_.inject_params->k, desc_.inject_params->transpose_B);
                }

                down_native_ = dynamic_cast<CPUNativeQuantisedGemmKernel *>(down_gemm_);
                up_native_ = dynamic_cast<CPUNativeQuantisedGemmKernel *>(up_gemm_);
                inject_native_ = dynamic_cast<CPUNativeQuantisedGemmKernel *>(inject_gemm_);
                if (desc_.inject_params && !inject_native_)
                {
                    const auto *inj_b = dynamic_cast<const TensorBase *>(desc_.inject_params->B);
                    if (inj_b && inj_b->native_type() == TensorType::FP32 &&
                        inject_transpose_b_ &&
                        desc_.inject_params->n == 4 &&
                        desc_.inject_params->k == 4 * hidden_ &&
                        desc_.inject_params->alpha == 1.0f &&
                        desc_.inject_params->beta == 0.0f &&
                        !desc_.inject_params->bias &&
                        !desc_.inject_params->bias_tensor &&
                        gemm::usesFixedTreeSkinnyFP32(desc_.inject_params->n, desc_.inject_params->k, true) &&
                        inj_b->numel() >= static_cast<size_t>(4) * static_cast<size_t>(4 * hidden_))
                    {
                        inject_fp32_w_ = inj_b->data();
                    }
                }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (inject_fp32_w_ && desc_.inject_params && (hidden_ % 16) == 0 && hidden_ >= 512)
                {
                    // Phase 2 fuses the exact 4-branch x 16-lane fixed-tree FP32 hc_inject
                    // directly on `inject_fp32_w_` while each normalized branch row is hot in
                    // L1d — 0-ULP bit-exact with `FloatingPointGemmKernel::run_fp32_skinny_matmul`
                    // across all widths (including QFN H=2560 and Qwen4-35B H=2048).
                    inject_fused_brgemm_ = true;
                }
#endif

                const auto is_direct_q8_0 = [](const CPUNativeQuantisedGemmKernel *k) noexcept {
                    if (!k)
                        return false;
                    const auto &p = k->packedWeights();
                    return p.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
                           !p.is_superblock && !p.is_asymmetric &&
                           p.usesSignedInt8SingleScale() && p.hasInterleavedData();
                };
                const size_t h = static_cast<size_t>(hidden_);
                const size_t max_slice_floats =
                    static_cast<size_t>(qwen4ExpSPLocalRowCapacity(total_rows_, participants_)) * h;
                const size_t peers = static_cast<size_t>(std::max(0, participants_ - 1));
                const bool rs_parallel = !desc_.ar_tensor || (max_slice_floats * peers >= 32u * 1024u);
                const bool ag_parallel =
                    static_cast<size_t>(total_rows_) * h * sizeof(float) >= 128u * 1024u;
                const bool trunk_ag_parallel = !desc_.allgather_trunk_at_exit ||
                    (static_cast<size_t>(total_rows_) * 4u * h * sizeof(float) >= 128u * 1024u);
                can_in_team_collective_ =
                    tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather() &&
                    rs_parallel && ag_parallel && trunk_ag_parallel &&
                    !desc_.broadcast_last_row_at_exit;

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                const bool down_ok =
                    is_direct_q8_0(down_native_) &&
                    desc_.down_params.k == 4 * hidden_ &&
                    (desc_.down_params.k % 64) == 0 &&
                    desc_.down_params.n > 0 &&
                    (desc_.down_params.n % 64) == 0;
                bool up_single_ktile = false;
                if (is_direct_q8_0(up_native_))
                {
                    const auto &up_p = up_native_->packedWeights();
                    const int up_workers = std::max(1, cpu::native_quantised::nativeQuantisedInvocationWorkerCount());
                    const auto ucfg = cpu::native_quantised::serialTileConfigForPackedMatrix(
                        up_p, cpu::native_quantised::cpuNativeQuantisedSerialEquivalentPolicyN(up_p.N),
                        up_p.K, up_workers);
                    up_single_ktile = !cpu::native_quantised::nativeQuantisedUsesKPartitions(ucfg.k_tiles);
                }
                const bool up_ok =
                    is_direct_q8_0(up_native_) &&
                    up_single_ktile &&
                    desc_.up_params.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
                    desc_.up_params.n == 4 * hidden_ &&
                    (hidden_ % 64) == 0 &&
                    (desc_.up_params.k % 32) == 0 &&
                    desc_.up_params.k == desc_.down_params.n &&
                    up_native_->packedWeights().numerical_policy == CPUProjectionNumericalPolicy::BackendNative &&
                    (!desc_.act_op || desc_.up_params.hc_residual_down.has_value());
                const bool inject_ok =
                    !desc_.inject_params ||
                    (inject_fp32_w_ != nullptr) ||
                    (is_direct_q8_0(inject_native_) &&
                     desc_.inject_params->k == 4 * hidden_ &&
                     desc_.inject_params->n > 0 &&
                     desc_.inject_params->n <= 32);
                const bool norm_ok =
                    (hidden_ % 256) == 0 &&
                    (desc_.fused_write_norm ? desc_.write_norm_op.has_value()
                                            : desc_.norm_op.has_value()) &&
                    desc_.read_op.has_value();
                fused_q8_avx512_eligible_ = down_ok && up_ok && inject_ok && norm_ok;
#endif
            }

            std::string name() const override { return "RetainedCPUPrefillSPHC"; }
            ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
            const char *stageTypeName() const override { return "QWEN4EXP_RESIDUAL_READ"; }
            bool isCollectiveStage() const override { return true; }
            bool requiresAllreduce() const override { return false; }

            CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (fused_q8_avx512_eligible_ && can_in_team_collective_ &&
                    (!inject_fp32_w_ || inject_fused_brgemm_) &&
                    activeISALevel() >= ISALevel::AVX512)
                {
                    return CPURetainedTeamMode::CollectiveTeam;
                }
#endif
                return CPURetainedTeamMode::None;
            }

            void prepareForRetainedTeam(IDeviceContext *ctx) override
            {
                (void)ctx;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                team_prepared_ = prepareFusedBindings();
#endif
            }

            StageDumpInfo buildDumpInfoImpl() const override
            {
                StageDumpInfo info;
                info.addScalarInt("retained_cpu_prefill_sp_hc", 1);
                info.addScalarInt("rank", rank_);
                info.addScalarInt("participants", participants_);
                info.addScalarInt("total_rows", total_rows_);
                return info;
            }

            bool supportsBackend(ComputeBackendType backend) const override
            {
                return backend == ComputeBackendType::CPU;
            }

            bool isFusedQ8AVX512Eligible() const noexcept { return fused_q8_avx512_eligible_; }
            bool canInTeamCollective() const noexcept { return can_in_team_collective_; }

            size_t estimatedFlops() const override { return meta_.estimated_flops; }
            size_t estimatedMemoryBytes() const override { return meta_.estimated_mem_bytes; }
            StageBufferContract bufferContract() const override { return meta_.contract; }
            StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }

            WorkspaceRequirements getWorkspaceRequirements(int m, int n, int k) const override
            {
                (void)m;
                (void)n;
                (void)k;
                return meta_.workspace_reqs;
            }

            IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override { return nullptr; }

            bool execute(IDeviceContext *ctx) override
            {
                if (!ctx || ctx->deviceId() != device() || !tp_ctx_ || !qwen4exp_kernels_ ||
                    !down_gemm_ || !up_gemm_)
                {
                    return false;
                }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (fused_q8_avx512_eligible_ && activeISALevel() >= ISALevel::AVX512)
                {
                    const bool in_team = ::llaminar::v2::inLexicalWorkshare();
                    if (in_team)
                    {
                        if (!team_prepared_)
                            return false;
                        return executeFusedQ8AVX512InTeam();
                    }
                    if (!prepareFusedBindings())
                        return false;
                    if (can_in_team_collective_)
                    {
                        std::atomic<bool> ok{true};
                        OMP_LAYER_PARALLEL({
                            if (!executeFusedQ8AVX512InTeam())
                                ok.store(false, std::memory_order_relaxed);
                        });
                        if (!ok.load(std::memory_order_acquire))
                            return false;
                        if (inject_fp32_w_ && !inject_fused_brgemm_ && desc_.inject_params && inject_gemm_ && fused_.row_count > 0)
                        {
                            const auto *inj_a = dynamic_cast<const TensorBase *>(desc_.inject_params->A);
                            auto *inj_c = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                            if (!inj_a || !inj_c ||
                                !inject_gemm_->multiply_tensor(
                                    inj_a, inj_c, fused_.row_count, desc_.inject_params->n, desc_.inject_params->k,
                                    inject_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                            {
                                LOG_ERROR("[RetainedCPUPrefillSPHCStage] fused post-team FP32 hc_inject GEMM failed");
                                return false;
                            }
                        }
                        return true;
                    }
                    // Non-in-team collective path (e.g. tiny M or broadcast_last_row_at_exit):
                    // run RS outside, then ONE single OMP_LAYER_PARALLEL for all compute phases,
                    // then FP32 inject (if needed) + AG/exit outside.
                    if (desc_.ar_tensor)
                    {
                        if (!tp_ctx_->reduceScatterRowSliceFloats(
                                desc_.ar_tensor->mutable_data(), total_rows_, hidden_))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] reduceScatterRowSliceFloats failed");
                            return false;
                        }
                    }
                    std::atomic<bool> ok{true};
                    OMP_LAYER_PARALLEL({
                        if (!executeFusedQ8AVX512ComputeOnlyInTeam())
                            ok.store(false, std::memory_order_relaxed);
                    });
                    if (!ok.load(std::memory_order_acquire))
                        return false;
                    if (inject_fp32_w_ && !inject_fused_brgemm_ && desc_.inject_params && inject_gemm_ && fused_.row_count > 0)
                    {
                        const auto *inj_a = dynamic_cast<const TensorBase *>(desc_.inject_params->A);
                        auto *inj_c = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                        if (!inj_a || !inj_c ||
                            !inject_gemm_->multiply_tensor(
                                inj_a, inj_c, fused_.row_count, desc_.inject_params->n, desc_.inject_params->k,
                                inject_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] fused FP32 hc_inject GEMM failed");
                            return false;
                        }
                    }
                    return executePostComputeCollectives();
                }
#endif

                const auto slice = computeQwen4ExpSPRowSlice(total_rows_, rank_, participants_);
                const int row_start = slice.row_start;
                const int row_count = slice.row_count;
                const size_t h = static_cast<size_t>(hidden_);
                const size_t h4 = 4u * h;

                // 1. Reduce-scatter upstream attention/FFN output to this rank's contiguous row slice.
                if (desc_.ar_tensor)
                {
                    if (!tp_ctx_->reduceScatterRowSliceFloats(
                            desc_.ar_tensor->mutable_data(), total_rows_, hidden_))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] reduceScatterRowSliceFloats failed");
                        return false;
                    }
                }

                // 2. Execute row-local HyperConnections strictly on [row_start, row_start + row_count).
                if (row_count > 0)
                {
                    const qwen4exp::RowExtent extent{row_count, nullptr};
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                    {
                        const auto &op = *desc_.write_norm_op;
                        const float *res_in = op.residual.tensor->data() + static_cast<size_t>(row_start) * h4;
                        const float *blk_in = op.block.tensor->data() + static_cast<size_t>(row_start) * h;
                        const float *gl_in = op.gateLogits.tensor->data() +
                            (desc_.read_global_write_logits ? static_cast<size_t>(row_start) * 4u : 0u);
                        float *res_out = op.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h4;
                        const float *gain_ptr = op.gain.tensor->data();
                        float *norm_out = op.normalized.tensor->mutable_data();
                        qwen4exp_kernels_->residualWriteBranchRMSNorm(
                            {extent, op.hidden, op.epsilon, res_in, blk_in, gl_in, res_out, gain_ptr, norm_out},
                            nullptr);
                    }
                    else
                    {
                        if (desc_.write_op)
                        {
                            const auto &w = *desc_.write_op;
                            const float *res_in = w.residual.tensor->data() + static_cast<size_t>(row_start) * h4;
                            const float *blk_in = w.block.tensor->data() + static_cast<size_t>(row_start) * h;
                            const float *gl_in = w.gateLogits.tensor->data() +
                                (desc_.read_global_write_logits ? static_cast<size_t>(row_start) * 4u : 0u);
                            float *res_out = w.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h4;
                            qwen4exp_kernels_->residualWrite(
                                {extent, w.hidden, res_in, blk_in, gl_in, res_out}, nullptr);
                        }
                        if (desc_.norm_op)
                        {
                            const auto &n = *desc_.norm_op;
                            const float *in_ptr = n.input.tensor->data() + static_cast<size_t>(row_start) * h4;
                            const float *gain_ptr = n.gain.tensor->data();
                            float *norm_out = n.output.tensor->mutable_data();
                            qwen4exp_kernels_->branchRMSNorm(
                                {extent, n.hidden, n.epsilon, in_ptr, gain_ptr, norm_out}, nullptr);
                        }
                    }

                    const auto *down_a = dynamic_cast<const TensorBase *>(desc_.down_params.A);
                    auto *down_c = dynamic_cast<TensorBase *>(desc_.down_params.C);
                    if (!down_a || !down_c)
                        return false;
                    if (!down_gemm_->multiply_tensor(
                            down_a, down_c, row_count, desc_.down_params.n, desc_.down_params.k,
                            down_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_down GEMM failed");
                        return false;
                    }

                    if (desc_.inject_params && inject_gemm_)
                    {
                        const auto *inj_a = dynamic_cast<const TensorBase *>(desc_.inject_params->A);
                        auto *inj_c = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                        if (!inj_a || !inj_c)
                            return false;
                        if (!inject_gemm_->multiply_tensor(
                                inj_a, inj_c, row_count, desc_.inject_params->n, desc_.inject_params->k,
                                inject_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_inject GEMM failed");
                            return false;
                        }
                    }

                    const auto *up_a = dynamic_cast<const TensorBase *>(desc_.up_params.A);
                    auto *up_c = dynamic_cast<TensorBase *>(desc_.up_params.C);
                    if (!up_a || !up_c)
                        return false;
                    if (desc_.up_params.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8)
                    {
                        const auto rows_range = DeviceRowRange::fullyActive(row_count);
                        if (desc_.up_params.hc_residual_down)
                        {
                            auto *activated = desc_.up_params.hc_residual_down->activated;
                            const HCResidualDownInput input{
                                *up_a, *activated, std::nullopt, desc_.up_params.hc_prepublished_down};
                            up_gemm_->multiply_q8_residual_corrected(
                                input, up_c, rows_range, desc_.up_params.n, desc_.up_params.k, getWorkspace());
                        }
                        else
                        {
                            up_gemm_->multiply_q8_residual_corrected(
                                up_a, up_c, rows_range, desc_.up_params.n, desc_.up_params.k, getWorkspace());
                        }
                    }
                    else
                    {
                        if (desc_.act_op)
                        {
                            const auto &act = *desc_.act_op;
                            qwen4exp_kernels_->residualDown(
                                {extent, act.lowRank, act.input.tensor->data(), act.output.tensor->mutable_data()},
                                nullptr);
                        }
                        if (!up_gemm_->multiply_tensor(
                                up_a, up_c, row_count, desc_.up_params.n, desc_.up_params.k,
                                up_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_up GEMM failed");
                            return false;
                        }
                    }

                    const auto &rd = *desc_.read_op;
                    const float *norm_in = rd.normalized.tensor->data();
                    const float *gate_in = rd.gateLogits.tensor->data();
                    float *mixed_slice_out = rd.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h;
                    qwen4exp_kernels_->residualRead(
                        {extent, rd.hidden, norm_in, gate_in, mixed_slice_out}, nullptr);
                }

                // 3. All-gather row-local mixed outputs into contiguous [total_rows, H].
                if (!tp_ctx_->allgatherRowSlicesFloats(
                        desc_.read_op->output.tensor->mutable_data(), total_rows_, hidden_))
                {
                    LOG_ERROR("[RetainedCPUPrefillSPHCStage] allgatherRowSlicesFloats failed");
                    return false;
                }

                // 4. Exit synchronization of trunk hidden_state for downstream consumers:
                //    - For output_hc_read (--mtp), all-gather the updated [total_rows, 4*H] trunk so
                //      mtp_shifted_prefill observes the exact full-sequence terminal hidden states.
                //    - For trimmed terminal exit (--no-mtp on final layer QSA), broadcast only row (M - 1).
                if (desc_.allgather_trunk_at_exit)
                {
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    if (!trunk || !tp_ctx_->allgatherRowSlicesFloats(trunk, total_rows_, 4 * hidden_))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal trunk allgatherRowSlicesFloats failed");
                        return false;
                    }
                }
                if (desc_.broadcast_last_row_at_exit && desc_.inject_params)
                {
                    const auto last = locateQwen4ExpSPLastRow(total_rows_, participants_);
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    auto *wl_tensor = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                    if (!trunk || !wl_tensor)
                        return false;
                    float *wl = wl_tensor->mutable_data();
                    const size_t last_global = static_cast<size_t>(total_rows_ - 1);
                    if (rank_ == last.owner_rank && last.local_row != total_rows_ - 1)
                    {
                        std::memcpy(
                            wl + last_global * 4u,
                            wl + static_cast<size_t>(last.local_row) * 4u,
                            4u * sizeof(float));
                    }
                    if (!tp_ctx_->broadcastFloats(trunk + last_global * h4, h4, last.owner_rank) ||
                        !tp_ctx_->broadcastFloats(wl + last_global * 4u, 4u, last.owner_rank))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal last-row broadcast failed");
                        return false;
                    }
                }

                return true;
            }

        private:
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            struct FusedBindings
            {
                int row_start = 0;
                int row_count = 0;
                int workers = 1;
                int down_k_tiles = 1;
                int down_bpt = 1;
                int inject_k_tiles = 1;
                int inject_bpt = 1;
                size_t norm_branch_stride = 0;
                size_t norm_row_stride = 0;
                float *ar_ptr = nullptr;
                const float *res_in = nullptr;
                const float *blk_in = nullptr;
                const float *gl_in = nullptr;
                float *res_out = nullptr;
                const float *gain_ptr = nullptr;
                float *norm_out = nullptr;
                float *down_out = nullptr;
                float *act_out = nullptr;
                float *inject_out = nullptr;
                float *mixed_all = nullptr;
                Q8_1Block *q8_norm = nullptr;
                Q8_1Block *primary_q8 = nullptr;
                Q8_1Block *residual_q8 = nullptr;
            };

            bool prepareFusedBindings()
            {
                using namespace cpu::native_quantised;
                FusedBindings b{};
                const auto slice = computeQwen4ExpSPRowSlice(total_rows_, rank_, participants_);
                b.row_start = slice.row_start;
                b.row_count = slice.row_count;
                const size_t h = static_cast<size_t>(hidden_);
                const size_t h4 = 4u * h;

                if (desc_.ar_tensor)
                    b.ar_ptr = desc_.ar_tensor->mutable_data();

                if (desc_.fused_write_norm && desc_.write_norm_op)
                {
                    const auto &op = *desc_.write_norm_op;
                    b.res_in = op.residual.tensor->data() + static_cast<size_t>(b.row_start) * h4;
                    b.blk_in = op.block.tensor->data() + static_cast<size_t>(b.row_start) * h;
                    b.gl_in = op.gateLogits.tensor->data() +
                        (desc_.read_global_write_logits ? static_cast<size_t>(b.row_start) * 4u : 0u);
                    b.res_out = op.output.tensor->mutable_data() + static_cast<size_t>(b.row_start) * h4;
                    b.gain_ptr = op.gain.tensor->data();
                    b.norm_out = op.normalized.tensor->mutable_data();
                }
                else
                {
                    if (desc_.write_op)
                    {
                        const auto &w = *desc_.write_op;
                        b.res_in = w.residual.tensor->data() + static_cast<size_t>(b.row_start) * h4;
                        b.blk_in = w.block.tensor->data() + static_cast<size_t>(b.row_start) * h;
                        b.gl_in = w.gateLogits.tensor->data() +
                            (desc_.read_global_write_logits ? static_cast<size_t>(b.row_start) * 4u : 0u);
                        b.res_out = w.output.tensor->mutable_data() + static_cast<size_t>(b.row_start) * h4;
                    }
                    const auto &n = *desc_.norm_op;
                    b.gain_ptr = n.gain.tensor->data();
                    b.norm_out = n.output.tensor->mutable_data();
                    if (!b.res_out)
                        b.res_in = n.input.tensor->data() + static_cast<size_t>(b.row_start) * h4;
                }

                auto *down_c = dynamic_cast<TensorBase *>(desc_.down_params.C);
                if (!down_c)
                    return false;
                b.down_out = down_c->mutable_data();
                if (desc_.up_params.hc_residual_down && desc_.up_params.hc_residual_down->activated)
                    b.act_out = desc_.up_params.hc_residual_down->activated->mutable_data();
                else
                    b.act_out = b.down_out;

                if (desc_.inject_params)
                {
                    auto *inj_c = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                    if (!inj_c)
                        return false;
                    b.inject_out = inj_c->mutable_data();
                }
                b.mixed_all = desc_.read_op->output.tensor->mutable_data();
                if (!b.norm_out || !b.down_out || !b.act_out || !b.mixed_all)
                    return false;

                auto *ws = getWorkspace();
                if (!ws)
                    return false;
                const int k_down = desc_.down_params.k;
                const int k_up = desc_.up_params.k;
                if (b.row_count > 0)
                {
                    auto q8_span = CPUInvocationWorkspace::require<Q8_1Block>(
                        ws, kCPUProjectionQ8, cpuProjectionQ8Blocks(b.row_count, k_down));
                    auto res_q8_span = CPUInvocationWorkspace::require<Q8_1Block>(
                        ws, kCPUProjectionResidualQ8, cpuProjectionQ8Blocks(b.row_count, k_up));
                    b.q8_norm = q8_span.data();
                    b.primary_q8 = q8_span.data();
                    b.residual_q8 = res_q8_span.data();
                }

                b.workers = std::max(1, nativeQuantisedInvocationWorkerCount());
                const auto &dp = down_native_->packedWeights();
                cpu::native_quantised::requireAdmittedNativeQuantisedWeights(dp);
                cpu::native_quantised::requireAdmittedNativeQuantisedWeights(up_native_->packedWeights());
                const auto dcfg = serialTileConfigForPackedMatrix(
                    dp, cpuNativeQuantisedSerialEquivalentPolicyN(dp.N), dp.K, b.workers);
                b.down_k_tiles = nativeQuantisedUsesKPartitions(dcfg.k_tiles) ? dcfg.k_tiles : 1;
                b.down_bpt = (dp.blocks_per_row + b.down_k_tiles - 1) / b.down_k_tiles;
                if (inject_native_)
                {
                    const auto &ip = inject_native_->packedWeights();
                    cpu::native_quantised::requireAdmittedNativeQuantisedWeights(ip);
                    const auto icfg = serialTileConfigForPackedMatrix(
                        ip, cpuNativeQuantisedSerialEquivalentPolicyN(ip.N), ip.K, b.workers);
                    b.inject_k_tiles = nativeQuantisedUsesKPartitions(icfg.k_tiles) ? icfg.k_tiles : 1;
                    b.inject_bpt = (ip.blocks_per_row + b.inject_k_tiles - 1) / b.inject_k_tiles;
                }
                const size_t norm_numel = desc_.fused_write_norm
                    ? desc_.write_norm_op->normalized.tensor->numel()
                    : desc_.norm_op->output.tensor->numel();
                const size_t padded_br_stride = static_cast<size_t>(hidden_) + 16u;
                const size_t padded_row_stride = 4u * padded_br_stride;
                const bool use_padded_norm =
                    desc_.norm_out_private &&
                    (!inject_fp32_w_ || inject_fused_brgemm_) &&
                    b.row_count > 0 &&
                    (static_cast<size_t>(b.row_count) * padded_row_stride <= norm_numel);
                b.norm_branch_stride = use_padded_norm ? padded_br_stride : static_cast<size_t>(hidden_);
                b.norm_row_stride = use_padded_norm ? padded_row_stride : (4u * static_cast<size_t>(hidden_));
#if LLAMINAR_COMPILED_WITH_AMX
                if (b.row_count > 0)
                {
                    const int down_chunks_prep = dp.N / 64 + ((inject_native_ && b.inject_out) ? 1 : 0);
                    if (down_chunks_prep > b.workers &&
                        codebook_panels_amx::canUseCodebookPanelAMX(dp, ISALevel::AVX512) &&
                        b.row_count >= codebook_panels_amx::codebookPanelMinRowsAMX(dp))
                    {
                        const size_t down_tiles = static_cast<size_t>((b.row_count + 15) >> 4);
                        amx_down_pre_.ensure(down_tiles * static_cast<size_t>(dp.blocks_per_row), false, false);
                    }
                    const auto &up_p = up_native_->packedWeights();
                    if (up_p.blocks_per_row > kSPHCQ8UpTileBlocks &&
                        codebook_panels_amx::canUseCodebookPanelAMX(up_p, ISALevel::AVX512) &&
                        b.row_count * 2 >= codebook_panels_amx::codebookPanelMinRowsAMX(up_p))
                    {
                        const size_t up_ptiles = static_cast<size_t>((b.row_count + 7) >> 3);
                        amx_up_pre_.ensure(up_ptiles * static_cast<size_t>(up_p.blocks_per_row), false, false);
                    }
                }
#endif
                fused_ = b;
                two_term_failed_.store(false, std::memory_order_relaxed);
                return true;
            }

            bool executeFusedQ8AVX512ComputeOnlyInTeam() noexcept
            {
                using namespace cpu::native_quantised;
                const auto &b = fused_;
                if (b.row_count <= 0)
                    return true;
#if LLAMINAR_COMPILED_WITH_AMX
                codebook_panels_amx::AMXWorkerRegionGuard sphc_amx_guard;
#endif

                const int rc = b.row_count;
                const int H = hidden_;
                const size_t h = static_cast<size_t>(H);
                const size_t norm_br_stride = b.norm_branch_stride;
                const size_t norm_row_stride = b.norm_row_stride;
                const int branch_chunks = H / 64;
                const int bpr_branch = H / 32;
                const int bpr_down = 4 * bpr_branch;
                const auto &down_packed = down_native_->packedWeights();
                const auto &up_packed = up_native_->packedWeights();
                const int n_down = down_packed.N;
                const int down_chunks = n_down / 64;
                const int k_up = up_packed.K;
                const int bpr_up = up_packed.blocks_per_row;
                const float eps = desc_.fused_write_norm ? desc_.write_norm_op->epsilon : desc_.norm_op->epsilon;
                const int tid = omp_get_thread_num();
                const int nt = std::max(1, omp_get_num_threads());

                const bool observe_sub = PerfStatsCollector::isDomainEnabled("sphc_sub");
                using Clock = std::chrono::steady_clock;
                Clock::time_point tp_p2_start, tp_p3_start, tp_p4_start, tp_p5_start, tp_p5_end;
                if (observe_sub && tid == 0)
                    tp_p2_start = Clock::now();

                // Phase 2: Row-paired ResidualWrite + BranchRMSNorm directly into (+16-float
                // padded, set-conflict-free) norm_out + inline Q8_1 quantization + 0-ULP bit-exact
                // 4-branch x 16-lane fixed-tree FP32 hc_inject while normalized rows are hot in L1d.
                const bool do_fused_inject = inject_fused_brgemm_ && b.inject_out && inject_fp32_w_;
                const size_t inj_K = static_cast<size_t>(4) * h;
                const int row_pairs = (rc + 1) / 2;
#pragma omp for schedule(static)
                for (int pair = 0; pair < row_pairs; ++pair)
                {
                    const int row0 = pair * 2;
                    const int live = std::min(2, rc - row0);
                    float inj_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float inj_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                    for (int br = 0; br < 4; ++br)
                    {
                        const float *const gain = b.gain_ptr + static_cast<size_t>(br) * h;
                        float *norm_ptrs[2];
                        for (int u = 0; u < live; ++u)
                        {
                            const int row = row0 + u;
                            const int task = row * 4 + br;
                            const size_t res_base = static_cast<size_t>(task) * h;
                            float *dst = b.norm_out + static_cast<size_t>(row) * norm_row_stride +
                                         static_cast<size_t>(br) * norm_br_stride;
                            norm_ptrs[u] = dst;
                            if (b.res_out && b.blk_in && b.gl_in)
                            {
                                const float x = b.gl_in[task] * 0.25f;
                                const float gate = 2.0f * (1.0f / (1.0f + std::exp(-x)));
                                qwen4exp::cpu_detail::residualWriteAndNormalizeBranch(
                                    H, eps, gate,
                                    b.res_in + res_base,
                                    b.blk_in + static_cast<size_t>(row) * h,
                                    gain,
                                    b.res_out + res_base,
                                    dst,
                                    16);
                            }
                            else
                            {
                                qwen4exp::cpu_detail::normalizeBranch(
                                    H, eps, b.res_in + res_base, gain, dst, 16);
                            }

                            Q8_1Block *const q8_dst =
                                b.q8_norm + static_cast<size_t>(row) * static_cast<size_t>(bpr_down) +
                                static_cast<size_t>(br) * static_cast<size_t>(bpr_branch);
                            if (down_packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                for (int blk = 0; blk < bpr_branch; blk += 2)
                                {
                                    quantizeGPUAlignedTwoBlocksAVX512(
                                        dst + static_cast<size_t>(blk) * 32u,
                                        q8_dst[blk],
                                        q8_dst[blk + 1]);
                                }
                            }
                            else
                            {
                                for (int blk = 0; blk < bpr_branch; blk += 2)
                                {
                                    simd::quantize_two_blocks_avx512(
                                        dst + static_cast<size_t>(blk) * 32u,
                                        q8_dst[blk],
                                        q8_dst[blk + 1]);
                                }
                            }
                        }

                        if (do_fused_inject)
                        {
                            // Exact 4-tile (1 tile = 1 branch = H elements) x 16-lane AVX-512 tree,
                            // 0-ULP bit-identical to FloatingPointGemmKernel::run_fp32_skinny_matmul.
                            const size_t br_off = static_cast<size_t>(br) * h;
                            const float *const b0 = inject_fp32_w_ + 0u * inj_K + br_off;
                            const float *const b1 = inject_fp32_w_ + 1u * inj_K + br_off;
                            const float *const b2 = inject_fp32_w_ + 2u * inj_K + br_off;
                            const float *const b3 = inject_fp32_w_ + 3u * inj_K + br_off;
                            const float *const n0 = norm_ptrs[0];
                            if (live == 2)
                            {
                                const float *const n1 = norm_ptrs[1];
                                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                                __m512 a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
                                __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                                for (int i = 0; i < H; i += 16)
                                {
                                    const __m512 w0 = _mm512_loadu_ps(b0 + i);
                                    const __m512 w1 = _mm512_loadu_ps(b1 + i);
                                    const __m512 w2 = _mm512_loadu_ps(b2 + i);
                                    const __m512 w3 = _mm512_loadu_ps(b3 + i);
                                    const __m512 v0 = _mm512_loadu_ps(n0 + i);
                                    const __m512 v1 = _mm512_loadu_ps(n1 + i);
                                    a00 = _mm512_fmadd_ps(v0, w0, a00);
                                    a01 = _mm512_fmadd_ps(v0, w1, a01);
                                    a02 = _mm512_fmadd_ps(v0, w2, a02);
                                    a03 = _mm512_fmadd_ps(v0, w3, a03);
                                    a10 = _mm512_fmadd_ps(v1, w0, a10);
                                    a11 = _mm512_fmadd_ps(v1, w1, a11);
                                    a12 = _mm512_fmadd_ps(v1, w2, a12);
                                    a13 = _mm512_fmadd_ps(v1, w3, a13);
                                }
                                alignas(64) float l0[4][16], l1[4][16];
                                _mm512_store_ps(l0[0], a00); _mm512_store_ps(l0[1], a01);
                                _mm512_store_ps(l0[2], a02); _mm512_store_ps(l0[3], a03);
                                _mm512_store_ps(l1[0], a10); _mm512_store_ps(l1[1], a11);
                                _mm512_store_ps(l1[2], a12); _mm512_store_ps(l1[3], a13);
                                for (int col = 0; col < 4; ++col)
                                {
                                    float s0 = l0[col][0], s1 = l1[col][0];
                                    for (int l = 1; l < 16; ++l)
                                    {
                                        s0 += l0[col][l];
                                        s1 += l1[col][l];
                                    }
                                    inj_acc0[col] += s0;
                                    inj_acc1[col] += s1;
                                }
                            }
                            else
                            {
                                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                                __m512 a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                                for (int i = 0; i < H; i += 16)
                                {
                                    const __m512 v0 = _mm512_loadu_ps(n0 + i);
                                    a00 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(b0 + i), a00);
                                    a01 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(b1 + i), a01);
                                    a02 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(b2 + i), a02);
                                    a03 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(b3 + i), a03);
                                }
                                alignas(64) float l0[4][16];
                                _mm512_store_ps(l0[0], a00); _mm512_store_ps(l0[1], a01);
                                _mm512_store_ps(l0[2], a02); _mm512_store_ps(l0[3], a03);
                                for (int col = 0; col < 4; ++col)
                                {
                                    float s0 = l0[col][0];
                                    for (int l = 1; l < 16; ++l)
                                        s0 += l0[col][l];
                                    inj_acc0[col] += s0;
                                }
                            }
                        }
                    }
                    if (do_fused_inject)
                    {
                        std::memcpy(b.inject_out + static_cast<size_t>(row0) * 4u, inj_acc0, 4u * sizeof(float));
                        if (live == 2)
                            std::memcpy(b.inject_out + static_cast<size_t>(row0 + 1) * 4u, inj_acc1, 4u * sizeof(float));
                    }
                }
                // Implicit barrier publishes q8_norm, norm_out, and fused FP32 inject_out.
                if (observe_sub && tid == 0)
                    tp_p3_start = Clock::now();

                // Phase 3: hc_down (+ optional native Q8 hc_inject). Uses AMX with parallel once-per-call
                // pre-packing when active, falling back to L1d-resident 4-block unpacked 4z AVX-512 VNNI.
                const int has_native_inject = (inject_native_ && b.inject_out) ? 1 : 0;
#if LLAMINAR_COMPILED_WITH_AMX
                const bool use_amx_down =
                    codebook_panels_amx::canUseCodebookPanelAMX(down_packed, ISALevel::AVX512) &&
                    rc >= codebook_panels_amx::codebookPanelMinRowsAMX(down_packed);
                if (use_amx_down)
                {
                    const int amx_down_tiles = (rc + 15) >> 4;
                    const size_t down_pre_need =
                        static_cast<size_t>(amx_down_tiles) * static_cast<size_t>(bpr_down) * 512u;
                    const bool prepack_down_shared =
                        (down_chunks + has_native_inject) > nt &&
                        amx_down_pre_.a_q8.size() >= down_pre_need;
                    if (prepack_down_shared)
                    {
#pragma omp for schedule(static)
                        for (int t = 0; t < amx_down_tiles; ++t)
                        {
                            const int r0 = t * 16;
                            const int tr = std::min(16, rc - r0);
                            const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(bpr_down);
                            const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(bpr_down);
                            codebook_panels_amx::packAMXContiguousTile(
                                b.q8_norm + src_off, nullptr, nullptr, tr, bpr_down, static_cast<size_t>(bpr_down),
                                amx_down_pre_.a_q8.data() + dst_blk * 512u,
                                amx_down_pre_.sa.data() + dst_blk * 16u,
                                nullptr, nullptr, nullptr, nullptr);
                        }
                        // Implicit barrier publishes amx_down_pre_ across all workers.
                    }
                    const int down_tile_bands = std::max(1, std::min(amx_down_tiles, chooseBalancedStripCount(down_chunks, rc, nt)));
                    const int base_t = amx_down_tiles / down_tile_bands;
                    const int rem_t = amx_down_tiles % down_tile_bands;
                    const int total_down_tasks = (down_chunks + has_native_inject) * down_tile_bands;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_down_tasks; ++task)
                    {
                        const int chunk_idx = task / down_tile_bands;
                        const int strip_idx = task % down_tile_bands;
                        const int tile_begin = strip_idx * base_t + std::min(strip_idx, rem_t);
                        const int band_tiles = base_t + (strip_idx < rem_t ? 1 : 0);
                        const int r_begin = tile_begin * 16;
                        const int strip_rows = std::min(rc - r_begin, band_tiles * 16);
                        if (strip_rows <= 0)
                            continue;
                        const codebook_panels_amx::PrepackedAMXInputView band_pre{
                            amx_down_pre_.a_q8.data(), amx_down_pre_.sa.data(),
                            nullptr, nullptr, nullptr, nullptr,
                            strip_rows, bpr_down, tile_begin};
                        const codebook_panels_amx::PrepackedAMXInputView *const band_pre_ptr =
                            prepack_down_shared ? &band_pre : nullptr;
                        if (chunk_idx < down_chunks)
                        {
                            codebook_panels_amx::runCodebookContiguousBandPanelAMX(
                                down_packed,
                                b.q8_norm + static_cast<size_t>(r_begin) * static_cast<size_t>(bpr_down),
                                nullptr, nullptr, strip_rows, bpr_down,
                                b.down_out + static_cast<size_t>(r_begin) * static_cast<size_t>(n_down),
                                static_cast<size_t>(n_down), nullptr, chunk_idx,
                                b.down_k_tiles, b.down_bpt, 64, false, band_pre_ptr);
                        }
                        else
                        {
                            const auto &ip = inject_native_->packedWeights();
                            const int cols = ip.N;
                            if (codebook_panels_amx::canUseCodebookPanelAMX(ip, ISALevel::AVX512) &&
                                strip_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(ip))
                            {
                                codebook_panels_amx::runCodebookContiguousBandPanelAMX(
                                    ip,
                                    b.q8_norm + static_cast<size_t>(r_begin) * static_cast<size_t>(bpr_down),
                                    nullptr, nullptr, strip_rows, ip.blocks_per_row,
                                    b.inject_out + static_cast<size_t>(r_begin) * static_cast<size_t>(cols),
                                    static_cast<size_t>(cols), nullptr, 0,
                                    b.inject_k_tiles, b.inject_bpt, cols, false, band_pre_ptr);
                            }
                            else
                            {
                                const int vec_cols = (cols <= 16) ? 16 : (cols <= 32 ? 32 : 64);
                                const int k_tiles = b.inject_k_tiles;
                                const int bpt = b.inject_bpt;
                                const int k_blocks = ip.blocks_per_row;
                                const bool inj_ordered = (ip.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
                                const int r_end = r_begin + strip_rows;
                                for (int r0 = r_begin; r0 < r_end; r0 += 6)
                                {
                                    const int live = std::min(6, r_end - r0);
                                    const Q8_1Block *rq[6];
                                    for (int rr = 0; rr < 6; ++rr)
                                        rq[rr] = b.q8_norm + static_cast<size_t>(r0 + std::min(rr, live - 1)) * static_cast<size_t>(bpr_down);
                                    alignas(64) float acc[6][64];
                                    alignas(64) float part[6][64];
                                    for (int kt = 0; kt < k_tiles; ++kt)
                                    {
                                        const int kb_start = (k_tiles <= 1) ? 0 : orderedKTileBegin(kt, bpt, k_blocks);
                                        const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                                        float (*const dst_tile)[64] = (kt == 0) ? acc : part;
                                        if (kb_start < kb_end)
                                        {
                                            gemm_6row_unsigned_int8_2z_direct(
                                                ip, rq[0], rq[1], rq[2], rq[3], rq[4], rq[5],
                                                dst_tile[0], dst_tile[1], dst_tile[2],
                                                dst_tile[3], dst_tile[4], dst_tile[5],
                                                0, kb_start, kb_end, cols);
                                        }
                                        else
                                        {
                                            for (int rr = 0; rr < live; ++rr)
                                                std::memset(dst_tile[rr], 0, static_cast<size_t>(vec_cols) * sizeof(float));
                                        }
                                        if (kt > 0)
                                        {
                                            for (int rr = 0; rr < live; ++rr)
                                            {
                                                for (int c = 0; c < vec_cols; c += 16)
                                                {
                                                    const __m512 a_v = _mm512_load_ps(acc[rr] + c);
                                                    const __m512 p_v = _mm512_load_ps(part[rr] + c);
                                                    _mm512_store_ps(acc[rr] + c,
                                                        inj_ordered ? addOrderedAVX512(a_v, p_v) : _mm512_add_ps(a_v, p_v));
                                                }
                                            }
                                        }
                                    }
                                    for (int rr = 0; rr < live; ++rr)
                                    {
                                        std::memcpy(
                                            b.inject_out + static_cast<size_t>(r0 + rr) * static_cast<size_t>(cols),
                                            acc[rr], static_cast<size_t>(cols) * sizeof(float));
                                    }
                                }
                            }
                        }
                    }
                }
                else
#endif
                {
                const int down_strips = chooseBalancedStripCount(down_chunks, rc, nt);
                const int total_down_tasks = (down_chunks + has_native_inject) * down_strips;
                const bool down_ordered =
                    (down_packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
#pragma omp for schedule(static)
                for (int task = 0; task < total_down_tasks; ++task)
                {
                    const int chunk_idx = task / down_strips;
                    const int strip_idx = task % down_strips;
                    const int r_begin = (rc * strip_idx) / down_strips;
                    const int r_end = (rc * (strip_idx + 1)) / down_strips;
                    const int strip_rows = r_end - r_begin;
                    if (strip_rows <= 0)
                        continue;

                    if (chunk_idx < down_chunks)
                    {
                        const Q8_1Block *row_ptrs[kSPHCStripMaxRows];
                        for (int rr = 0; rr < strip_rows; ++rr)
                            row_ptrs[rr] = b.q8_norm + static_cast<size_t>(r_begin + rr) * static_cast<size_t>(bpr_down);

                        alignas(64) uint8_t u8_w[kSPHCQ8DownTileBlocks * 2048];
                        alignas(64) float f32_sc[kSPHCQ8DownTileBlocks * 64];
                        alignas(64) float acc[kSPHCStripMaxRows][64];
                        alignas(64) float part[kSPHCStripMaxRows][64];
                        const int k_tiles = b.down_k_tiles;
                        const int bpt = b.down_bpt;
                        const int k_blocks = down_packed.blocks_per_row;
                        for (int kt = 0; kt < k_tiles; ++kt)
                        {
                            const int kb_start = (k_tiles <= 1) ? 0 : orderedKTileBegin(kt, bpt, k_blocks);
                            const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                            float (*const dst_tile)[64] = (kt == 0) ? acc : part;
                            if (kb_start < kb_end)
                            {
                                for (int kb0 = kb_start; kb0 < kb_end; kb0 += kSPHCQ8DownTileBlocks)
                                {
                                    const int kb1 = std::min(kb0 + kSPHCQ8DownTileBlocks, kb_end);
                                    unpackQ8ChunkBlocksAVX512(down_packed, chunk_idx, kb0, kb1, u8_w, f32_sc);
                                    if (down_ordered)
                                    {
                                        accumStrip4zU8TileAVX512<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                                            row_ptrs, strip_rows, kb0, kb1 - kb0, u8_w, f32_sc, kb0 == kb_start, dst_tile);
                                    }
                                    else
                                    {
                                        accumStrip4zU8TileAVX512<CPUProjectionNumericalPolicy::BackendNative>(
                                            row_ptrs, strip_rows, kb0, kb1 - kb0, u8_w, f32_sc, kb0 == kb_start, dst_tile);
                                    }
                                }
                            }
                            else
                            {
                                for (int rr = 0; rr < strip_rows; ++rr)
                                    std::memset(dst_tile[rr], 0, 64u * sizeof(float));
                            }
                            if (kt > 0)
                            {
                                for (int rr = 0; rr < strip_rows; ++rr)
                                {
                                    for (int c = 0; c < 64; c += 16)
                                    {
                                        const __m512 a_v = _mm512_load_ps(acc[rr] + c);
                                        const __m512 p_v = _mm512_load_ps(part[rr] + c);
                                        _mm512_store_ps(acc[rr] + c,
                                            down_ordered ? addOrderedAVX512(a_v, p_v) : _mm512_add_ps(a_v, p_v));
                                    }
                                }
                            }
                        }
                        const int col_off = chunk_idx * 64;
                        for (int rr = 0; rr < strip_rows; ++rr)
                        {
                            float *dst = b.down_out + static_cast<size_t>(r_begin + rr) * static_cast<size_t>(n_down) + col_off;
                            _mm512_storeu_ps(dst +  0, _mm512_load_ps(acc[rr] +  0));
                            _mm512_storeu_ps(dst + 16, _mm512_load_ps(acc[rr] + 16));
                            _mm512_storeu_ps(dst + 32, _mm512_load_ps(acc[rr] + 32));
                            _mm512_storeu_ps(dst + 48, _mm512_load_ps(acc[rr] + 48));
                        }
                    }
                    else
                    {
                        const auto &ip = inject_native_->packedWeights();
                        const int cols = ip.N;
                        const int vec_cols = (cols <= 16) ? 16 : (cols <= 32 ? 32 : 64);
                        const int k_tiles = b.inject_k_tiles;
                        const int bpt = b.inject_bpt;
                        const int k_blocks = ip.blocks_per_row;
                        const bool inj_ordered = (ip.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
                        for (int r0 = r_begin; r0 < r_end; r0 += 6)
                        {
                            const int live = std::min(6, r_end - r0);
                            const Q8_1Block *rq[6];
                            for (int rr = 0; rr < 6; ++rr)
                                rq[rr] = b.q8_norm + static_cast<size_t>(r0 + std::min(rr, live - 1)) * static_cast<size_t>(bpr_down);
                            alignas(64) float acc[6][64];
                            alignas(64) float part[6][64];
                            for (int kt = 0; kt < k_tiles; ++kt)
                            {
                                const int kb_start = (k_tiles <= 1) ? 0 : orderedKTileBegin(kt, bpt, k_blocks);
                                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                                float (*const dst_tile)[64] = (kt == 0) ? acc : part;
                                if (kb_start < kb_end)
                                {
                                    gemm_6row_unsigned_int8_2z_direct(
                                        ip, rq[0], rq[1], rq[2], rq[3], rq[4], rq[5],
                                        dst_tile[0], dst_tile[1], dst_tile[2],
                                        dst_tile[3], dst_tile[4], dst_tile[5],
                                        0, kb_start, kb_end, cols);
                                }
                                else
                                {
                                    for (int rr = 0; rr < live; ++rr)
                                        std::memset(dst_tile[rr], 0, static_cast<size_t>(vec_cols) * sizeof(float));
                                }
                                if (kt > 0)
                                {
                                    for (int rr = 0; rr < live; ++rr)
                                    {
                                        for (int c = 0; c < vec_cols; c += 16)
                                        {
                                            const __m512 a_v = _mm512_load_ps(acc[rr] + c);
                                            const __m512 p_v = _mm512_load_ps(part[rr] + c);
                                            _mm512_store_ps(acc[rr] + c,
                                                inj_ordered ? addOrderedAVX512(a_v, p_v) : _mm512_add_ps(a_v, p_v));
                                        }
                                    }
                                }
                            }
                            for (int rr = 0; rr < live; ++rr)
                            {
                                std::memcpy(
                                    b.inject_out + static_cast<size_t>(r0 + rr) * static_cast<size_t>(cols),
                                    acc[rr], static_cast<size_t>(cols) * sizeof(float));
                            }
                        }
                    }
                }
                }
                // Implicit barrier publishes down_out & native inject_out; q8_norm is now dead and reused below.
                if (observe_sub && tid == 0)
                    tp_p4_start = Clock::now();

                // Phase 4: In-team HC /4 SiLU activation + TwoTermQ8 primary/residual quantization
                // (+ fused zero-extra-barrier AMX TwoTerm pair-tile pre-packing when AMX is active).
                const bool do_hc_act = desc_.up_params.hc_residual_down.has_value() || desc_.act_op.has_value();
#if LLAMINAR_COMPILED_WITH_AMX
                // Short-K (bpr_up <= 8) fits all 8 Q8 blocks in 16 KiB L1d and fuses TwoTerm +
                // sigmoid + residualRead directly in AVX-512 ZMM registers with zero stack spill
                // and without triggering AMX turbo downclock immediately before norm/MoE stages.
                const bool use_amx_up =
                    (bpr_up > kSPHCQ8UpTileBlocks) &&
                    codebook_panels_amx::canUseCodebookPanelAMX(up_packed, ISALevel::AVX512) &&
                    rc * 2 >= codebook_panels_amx::codebookPanelMinRowsAMX(up_packed);
#else
                constexpr bool use_amx_up = false;
#endif
                const int up_ptiles = (rc + 7) >> 3;
#pragma omp for schedule(static)
                for (int pt = 0; pt < up_ptiles; ++pt)
                {
                    const int r0 = pt * 8;
                    const int pr = std::min(8, rc - r0);
                    bool tile_failed = false;
                    for (int rr = 0; rr < pr; ++rr)
                    {
                        const int row = r0 + rr;
                        const size_t base = static_cast<size_t>(row) * static_cast<size_t>(k_up);
                        const float *src_fp32 = b.down_out + base;
                        if (do_hc_act)
                        {
                            qwen4exp::cpu_detail::residualDownChannels(
                                b.down_out + base, b.act_out + base, 0, k_up, 16);
                            src_fp32 = b.act_out + base;
                        }
                        for (int blk = 0; blk < bpr_up; ++blk)
                        {
                            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(bpr_up) +
                                               static_cast<size_t>(blk);
                            if (!quantizeTwoTermQ8BlockChecked(
                                    src_fp32 + static_cast<size_t>(blk) * 32u,
                                    b.primary_q8[off],
                                    b.residual_q8[off],
                                    up_packed.numerical_policy,
                                    true))
                            {
                                tile_failed = true;
                            }
                        }
                    }
                    if (tile_failed)
                    {
                        two_term_failed_.store(true, std::memory_order_relaxed);
                    }
#if LLAMINAR_COMPILED_WITH_AMX
                    else if (use_amx_up)
                    {
                        const size_t src_blk = static_cast<size_t>(r0) * static_cast<size_t>(bpr_up);
                        const size_t dst_blk = static_cast<size_t>(pt) * static_cast<size_t>(bpr_up);
                        codebook_panels_amx::packAMXTwoTermTile(
                            b.primary_q8 + src_blk, b.residual_q8 + src_blk, nullptr, nullptr,
                            pr, bpr_up,
                            amx_up_pre_.a_q8.data() + dst_blk * 512u,
                            amx_up_pre_.sa.data() + dst_blk * 16u,
                            nullptr, nullptr, nullptr, nullptr);
                    }
#endif
                }
                // Implicit barrier publishes primary_q8, residual_q8, amx_up_pre_, and two_term_failed_.
                if (two_term_failed_.load(std::memory_order_relaxed))
                    return false;
                if (observe_sub && tid == 0)
                    tp_p5_start = Clock::now();

                // Phase 5: Branch-outer TwoTermQ8 hc_up + residualRead across ALL nt cores.
                const __m512 vquarter = _mm512_set1_ps(0.25f);
#if LLAMINAR_COMPILED_WITH_AMX
                if (use_amx_up)
                {
                    constexpr int kSPHCUpAMXBufRows = 64; // Exact multiple of 8 pair-tiles (16 KiB gate + 16 KiB sum)
                    const int up_strips = std::max(1, std::min(up_ptiles, chooseBalancedStripCount(branch_chunks, rc, nt)));
                    const int total_up_tasks = branch_chunks * up_strips;
                    const int task_begin = (total_up_tasks * tid) / nt;
                    const int task_end = (total_up_tasks * (tid + 1)) / nt;
                    alignas(64) float gate_buf[kSPHCUpAMXBufRows][64];
                    alignas(64) float sum_buf[kSPHCUpAMXBufRows][64];

                    for (int task = task_begin; task < task_end;)
                    {
                        const int c = task / up_strips;
                        const int strip_first = task % up_strips;
                        int task_next = task + 1;
                        while (task_next < task_end && (task_next / up_strips) == c)
                            ++task_next;
                        const int strip_last = (task_next - 1) % up_strips;
                        task = task_next;

                        const int pt_begin = (up_ptiles * strip_first) / up_strips;
                        const int pt_end = (up_ptiles * (strip_last + 1)) / up_strips;
                        const int run_begin = pt_begin * 8;
                        const int run_end = std::min(rc, pt_end * 8);
                        if (run_begin >= run_end)
                            continue;

                        const int col_off = c * 64;
                        for (int blk_r = run_begin; blk_r < run_end; blk_r += kSPHCUpAMXBufRows)
                        {
                            const int blk_end = std::min(blk_r + kSPHCUpAMXBufRows, run_end);
                            const int blk_rows = blk_end - blk_r;
                            const codebook_panels_amx::PrepackedAMXInputView blk_pre{
                                amx_up_pre_.a_q8.data(), amx_up_pre_.sa.data(),
                                nullptr, nullptr, nullptr, nullptr,
                                blk_rows * 2, bpr_up, blk_r >> 3};
                            for (int br = 0; br < 4; ++br)
                            {
                                const int phys_chunk = br * branch_chunks + c;
                                codebook_panels_amx::runCodebookTwoTermChunkPanelAMX(
                                    up_packed,
                                    b.primary_q8 + static_cast<size_t>(blk_r) * static_cast<size_t>(bpr_up),
                                    b.residual_q8 + static_cast<size_t>(blk_r) * static_cast<size_t>(bpr_up),
                                    gate_buf[0], 64u, blk_rows, phys_chunk, 64,
                                    nullptr, nullptr, false, &blk_pre, /*output_is_chunk_local=*/true);
                                const size_t br_col_off = static_cast<size_t>(br) * norm_br_stride + static_cast<size_t>(col_off);
                                for (int rr = 0; rr < blk_rows; ++rr)
                                {
                                    const int row = blk_r + rr;
                                    const float *const nrow =
                                        b.norm_out + static_cast<size_t>(row) * norm_row_stride + br_col_off;
                                    const __m512 s0 = qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate_buf[rr] +  0));
                                    const __m512 s1 = qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate_buf[rr] + 16));
                                    const __m512 s2 = qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate_buf[rr] + 32));
                                    const __m512 s3 = qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate_buf[rr] + 48));
                                    const __m512 n0 = _mm512_loadu_ps(nrow +  0);
                                    const __m512 n1 = _mm512_loadu_ps(nrow + 16);
                                    const __m512 n2 = _mm512_loadu_ps(nrow + 32);
                                    const __m512 n3 = _mm512_loadu_ps(nrow + 48);
                                    const __m512 p0 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] +  0);
                                    const __m512 p1 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 16);
                                    const __m512 p2 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 32);
                                    const __m512 p3 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 48);
                                    const __m512 a0 = _mm512_fmadd_ps(s0, n0, p0);
                                    const __m512 a1 = _mm512_fmadd_ps(s1, n1, p1);
                                    const __m512 a2 = _mm512_fmadd_ps(s2, n2, p2);
                                    const __m512 a3 = _mm512_fmadd_ps(s3, n3, p3);
                                    if (br == 3)
                                    {
                                        float *const out_row =
                                            b.mixed_all + static_cast<size_t>(b.row_start + row) * h +
                                            static_cast<size_t>(col_off);
                                        _mm512_storeu_ps(out_row +  0, _mm512_mul_ps(a0, vquarter));
                                        _mm512_storeu_ps(out_row + 16, _mm512_mul_ps(a1, vquarter));
                                        _mm512_storeu_ps(out_row + 32, _mm512_mul_ps(a2, vquarter));
                                        _mm512_storeu_ps(out_row + 48, _mm512_mul_ps(a3, vquarter));
                                    }
                                    else
                                    {
                                        _mm512_store_ps(sum_buf[rr] +  0, a0);
                                        _mm512_store_ps(sum_buf[rr] + 16, a1);
                                        _mm512_store_ps(sum_buf[rr] + 32, a2);
                                        _mm512_store_ps(sum_buf[rr] + 48, a3);
                                    }
                                }
                            }
                        }
                    }
                }
                else
#endif
                {
                const int up_strips = chooseBalancedStripCount(branch_chunks, rc, nt);
                const int total_up_tasks = branch_chunks * up_strips;
                const int task_begin = (total_up_tasks * tid) / nt;
                const int task_end = (total_up_tasks * (tid + 1)) / nt;
                for (int task = task_begin; task < task_end;)
                {
                    const int c = task / up_strips;
                    const int strip_first = task % up_strips;
                    int task_next = task + 1;
                    while (task_next < task_end && (task_next / up_strips) == c)
                        ++task_next;
                    const int strip_last = (task_next - 1) % up_strips;
                    task = task_next;

                    const int run_begin = (rc * strip_first) / up_strips;
                    const int run_end = (rc * (strip_last + 1)) / up_strips;
                    if (run_begin >= run_end)
                        continue;

                    const int col_off = c * 64;
                    if (bpr_up <= kSPHCQ8UpTileBlocks)
                    {
                        alignas(64) uint8_t u8_w[kSPHCQ8UpTileBlocks * 2048];
                        alignas(64) float f32_sc[kSPHCQ8UpTileBlocks * 64];
                        alignas(64) float sum_buf[kSPHCUpRunBufRows][64];

                        for (int blk_r = run_begin; blk_r < run_end; blk_r += kSPHCUpRunBufRows)
                        {
                            const int blk_end = std::min(blk_r + kSPHCUpRunBufRows, run_end);
                            const int blk_rows = blk_end - blk_r;
                            for (int br = 0; br < 4; ++br)
                            {
                                const int phys_chunk = br * branch_chunks + c;
                                unpackQ8ChunkBlocksAVX512(up_packed, phys_chunk, 0, bpr_up, u8_w, f32_sc);
                                const size_t br_col_off = static_cast<size_t>(br) * norm_br_stride + static_cast<size_t>(col_off);
                                for (int rr = 0; rr < blk_rows; ++rr)
                                {
                                    const int row = blk_r + rr;
                                    const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(bpr_up);
                                    if (rr + 1 < blk_rows)
                                    {
                                        const float *next_n = b.norm_out + static_cast<size_t>(row + 1) * norm_row_stride + br_col_off;
                                        _mm_prefetch(reinterpret_cast<const char *>(next_n +  0), _MM_HINT_T0);
                                        _mm_prefetch(reinterpret_cast<const char *>(next_n + 16), _MM_HINT_T0);
                                        _mm_prefetch(reinterpret_cast<const char *>(next_n + 32), _MM_HINT_T0);
                                        _mm_prefetch(reinterpret_cast<const char *>(next_n + 48), _MM_HINT_T0);
                                    }
                                    __m512 g0, g1, g2, g3;
                                    computeTwoTermSingle4zU8AVX512(
                                        b.primary_q8 + qoff, b.residual_q8 + qoff,
                                        bpr_up, u8_w, f32_sc, g0, g1, g2, g3);
                                    const float *const nrow =
                                        b.norm_out + static_cast<size_t>(row) * norm_row_stride + br_col_off;
                                    const __m512 s0 = qwen4exp::cpu_detail::sigmoid(g0);
                                    const __m512 s1 = qwen4exp::cpu_detail::sigmoid(g1);
                                    const __m512 s2 = qwen4exp::cpu_detail::sigmoid(g2);
                                    const __m512 s3 = qwen4exp::cpu_detail::sigmoid(g3);
                                    const __m512 n0 = _mm512_loadu_ps(nrow +  0);
                                    const __m512 n1 = _mm512_loadu_ps(nrow + 16);
                                    const __m512 n2 = _mm512_loadu_ps(nrow + 32);
                                    const __m512 n3 = _mm512_loadu_ps(nrow + 48);
                                    const __m512 p0 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] +  0);
                                    const __m512 p1 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 16);
                                    const __m512 p2 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 32);
                                    const __m512 p3 = (br == 0) ? _mm512_setzero_ps() : _mm512_load_ps(sum_buf[rr] + 48);
                                    const __m512 a0 = _mm512_fmadd_ps(s0, n0, p0);
                                    const __m512 a1 = _mm512_fmadd_ps(s1, n1, p1);
                                    const __m512 a2 = _mm512_fmadd_ps(s2, n2, p2);
                                    const __m512 a3 = _mm512_fmadd_ps(s3, n3, p3);
                                    if (br == 3)
                                    {
                                        float *const out_row =
                                            b.mixed_all + static_cast<size_t>(b.row_start + row) * h +
                                            static_cast<size_t>(col_off);
                                        _mm512_storeu_ps(out_row +  0, _mm512_mul_ps(a0, vquarter));
                                        _mm512_storeu_ps(out_row + 16, _mm512_mul_ps(a1, vquarter));
                                        _mm512_storeu_ps(out_row + 32, _mm512_mul_ps(a2, vquarter));
                                        _mm512_storeu_ps(out_row + 48, _mm512_mul_ps(a3, vquarter));
                                    }
                                    else
                                    {
                                        _mm512_store_ps(sum_buf[rr] +  0, a0);
                                        _mm512_store_ps(sum_buf[rr] + 16, a1);
                                        _mm512_store_ps(sum_buf[rr] + 32, a2);
                                        _mm512_store_ps(sum_buf[rr] + 48, a3);
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        for (int r0 = run_begin; r0 < run_end; r0 += 3)
                        {
                            const int live = std::min(3, run_end - r0);
                            const Q8_1Block *p0 = b.primary_q8 + static_cast<size_t>(r0) * static_cast<size_t>(bpr_up);
                            const Q8_1Block *q0 = b.residual_q8 + static_cast<size_t>(r0) * static_cast<size_t>(bpr_up);
                            alignas(64) float gate[3][4][64];
                            for (int br = 0; br < 4; ++br)
                            {
                                const int phys_chunk = br * branch_chunks + c;
                                if (live == 3)
                                {
                                    gemm_6row_unsigned_int8_2z_sum_pairs(
                                        up_packed,
                                        p0, q0, p0 + bpr_up, q0 + bpr_up, p0 + 2 * bpr_up, q0 + 2 * bpr_up,
                                        gate[0][br], gate[1][br], gate[2][br], phys_chunk, 0, bpr_up);
                                }
                                else if (live == 2)
                                {
                                    gemm_4row_non_nibble_2z_chunk<true>(
                                        up_packed, p0, q0, p0 + bpr_up, q0 + bpr_up,
                                        gate[0][br], nullptr, gate[1][br], nullptr, phys_chunk, 0, bpr_up, false);
                                }
                                else
                                {
                                    gemm_2row_non_nibble_chunk<true>(
                                        up_packed, p0, q0, gate[0][br], nullptr, phys_chunk, 0, bpr_up, false, 64, -1);
                                }
                            }
                            for (int rr = 0; rr < live; ++rr)
                            {
                                float *out_row =
                                    b.mixed_all + static_cast<size_t>(b.row_start + r0 + rr) * h +
                                    static_cast<size_t>(col_off);
                                for (int ch = 0; ch < 64; ch += 16)
                                {
                                    __m512 sum = _mm512_setzero_ps();
                                    for (int br = 0; br < 4; ++br)
                                    {
                                        const float *nrow =
                                            b.norm_out + static_cast<size_t>(r0 + rr) * norm_row_stride +
                                            static_cast<size_t>(br) * norm_br_stride + static_cast<size_t>(col_off);
                                        sum = _mm512_fmadd_ps(
                                            qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate[rr][br] + ch)),
                                            _mm512_loadu_ps(nrow + ch),
                                            sum);
                                    }
                                    _mm512_storeu_ps(out_row + ch, _mm512_mul_ps(sum, vquarter));
                                }
                            }
                        }
                    }
                }
                }
#pragma omp barrier
                if (observe_sub && tid == 0)
                {
                    tp_p5_end = Clock::now();
                    auto ns = [](Clock::time_point a, Clock::time_point b) -> uint64_t {
                        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
                    };
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p2_write_norm_q8", ns(tp_p2_start, tp_p3_start), "prefill", "CPU");
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p3_hc_down", ns(tp_p3_start, tp_p4_start), "prefill", "CPU");
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p4_act_2q8", ns(tp_p4_start, tp_p5_start), "prefill", "CPU");
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p5_total", ns(tp_p5_start, tp_p5_end), "prefill", "CPU");
                }
                return true;
            }

            bool executeFusedQ8AVX512InTeam() noexcept
            {
                const auto &b = fused_;
                const bool observe_sub = PerfStatsCollector::isDomainEnabled("sphc_sub");
                const int tid0 = omp_get_thread_num();
                using Clock = std::chrono::steady_clock;
                Clock::time_point t0, t1, t2, t3;
                if (observe_sub && tid0 == 0)
                    t0 = Clock::now();
                if (b.ar_ptr)
                {
                    if (!tp_ctx_->reduceScatterRowSliceFloats(b.ar_ptr, total_rows_, hidden_))
                        return false;
                }
                if (observe_sub && tid0 == 0)
                    t1 = Clock::now();
                if (!executeFusedQ8AVX512ComputeOnlyInTeam())
                    return false;
                if (observe_sub && tid0 == 0)
                    t2 = Clock::now();
                if (!tp_ctx_->allgatherRowSlicesFloats(b.mixed_all, total_rows_, hidden_))
                    return false;
                if (desc_.allgather_trunk_at_exit)
                {
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    if (!trunk || !tp_ctx_->allgatherRowSlicesFloats(trunk, total_rows_, 4 * hidden_))
                        return false;
                }
                if (observe_sub && tid0 == 0)
                {
                    t3 = Clock::now();
                    auto ns = [](Clock::time_point a, Clock::time_point b) -> uint64_t {
                        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
                    };
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p1_rs", ns(t0, t1), "prefill", "CPU");
                    PerfStatsCollector::recordTimingNs("sphc_sub", "sphc_p6_ag", ns(t2, t3), "prefill", "CPU");
                }
                return true;
            }

            bool executePostComputeCollectives()
            {
                const size_t h4 = 4u * static_cast<size_t>(hidden_);
                if (!tp_ctx_->allgatherRowSlicesFloats(fused_.mixed_all, total_rows_, hidden_))
                {
                    LOG_ERROR("[RetainedCPUPrefillSPHCStage] allgatherRowSlicesFloats failed");
                    return false;
                }
                if (desc_.allgather_trunk_at_exit)
                {
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    if (!trunk || !tp_ctx_->allgatherRowSlicesFloats(trunk, total_rows_, 4 * hidden_))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal trunk allgatherRowSlicesFloats failed");
                        return false;
                    }
                }
                if (desc_.broadcast_last_row_at_exit && desc_.inject_params)
                {
                    const auto last = locateQwen4ExpSPLastRow(total_rows_, participants_);
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    auto *wl_tensor = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                    if (!trunk || !wl_tensor)
                        return false;
                    float *wl = wl_tensor->mutable_data();
                    const size_t last_global = static_cast<size_t>(total_rows_ - 1);
                    if (rank_ == last.owner_rank && last.local_row != total_rows_ - 1)
                    {
                        std::memcpy(
                            wl + last_global * 4u,
                            wl + static_cast<size_t>(last.local_row) * 4u,
                            4u * sizeof(float));
                    }
                    if (!tp_ctx_->broadcastFloats(trunk + last_global * h4, h4, last.owner_rank) ||
                        !tp_ctx_->broadcastFloats(wl + last_global * 4u, 4u, last.owner_rank))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal last-row broadcast failed");
                        return false;
                    }
                }
                return true;
            }
#endif

            static ITensorGemm *resolveGemm(const GEMMStage::Params &p)
            {
                if (!p.prepared_store || !p.prepared_ref.has_value())
                    return nullptr;
                return p.output_range.empty()
                    ? p.prepared_store->gemmKernel(*p.prepared_ref)
                    : p.prepared_store->slicedGemmKernel(*p.prepared_ref, p.output_range.start, p.output_range.end);
            }

            ITPContext *tp_ctx_ = nullptr;
            int rank_ = 0;
            int participants_ = 1;
            int total_rows_ = 0;
            int hidden_ = 0;
            CPUPrefillHCSiteDesc desc_;
            ContractedCPUSPHCMetadata meta_;
            std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
            ITensorGemm *down_gemm_ = nullptr;
            ITensorGemm *up_gemm_ = nullptr;
            ITensorGemm *inject_gemm_ = nullptr;
            CPUNativeQuantisedGemmKernel *down_native_ = nullptr;
            CPUNativeQuantisedGemmKernel *up_native_ = nullptr;
            CPUNativeQuantisedGemmKernel *inject_native_ = nullptr;
            const float *inject_fp32_w_ = nullptr;
            bool inject_fused_brgemm_ = false;
            bool down_transpose_b_ = false;
            bool up_transpose_b_ = false;
            bool inject_transpose_b_ = false;
            bool can_in_team_collective_ = false;
            bool fused_q8_avx512_eligible_ = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            FusedBindings fused_{};
            bool team_prepared_ = false;
            std::atomic<bool> two_term_failed_{false};
#if LLAMINAR_COMPILED_WITH_AMX
            cpu::native_quantised::codebook_panels_amx::AMXPrepackBuffer amx_down_pre_{};
            cpu::native_quantised::codebook_panels_amx::AMXPrepackBuffer amx_up_pre_{};
#endif
#endif
        };

        std::optional<int> parseLayerPrefixIndex(const std::string &name) noexcept
        {
            if (name.rfind("layer", 0) != 0)
                return std::nullopt;
            std::size_t pos = 5;
            if (pos >= name.size() || !std::isdigit(static_cast<unsigned char>(name[pos])))
                return std::nullopt;
            int value = 0;
            while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos])))
            {
                value = value * 10 + (name[pos] - '0');
                ++pos;
            }
            if (pos >= name.size() || name[pos] != '_')
                return std::nullopt;
            return value;
        }

        bool discoverCPUPrefillHCSite(
            const ComputeGraph &graph,
            const std::vector<std::string> &order,
            const std::string &read_name,
            std::size_t read_order_idx,
            bool allow_entry_without_write,
            const CPUPrefillSPHCConfig &cfg,
            CPUPrefillHCSiteDesc &out,
            std::string *reject_reason = nullptr)
        {
            const auto fail = [&](const char *reason) {
                if (reject_reason)
                    *reject_reason = std::string(read_name) + ": " + reason;
                return false;
            };
            using Prim = Qwen4ExpPrimitiveStage;
            const auto *read_node = graph.getNode(read_name);
            if (!read_node || !read_node->stage || read_node->device != cfg.device)
                return false;
            const auto *read_stage = dynamic_cast<const Prim *>(read_node->stage.get());
            const auto *r = read_stage ? std::get_if<Prim::ResidualRead>(&read_stage->getParams().operation) : nullptr;
            if (!r || read_stage->getParams().rows.capacity != cfg.bucket_rows ||
                read_stage->getParams().rows.liveRows.has_value() ||
                r->hidden != cfg.hidden ||
                r->normalized.byteOffset != 0u || r->gateLogits.byteOffset != 0u || r->output.byteOffset != 0u)
            {
                return false;
            }

            const Prim *norm_stage = nullptr;
            const GEMMStage *up_stage = nullptr;
            std::string norm_name;
            std::string up_name;
            bool is_fused_wn = false;

            for (const auto &dep : read_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                if (!node || !node->stage || node->device != cfg.device)
                    continue;
                if (const auto *prim = dynamic_cast<const Prim *>(node->stage.get()))
                {
                    if (const auto *wn = std::get_if<Prim::ResidualWriteBranchRMSNorm>(&prim->getParams().operation))
                    {
                        if (wn->normalized.tensor == r->normalized.tensor &&
                            wn->normalized.buffer == r->normalized.buffer &&
                            wn->normalized.byteOffset == 0u &&
                            wn->residual.tensor == cfg.hidden_state &&
                            wn->output.tensor == cfg.hidden_state &&
                            wn->gateLogits.tensor == cfg.hc_write_logits &&
                            wn->residual.byteOffset == 0u && wn->output.byteOffset == 0u &&
                            wn->block.byteOffset == 0u && wn->gateLogits.byteOffset == 0u &&
                            !wn->single_q8 && !wn->write_projection &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            if (norm_stage)
                                return false;
                            norm_stage = prim;
                            norm_name = dep;
                            is_fused_wn = true;
                        }
                    }
                    else if (const auto *bn = std::get_if<Prim::BranchRMSNorm>(&prim->getParams().operation))
                    {
                        if (bn->output.tensor == r->normalized.tensor &&
                            bn->output.buffer == r->normalized.buffer &&
                            bn->output.byteOffset == 0u &&
                            bn->input.tensor == cfg.hidden_state &&
                            bn->input.byteOffset == 0u &&
                            !bn->single_q8 &&
                            bn->diagnostic_input_publication == Prim::DiagnosticInputPublication::None &&
                            bn->input_role == Prim::BranchNormInputRole::Ordinary &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            if (norm_stage)
                                return false;
                            norm_stage = prim;
                            norm_name = dep;
                            is_fused_wn = false;
                        }
                    }
                }
                else if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
                {
                    if (gemm->getParams().C == r->gateLogits.tensor)
                    {
                        if (up_stage)
                            return false;
                        up_stage = gemm;
                        up_name = dep;
                    }
                }
            }
            if (!norm_stage || !up_stage)
                return fail("missing norm or up");

            const auto validGEMM = [&](const GEMMStage::Params &p) -> bool {
                return p.m == cfg.bucket_rows && !p.needs_allreduce && p.output_range.empty() &&
                       !p.force_decode_equivalent_verifier_prefill && !p.request_rows &&
                       !p.projection_row_work && !p.hc_short_k_read && !p.gated_norm &&
                       !p.hc_branch_norm_input && !p.hc_down_output && !p.hc_prepublished_down &&
                       !p.do_swiglu && !p.gate_input && !p.bias && !p.bias_tensor &&
                       p.alpha == 1.0f && p.beta == 0.0f &&
                       p.prepared_store && p.prepared_ref && p.prepared_store->contains(*p.prepared_ref);
            };
            if (!validGEMM(up_stage->getParams()))
                return fail("invalid up GEMM");

            // Locate hc_down (and optional ResidualDown) feeding up_stage.
            const GEMMStage *down_stage = nullptr;
            const Prim *act_stage = nullptr;
            std::string down_name;
            std::string act_name;
            const auto *up_node = graph.getNode(up_name);
            for (const auto &dep : up_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                if (!node || !node->stage || node->device != cfg.device)
                    continue;
                if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
                {
                    if (gemm->getParams().C == up_stage->getParams().A)
                    {
                        down_stage = gemm;
                        down_name = dep;
                    }
                }
                else if (const auto *prim = dynamic_cast<const Prim *>(node->stage.get()))
                {
                    if (const auto *rd = std::get_if<Prim::ResidualDown>(&prim->getParams().operation))
                    {
                        if (rd->output.tensor == up_stage->getParams().A &&
                            rd->input.byteOffset == 0u && rd->output.byteOffset == 0u &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            act_stage = prim;
                            act_name = dep;
                            for (const auto &adep : node->dependencies)
                            {
                                const auto *anode = graph.getNode(adep);
                                const auto *dgemm = anode ? dynamic_cast<const GEMMStage *>(anode->stage.get()) : nullptr;
                                if (dgemm && dgemm->getParams().C == rd->input.tensor)
                                {
                                    down_stage = dgemm;
                                    down_name = adep;
                                }
                            }
                        }
                    }
                }
            }
            if (!down_stage || !validGEMM(down_stage->getParams()) ||
                down_stage->getParams().A != r->normalized.tensor)
            {
                return fail("invalid down GEMM");
            }

            // Locate optional hc_inject consuming the same norm_name and writing cfg.hc_write_logits.
            const GEMMStage *inject_stage = nullptr;
            std::string inject_name;
            for (const auto &cand : order)
            {
                const auto *cnode = graph.getNode(cand);
                if (!cnode || !cnode->stage || cnode->device != cfg.device)
                    continue;
                const auto *g = dynamic_cast<const GEMMStage *>(cnode->stage.get());
                if (!g || g == down_stage || g == up_stage)
                    continue;
                if (g->getParams().A == r->normalized.tensor &&
                    g->getParams().C == cfg.hc_write_logits &&
                    g->getParams().n == 4 && g->getParams().k == 4 * cfg.hidden &&
                    std::find(cnode->dependencies.begin(), cnode->dependencies.end(), norm_name) !=
                        cnode->dependencies.end())
                {
                    if (!validGEMM(g->getParams()))
                        return false;
                    inject_stage = g;
                    inject_name = cand;
                    break;
                }
            }

            // Locate preceding ResidualWrite (if not fused) and upstream TPAllreduceStage.
            std::string write_name;
            const Prim *write_stage = nullptr;
            const ComputeNode *write_or_wn_node = graph.getNode(norm_name);
            const TensorBase *block_tensor = nullptr;

            if (is_fused_wn)
            {
                block_tensor = std::get<Prim::ResidualWriteBranchRMSNorm>(norm_stage->getParams().operation).block.tensor;
            }
            else
            {
                for (const auto &dep : write_or_wn_node->dependencies)
                {
                    const auto *dnode = graph.getNode(dep);
                    const auto *dprim = dnode ? dynamic_cast<const Prim *>(dnode->stage.get()) : nullptr;
                    const auto *rw = dprim ? std::get_if<Prim::ResidualWrite>(&dprim->getParams().operation) : nullptr;
                    if (rw && rw->residual.tensor == cfg.hidden_state &&
                        rw->output.tensor == cfg.hidden_state &&
                        rw->gateLogits.tensor == cfg.hc_write_logits &&
                        rw->residual.byteOffset == 0u && rw->output.byteOffset == 0u &&
                        rw->block.byteOffset == 0u && rw->gateLogits.byteOffset == 0u &&
                        dprim->getParams().rows.capacity == cfg.bucket_rows &&
                        !dprim->getParams().rows.liveRows.has_value())
                    {
                        write_name = dep;
                        write_stage = dprim;
                        write_or_wn_node = dnode;
                        block_tensor = rw->block.tensor;
                        break;
                    }
                }
            }
            if (!block_tensor)
            {
                if (!allow_entry_without_write)
                    return fail("missing ResidualWrite/block_tensor");
            }

            // Require an upstream TPAllreduceStage on block_tensor when a ResidualWrite is present.
            std::string ar_name;
            TensorBase *ar_tensor = nullptr;
            if (block_tensor)
            {
                const std::size_t expected_elems =
                    static_cast<std::size_t>(cfg.bucket_rows) * static_cast<std::size_t>(cfg.hidden);
                for (const auto &dep : write_or_wn_node->dependencies)
                {
                    const auto *dnode = graph.getNode(dep);
                    const auto *ar = dnode ? dynamic_cast<const TPAllreduceStage *>(dnode->stage.get()) : nullptr;
                    if (!ar || ar->params().tp_ctx != cfg.tp_ctx ||
                        !ar->params().sidebands.empty() || !ar->params().sideband_workspace_bindings.empty() ||
                        ar->params().request_rows.has_value() || ar->params().live_rows.has_value() ||
                        ar->params().arithmetic_policy != TPAllreduceArithmeticPolicy::NativeCollective ||
                        ar->params().tensor != block_tensor ||
                        ar->params().tensor->native_type() != TensorType::FP32)
                    {
                        continue;
                    }
                    const std::size_t eff = ar->params().count > 0u
                        ? ar->params().count
                        : ar->params().tensor->numel();
                    if (eff == expected_elems && graph.directConsumersOf(dep).size() == 1u)
                    {
                        ar_name = dep;
                        ar_tensor = ar->params().tensor;
                        break;
                    }
                }
                if (ar_name.empty() || !ar_tensor)
                    return fail("missing replaceable upstream TPAllreduceStage");
            }

            out = CPUPrefillHCSiteDesc{};
            out.ar_name = ar_name;
            out.ar_tensor = ar_tensor;
            out.write_name = write_name;
            out.norm_name = norm_name;
            out.down_name = down_name;
            out.inject_name = inject_name;
            out.act_name = act_name;
            out.up_name = up_name;
            out.read_name = read_name;
            out.read_order_idx = read_order_idx;
            out.fused_write_norm = is_fused_wn;
            if (is_fused_wn)
                out.write_norm_op = std::get<Prim::ResidualWriteBranchRMSNorm>(norm_stage->getParams().operation);
            else
            {
                if (write_stage)
                    out.write_op = std::get<Prim::ResidualWrite>(write_stage->getParams().operation);
                out.norm_op = std::get<Prim::BranchRMSNorm>(norm_stage->getParams().operation);
            }
            out.down_params = down_stage->getParams();
            if (inject_stage)
                out.inject_params = inject_stage->getParams();
            if (act_stage)
                out.act_op = std::get<Prim::ResidualDown>(act_stage->getParams().operation);
            out.up_params = up_stage->getParams();
            out.read_op = *r;
            return true;
        }
    } // namespace

    bool lowerCPUPrefillSequenceParallelHC(
        ComputeGraph &graph,
        const CPUPrefillSPHCConfig &cfg)
    {
        const auto mode = parseCPUSPHCMode();
        if (mode == Qwen4ExpSequenceParallelHCMode::Off)
            return false;
        if (!cfg.device.is_cpu() || !cfg.tp_ctx || cfg.tp_ctx->degree() < 2 ||
            cfg.participant_index < 0 || cfg.participant_index >= cfg.tp_ctx->degree() ||
            cfg.batch_size != 1 || cfg.hidden <= 0 || cfg.has_live_rows_scalar ||
            !cfg.hidden_state || !cfg.hc_write_logits)
        {
            return false;
        }
        // In Auto mode, enable only for same-node zero-copy shared-memory TP
        // with multi-row prefill buckets >= 64 rows. Over cross-host TCP, splitting
        // one AllReduce into ReduceScatter + AllGather doubles network RTTs for
        // tiny HC compute savings.
        if (mode == Qwen4ExpSequenceParallelHCMode::Auto &&
            (cfg.bucket_rows < 64 || !cfg.tp_ctx->hasFastInTeamShmemAllgather()))
            return false;
        if (cfg.bucket_rows < 2)
            return false;

        const auto order = graph.getExecutionOrder();
        // PLE sits at the start of cfg.ple_layer (before layer{ple}_hc_attn_branch_norm), so
        // starting SP-HC at cfg.ple_layer safely lowers layer{ple}_attn_norm and layer{ple}_ffn_norm too.
        const int start_layer = (cfg.ple_layer >= 0) ? cfg.ple_layer : cfg.first_layer;
        if (start_layer >= cfg.last_layer_exclusive)
            return false;

        // Dynamically discover all ResidualRead nodes at layer >= start_layer (plus final output HC read)
        // in strict topological execution order, independent of public terminal naming (e.g. attn_norm/ffn_norm/final_norm).
        using Prim = Qwen4ExpPrimitiveStage;
        std::vector<std::pair<std::string, std::size_t>> candidate_reads;
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            const auto *node = graph.getNode(order[i]);
            if (!node || !node->stage || node->device != cfg.device)
                continue;
            const auto *prim = dynamic_cast<const Prim *>(node->stage.get());
            if (!prim || !std::holds_alternative<Prim::ResidualRead>(prim->getParams().operation))
                continue;
            const auto layer_opt = parseLayerPrefixIndex(order[i]);
            if (layer_opt.has_value() && *layer_opt < start_layer)
                continue;
            candidate_reads.emplace_back(order[i], i);
        }

        std::vector<CPUPrefillHCSiteDesc> sites;
        std::unordered_set<std::string> all_member_names;
        std::string reject_reason;
        for (const auto &[rname, ord_idx] : candidate_reads)
        {
            CPUPrefillHCSiteDesc desc;
            const bool is_final_read = !parseLayerPrefixIndex(rname).has_value();
            if (!discoverCPUPrefillHCSite(graph, order, rname, ord_idx, sites.empty(), cfg, desc, &reject_reason))
            {
                if (is_final_read)
                    break;
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (" << reject_reason << ")");
                return false;
            }
            if (!desc.ar_name.empty())
                all_member_names.insert(desc.ar_name);
            if (!desc.write_name.empty())
                all_member_names.insert(desc.write_name);
            all_member_names.insert(desc.norm_name);
            all_member_names.insert(desc.down_name);
            if (!desc.inject_name.empty())
                all_member_names.insert(desc.inject_name);
            if (!desc.act_name.empty())
                all_member_names.insert(desc.act_name);
            all_member_names.insert(desc.up_name);
            all_member_names.insert(desc.read_name);
            sites.push_back(std::move(desc));
        }

        if (sites.size() < 2u)
        {
            LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                     << " (sites=" << sites.size() << ", candidates=" << candidate_reads.size() << ")");
            return false;
        }

        // Verify strict buffer closure: no non-member node between sites.front() and sites.back()
        // may touch HIDDEN_STATE or QFN_HC_WRITE_LOGITS.
        const std::string &first_member = !sites.front().ar_name.empty()
            ? sites.front().ar_name
            : (!sites.front().write_name.empty() ? sites.front().write_name : sites.front().norm_name);
        const std::size_t first_idx = static_cast<std::size_t>(
            std::distance(order.begin(), std::find(order.begin(), order.end(), first_member)));
        const std::size_t last_idx = sites.back().read_order_idx;
        for (std::size_t i = first_idx; i <= last_idx; ++i)
        {
            const std::string &name = order[i];
            if (all_member_names.count(name))
                continue;
            const auto *node = graph.getNode(name);
            if (node && stageTouchesHCBuffers(node->stage.get()))
            {
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (buffer closure broken by " << name << ")");
                return false;
            }
        }

        // Authenticate exit boundary after sites.back():
        // Case A: final output HC read was lowered -> no downstream node touches HIDDEN_STATE or QFN_HC_WRITE_LOGITS.
        // Case B: --no-mtp trimmed terminal on final layer QSA -> only row (M - 1) is consumed after sites.back().
        const auto back_layer = parseLayerPrefixIndex(sites.back().read_name);
        const bool ends_with_output_hc = !back_layer.has_value();
        if (ends_with_output_hc)
        {
            for (std::size_t i = last_idx + 1u; i < order.size(); ++i)
            {
                const auto *node = graph.getNode(order[i]);
                if (node && stageTouchesHCBuffers(node->stage.get()))
                {
                    LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                             << " (post-output_hc buffer touch by " << order[i] << ")");
                    return false;
                }
            }
            // Publish full [M, 4H] trunk hidden_state at output_hc_read so MTP shifted prefill
            // (which consumes BufferId::HIDDEN_STATE after main prefill) sees exact bit-identical rows.
            sites.back().allgather_trunk_at_exit = true;
        }
        else
        {
            const std::string last_prefix = "layer" + std::to_string(cfg.last_layer_exclusive - 1) + "_";
            const bool is_trimmed_final_qsa =
                (*back_layer == cfg.last_layer_exclusive - 1) &&
                sites.back().inject_params.has_value() &&
                graph.getNode(last_prefix + "trim_hidden_commit") != nullptr &&
                graph.getNode(last_prefix + "trim_gates_stage") != nullptr;
            if (!is_trimmed_final_qsa)
            {
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (exit boundary not output_hc or trimmed final QSA: back=" << sites.back().read_name << ")");
                return false;
            }
            sites.back().broadcast_last_row_at_exit = true;
        }

        sites.front().read_global_write_logits = true;

        // Atomically contract each discovered HC site (+ its optional upstream TPAllreduceStage).
        int lowered_count = 0;
        int fused_q8_count = 0;
        int collective_team_count = 0;
        for (auto &site : sites)
        {
            std::vector<std::string> members;
            if (!site.ar_name.empty())
                members.push_back(site.ar_name);
            if (!site.write_name.empty())
                members.push_back(site.write_name);
            members.push_back(site.norm_name);
            members.push_back(site.down_name);
            if (!site.inject_name.empty())
                members.push_back(site.inject_name);
            if (!site.act_name.empty())
                members.push_back(site.act_name);
            members.push_back(site.up_name);
            members.push_back(site.read_name);

            ContractedCPUSPHCMetadata meta;
            meta.absorb(graph, members);

            const std::unordered_set<std::string> member_set(members.begin(), members.end());
            bool norm_private = !site.norm_name.empty();
            if (norm_private)
            {
                for (const auto &consumer : graph.directConsumersOf(site.norm_name))
                {
                    if (!member_set.count(consumer))
                    {
                        norm_private = false;
                        break;
                    }
                }
            }
            site.norm_out_private = norm_private;

            const std::string terminal_name = site.read_name;
            auto replacement = std::make_unique<RetainedCPUPrefillSPHCStage>(
                cfg.device,
                cfg.tp_ctx,
                cfg.participant_index,
                cfg.tp_ctx->degree(),
                cfg.bucket_rows,
                cfg.hidden,
                std::move(site),
                std::move(meta));
            if (replacement->isFusedQ8AVX512Eligible())
                ++fused_q8_count;
            if (replacement->cpuRetainedTeamMode() == IComputeStage::CPURetainedTeamMode::CollectiveTeam)
                ++collective_team_count;
            const auto addDepIfMissing = [&](const std::string &dst, const std::string &src) {
                if (dst == src)
                    return;
                const auto *n = graph.getNode(dst);
                if (!n)
                    return;
                if (std::find(n->dependencies.begin(), n->dependencies.end(), src) == n->dependencies.end())
                    graph.addDependency(dst, src);
            };
            // Ensure every external dependency of any member reaches terminal_name, and every
            // external consumer of any member (e.g. hc_inject -> next write / trim_gates_stage)
            // depends on terminal_name before bypassing the non-terminal members.
            for (const auto &m : members)
            {
                if (m == terminal_name)
                    continue;
                if (const auto *mnode = graph.getNode(m))
                {
                    for (const auto &dep : mnode->dependencies)
                    {
                        if (!member_set.count(dep))
                            addDepIfMissing(terminal_name, dep);
                    }
                }
                for (const auto &consumer : graph.directConsumersOf(m))
                {
                    if (!member_set.count(consumer))
                        addDepIfMissing(consumer, terminal_name);
                }
            }

            graph.replaceNodeStage(terminal_name, std::move(replacement));
            for (const auto &m : members)
            {
                if (m != terminal_name)
                    graph.removeNodeAndBypass(m);
            }
            ++lowered_count;
        }

        LOG_INFO("[RetainedCPUPrefillSPHCStage] Lowered " << lowered_count
                 << " CPU Sequence-Parallel HC prefill sites (M=" << cfg.bucket_rows
                 << ", TP=" << cfg.tp_ctx->degree()
                 << ", fused_q8=" << fused_q8_count
                 << ", collective_team=" << collective_team_count
                 << ", start_layer=" << start_layer
                 << ", exit=" << (ends_with_output_hc ? "output_hc" : "trimmed_last_row_broadcast") << ")");
        return lowered_count > 0;
    }

    namespace
    {
        struct CPUPrefillPLESiteDesc
        {
            GEMMStage::Params key_params;
            GEMMStage::Params val_params;
            Qwen4ExpPrimitiveStage::BranchRMSNorm key_norm_op;
            Qwen4ExpPrimitiveStage::BranchRMSNorm query_norm_op;
            Qwen4ExpPrimitiveStage::PLEGate gate_op;
            Qwen4ExpPrimitiveStage::BranchRMSNorm conv_norm_op;
            Qwen4ExpPrimitiveStage::PLEConv conv_op;
            bool skip_trunk_allgather = false;
        };

#if defined(__AVX512F__) && defined(__AVX512BW__)
        static inline __m128 pleHsum16x4ExactTreeAVX512(
            __m512 v0, __m512 v1, __m512 v2, __m512 v3) noexcept
        {
            const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
            const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
            const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
            const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));
            __m128 b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
            __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
            __m128 b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
            __m128 b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
            _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
            return _mm_add_ps(_mm_add_ps(b0, b2), _mm_add_ps(b1, b3));
        }

        // Column-outer 4x4 BF16 GEMM helper: packs 4 BF16 columns ONCE into 32 KiB L2-hot
        // contiguous FP32 b_panel, then sweeps all m_tiles purely from L3-resident a_packed
        // (reads 41.9 MB ple_key + ple_value weights from DRAM exactly ONCE instead of 55x).
        static inline void pleBf16ColBlock4SweepAVX512(
            const float *a_packed,
            const uint16_t *weight_bf16_4cols,
            float *out_base,
            int out_stride,
            int col0,
            int row_count,
            int m_tiles,
            int k_steps,
            size_t k_stride) noexcept
        {
            constexpr int kLanes = 256;
            constexpr int kMaxKSteps = 16;
            static constexpr int kTreeOrder16[16] = {
                0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
            alignas(64) float b_panel[16 * kMaxKSteps * 64];
            alignas(64) float fold_stack[4][4][4][16];

            for (int step_idx = 0; step_idx < 16; ++step_idx)
            {
                const int lo = kTreeOrder16[step_idx] * 16;
                for (int step = 0; step < k_steps; ++step)
                {
                    const size_t off = static_cast<size_t>(lo) + static_cast<size_t>(step) * kLanes;
                    float *dst = b_panel + (static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) +
                                            static_cast<size_t>(step)) * 64u;
                    for (int c = 0; c < 4; ++c)
                    {
                        const __m256i raw = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(
                                weight_bf16_4cols + static_cast<size_t>(c) * k_stride + off));
                        const __m512 w = _mm512_castsi512_ps(
                            _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
                        _mm512_store_ps(dst + c * 16, w);
                    }
                }
            }

            const size_t a_tile_floats = static_cast<size_t>(16) * static_cast<size_t>(k_steps) * 64u;
            for (int mt = 0; mt < m_tiles; ++mt)
            {
                const int r0 = mt * 4;
                const int live = std::min(4, row_count - r0);
                const float *ap = a_packed + static_cast<size_t>(mt) * a_tile_floats;

                for (int step_idx = 0; step_idx < 16; ++step_idx)
                {
                    const int fold_levels = __builtin_ctz(~static_cast<unsigned>(step_idx));
                    const float *ap_s = ap + static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) * 64u;
                    const float *bp_s = b_panel + static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) * 64u;
                    __m512 acc[4][4];
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
#pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            acc[r][c] = _mm512_setzero_ps();
                    for (int step = 0; step < k_steps; ++step)
                    {
                        const float *ac = ap_s + static_cast<size_t>(step) * 64u;
                        const float *bc = bp_s + static_cast<size_t>(step) * 64u;
                        const __m512 a0 = _mm512_load_ps(ac + 0);
                        const __m512 a1 = _mm512_load_ps(ac + 16);
                        const __m512 a2 = _mm512_load_ps(ac + 32);
                        const __m512 a3 = _mm512_load_ps(ac + 48);
#pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                        {
                            const __m512 w = _mm512_load_ps(bc + c * 16);
                            acc[0][c] = _mm512_fmadd_ps(a0, w, acc[0][c]);
                            acc[1][c] = _mm512_fmadd_ps(a1, w, acc[1][c]);
                            acc[2][c] = _mm512_fmadd_ps(a2, w, acc[2][c]);
                            acc[3][c] = _mm512_fmadd_ps(a3, w, acc[3][c]);
                        }
                    }
                    if (fold_levels < 4)
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
#pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                            {
                                __m512 cur = acc[r][c];
                                for (int lvl = 0; lvl < fold_levels; ++lvl)
                                    cur = _mm512_add_ps(_mm512_load_ps(fold_stack[lvl][r][c]), cur);
                                _mm512_store_ps(fold_stack[fold_levels][r][c], cur);
                            }
                    }
                    else
                    {
                        for (int r = 0; r < live; ++r)
                        {
                            __m512 s[4];
#pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                            {
                                __m512 cur = acc[r][c];
                                cur = _mm512_add_ps(_mm512_load_ps(fold_stack[0][r][c]), cur);
                                cur = _mm512_add_ps(_mm512_load_ps(fold_stack[1][r][c]), cur);
                                cur = _mm512_add_ps(_mm512_load_ps(fold_stack[2][r][c]), cur);
                                cur = _mm512_add_ps(_mm512_load_ps(fold_stack[3][r][c]), cur);
                                s[c] = cur;
                            }
                            _mm_storeu_ps(
                                out_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(out_stride) + col0,
                                pleHsum16x4ExactTreeAVX512(s[0], s[1], s[2], s[3]));
                        }
                    }
                }
            }
        }
#endif

        class RetainedCPUPrefillSPPLEStage final : public IComputeStage, public IWorkspaceConsumerStage
        {
        public:
            RetainedCPUPrefillSPPLEStage(
                DeviceId device,
                ITPContext *tp_ctx,
                int rank,
                int participants,
                int total_rows,
                int hidden,
                CPUPrefillPLESiteDesc desc,
                ContractedCPUSPHCMetadata meta)
                : IComputeStage(device),
                  tp_ctx_(tp_ctx),
                  rank_(rank),
                  participants_(participants),
                  total_rows_(total_rows),
                  hidden_(hidden),
                  desc_(std::move(desc)),
                  meta_(std::move(meta))
            {
                qwen4exp_kernels_ = llaminar::v2::kernels::KernelFactory::createQwen4Exp(device);
                key_gemm_ = resolveGemm(desc_.key_params);
                val_gemm_ = resolveGemm(desc_.val_params);
                key_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.key_params.B),
                    desc_.key_params.n, desc_.key_params.k, desc_.key_params.transpose_B);
                val_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.val_params.B),
                    desc_.val_params.n, desc_.val_params.k, desc_.val_params.transpose_B);
                const auto *kb = dynamic_cast<const BF16Tensor *>(desc_.key_params.B);
                const auto *vb = dynamic_cast<const BF16Tensor *>(desc_.val_params.B);
                if (kb && vb && key_transpose_b_ && val_transpose_b_ &&
                    hidden_ >= 256 && (hidden_ % 256) == 0 && hidden_ <= 4096)
                {
                    key_bf16_ = reinterpret_cast<const uint16_t *>(kb->typed_data());
                    val_bf16_ = reinterpret_cast<const uint16_t *>(vb->typed_data());
                }
                const auto slice = computeQwen4ExpSPRowSlice(total_rows_, rank_, participants_);
                if (slice.row_start > 0 && slice.row_start < 9)
                    boundary_prior_.resize(static_cast<size_t>(9) * static_cast<size_t>(4 * hidden_));
            }

            std::string name() const override { return "RetainedCPUPrefillSPPLE"; }
            ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
            const char *stageTypeName() const override { return "QWEN4EXP_PLE_CONV"; }
            bool isCollectiveStage() const override { return true; }
            bool requiresAllreduce() const override { return false; }

            StageDumpInfo buildDumpInfoImpl() const override
            {
                StageDumpInfo info;
                info.addScalarInt("retained_cpu_prefill_sp_ple", 1);
                info.addScalarInt("rank", rank_);
                info.addScalarInt("participants", participants_);
                info.addScalarInt("total_rows", total_rows_);
                return info;
            }

            bool supportsBackend(ComputeBackendType backend) const override
            {
                return backend == ComputeBackendType::CPU;
            }

            size_t estimatedFlops() const override { return meta_.estimated_flops; }
            size_t estimatedMemoryBytes() const override { return meta_.estimated_mem_bytes; }
            StageBufferContract bufferContract() const override { return meta_.contract; }
            StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }

            WorkspaceRequirements getWorkspaceRequirements(int m, int n, int k) const override
            {
                (void)m;
                (void)n;
                (void)k;
                return meta_.workspace_reqs;
            }

            IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override { return nullptr; }

            bool execute(IDeviceContext *ctx) override
            {
                if (!ctx || ctx->deviceId() != device() || !tp_ctx_ || !qwen4exp_kernels_ ||
                    !key_gemm_ || !val_gemm_)
                {
                    return false;
                }

                const auto slice = computeQwen4ExpSPRowSlice(total_rows_, rank_, participants_);
                const int row_start = slice.row_start;
                const int row_count = slice.row_count;
                const size_t h = static_cast<size_t>(hidden_);
                const size_t h4 = 4u * h;

                const auto *emb_tensor = dynamic_cast<const TensorBase *>(desc_.key_params.A);
                auto *key_tensor = dynamic_cast<TensorBase *>(desc_.key_params.C);
                auto *val_tensor = dynamic_cast<TensorBase *>(desc_.val_params.C);
                if (!emb_tensor || !key_tensor || !val_tensor)
                    return false;

                float *norm_all = desc_.conv_norm_op.output.tensor->mutable_data();
                float *gated_all = desc_.gate_op.gated.tensor->mutable_data();
                float *trunk_all = desc_.conv_op.output.tensor->mutable_data();
                const float *trunk_in_all = desc_.conv_op.residual.tensor->data();
                if (!norm_all || !gated_all || !trunk_all || !trunk_in_all)
                    return false;

                if (row_count > 0)
                {
                    bool used_fused_bf16_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (key_bf16_ && val_bf16_ &&
                        emb_tensor->native_type() == TensorType::FP32 &&
                        activeISALevel() >= ISALevel::AVX512)
                    {
                        const float *const emb_ptr = emb_tensor->data();
                        const float *const key_gain = desc_.key_norm_op.gain.tensor->data();
                        const float *const query_in_all = desc_.query_norm_op.input.tensor->data();
                        const float *const query_gain = desc_.query_norm_op.gain.tensor->data();
                        const float *const conv_gain = desc_.conv_norm_op.gain.tensor->data();
                        float *const key_out_ptr = key_tensor->mutable_data();
                        float *const val_out_ptr = val_tensor->mutable_data();
                        auto *const q_scratch_tensor = desc_.query_norm_op.output.tensor;
                        const int H = hidden_;
                        const int m_tiles = (row_count + 3) / 4;
                        const size_t a_packed_floats = static_cast<size_t>(m_tiles) * 4u * h;
                        if (emb_ptr && key_gain && query_in_all && query_gain && conv_gain &&
                            key_out_ptr && val_out_ptr && q_scratch_tensor &&
                            q_scratch_tensor->mutable_data() &&
                            q_scratch_tensor->numel() >= a_packed_floats + 16u)
                        {
                            constexpr int kLanes = 256;
                            constexpr int kMaxStackH = 4096;
                            static constexpr int kTreeOrder16[16] = {
                                0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
                            const int k_steps = H / kLanes;
                            const size_t a_tile_floats = static_cast<size_t>(16) * static_cast<size_t>(k_steps) * 64u;
                            const float key_eps = desc_.key_norm_op.epsilon;
                            const float query_eps = desc_.query_norm_op.epsilon;
                            const float conv_eps = desc_.conv_norm_op.epsilon;
                            const float sqrt_h = std::sqrt(static_cast<float>(H));
                            const int val_blocks4 = H / 4;
                            const int total_blocks4 = (5 * H) / 4;
                            const int total_branch_tasks = row_count * 4;
                            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(q_scratch_tensor->mutable_data());
                            float *const a_packed = reinterpret_cast<float *>((raw_addr + 63u) & ~uintptr_t(63u));

                            auto fused_ple_work = [&]()
                            {
                                // Phase 1: Pack [row_count, H] embeddings ONCE into arena-owned scratch (1.8 MB L3-resident).
#pragma omp for schedule(static)
                                for (int mt = 0; mt < m_tiles; ++mt)
                                {
                                    const int r0 = mt * 4;
                                    const int live = std::min(4, row_count - r0);
                                    float *ap = a_packed + static_cast<size_t>(mt) * a_tile_floats;
                                    for (int step_idx = 0; step_idx < 16; ++step_idx)
                                    {
                                        const int lo = kTreeOrder16[step_idx] * 16;
                                        for (int step = 0; step < k_steps; ++step)
                                        {
                                            const size_t off =
                                                static_cast<size_t>(lo) + static_cast<size_t>(step) * kLanes;
                                            float *dst =
                                                ap + (static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) +
                                                      static_cast<size_t>(step)) * 64u;
                                            for (int r = 0; r < live; ++r)
                                            {
                                                _mm512_store_ps(
                                                    dst + r * 16,
                                                    _mm512_loadu_ps(
                                                        emb_ptr + static_cast<size_t>(row_start + r0 + r) * h + off));
                                            }
                                            for (int r = live; r < 4; ++r)
                                                _mm512_store_ps(dst + r * 16, _mm512_setzero_ps());
                                        }
                                    }
                                }

                                // Phase 2: Column-outer exact 256-lane BF16 GEMM across ple_value + ple_key.
                                // Streams all 41.9 MB of BF16 weights from DRAM exactly ONCE!
#pragma omp for schedule(static)
                                for (int cb = 0; cb < total_blocks4; ++cb)
                                {
                                    if (cb < val_blocks4)
                                    {
                                        const int col0 = cb * 4;
                                        pleBf16ColBlock4SweepAVX512(
                                            a_packed,
                                            val_bf16_ + static_cast<size_t>(col0) * h,
                                            val_out_ptr, H, col0, row_count, m_tiles, k_steps, h);
                                    }
                                    else
                                    {
                                        const int col0 = (cb - val_blocks4) * 4;
                                        pleBf16ColBlock4SweepAVX512(
                                            a_packed,
                                            key_bf16_ + static_cast<size_t>(col0) * h,
                                            key_out_ptr, 4 * H, col0, row_count, m_tiles, k_steps, h);
                                    }
                                }

                                // Phase 3: Fused key_norm + query_norm + pleGate + conv_norm in L1d.
                                alignas(64) float tile_qnorm[kMaxStackH];
                                alignas(64) float partial[256];
#pragma omp for schedule(static)
                                for (int task = 0; task < total_branch_tasks; ++task)
                                {
                                    const int r = task >> 2;
                                    const int br = task & 3;
                                    const int rg = row_start + r;
                                    float *k_row = key_out_ptr + static_cast<size_t>(r) * h4 + static_cast<size_t>(br) * h;
                                    const float *v_row = val_out_ptr + static_cast<size_t>(r) * h;
                                    const float *q_src = query_in_all + static_cast<size_t>(rg) * h4 + static_cast<size_t>(br) * h;
                                    float *gated_dst = gated_all + static_cast<size_t>(rg) * h4 + static_cast<size_t>(br) * h;
                                    float *norm_dst = norm_all + static_cast<size_t>(rg) * h4 + static_cast<size_t>(br) * h;

                                    qwen4exp::cpu_detail::normalizeBranch(
                                        H, key_eps, k_row, key_gain + static_cast<size_t>(br) * h, k_row, 16);
                                    qwen4exp::cpu_detail::normalizeBranch(
                                        H, query_eps, q_src, query_gain + static_cast<size_t>(br) * h, tile_qnorm, 16);

                                    __m512 acc[16];
                                    for (int j = 0; j < 16; ++j)
                                        acc[j] = _mm512_setzero_ps();
                                    for (int seg = 0; seg < H; seg += 256)
                                    {
                                        for (int j = 0; j < 16; ++j)
                                        {
                                            acc[j] = _mm512_fmadd_ps(
                                                _mm512_loadu_ps(k_row + seg + j * 16),
                                                _mm512_load_ps(tile_qnorm + seg + j * 16),
                                                acc[j]);
                                        }
                                    }
                                    // Exact 0-ULP pairwise tree reduction matching stride = 128, 64, 32, 16, 8, 4, 2, 1.
                                    for (int j = 0; j < 8; ++j) acc[j] = _mm512_add_ps(acc[j], acc[j + 8]);
                                    for (int j = 0; j < 4; ++j) acc[j] = _mm512_add_ps(acc[j], acc[j + 4]);
                                    for (int j = 0; j < 2; ++j) acc[j] = _mm512_add_ps(acc[j], acc[j + 2]);
                                    _mm512_store_ps(partial, _mm512_add_ps(acc[0], acc[1]));
                                    for (int stride = 8; stride > 0; stride /= 2)
                                        for (int lane = 0; lane < stride; ++lane)
                                            partial[lane] += partial[lane + stride];
                                    const float similarity = partial[0] / sqrt_h;
                                    const float sign = similarity > 0.0f ? 1.0f : (similarity < 0.0f ? -1.0f : 0.0f);
                                    const float gate = 1.0f / (1.0f + std::exp(-(sign * std::sqrt(std::max(std::abs(similarity), 1e-6f)))));
                                    const __m512 vg = _mm512_set1_ps(gate);
                                    for (int ch = 0; ch < H; ch += 16)
                                        _mm512_storeu_ps(gated_dst + ch, _mm512_mul_ps(vg, _mm512_loadu_ps(v_row + ch)));

                                    qwen4exp::cpu_detail::normalizeBranch(
                                        H, conv_eps, gated_dst, conv_gain + static_cast<size_t>(br) * h, norm_dst, 16);
                                }
                            };
                            OMP_WORKSHARE_REGION(fused_ple_work);
                            used_fused_bf16_avx512 = true;
                        }
                    }
#endif
                    if (!used_fused_bf16_avx512)
                    {
                        const qwen4exp::RowExtent extent{row_count, nullptr};
                        if (!key_gemm_->multiply_tensor(
                                emb_tensor, key_tensor, row_count, desc_.key_params.n, desc_.key_params.k,
                                key_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace(),
                                /*activation_row_offset=*/row_start))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPPLEStage] ple_key GEMM failed");
                            return false;
                        }
                        if (!val_gemm_->multiply_tensor(
                                emb_tensor, val_tensor, row_count, desc_.val_params.n, desc_.val_params.k,
                                val_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace(),
                                /*activation_row_offset=*/row_start))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPPLEStage] ple_value GEMM failed");
                            return false;
                        }

                        float *key_ptr = desc_.key_norm_op.output.tensor->mutable_data();
                        const float *key_in = desc_.key_norm_op.input.tensor->data();
                        qwen4exp_kernels_->branchRMSNorm(
                            {extent, desc_.key_norm_op.hidden, desc_.key_norm_op.epsilon,
                             key_in, desc_.key_norm_op.gain.tensor->data(), key_ptr},
                            nullptr);

                        const float *q_in =
                            desc_.query_norm_op.input.tensor->data() + static_cast<size_t>(row_start) * h4;
                        float *q_out = desc_.query_norm_op.output.tensor->mutable_data();
                        qwen4exp_kernels_->branchRMSNorm(
                            {extent, desc_.query_norm_op.hidden, desc_.query_norm_op.epsilon,
                             q_in, desc_.query_norm_op.gain.tensor->data(), q_out},
                            nullptr);

                        float *gated_slice = gated_all + static_cast<size_t>(row_start) * h4;
                        qwen4exp_kernels_->pleGate(
                            {extent, desc_.gate_op.hidden,
                             desc_.gate_op.normalizedKey.tensor->data(),
                             desc_.gate_op.normalizedQuery.tensor->data(),
                             desc_.gate_op.value.tensor->data(),
                             gated_slice},
                            nullptr);

                        float *norm_slice = norm_all + static_cast<size_t>(row_start) * h4;
                        qwen4exp_kernels_->branchRMSNorm(
                            {extent, desc_.conv_norm_op.hidden, desc_.conv_norm_op.epsilon,
                             gated_slice, desc_.conv_norm_op.gain.tensor->data(), norm_slice},
                            nullptr);
                    }
                }

                // Publish complete normalized [total_rows, 4*H] for causal 9-tap dilated conv & commit.
                if (!tp_ctx_->allgatherRowSlicesFloats(norm_all, total_rows_, static_cast<int>(h4)))
                {
                    LOG_ERROR("[RetainedCPUPrefillSPPLEStage] normalized allgatherRowSlicesFloats failed");
                    return false;
                }

                if (row_count > 0)
                {
                    const qwen4exp::RowExtent extent{row_count, nullptr};
                    const float *prior_ptr = desc_.conv_op.priorHistory.tensor->data();
                    if (row_start >= 9)
                    {
                        prior_ptr = norm_all + static_cast<size_t>(row_start - 9) * h4;
                    }
                    else if (row_start > 0)
                    {
                        const int keep_prior = 9 - row_start;
                        std::memcpy(
                            boundary_prior_.data(),
                            prior_ptr + static_cast<size_t>(row_start) * h4,
                            static_cast<size_t>(keep_prior) * h4 * sizeof(float));
                        std::memcpy(
                            boundary_prior_.data() + static_cast<size_t>(keep_prior) * h4,
                            norm_all,
                            static_cast<size_t>(row_start) * h4 * sizeof(float));
                        prior_ptr = boundary_prior_.data();
                    }

                    qwen4exp_kernels_->pleConv(
                        {extent, desc_.conv_op.channels,
                         norm_all + static_cast<size_t>(row_start) * h4,
                         prior_ptr,
                         desc_.conv_op.weights.tensor->data(),
                         gated_all + static_cast<size_t>(row_start) * h4,
                         trunk_in_all + static_cast<size_t>(row_start) * h4,
                         trunk_all + static_cast<size_t>(row_start) * h4},
                        nullptr);
                }

                if (!desc_.skip_trunk_allgather)
                {
                    if (!tp_ctx_->allgatherRowSlicesFloats(trunk_all, total_rows_, static_cast<int>(h4)))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPPLEStage] trunk allgatherRowSlicesFloats failed");
                        return false;
                    }
                }

                return true;
            }

        private:
            static ITensorGemm *resolveGemm(const GEMMStage::Params &p)
            {
                if (!p.prepared_store || !p.prepared_ref.has_value())
                    return nullptr;
                return p.output_range.empty()
                    ? p.prepared_store->gemmKernel(*p.prepared_ref)
                    : p.prepared_store->slicedGemmKernel(*p.prepared_ref, p.output_range.start, p.output_range.end);
            }

            ITPContext *tp_ctx_ = nullptr;
            int rank_ = 0;
            int participants_ = 1;
            int total_rows_ = 0;
            int hidden_ = 0;
            CPUPrefillPLESiteDesc desc_;
            ContractedCPUSPHCMetadata meta_;
            std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
            ITensorGemm *key_gemm_ = nullptr;
            ITensorGemm *val_gemm_ = nullptr;
            const uint16_t *key_bf16_ = nullptr;
            const uint16_t *val_bf16_ = nullptr;
            bool key_transpose_b_ = false;
            bool val_transpose_b_ = false;
            std::vector<float> boundary_prior_;
        };
    } // namespace

    bool lowerCPUPrefillSequenceParallelPLE(
        ComputeGraph &graph,
        const std::string &ple_prefix,
        const CPUPrefillSPHCConfig &cfg)
    {
        const auto mode = parseCPUSPHCMode();
        if (mode == Qwen4ExpSequenceParallelHCMode::Off)
            return false;
        if (!cfg.device.is_cpu() || !cfg.tp_ctx || cfg.tp_ctx->degree() < 2 ||
            cfg.participant_index < 0 || cfg.participant_index >= cfg.tp_ctx->degree() ||
            cfg.batch_size != 1 || cfg.hidden <= 0 || cfg.has_live_rows_scalar ||
            ple_prefix.empty())
        {
            return false;
        }
        if (mode == Qwen4ExpSequenceParallelHCMode::Auto &&
            (cfg.bucket_rows < 64 || !cfg.tp_ctx->hasFastInTeamShmemAllgather()))
            return false;
        if (cfg.bucket_rows < 2)
            return false;

        using Prim = Qwen4ExpPrimitiveStage;
        const std::string key_name = ple_prefix + "key";
        const std::string val_name = ple_prefix + "value";
        const std::string kn_name = ple_prefix + "key_norm";
        const std::string qn_name = ple_prefix + "query_norm";
        const std::string gate_name = ple_prefix + "gate";
        const std::string cn_name = ple_prefix + "conv_norm";
        const std::string conv_name = ple_prefix + "convolution";

        const auto *key_node = graph.getNode(key_name);
        const auto *val_node = graph.getNode(val_name);
        const auto *kn_node = graph.getNode(kn_name);
        const auto *qn_node = graph.getNode(qn_name);
        const auto *gate_node = graph.getNode(gate_name);
        const auto *cn_node = graph.getNode(cn_name);
        const auto *conv_node = graph.getNode(conv_name);

        const auto *key_st = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
        const auto *val_st = val_node ? dynamic_cast<const GEMMStage *>(val_node->stage.get()) : nullptr;
        const auto *kn_st = kn_node ? dynamic_cast<const Prim *>(kn_node->stage.get()) : nullptr;
        const auto *qn_st = qn_node ? dynamic_cast<const Prim *>(qn_node->stage.get()) : nullptr;
        const auto *gate_st = gate_node ? dynamic_cast<const Prim *>(gate_node->stage.get()) : nullptr;
        const auto *cn_st = cn_node ? dynamic_cast<const Prim *>(cn_node->stage.get()) : nullptr;
        const auto *conv_st = conv_node ? dynamic_cast<const Prim *>(conv_node->stage.get()) : nullptr;
        if (!key_st || !val_st || !kn_st || !qn_st || !gate_st || !cn_st || !conv_st)
            return false;

        const auto *kn_op = std::get_if<Prim::BranchRMSNorm>(&kn_st->getParams().operation);
        const auto *qn_op = std::get_if<Prim::BranchRMSNorm>(&qn_st->getParams().operation);
        const auto *gate_op = std::get_if<Prim::PLEGate>(&gate_st->getParams().operation);
        const auto *cn_op = std::get_if<Prim::BranchRMSNorm>(&cn_st->getParams().operation);
        const auto *conv_op = std::get_if<Prim::PLEConv>(&conv_st->getParams().operation);
        if (!kn_op || !qn_op || !gate_op || !cn_op || !conv_op)
            return false;

        const auto &kp = key_st->getParams();
        const auto &vp = val_st->getParams();
        const auto validPleGemm = [&](const GEMMStage::Params &p, int expected_n) -> bool {
            return p.device_id == cfg.device && p.m == cfg.bucket_rows &&
                   p.n == expected_n && p.k == cfg.hidden &&
                   !p.needs_allreduce && p.output_range.empty() &&
                   !p.force_decode_equivalent_verifier_prefill && !p.verifier_row_range &&
                   !p.request_rows && !p.projection_row_work &&
                   !p.bias && !p.bias_tensor && p.alpha == 1.0f && p.beta == 0.0f &&
                   p.prepared_store && p.prepared_ref && p.prepared_store->contains(*p.prepared_ref);
        };
        if (!validPleGemm(kp, 4 * cfg.hidden) || !validPleGemm(vp, cfg.hidden) || kp.A != vp.A)
            return false;

        const auto validRows = [&](const Qwen4ExpStageRows &r) {
            return r.capacity == cfg.bucket_rows && !r.liveRows.has_value();
        };
        if (!validRows(kn_st->getParams().rows) || !validRows(qn_st->getParams().rows) ||
            !validRows(gate_st->getParams().rows) || !validRows(cn_st->getParams().rows) ||
            !validRows(conv_st->getParams().rows))
        {
            return false;
        }
        if (kn_op->hidden != cfg.hidden || qn_op->hidden != cfg.hidden ||
            gate_op->hidden != cfg.hidden || cn_op->hidden != cfg.hidden ||
            conv_op->channels != 4 * cfg.hidden ||
            kn_op->input.tensor != kp.C || kn_op->output.tensor != kp.C ||
            kn_op->input.byteOffset != 0u || kn_op->output.byteOffset != 0u ||
            qn_op->input.byteOffset != 0u || qn_op->output.byteOffset != 0u ||
            gate_op->normalizedKey.tensor != kn_op->output.tensor ||
            gate_op->normalizedQuery.tensor != qn_op->output.tensor ||
            gate_op->value.tensor != vp.C ||
            cn_op->input.tensor != gate_op->gated.tensor ||
            conv_op->normalized.tensor != cn_op->output.tensor ||
            conv_op->gated.tensor != gate_op->gated.tensor ||
            conv_op->normalized.byteOffset != 0u || conv_op->priorHistory.byteOffset != 0u ||
            conv_op->gated.byteOffset != 0u || conv_op->residual.byteOffset != 0u ||
            conv_op->output.byteOffset != 0u ||
            kn_op->single_q8 || qn_op->single_q8 || cn_op->single_q8)
        {
            return false;
        }

        if (graph.directConsumersOf(key_name) != std::vector<std::string>{kn_name} ||
            graph.directConsumersOf(val_name) != std::vector<std::string>{gate_name} ||
            graph.directConsumersOf(kn_name) != std::vector<std::string>{gate_name} ||
            graph.directConsumersOf(qn_name) != std::vector<std::string>{gate_name} ||
            graph.directConsumersOf(gate_name) != std::vector<std::string>{cn_name})
        {
            return false;
        }

        const std::vector<std::string> members = {
            key_name, val_name, kn_name, qn_name, gate_name, cn_name, conv_name};
        ContractedCPUSPHCMetadata meta;
        meta.absorb(graph, members);

        // Self-verify whether downstream HIDDEN_STATE stays strictly row-sharded into SP-HC:
        // if layer{ple_layer}_attn_norm is already a RetainedCPUPrefillSPHCStage and no intermediate
        // node between conv_name and that SP-HC entry touches HIDDEN_STATE, skip the 14.3 MB trunk AG.
        bool skip_trunk_allgather = false;
#ifndef ENABLE_PIPELINE_SNAPSHOTS
        if (cfg.ple_layer >= 0)
        {
            const std::string next_hc = "layer" + std::to_string(cfg.ple_layer) + "_attn_norm";
            const auto *next_node = graph.getNode(next_hc);
            if (next_node && dynamic_cast<const RetainedCPUPrefillSPHCStage *>(next_node->stage.get()) != nullptr)
            {
                const auto order = graph.getExecutionOrder();
                const auto it_conv = std::find(order.begin(), order.end(), conv_name);
                const auto it_next = std::find(order.begin(), order.end(), next_hc);
                if (it_conv != order.end() && it_next != order.end() && it_conv < it_next)
                {
                    bool clean_between = true;
                    for (auto it = it_conv + 1; it != it_next; ++it)
                    {
                        const auto *mid = graph.getNode(*it);
                        if (mid && stageTouchesBuffer(mid->stage.get(), BufferId::HIDDEN_STATE))
                        {
                            clean_between = false;
                            break;
                        }
                    }
                    skip_trunk_allgather = clean_between;
                }
            }
        }
#endif

        CPUPrefillPLESiteDesc desc{
            .key_params = kp,
            .val_params = vp,
            .key_norm_op = *kn_op,
            .query_norm_op = *qn_op,
            .gate_op = *gate_op,
            .conv_norm_op = *cn_op,
            .conv_op = *conv_op,
            .skip_trunk_allgather = skip_trunk_allgather,
        };

        auto replacement = std::make_unique<RetainedCPUPrefillSPPLEStage>(
            cfg.device,
            cfg.tp_ctx,
            cfg.participant_index,
            cfg.tp_ctx->degree(),
            cfg.bucket_rows,
            cfg.hidden,
            std::move(desc),
            std::move(meta));

        const std::unordered_set<std::string> member_set(members.begin(), members.end());
        const auto addDepIfMissing = [&](const std::string &dst, const std::string &src) {
            if (dst == src)
                return;
            const auto *n = graph.getNode(dst);
            if (!n)
                return;
            if (std::find(n->dependencies.begin(), n->dependencies.end(), src) == n->dependencies.end())
                graph.addDependency(dst, src);
        };
        for (const auto &m : members)
        {
            if (m == conv_name)
                continue;
            if (const auto *mnode = graph.getNode(m))
            {
                for (const auto &dep : mnode->dependencies)
                {
                    if (!member_set.count(dep))
                        addDepIfMissing(conv_name, dep);
                }
            }
            for (const auto &consumer : graph.directConsumersOf(m))
            {
                if (!member_set.count(consumer))
                    addDepIfMissing(consumer, conv_name);
            }
        }

        graph.replaceNodeStage(conv_name, std::move(replacement));
        for (const auto &m : members)
        {
            if (m != conv_name)
                graph.removeNodeAndBypass(m);
        }

        LOG_INFO("[RetainedCPUPrefillSPPLEStage] Lowered CPU Sequence-Parallel PLE prefill (prefix="
                 << ple_prefix << ", M=" << cfg.bucket_rows
                 << ", TP=" << cfg.tp_ctx->degree()
                 << ", skip_trunk_ag=" << (skip_trunk_allgather ? "true" : "false") << ")");
        return true;
    }
} // namespace llaminar2
