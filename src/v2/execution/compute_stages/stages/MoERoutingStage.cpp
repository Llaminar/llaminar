/**
 * @file MoERoutingStage.cpp
 * @brief Participant-local routing and phase-tagged executed-work publication.
 *
 * CPU routing publishes whole invocation demand while its row geometry and
 * top-k results are live. This evidence never changes KV, sampler or accepted
 * token state. GPU routing stays device-owned or uses an explicitly declared
 * heterogeneous ticket boundary; no host readback is introduced here.
 */

#ifdef HAVE_ROCM
#include "kernels/rocm/moe/ROCmMoEKernel.h"
#endif
#include "MoERoutingStage.h"
#include "../../../collective/ITPContext.h"
#include "../../../memory/CPURouterQ8StorageLayout.h"
#include "../../../kernels/cpu/moe/CPUMoEKernel.h"
#include "../../../kernels/cpu/primitives/GPUAlignedExpertQ8Primitives.h"
#include "../../../kernels/cpu/primitives/SoftmaxPrimitives_New.h"
#include "../../../kernels/cpu/primitives/VectorPrimitives.h"
#include "../../../models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "MoEDeviceRebalanceStage.h"
#include "../../../kernels/KernelFactory.h"
#include "../../../kernels/IMoEKernel.h"
#include "../../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../../execution/moe/MoEWorkspaceRequirements.h"
#include "../../../execution/local_execution/device/DeviceWorkspaceManager.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../tensors/GpuTensorView.h"
#include "../../../tensors/Tensors.h"
#include "../../../transfer/TransferEngine.h"
#include "../../../utils/Assertions.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/DebugEnv.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace llaminar2
{

    // Alias for fully-qualified KernelFactory access
    using KernelFactory = llaminar::v2::kernels::KernelFactory;

    namespace
    {
        bool supportsGroupedPrefillExecutionBackend(DeviceId device)
        {
#if !defined(HAVE_ROCM) && !defined(HAVE_CUDA)
            (void)device;
            return false;
#else
#if defined(HAVE_ROCM)
            if (device.is_rocm())
                return true;
#endif
#if defined(HAVE_CUDA)
            if (device.is_cuda())
                return true;
#endif
            return false;
#endif
        }

        bool supportsGroupedPrefillGraphCaptureBackend(DeviceId device)
        {
            return supportsGroupedPrefillExecutionBackend(device);
        }

        bool supportsDeviceRoutedDecodeGraphCaptureBackend(DeviceId device)
        {
#if !defined(HAVE_ROCM) && !defined(HAVE_CUDA)
            (void)device;
            return false;
#else
            const auto &rocm = debugEnv().rocm;
            if (!rocm.moe_grouped_decode || !rocm.moe_device_routed_decode)
                return false;
#if defined(HAVE_ROCM)
            if (device.is_rocm())
                return true;
#endif
#if defined(HAVE_CUDA)
            if (device.is_cuda())
                return true;
#endif
            return false;
#endif
        }

#if defined(__AVX512F__) && defined(__AVX512BW__)
        /// Exact 16->8->4->2->1 SIMD horizontal binary-tree reduction for 4 columns
        /// simultaneously (0-ULP bit-identical to device_fp32_contract::add).
        static inline __m128 hsum16x4ExactTreeAVX512(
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

        /**
         * @brief Zero-call, zero-vzeroupper AVX-512 GPU-aligned Q8_1 quantization of two 32-float blocks.
         *
         * Bit-identical to `cpu::gpu_aligned_expert_q8::quantizeTwoBlocks` on every finite,
         * subnormal, infinite, and NaN FP32 input: keeps all 64 floats live in ZMM registers,
         * clamps scales branchlessly via SSE min/max (zero libm PLT calls), converts both scales
         * to binary16 via one F16C `vcvtps2ph`, and uses the compile-time reciprocal LUT.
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

            // x86 vmaxps(a, b) returns b when a is NaN, matching fmaxf(0x1p-24f, raw) identically.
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

        /**
         * @brief Single-team 2D L2-blocked Sequence-Parallel CPU prefill router.
         *
         * Fuses all three CPU routing phases into ONE OMP_WORKSHARE_REGION:
         *   1. Inlined zero-vzeroupper AVX-512 Q8_1 quantization of all `seq_len` hidden rows
         *      while packing owned rows into L3-hot `a_packed` in exact 256-lane tree order
         *      (applying `HalfRNE` once instead of `num_experts/4` times).
         *   2. 2D cache-line-aligned `(M_groups x N_groups)` L2-blocked 4x4 AVX-512 exact
         *      256-lane binary-tree FP16/BF16 matmul: keeps each thread's `a_packed` slice
         *      L2-resident (~256 KiB), unpacks each 4-expert `b_panel` ONCE per M-group
         *      (8x less gate traffic and 16x less A traffic), and eliminates false sharing
         *      on `logits_buf` (16-expert / 64-byte aligned column partitions).
         *   3. Parallel L2-hot `softmax_row_fp32` + `partial_sort` top-k + route packing.
         *
         * Strictly 0-ULP bit-identical to CPUMoEKernel::routePrepared + quantizeRouterQ8Rows.
         */
        template <TensorType WeightType, bool HalfRNE>
        void runFusedSPRouterAVX512(
            const float *hidden,
            const uint16_t *gate_u16,
            Q8_1Block *q8_dst,
            float *a_packed_aligned,
            float *logits_buf,
            float *packed_all,
            float *snapshot_logits_out,
            int seq_len,
            int row_start,
            int row_count,
            int d_model,
            int num_experts,
            int top_k,
            bool norm_topk_prob)
        {
            static_assert(WeightType == TensorType::FP16 || WeightType == TensorType::BF16);
            constexpr int kLanes = 256;
            constexpr int kMaxKSteps = 16;       // d_model <= 4096
            constexpr int kMaxStackExperts = 512;
            static constexpr int kTreeOrder16[16] = {
                0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

            const int k_steps = d_model / kLanes;
            const int blocks_per_row = d_model / Q8_1Block::BLOCK_SIZE;
            const size_t k_stride = static_cast<size_t>(d_model);
            const size_t packed_width = static_cast<size_t>(top_k) * 2u;
            const int m_tiles = (row_count + 3) / 4;
            const int col_blocks = num_experts / 4;
            const int non_owned_rows = seq_len - row_count;
            const size_t mt_stride_floats = static_cast<size_t>(4 * d_model);

            auto quantize_row = [&](int global_row) __attribute__((always_inline))
            {
                const float *row_src = hidden + static_cast<size_t>(global_row) * k_stride;
                Q8_1Block *row_q8 = q8_dst + static_cast<size_t>(global_row) * static_cast<size_t>(blocks_per_row);
                for (int blk = 0; blk < blocks_per_row; blk += 2)
                {
                    quantizeGPUAlignedTwoBlocksAVX512(
                        row_src + static_cast<size_t>(blk) * Q8_1Block::BLOCK_SIZE,
                        row_q8[blk],
                        row_q8[blk + 1]);
                }
            };

            auto team_work = [&]()
            {
                // Phase 1a (nowait): Quantize peer-owned rows into q8_dst.
#pragma omp for schedule(static) nowait
                for (int i = 0; i < non_owned_rows; ++i)
                {
                    const int global_row = (i < row_start) ? i : (i + row_count);
                    quantize_row(global_row);
                }

                // Phase 1b: Quantize owned rows and pack once into L3-hot a_packed in exact tree order.
#pragma omp for schedule(static)
                for (int mt = 0; mt < m_tiles; ++mt)
                {
                    const int r0 = mt * 4;
                    const int live = std::min(4, row_count - r0);
                    for (int r = 0; r < live; ++r)
                        quantize_row(row_start + r0 + r);

                    float *const ap_mt = a_packed_aligned + static_cast<size_t>(mt) * mt_stride_floats;
                    for (int step_idx = 0; step_idx < 16; ++step_idx)
                    {
                        const int lane_offset = kTreeOrder16[step_idx] * 16;
                        for (int step = 0; step < k_steps; ++step)
                        {
                            const size_t off =
                                static_cast<size_t>(lane_offset) + static_cast<size_t>(step) * kLanes;
                            float *dst =
                                ap_mt + (static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) +
                                         static_cast<size_t>(step)) * 64u;
                            for (int r = 0; r < live; ++r)
                            {
                                __m512 v = _mm512_loadu_ps(
                                    hidden + static_cast<size_t>(row_start + r0 + r) * k_stride + off);
                                if constexpr (HalfRNE)
                                {
                                    v = _mm512_cvtph_ps(
                                        _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                                }
                                _mm512_store_ps(dst + r * 16, v);
                            }
                            for (int r = live; r < 4; ++r)
                                _mm512_store_ps(dst + r * 16, _mm512_setzero_ps());
                        }
                    }
                }
                // Implicit barrier publishes a_packed_aligned.

                // Phase 2: 2D L2-blocked cache-line-aligned 4x4 AVX-512 exact binary-tree GEMM.
                // Choose (best_mg x best_ng) minimizing L3 traffic while keeping each core's
                // a_packed tile L2-resident (<= 512 KiB) and 16-expert (64B) aligned in logits_buf.
                const int tid = omp_get_thread_num();
                const int nt = std::max(1, omp_get_num_threads());
                const int n_cl = std::max(1, col_blocks / 4);
                int best_mg = 1, best_ng = 1;
                if (m_tiles > 0 && col_blocks > 0)
                {
                    double best_score = 1e30;
                    const double a_bytes = static_cast<double>(m_tiles) * static_cast<double>(mt_stride_floats) * sizeof(float);
                    const double b_bytes = static_cast<double>(num_experts) * static_cast<double>(d_model) * sizeof(uint16_t);
                    const int max_ng = std::min(n_cl, std::min(nt, 8));
                    for (int ng = 1; ng <= max_ng; ++ng)
                    {
                        const int mg_base = std::max(1, nt / ng);
                        const int candidates[2] = {std::min(m_tiles, mg_base), std::min(m_tiles, mg_base + 1)};
                        for (int ci = 0; ci < 2; ++ci)
                        {
                            const int mg = candidates[ci];
                            if (mg < 1)
                                continue;
                            const int tasks = mg * ng;
                            const int max_per_t = (tasks + nt - 1) / nt;
                            const double imbalance = static_cast<double>(max_per_t) * static_cast<double>(nt) / static_cast<double>(tasks);
                            const double a_tile_kb = a_bytes / (static_cast<double>(mg) * 1024.0);
                            const double l3_mb = (static_cast<double>(ng) * a_bytes + static_cast<double>(mg) * b_bytes) / (1024.0 * 1024.0);
                            const double l2_pen = (a_tile_kb > 512.0) ? (1.0 + (a_tile_kb - 512.0) / 512.0) : 1.0;
                            const double score = imbalance * (10.0 + l3_mb) * l2_pen;
                            if (score < best_score)
                            {
                                best_score = score;
                                best_mg = mg;
                                best_ng = ng;
                            }
                        }
                    }
                }
                const int total_tasks = (m_tiles > 0 && col_blocks > 0) ? (best_mg * best_ng) : 0;
                const int task_begin = (total_tasks * tid) / nt;
                const int task_end = (total_tasks * (tid + 1)) / nt;
                alignas(64) float b_panel[16 * kMaxKSteps * 64];
                alignas(64) float fold_stack[4][4][4][16];

                for (int task = task_begin; task < task_end; ++task)
                {
                    const int mg_idx = task / best_ng;
                    const int ng_idx = task % best_ng;
                    const int mt_begin = (m_tiles * mg_idx) / best_mg;
                    const int mt_end = (m_tiles * (mg_idx + 1)) / best_mg;
                    if (mt_begin >= mt_end)
                        continue;
                    const int cb_begin = (ng_idx == 0) ? 0 : ((n_cl * ng_idx) / best_ng) * 4;
                    const int cb_end = (ng_idx + 1 == best_ng) ? col_blocks : ((n_cl * (ng_idx + 1)) / best_ng) * 4;

                    for (int cb = cb_begin; cb < cb_end; ++cb)
                    {
                        const int col0 = cb * 4;
                        const uint16_t *const bs[4] = {
                            gate_u16 + static_cast<size_t>(col0 + 0) * k_stride,
                            gate_u16 + static_cast<size_t>(col0 + 1) * k_stride,
                            gate_u16 + static_cast<size_t>(col0 + 2) * k_stride,
                            gate_u16 + static_cast<size_t>(col0 + 3) * k_stride,
                        };

                        // Unpack 4 expert columns ONCE into 32 KiB L1/L2-hot contiguous FP32 b_panel.
                        for (int step_idx = 0; step_idx < 16; ++step_idx)
                        {
                            const int lane_offset = kTreeOrder16[step_idx] * 16;
                            for (int step = 0; step < k_steps; ++step)
                            {
                                const size_t boff =
                                    static_cast<size_t>(lane_offset) + static_cast<size_t>(step) * kLanes;
                                float *dst =
                                    b_panel + (static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) +
                                               static_cast<size_t>(step)) * 64u;
#pragma GCC unroll 4
                                for (int c = 0; c < 4; ++c)
                                {
                                    const __m256i raw = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i *>(bs[c] + boff));
                                    __m512 w;
                                    if constexpr (WeightType == TensorType::FP16)
                                        w = _mm512_cvtph_ps(raw);
                                    else
                                        w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
                                    _mm512_store_ps(dst + c * 16, w);
                                }
                            }
                        }

                        for (int mt = mt_begin; mt < mt_end; ++mt)
                        {
                            const int r0 = mt * 4;
                            const int live = std::min(4, row_count - r0);
                            const float *const ap_mt = a_packed_aligned + static_cast<size_t>(mt) * mt_stride_floats;

                            for (int step_idx = 0; step_idx < 16; ++step_idx)
                            {
                                const int fold_levels = __builtin_ctz(~static_cast<unsigned>(step_idx));
                                const size_t s_off = static_cast<size_t>(step_idx) * static_cast<size_t>(k_steps) * 64u;
                                const float *const ap_s = ap_mt + s_off;
                                const float *const bp_s = b_panel + s_off;

                                __m512 acc[4][4];
#pragma GCC unroll 4
                                for (int r = 0; r < 4; ++r)
#pragma GCC unroll 4
                                    for (int c = 0; c < 4; ++c)
                                        acc[r][c] = _mm512_setzero_ps();

                                for (int step = 0; step < k_steps; ++step)
                                {
                                    const float *const ac = ap_s + static_cast<size_t>(step) * 64u;
                                    const float *const bc = bp_s + static_cast<size_t>(step) * 64u;
                                    const __m512 a0 = _mm512_load_ps(ac +  0);
                                    const __m512 a1 = _mm512_load_ps(ac + 16);
                                    const __m512 a2 = _mm512_load_ps(ac + 32);
                                    const __m512 a3 = _mm512_load_ps(ac + 48);
                                    const __m512 w0 = _mm512_load_ps(bc +  0);
                                    acc[0][0] = _mm512_fmadd_ps(a0, w0, acc[0][0]);
                                    acc[1][0] = _mm512_fmadd_ps(a1, w0, acc[1][0]);
                                    acc[2][0] = _mm512_fmadd_ps(a2, w0, acc[2][0]);
                                    acc[3][0] = _mm512_fmadd_ps(a3, w0, acc[3][0]);
                                    const __m512 w1 = _mm512_load_ps(bc + 16);
                                    acc[0][1] = _mm512_fmadd_ps(a0, w1, acc[0][1]);
                                    acc[1][1] = _mm512_fmadd_ps(a1, w1, acc[1][1]);
                                    acc[2][1] = _mm512_fmadd_ps(a2, w1, acc[2][1]);
                                    acc[3][1] = _mm512_fmadd_ps(a3, w1, acc[3][1]);
                                    const __m512 w2 = _mm512_load_ps(bc + 32);
                                    acc[0][2] = _mm512_fmadd_ps(a0, w2, acc[0][2]);
                                    acc[1][2] = _mm512_fmadd_ps(a1, w2, acc[1][2]);
                                    acc[2][2] = _mm512_fmadd_ps(a2, w2, acc[2][2]);
                                    acc[3][2] = _mm512_fmadd_ps(a3, w2, acc[3][2]);
                                    const __m512 w3 = _mm512_load_ps(bc + 48);
                                    acc[0][3] = _mm512_fmadd_ps(a0, w3, acc[0][3]);
                                    acc[1][3] = _mm512_fmadd_ps(a1, w3, acc[1][3]);
                                    acc[2][3] = _mm512_fmadd_ps(a2, w3, acc[2][3]);
                                    acc[3][3] = _mm512_fmadd_ps(a3, w3, acc[3][3]);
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
                                            logits_buf + static_cast<size_t>(r0 + r) * static_cast<size_t>(num_experts) + col0,
                                            hsum16x4ExactTreeAVX512(s[0], s[1], s[2], s[3]));
                                    }
                                }
                            }
                        }
                    }
                }
#pragma omp barrier

                // Phase 3: Parallel L2-hot softmax, top-k selection, normalization, and route packing.
                int expert_order[kMaxStackExperts];
#pragma omp for schedule(static)
                for (int r = 0; r < row_count; ++r)
                {
                    float *probs = logits_buf + static_cast<size_t>(r) * static_cast<size_t>(num_experts);
                    primitives::softmax_row_fp32(probs, num_experts);
                    const int rg = row_start + r;
                    if (snapshot_logits_out)
                    {
                        std::memcpy(
                            snapshot_logits_out + static_cast<size_t>(rg) * static_cast<size_t>(num_experts),
                            probs,
                            static_cast<size_t>(num_experts) * sizeof(float));
                    }
                    for (int e = 0; e < num_experts; ++e)
                        expert_order[e] = e;
                    std::partial_sort(
                        expert_order,
                        expert_order + top_k,
                        expert_order + num_experts,
                        [probs](int left, int right) { return probs[left] > probs[right]; });
                    float topk_sum = 0.0f;
                    for (int k = 0; k < top_k; ++k)
                        topk_sum += probs[expert_order[k]];
                    float *dst_pack = packed_all + static_cast<size_t>(rg) * packed_width;
                    for (int k = 0; k < top_k; ++k)
                    {
                        dst_pack[static_cast<size_t>(k)] = static_cast<float>(expert_order[k]);
                        dst_pack[static_cast<size_t>(top_k + k)] =
                            norm_topk_prob ? (probs[expert_order[k]] / topk_sum) : probs[expert_order[k]];
                    }
                }
            };
            OMP_WORKSHARE_REGION(team_work);
        }
#endif
    } // namespace

    MoERoutingStage::MoERoutingStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        // A device count can be zero on any captured replay. Host token-window
        // bookkeeping cannot infer that live extent; GPU demand remains in the
        // runtime ledger and is admitted/drained through its device authority.
        if (params_.device_id.is_gpu() && params_.active_row_count_device && params_.decode_histogram)
            throw std::invalid_argument("Counted GPU routing requires device-owned histogram boundaries");
        if (params_.owned_rows)
        {
            const auto &owned = *params_.owned_rows;
            if (!params_.device_id.is_gpu() || !owned.layout.valid() ||
                owned.layout.capacity != params_.seq_len || owned.layout.top_k != params_.top_k ||
                !owned.packet || owned.packet->size_bytes() < owned.layout.packetBytes() ||
                !owned.selected_bytes || !params_.active_row_count_device ||
                params_.force_decode_equivalent_verifier_prefill ||
                params_.grouped_verifier_histogram_role != MoEGroupedVerifierHistogramRole::NotOwner ||
                params_.decode_histogram || params_.device_rebalance_route_apply)
                throw std::invalid_argument("Owned router rows require complete ordinary-prefill bindings");
        }
        if (params_.moe_runtime_table && params_.layer_idx >= 0)
            moe_runtime_layer_ = params_.moe_runtime_table->deviceLayerState(params_.layer_idx);
        if (params_.decode_histogram)
        {
            if (params_.device_id.is_cpu() &&
                (expertHistogramProductionSourceIndex(params_.host_routing_source) ==
                     kExpertHistogramProductionSourceCount ||
                 (params_.force_decode_equivalent_verifier_prefill &&
                  params_.host_routing_source != ExpertHistogramSource::GroupedVerifier)))
                throw std::invalid_argument("CPU routing evidence requires its explicit production phase");
            if (params_.num_experts <= 0)
            {
                throw std::invalid_argument(
                    "MoE routing histogram publication requires positive expert geometry");
            }
            routing_evidence_count_scratch_.resize(
                static_cast<std::size_t>(params_.num_experts));
        }
    }

    void MoERoutingStage::enableSequenceParallelCPUPrefill(
        ITPContext *tp_ctx,
        int rank,
        std::shared_ptr<SPPrefillRouterScratch> shared_scratch)
    {
        if (!params_.device_id.is_cpu() || !tp_ctx || tp_ctx->degree() < 2 ||
            rank < 0 || rank >= tp_ctx->degree() ||
            params_.seq_len < 64 || params_.d_model <= 0 ||
            params_.num_experts <= 0 || params_.top_k <= 0 ||
            params_.active_row_count_device != nullptr ||
            params_.force_decode_equivalent_verifier_prefill ||
            params_.scoring_function != MoERouterScoringPolicy::Function::Softmax ||
            !params_.input || !params_.gate_weights ||
            params_.input->native_type() != TensorType::FP32)
        {
            return;
        }
        const TensorType gt = params_.gate_weights->native_type();
        if (gt != TensorType::FP32 && gt != TensorType::FP16 && gt != TensorType::BF16)
            return;
        sp_prefill_tp_ctx_ = tp_ctx;
        sp_prefill_rank_ = rank;
        sp_packed_routes_.resize(
            static_cast<size_t>(params_.seq_len) * static_cast<size_t>(params_.top_k) * 2u);
        sp_router_scratch_ = shared_scratch ? std::move(shared_scratch)
                                            : std::make_shared<SPPrefillRouterScratch>();
        const auto slice = computeQwen4ExpSPRowSlice(params_.seq_len, rank, tp_ctx->degree());
        const size_t m_tiles = static_cast<size_t>((slice.row_count + 3) / 4);
        const size_t need_a = m_tiles * 4u * static_cast<size_t>(params_.d_model) + 16u;
        const size_t need_l = static_cast<size_t>(std::max(1, slice.row_count)) * static_cast<size_t>(params_.num_experts);
        if (sp_router_scratch_->a_packed.size() < need_a)
            sp_router_scratch_->a_packed.resize(need_a);
        if (sp_router_scratch_->logits.size() < need_l)
            sp_router_scratch_->logits.resize(need_l);
    }

    void MoERoutingStage::resetSessionState()
    {
        IComputeStage::resetSessionState();
        routing_indices_f32_.clear();
        routing_weights_.clear();
        router_logits_.clear();
        cached_routing_ = MoERoutingResult{};
    }

    void MoERoutingStage::resetSessionStatePreservingCapturedReplay()
    {
        IComputeStage::resetSessionState();
        routing_indices_f32_.clear();
        routing_weights_.clear();
        router_logits_.clear();
        cached_routing_ = MoERoutingResult{};
    }

    void MoERoutingStage::resetSessionStatePreservingLazyInitialization()
    {
        resetSessionStatePreservingCapturedReplay();
    }

    void MoERoutingStage::invalidateKernelDynamicState()
    {
        IMoEKernel *kernel =
            params_.routed_pipeline_kernel_owner &&
                    params_.routed_pipeline_kernel_owner->kernel
                ? params_.routed_pipeline_kernel_owner->kernel.get()
                : owned_moe_kernel_.get();
        if (!kernel)
            return;

        kernel->resetDynamicState();
        kernel->clearGPUStreamBinding();
    }

    IMoEKernel *MoERoutingStage::acquireMoEKernelObject() const
    {
        if (!moe_kernel_)
        {
            if (params_.routed_pipeline_kernel_owner)
            {
                if (!params_.routed_pipeline_kernel_owner->kernel)
                {
                    params_.routed_pipeline_kernel_owner->kernel =
                        KernelFactory::createMoEKernel(params_.device_id);
                }
                moe_kernel_ = params_.routed_pipeline_kernel_owner->kernel.get();
            }
            else
            {
                owned_moe_kernel_ = KernelFactory::createMoEKernel(params_.device_id);
                moe_kernel_ = owned_moe_kernel_.get();
            }
        }

        return moe_kernel_;
    }

    IMoEKernel *MoERoutingStage::ensureMoEKernel() const
    {
        if (!acquireMoEKernelObject())
            return nullptr;

        if (params_.device_id.is_gpu() &&
            params_.routed_pipeline_kernel_owner)
        {
            const auto &publication =
                params_.routed_pipeline_kernel_owner->router_q8_publication;
            if (!moe_kernel_ ||
                !moe_kernel_->bindRouterQ8HiddenPublication(
                    publication,
                    MoERouterQ8PublicationAccess::ProducerAndConsumer))
            {
                LOG_ERROR("[MoERoutingStage] Failed to bind the graph-local "
                          "router Q8 publication on "
                          << params_.device_id.to_string());
                return nullptr;
            }
        }
        auto *kernel = bindStageStream(moe_kernel_);
        if (bound_workspace_)
        {
            if (auto *consumer = dynamic_cast<IWorkspaceConsumer *>(kernel))
            {
                consumer->bindWorkspace(bound_workspace_);
            }
        }
        return kernel;
    }

    MoERouteLaunchKind MoERoutingStage::routeLaunchKind() const noexcept
    {
        if (params_.force_decode_equivalent_verifier_prefill)
            return MoERouteLaunchKind::DecodeEquivalentVerifier;
        if (params_.seq_len == 1 &&
            !params_.force_grouped_verifier_prefill_for_decode)
        {
            return MoERouteLaunchKind::RuntimeDecode;
        }
        return MoERouteLaunchKind::GroupedPrefill;
    }

    void MoERoutingStage::stashRoutingResults(
        const std::vector<int> &expert_indices,
        const std::vector<float> &expert_weights,
        int seq_len, int top_k) const
    {
        const size_t n = static_cast<size_t>(seq_len) * top_k;
        routing_indices_f32_.resize(n);
        routing_weights_.resize(n);
        for (size_t i = 0; i < n; ++i)
            routing_indices_f32_[i] = static_cast<float>(expert_indices[i]);
        std::copy(expert_weights.begin(), expert_weights.end(), routing_weights_.begin());

        // Invalidate cached dump info so snapshot callback sees the routing data
        invalidateDumpInfoCache();
    }

    void MoERoutingStage::recordRuntimeHistogramTokenBoundary() const
    {
        if (params_.decode_histogram && params_.layer_idx >= 0 && params_.seq_len == 1)
            params_.decode_histogram->recordTokenBoundary(params_.layer_idx);
    }

    bool MoERoutingStage::publishCPURoutingEvidence() const
    {
        if (!params_.decode_histogram)
            return true;
        const auto source = params_.host_routing_source;
        if (!params_.device_id.is_cpu())
        {
            LOG_ERROR("[MoERoutingStage] Host grouped-routing evidence is CPU-only; "
                      "GPU evidence must remain device-owned"
                      << " device=" << params_.device_id.toString()
                      << " layer=" << params_.layer_idx);
            return false;
        }
        if (params_.layer_idx < 0)
        {
            LOG_ERROR("[MoERoutingStage] CPU grouped-routing evidence requires a valid layer index");
            return false;
        }

        const int logical_rows =
            params_.host_logical_row_count > 0
                ? params_.host_logical_row_count
                : params_.seq_len == 1
                      ? 1
                      : 0;
        if (logical_rows <= 0 || logical_rows > params_.seq_len)
        {
            LOG_ERROR("[MoERoutingStage] CPU grouped-routing evidence has invalid logical geometry"
                      << " logical_rows=" << logical_rows
                      << " physical_rows=" << params_.seq_len
                      << " layer=" << params_.layer_idx);
            return false;
        }

        const size_t required_routes =
            static_cast<size_t>(logical_rows) *
            static_cast<size_t>(params_.top_k);
        if (cached_routing_.expert_indices.size() < required_routes)
        {
            LOG_ERROR("[MoERoutingStage] CPU grouped-routing evidence is incomplete"
                      << " required_routes=" << required_routes
                      << " available_routes="
                      << cached_routing_.expert_indices.size()
                      << " layer=" << params_.layer_idx);
            return false;
        }

        const ExpertHistogramMergeResult merged =
            params_.decode_histogram->mergeRoutedExpertRows(
                cached_routing_.expert_indices.data(),
                RoutedExpertHistogramMerge{
                    .source = source,
                    .layer_idx = params_.layer_idx,
                    .real_token_count = logical_rows,
                    .bucket_token_count = params_.seq_len,
                    .top_k = params_.top_k,
                    .route_stride = params_.top_k,
                    .count_window_tokens = true,
                },
                routing_evidence_count_scratch_);
        if (!merged)
        {
            LOG_ERROR("[MoERoutingStage] CPU grouped-routing evidence publication failed"
                      << " layer=" << params_.layer_idx
                      << " logical_rows=" << logical_rows
                      << " physical_rows=" << params_.seq_len
                      << " reason=" << merged.error);
            return false;
        }

        if (PerfStatsCollector::isDomainEnabled("moe"))
        {
            PerfStatsCollector::addCounter(
                "moe_rebalance",
                "cpu_grouped_routing_evidence_rows",
                static_cast<double>(logical_rows),
                source == ExpertHistogramSource::GroupedVerifier ? "verifier" :
                    source == ExpertHistogramSource::PrefillChunk ? "prefill" : "decode",
                params_.device_id.toString(),
                PerfStatsCollector::Tags{
                    {"layer", std::to_string(params_.layer_idx)},
                    {"physical_rows", std::to_string(params_.seq_len)}});
        }
        return true;
    }

    uint64_t MoERoutingStage::graphCaptureVariantSignature() const
    {
        if(params_.verifier_kernel_policy!=LocalGPUExpertKernelPolicy::Generic)
            return 0x47524f5550524f55ULL ^ static_cast<std::uint64_t>(params_.verifier_kernel_policy);
        const auto owner=params_.routed_pipeline_kernel_owner;
        if(!owner||!owner->router_q8_publication||!owner->router_q8_publication->requiredOriginalM1Source())return 0;
        if(moe_kernel_)(void)moe_kernel_->originalM1HiddenQ8BindingSignature();
        std::uint64_t signature=0x4d315138524f5554ULL;
        for(const auto word:{reinterpret_cast<std::uintptr_t>(owner->router_q8_publication.get()),
                reinterpret_cast<std::uintptr_t>(params_.input),static_cast<std::uintptr_t>(params_.d_model),
                static_cast<std::uintptr_t>(params_.seq_len)})signature=(signature^word)*1099511628211ULL;
        return signature?signature:1;
    }

    bool MoERoutingStage::prepareGraphLaunch(IDeviceContext *ctx, void *stream)
    {
        (void)ctx;
        if (params_.device_id.is_gpu() && !stream)
        {
            LOG_ERROR("[MoERoutingStage] Graph launch preparation requires the "
                      "exact non-null producer stream");
            return false;
        }
        if (stream)
            setGPUStream(stream);

        /* Async histogram banks are initialized on their maintenance stream.
         * Admit the exact routing stream now, while the graph owner can legally
         * join that uncaptured setup event. execute() will only publish the
         * already-prepared identity from inside the capture interval. */
        if (isRuntimeTableDecodeGraphCapturable() &&
            params_.collect_device_runtime_histogram)
        {
            try
            {
                params_.moe_runtime_table->prepareDecodeHistogramProducerStream(
                    stream);
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoERoutingStage] Failed to prepare the runtime "
                          "histogram producer before graph capture"
                          << " device=" << params_.device_id.toString()
                          << " layer=" << params_.layer_idx
                          << " reason=" << error.what());
                return false;
            }
        }

        /*
         * Resolve and bind the backend wrapper before beginCapture(). Creating
         * the wrapper from execute() used to require an eager routing pass; no
         * routing values or model outputs are produced by this preparation.
         */
        IMoEKernel *kernel = nullptr;
        if (params_.device_id.is_gpu())
            kernel = ensureMoEKernel();
        if (params_.device_id.is_gpu() && !kernel)
        {
            LOG_ERROR("[MoERoutingStage] Failed to bind the persistent MoE "
                      "routing kernel before graph capture");
            return false;
        }

        if (params_.device_id.is_gpu())
        {
            const MoERouteLaunchPlan launch_plan{
                .kind = routeLaunchKind(),
                .resident_set_policy = params_.routed_resident_set_policy,
                .physical_rows = params_.seq_len,
                .d_model = params_.d_model,
                .num_experts = params_.num_experts,
                .top_k = params_.top_k,
            };
            if (!kernel->prepareRouteLaunch(
                    params_.gate_weights,
                    launch_plan))
            {
                LOG_ERROR("[MoERoutingStage] Failed to prepare persistent "
                          "routing resources before graph capture"
                          << " device=" << params_.device_id.toString()
                          << " layer=" << params_.layer_idx
                          << " kind=" << static_cast<int>(launch_plan.kind)
                          << " rows=" << launch_plan.physical_rows);
                return false;
            }

            const auto owner=params_.routed_pipeline_kernel_owner;
            if(owner&&owner->router_q8_publication&&owner->router_q8_publication->requiredOriginalM1Source()) {
                // Both router formats publish the original FP32 hidden values as
                // Q8 with the quantizer of the experts, whatever their own basis is.
                if(launch_plan.kind!=MoERouteLaunchKind::RuntimeDecode||params_.seq_len!=1||params_.active_row_count_device||
                   !params_.gate_weights||(params_.gate_weights->native_type()!=TensorType::FP16&&
                                           params_.gate_weights->native_type()!=TensorType::FP32))
                    throw std::invalid_argument("Original M1 hidden Q8 requires a fully-active runtime router with an FP16 or FP32 gate");
                if(!kernel->prepareOriginalM1HiddenQ8Publication(params_.input,DeviceRowRange::fullyActive(1)))
                    throw std::logic_error("Original M1 hidden Q8 router preparation failed");
            }

            /*
             * Snapshot topology is finalized after launch preparation and
             * before beginCapture(). Require the diagnostic descriptor to
             * identify the same persistent route-logit buffer that the kernel
             * just prepared. A missing view is an incomplete graph workspace,
             * not permission to omit raw routing evidence.
             */
            if (!bindRouterLogitsDeviceView())
            {
                LOG_ERROR("[MoERoutingStage] Failed to bind canonical device "
                          "router-logit diagnostics before graph capture"
                          << " device=" << params_.device_id.toString()
                          << " layer=" << params_.layer_idx
                          << " rows=" << params_.seq_len
                          << " experts=" << params_.num_experts);
                return false;
            }
        }

        if (params_.device_id.is_gpu() && params_.active_row_count_device &&
            PerfStatsCollector::isDomainEnabled("moe"))
        {
            PerfStatsCollector::addCounter(
                "moe",
                "routing_device_row_count_bound",
                1.0,
                "prefill",
                params_.device_id.toString(),
                PerfStatsCollector::Tags{
                    {"physical_rows", std::to_string(params_.seq_len)},
                    {"row_count_source", "device_request_geometry"},
                    {"layer", std::to_string(params_.layer_idx)}});
        }
        return true;
    }

    bool MoERoutingStage::executeDecodeEquivalentVerifierPrefill(IDeviceContext *ctx)
    {
        const int seq_len = params_.seq_len;
        const int d_model = params_.d_model;
        const int num_experts = params_.num_experts;
        const int top_k = params_.top_k;
        const bool is_gpu = params_.device_id.is_gpu();

        if (seq_len < 1)
            return false;
        if (!params_.input || !params_.gate_weights ||
            !params_.output_indices || !params_.output_weights)
        {
            LOG_ERROR("[MoERoutingStage] Decode-equivalent verifier routing missing tensors");
            return false;
        }
        TensorBase *full_input = params_.input;
        TensorBase *full_indices = params_.output_indices;
        TensorBase *full_output_weights = params_.output_weights;

        if (is_gpu)
        {
            if (!isDecodeEquivalentVerifierPrefillExecutionSupported())
            {
                LOG_ERROR("[MoERoutingStage] Decode-equivalent GPU verifier routing is unsupported "
                          "for seq_len=" << seq_len
                          << " d_model=" << d_model
                          << " num_experts=" << num_experts
                          << " top_k=" << top_k
                          << " device=" << params_.device_id.toString());
                return false;
            }

            if (!full_input->gpu_data_ptr() ||
                !params_.gate_weights->gpu_data_ptr() ||
                !full_indices->gpu_data_ptr() ||
                !full_output_weights->gpu_data_ptr())
            {
                LOG_ERROR("[MoERoutingStage] Decode-equivalent GPU verifier routing requires "
                          "input, gate, indices, and weights to be device-resident before graph replay");
                return false;
            }

            cached_routing_ = MoERoutingResult{};

            if (seq_len == 1 && params_.moe_runtime_table)
            {
                /*
                 * M=1 is the serial decode case.  The backend verifier router
                 * below is row-equivalent to decode for its top-k tensors, but
                 * it deliberately does not publish DeviceMoELayerRuntime state.
                 * Ordinary GPU serial decode does publish that runtime row and
                 * the following expert stage consumes it through
                 * groupedExpertDecodeFromRuntime().  Keep the verifier oracle on
                 * exactly that route for the single-row bucket so the expert
                 * stage sees the same runtime bank, descriptor source, and
                 * accumulation order as the reference serial decode.
                 */
                struct ScopedRuntimeDecodeRoute
                {
                    Params &params;
                    bool force_grouped_verifier_prefill_for_decode;
                    bool force_decode_equivalent_verifier_prefill;
                    int seq_len;

                    ~ScopedRuntimeDecodeRoute()
                    {
                        params.force_grouped_verifier_prefill_for_decode =
                            force_grouped_verifier_prefill_for_decode;
                        params.force_decode_equivalent_verifier_prefill =
                            force_decode_equivalent_verifier_prefill;
                        params.seq_len = seq_len;
                    }
                } restore{
                    params_,
                    params_.force_grouped_verifier_prefill_for_decode,
                    params_.force_decode_equivalent_verifier_prefill,
                    params_.seq_len};

                params_.force_grouped_verifier_prefill_for_decode = false;
                params_.force_decode_equivalent_verifier_prefill = false;
                params_.seq_len = 1;

                if (isDeviceRoutedDecodeGraphCapturable())
                {
                    if (!execute(ctx))
                    {
                        LOG_ERROR("[MoERoutingStage] Decode-equivalent M=1 verifier routing failed "
                                  "through the runtime-table serial decode path for layer "
                                  << params_.layer_idx);
                        return false;
                    }

                    PerfStatsCollector::addCounter(
                        "mtp",
                        "moe_decode_equivalent_verifier_prefill_runs",
                        1.0,
                        "verifier",
                        params_.device_id.toString(),
                        {{"stage", "router"},
                         {"seq_len", "1"},
                         {"layer", std::to_string(params_.layer_idx)}});
                    return true;
                }
            }

            IMoEKernel *kernel = ensureMoEKernel();
            /*
             * GPU all-position verifier rows must use the same route math as
             * serial decode.  ROCm in particular can choose hipBLAS for tiny
             * verifier-prefill routing, which is mathematically valid prefill but
             * not bitwise-equivalent to the M=1 decode router.  Delegate to the
             * backend verifier contract so every runtime-M row uses serial-row
             * math while the backend still performs one grouped publication.
             */
            const auto route=[&](auto... operands) {
                if(params_.verifier_kernel_policy!=LocalGPUExpertKernelPolicy::Generic) {
#ifdef HAVE_ROCM
                    auto* native=dynamic_cast<ROCmMoEKernel*>(kernel);
                    if(!params_.device_id.is_rocm() || !native)
                        throw std::logic_error("Qualified verifier router lost its original ROCm owner");
                    return native->routeGroupedVerifierWithPolicy(params_.verifier_kernel_policy,operands...);
#else
                    throw std::logic_error("Qualified verifier router requires ROCm compilation");
#endif
                }
                return kernel->routeVerifierRowsDecodeEquivalent(operands...);
            };
            if (!route(
                    full_input,
                    params_.gate_weights,
                    seq_len,
                    d_model,
                    num_experts,
                    top_k,
                    params_.norm_topk_prob,
                    full_indices,
                    full_output_weights,
                    params_.active_row_count_device,
                    params_.grouped_verifier_histogram_role ==
                            MoEGroupedVerifierHistogramRole::DeferredAcceptedRows
                        ? moe_runtime_layer_
                        : nullptr))
            {
                LOG_ERROR("[MoERoutingStage] Decode-equivalent GPU verifier row routing failed "
                          "for layer " << params_.layer_idx);
                return false;
            }

            PerfStatsCollector::addCounter(
                "mtp",
                "moe_decode_equivalent_verifier_prefill_runs",
                1.0,
                "verifier",
                params_.device_id.toString(),
                {{"stage", "router"},
                 {"seq_len", std::to_string(seq_len)},
                 {"layer", std::to_string(params_.layer_idx)}});

#ifdef ENABLE_PIPELINE_SNAPSHOTS
            router_logits_.clear();
#endif
            routing_indices_f32_.clear();
            routing_weights_.clear();
            invalidateDumpInfoCache();
            return true;
        }

        /*
         * CPU verifier routing used to rebuild the all-position result by
         * recursively executing this stage one token at a time.  That made the
         * verifier path correct by construction, but it was still a production
         * row-replay path.  The grouped tensor API below is the contract we need
         * the backend to satisfy: every verifier row is routed in one stage
         * invocation, and focused regression tests compare those rows against a
         * diagnostic serial oracle outside production execution.
         */
        IMoEKernel *kernel = ::llaminar::v2::inLexicalWorkshare() && moe_kernel_
                                 ? moe_kernel_
                                 : ensureMoEKernel();
        OMP_SINGLE([&]() {
            cached_routing_ = MoERoutingResult{};
        });
        if (!kernel->routeWithTensors(
                full_input,
                params_.gate_weights,
                seq_len,
                d_model,
                num_experts,
                top_k,
                params_.norm_topk_prob,
                full_indices,
                full_output_weights,
                cached_routing_))
        {
            OMP_SINGLE([&]() {
                LOG_ERROR("[MoERoutingStage] Grouped CPU decode-equivalent verifier routing failed "
                          "for layer " << params_.layer_idx);
            });
            return false;
        }

        const size_t expected_topk =
            static_cast<size_t>(seq_len) * static_cast<size_t>(top_k);
        if (cached_routing_.expert_indices.size() < expected_topk ||
            cached_routing_.expert_weights.size() < expected_topk)
        {
            OMP_SINGLE([&]() {
                LOG_ERROR("[MoERoutingStage] Grouped CPU verifier routing produced incomplete "
                          "top-k results for layer " << params_.layer_idx);
                routing_indices_f32_.clear();
                routing_weights_.clear();
                router_logits_.clear();
                invalidateDumpInfoCache();
            });
            return false;
        }

        bool published_ok = true;
        auto finish_routing = [&]() -> bool {
            if (!cached_routing_.router_logits.empty())
                router_logits_ = std::move(cached_routing_.router_logits);
            else
                router_logits_.clear();
            stashRoutingResults(cached_routing_.expert_indices,
                                cached_routing_.expert_weights,
                                seq_len,
                                top_k);

            if (PerfStatsCollector::isDomainEnabled("mtp"))
            {
                PerfStatsCollector::addCounter(
                    "mtp",
                    "moe_decode_equivalent_verifier_prefill_runs",
                    1.0,
                    "verifier",
                    params_.device_id.toString(),
                    {{"stage", "router"},
                     {"route", "grouped_tensor"},
                     {"seq_len", std::to_string(seq_len)},
                     {"layer", std::to_string(params_.layer_idx)}});
            }
            if (params_.device_id.is_cpu() &&
                params_.cpu_expert_storage_cache &&
                params_.layer_idx >= 0 &&
                params_.cpu_expert_storage_cache->managesLayer(params_.layer_idx) &&
                full_indices && full_output_weights)
            {
                const float *idx_data = full_indices->data();
                const float *wt_data = full_output_weights->data();
                if (idx_data && wt_data)
                {
                    const int logical_rows =
                        params_.host_logical_row_count > 0
                            ? std::min(params_.host_logical_row_count, seq_len)
                            : seq_len;
                    const std::size_t max_wave =
                        params_.cpu_expert_storage_cache->maxBatchPinSlots(params_.layer_idx);
                    std::vector<int> wave_experts;
                    wave_experts.reserve(std::min<std::size_t>(
                        max_wave, static_cast<std::size_t>(logical_rows) * static_cast<std::size_t>(top_k)));
                    for (int r = 0; r < logical_rows && wave_experts.size() < max_wave; ++r)
                    {
                        for (int k = 0; k < top_k && wave_experts.size() < max_wave; ++k)
                        {
                            const std::size_t slot =
                                static_cast<std::size_t>(r) * static_cast<std::size_t>(top_k) +
                                static_cast<std::size_t>(k);
                            if (wt_data[slot] == 0.0f)
                                continue;
                            const int eid = static_cast<int>(idx_data[slot]);
                            if (eid < 0 || eid >= num_experts)
                                continue;
                            if (std::find(wave_experts.begin(), wave_experts.end(), eid) == wave_experts.end())
                                wave_experts.push_back(eid);
                        }
                    }
                    if (!wave_experts.empty())
                    {
                        params_.cpu_expert_storage_cache->prefetchExact(params_.layer_idx, wave_experts);
                    }
                }
            }

            // Every executed candidate costs service, even when MTP later rejects
            // it. Preserve one whole invocation; request groups are concurrent work,
            // not serial samples. Accepted KV/GDN/token publication is independent.
            return publishCPURoutingEvidence();
        };
        if (::llaminar::v2::inLexicalWorkshare())
        {
#pragma omp single copyprivate(published_ok)
            {
                published_ok = finish_routing();
            }
        }
        else
        {
            published_ok = finish_routing();
        }
        return published_ok;
    }

    bool MoERoutingStage::prepareGroupedVerifierHistogramProducer(
        void *producer_stream)
    {
        void *const publication_stream =
            groupedVerifierHistogramPublicationStream();
        if (groupedVerifierHistogramRole() !=
                MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
            !params_.moe_runtime_table || !producer_stream ||
            !publication_stream || producer_stream != publication_stream)
        {
            LOG_ERROR(
                "[MoERoutingStage] Overlay verifier histogram producer "
                "preparation requires the table-owned publication stream"
                << " layer=" << params_.layer_idx
                << " stream=" << producer_stream
                << " expected=" << publication_stream);
            return false;
        }
        // Accepted-state publication owns its table stream independently of
        // the verifier's compute stream. Cold retained widths may never execute
        // before this child is recorded. Acquire only object ownership here;
        // native enqueue below receives its exact stream explicitly.
        if (isGraphCaptureActive())
        {
            LOG_ERROR("[MoERoutingStage] Histogram kernel preparation must precede native capture");
            return false;
        }
        if (!acquireMoEKernelObject())
        {
            LOG_ERROR("[MoERoutingStage] Histogram publication could not prepare its graph-owned kernel");
            return false;
        }
        try
        {
            params_.moe_runtime_table->prepareDecodeHistogramProducerStream(
                producer_stream);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoERoutingStage] Overlay verifier histogram producer "
                "preparation failed"
                << " layer=" << params_.layer_idx
                << " reason=" << error.what());
            return false;
        }
        return true;
    }

    bool MoERoutingStage::
        transitionGroupedVerifierHistogramProducerCapture(
            void *producer_stream,
            RuntimeHistogramProducerCaptureTransition transition)
    {
        void *const publication_stream =
            groupedVerifierHistogramPublicationStream();
        if (groupedVerifierHistogramRole() !=
                MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
            !params_.moe_runtime_table || !producer_stream ||
            !publication_stream || producer_stream != publication_stream)
        {
            LOG_ERROR(
                "[MoERoutingStage] Overlay verifier histogram capture "
                "transition requires the table-owned publication stream"
                << " layer=" << params_.layer_idx
                << " stream=" << producer_stream
                << " expected=" << publication_stream);
            return false;
        }
        try
        {
            params_.moe_runtime_table
                ->transitionDecodeHistogramProducerCapture(
                    producer_stream, transition);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoERoutingStage] Overlay verifier histogram capture "
                "transition failed"
                << " layer=" << params_.layer_idx
                << " reason=" << error.what());
            return false;
        }
        return true;
    }

    bool MoERoutingStage::enqueueCommittedGroupedVerifierHistograms(
        const int32_t *accepted_state_counts_device,
        const int32_t *publication_ok_flags_device,
        int request_count,
        int rows_per_request,
        void *producer_stream)
    {
        if (groupedVerifierHistogramRole() !=
            MoEGroupedVerifierHistogramRole::DeferredAcceptedRows)
        {
            LOG_ERROR(
                "[MoERoutingStage] Committed grouped-verifier publication was "
                "requested from a router that does not own the overlay ticket ledger"
                << " layer=" << params_.layer_idx);
            return false;
        }
        // The accepted-state graph borrows the table-owned publication stream,
        // even when no asynchronous histogram drain is currently installed.
        void *const publication_stream = groupedVerifierHistogramPublicationStream();
        if (!producer_stream || !publication_stream || producer_stream != publication_stream ||
            !accepted_state_counts_device ||
            !publication_ok_flags_device ||
            request_count <= 0 ||
            rows_per_request <= 0 ||
            params_.seq_len != request_count * rows_per_request)
        {
            LOG_ERROR(
                "[MoERoutingStage] Invalid committed overlay-verifier histogram shape"
                << " layer=" << params_.layer_idx
                << " request_count=" << request_count
                << " rows_per_request=" << rows_per_request
                << " stage_rows=" << params_.seq_len
                << " stream=" << producer_stream);
            return false;
        }
        if (!hasCompleteOverlayVerifierLedgerBinding())
        {
            LOG_ERROR(
                "[MoERoutingStage] Committed overlay-verifier publication has "
                "no complete per-layer selected-route ledger"
                << " layer=" << params_.layer_idx);
            return false;
        }
        // Preparation established this immutable object before capture. Do not
        // bind the verifier's compute stream or construct a kernel here: the
        // accepted-state transaction supplies its table-owned launch stream.
        IMoEKernel *const kernel = moe_kernel_;
        if (!kernel)
        {
            LOG_ERROR(
                "[MoERoutingStage] Committed overlay-verifier publication "
                "requires its graph-owned kernel prepared before capture"
                << " layer=" << params_.layer_idx);
            return false;
        }

        try
        {
            params_.moe_runtime_table->recordDecodeHistogramProducerStream(
                producer_stream);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoERoutingStage] Overlay verifier histogram producer was "
                "not prepared before enqueue"
                << " layer=" << params_.layer_idx
                << " reason=" << error.what());
            return false;
        }

        const MoEKernelLaunchContext launch{
            .stream = producer_stream,
            .workspace = bound_workspace_};
        if (!kernel->commitGroupedVerifierHistograms(
                launch,
                moe_runtime_layer_,
                accepted_state_counts_device,
                publication_ok_flags_device,
                request_count,
                rows_per_request,
                params_.seq_len,
                params_.num_experts,
                params_.top_k))
        {
            LOG_ERROR(
                "[MoERoutingStage] Backend rejected committed overlay-verifier "
                "histogram publication"
                << " layer=" << params_.layer_idx);
            return false;
        }
        return true;
    }

    std::optional<MoEGroupedVerifierHistogramBatchBinding>
    MoERoutingStage::groupedVerifierHistogramBatchBinding() const noexcept
    {
        if (groupedVerifierHistogramRole() !=
                MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
            !hasCompleteOverlayVerifierLedgerBinding() ||
            !moe_kernel_ ||
            !params_.moe_runtime_table ||
            !moe_runtime_layer_)
        {
            return std::nullopt;
        }
        return MoEGroupedVerifierHistogramBatchBinding{
            .kernel = moe_kernel_,
            .runtime_table = params_.moe_runtime_table,
            .runtime_layer = moe_runtime_layer_,
            .workspace = bound_workspace_,
            .seq_len = params_.seq_len,
            .num_experts = params_.num_experts,
            .top_k = params_.top_k,
        };
    }

    void MoERoutingStage::prepareForRetainedTeam(IDeviceContext *)
    {
        if (cpuRetainedTeamMode() != CPURetainedTeamMode::CollectiveTeam)
            return;
        (void)ensureMoEKernel();
        const size_t packed_width = static_cast<size_t>(params_.top_k) * 2u;
        const size_t need_packed = static_cast<size_t>(params_.seq_len) * packed_width;
        if (sp_packed_routes_.size() < need_packed)
            sp_packed_routes_.resize(need_packed);
        if (!sp_router_scratch_)
            sp_router_scratch_ = std::make_shared<SPPrefillRouterScratch>();
        const size_t need_a = static_cast<size_t>((params_.seq_len + 3) / 4) * 4u * static_cast<size_t>(params_.d_model) + 16u;
        const size_t need_l = static_cast<size_t>(std::max(1, params_.seq_len)) * static_cast<size_t>(params_.num_experts);
        if (sp_router_scratch_->a_packed.size() < need_a)
            sp_router_scratch_->a_packed.resize(need_a);
        if (sp_router_scratch_->logits.size() < need_l)
            sp_router_scratch_->logits.resize(need_l);
    }

    bool MoERoutingStage::execute(IDeviceContext *ctx)
    {
        if (!ctx)
        {
            LOG_ERROR("[MoERoutingStage] Null device context");
            return false;
        }

        if (!params_.input || !params_.gate_weights)
        {
            LOG_ERROR("[MoERoutingStage] Null input or gate_weights tensor");
            return false;
        }

        if (!params_.output_indices || !params_.output_weights)
        {
            LOG_ERROR("[MoERoutingStage] Null output_indices or output_weights tensor");
            return false;
        }

        const int seq_len = params_.seq_len;
        const int d_model = params_.d_model;
        const int num_experts = params_.num_experts;
        const int top_k = params_.top_k;

        if (params_.scoring_function != MoERouterScoringPolicy::Function::Softmax)
        {
            // Resolve frozen policy tensors on the routing device and install
            // the policy on this layer's routed pipeline kernel. Host-only work:
            // pointers are stable, nothing is transferred or synchronized here.
            const bool gpu = params_.device_id.is_gpu();
            const auto address = [gpu](const TensorBase *tensor) -> const void * {
                return tensor ? (gpu ? tensor->gpu_data_ptr() : tensor->raw_data()) : nullptr;
            };
            MoERouterScoringPolicy policy;
            policy.function = params_.scoring_function;
            policy.selection_bias = static_cast<const float *>(address(params_.scoring_selection_bias));
            policy.route_scale = params_.scoring_route_scale;
            policy.hash_table = static_cast<const int32_t *>(address(params_.scoring_hash_table));
            policy.hash_vocab = params_.scoring_hash_table ? static_cast<int>(params_.scoring_hash_table->rows()) : 0;
            policy.token_ids = params_.scoring_token_ids;
            policy.image_bias = static_cast<const float *>(address(params_.scoring_image_bias));
            policy.image_sentinel_base = params_.scoring_image_sentinel_base;
            policy.image_sentinel_count = params_.scoring_image_sentinel_count;
            if ((policy.hash_table ? !policy.token_ids : !policy.selection_bias) ||
                (policy.image_bias && (!policy.token_ids || policy.image_sentinel_count <= 0)))
            {
                LOG_ERROR("[MoERoutingStage] scoring policy lacks its bias or hash-routing operands");
                return false;
            }
            // The CPU verifier's one grouped tensor invocation already uses
            // the ordinary CPU router's score, selection and normalization.
            // A GPU/counted/deferred owner needs its own native scored path.
            if (params_.force_decode_equivalent_verifier_prefill &&
                (!params_.device_id.is_cpu() || params_.active_row_count_device ||
                 params_.grouped_verifier_histogram_role == MoEGroupedVerifierHistogramRole::DeferredAcceptedRows))
            {
                LOG_ERROR("[MoERoutingStage] scored grouped verifier routing requires fixed native CPU rows without a deferred route ledger");
                return false;
            }
            OMP_SINGLE([&]() {
                ensureMoEKernel()->setRouterScoringPolicy(policy);
            });
        }

        if (params_.force_decode_equivalent_verifier_prefill)
            return executeDecodeEquivalentVerifierPrefill(ctx);

        // Delegate entirely to the kernel's tensor-aware API.
        // CPU: uses data()/mutable_data() — no device involvement.
        // GPU: routing runs on device, results written D2D to tensors,
        //      host_result populated via D2H for CPU-side expert dispatch.
        //      No intermediate H2D transfers.
        IMoEKernel *kernel = moe_kernel_;
        if (!::llaminar::v2::inLexicalWorkshare() || !kernel)
            kernel = ensureMoEKernel();

        if (params_.owned_rows)
        {
            const auto &owned = *params_.owned_rows;
            const bool ok = kernel->routeOwnedRowsWithTensors(
                params_.input, params_.gate_weights, owned.layout, d_model, num_experts,
                params_.norm_topk_prob, owned.packet, owned.selected_bytes, params_.active_row_count_device);
            if (ok)
                PerfStatsCollector::addCounter("moe", "routing_owned_rows_execute", 1.0, "prefill",
                    params_.device_id.toString(), {{"physical_rows", std::to_string(seq_len)},
                    {"participant", std::to_string(owned.layout.partition.participant())},
                    {"participants", std::to_string(owned.layout.partition.participants())}});
            return ok;
        }

        if (isRuntimeTableDecodeGraphCapturable())
        {
            void *route_stream = gpuStream();
            if (!route_stream)
            {
                LOG_ERROR("[MoERoutingStage] Runtime-table GPU decode routing requires an explicit stream on "
                          << params_.device_id.toString());
                return false;
            }
            if (params_.collect_device_runtime_histogram)
            {
                try
                {
                    params_.moe_runtime_table->recordDecodeHistogramProducerStream(
                        route_stream);
                }
                catch (const std::exception &error)
                {
                    LOG_ERROR("[MoERoutingStage] Runtime histogram producer was not "
                              "prepared for graph execution"
                              << " device=" << params_.device_id.toString()
                              << " layer=" << params_.layer_idx
                              << " reason=" << error.what());
                    return false;
                }
            }

            bool routed = false;
            if (params_.device_rebalance_route_apply)
            {
                if (!bound_workspace_)
                {
                    LOG_ERROR("[MoERoutingStage] Device rebalance route-apply requested without a bound workspace");
                    return false;
                }
                if (params_.device_rebalance_workspace_name.empty() ||
                    params_.device_rebalance_plan_capacity == 0 ||
                    params_.device_rebalance_command_buffer_count == 0 ||
                    params_.device_rebalance_config.num_layers !=
                        static_cast<uint32_t>(params_.moe_runtime_table->layerCount()) ||
                    params_.device_rebalance_config.num_experts !=
                        static_cast<uint32_t>(params_.num_experts) ||
                    params_.device_rebalance_config.top_k !=
                        static_cast<uint32_t>(params_.top_k) ||
                    !validateDeviceMoERebalanceConfig(params_.device_rebalance_config))
                {
                    LOG_ERROR("[MoERoutingStage] Device rebalance route-apply has an invalid binding"
                              << " workspace='" << params_.device_rebalance_workspace_name
                              << "' plan_capacity=" << params_.device_rebalance_plan_capacity
                              << " command_buffers=" << params_.device_rebalance_command_buffer_count);
                    return false;
                }

                auto requireWorkspaceBuffer =
                    [&](const char *base_name, size_t min_bytes) -> void *
                {
                    const std::string name =
                        MoEDeviceRebalanceStage::workspaceBufferName(
                            base_name,
                            params_.device_rebalance_workspace_name);
                    if (!bound_workspace_->hasBuffer(name) ||
                        bound_workspace_->getBufferSize(name) < min_bytes)
                    {
                        LOG_ERROR("[MoERoutingStage] Device rebalance route-apply missing workspace buffer '"
                                  << name << "' required_bytes=" << min_bytes
                                  << " actual_bytes=" << bound_workspace_->getBufferSize(name));
                        return nullptr;
                    }
                    void *ptr = bound_workspace_->getBuffer(name);
                    if (!ptr)
                    {
                        LOG_ERROR("[MoERoutingStage] Device rebalance route-apply workspace buffer '"
                                  << name << "' resolved to null");
                        return nullptr;
                    }
                    return ptr;
                };

                // Kernel command rows address compact stage storage; public
                // table lookups and graph parameters retain global model IDs.
                auto *runtime_layers = params_.moe_runtime_table->deviceLayerState(
                    params_.moe_runtime_table->firstModelLayer());
                const int requested_model_layer =
                    params_.device_rebalance_apply_layer_idx == -2
                        ? params_.layer_idx : params_.device_rebalance_apply_layer_idx;
                const int apply_storage_row = requested_model_layer == -1 ? -1 :
                    static_cast<int>(params_.moe_runtime_table->storageIndexForModelLayer(
                        requested_model_layer));
                auto *plan_entries = static_cast<DeviceMoERebalancePlanEntry *>(
                    requireWorkspaceBuffer(
                        MoEDeviceRebalanceStage::WS_TRANSFER_PLAN,
                        static_cast<size_t>(params_.device_rebalance_command_buffer_count) *
                            static_cast<size_t>(params_.device_rebalance_plan_capacity) *
                            sizeof(DeviceMoERebalancePlanEntry)));
                auto *command_headers = static_cast<DeviceMoERebalanceCommandBufferHeader *>(
                    requireWorkspaceBuffer(
                        MoEDeviceRebalanceStage::WS_COMMAND_HEADER,
                        static_cast<size_t>(params_.device_rebalance_command_buffer_count) *
                            sizeof(DeviceMoERebalanceCommandBufferHeader)));
                auto *apply_status = static_cast<DeviceMoERebalanceApplyStatus *>(
                    requireWorkspaceBuffer(
                        MoEDeviceRebalanceStage::WS_APPLY_STATUS,
                        sizeof(DeviceMoERebalanceApplyStatus)));
                auto *controller_state = static_cast<DeviceMoERebalanceGraphControllerState *>(
                    requireWorkspaceBuffer(
                        MoEDeviceRebalanceStage::WS_CONTROLLER_STATE,
                        sizeof(DeviceMoERebalanceGraphControllerState)));
                if (!runtime_layers || !plan_entries || !command_headers ||
                    !apply_status || !controller_state)
                {
                    return false;
                }

                // The current grouped expert decode still consumes the legacy routing
                // tensors, so keep them device-resident while also filling runtime top-k.
                routed = kernel->decodeRouteSelectWithReadyRebalanceApply(
                    runtime_layers,
                    moe_runtime_layer_,
                    params_.input,
                    params_.gate_weights,
                    d_model,
                    num_experts,
                    top_k,
                    params_.norm_topk_prob,
                    params_.output_indices,
                    params_.output_weights,
                    /*write_legacy_outputs=*/true,
                    params_.collect_device_runtime_histogram,
                    plan_entries,
                    params_.device_rebalance_plan_capacity,
                    command_headers,
                    params_.device_rebalance_local_transfer_slots,
                    params_.device_rebalance_local_transfer_slot_count,
                    params_.device_rebalance_config,
                    apply_status,
                    controller_state,
                    apply_storage_row,
                    params_.device_rebalance_command_buffer_count,
                    params_.absolute_position_ids_device,
                    params_.routed_row_execution_policy,
                    params_.active_row_count_device);
            }
            else
            {
                // The current grouped expert decode still consumes the legacy routing
                // tensors, so keep them device-resident while also filling runtime top-k.
                routed = kernel->decodeRouteSelect(
                    moe_runtime_layer_,
                    params_.input,
                    params_.gate_weights,
                    d_model,
                    num_experts,
                    top_k,
                    params_.norm_topk_prob,
                    params_.output_indices,
                    params_.output_weights,
                    /*write_legacy_outputs=*/true,
                    params_.collect_device_runtime_histogram,
                    params_.absolute_position_ids_device,
                    params_.routed_row_execution_policy,
                    params_.active_row_count_device);
            }

            if (!routed)
            {
                LOG_ERROR("[MoERoutingStage] Runtime-table decode routing failed");
                return false;
            }

            LOG_TRACE("[MoERoutingStage] Runtime-routed single token to top-"
                      << top_k << " of " << num_experts << " experts");
            if (params_.collect_device_runtime_histogram)
                recordRuntimeHistogramTokenBoundary();
            return true;
        }

        if (isOverlayTicketDecodeGraphCapturable())
        {
            /*
             * The following captured ticket-publish stage copies these exact
             * device tensors into its fixed host-visible ABI.  Placement and
             * histogram ownership live beyond that explicit heterogeneous
             * boundary, so this route neither creates a host mirror nor
             * invents a device runtime table whose expert descriptors would
             * belong to several backends.
             */
            if (!kernel->routeWithTensors(
                    params_.input,
                    params_.gate_weights,
                    seq_len,
                    d_model,
                    num_experts,
                    top_k,
                    params_.norm_topk_prob,
                    params_.output_indices,
                    params_.output_weights,
                    cached_routing_))
            {
                LOG_ERROR("[MoERoutingStage] Fixed-capacity ExpertOverlay "
                          "ticket decode routing failed");
                return false;
            }
            PerfStatsCollector::addCounter(
                "moe_overlay",
                "ticket_decode_route_publications",
                1.0,
                "decode",
                params_.device_id.toString(),
                {{"layer", std::to_string(params_.layer_idx)},
                 {"authority", "fixed_capacity_ticket"}});
            return true;
        }

        if (params_.seq_len == 1 && params_.force_grouped_verifier_prefill_for_decode &&
            !isDeviceRoutedPrefillExecutionSupported())
        {
            LOG_ERROR("[MoERoutingStage] MTP verifier correction replay requested grouped prefill "
                      "routing for seq_len=1, but the device-routed prefill path is unavailable"
                      << " (device=" << params_.device_id.toString()
                      << ", d_model=" << params_.d_model
                      << ", num_experts=" << params_.num_experts
                      << ", top_k=" << params_.top_k
                      << ", input=" << (params_.input != nullptr)
                      << ", gate_weights=" << (params_.gate_weights != nullptr)
                      << ", output_indices=" << (params_.output_indices != nullptr)
                      << ", output_weights=" << (params_.output_weights != nullptr)
                      << ")");
            return false;
        }

        if (params_.device_id.is_gpu() && params_.seq_len == 1 &&
            !isDeviceRoutedDecodeGraphCapturable() &&
            !isDeviceRoutedPrefillExecutionSupported())
        {
            /*
             * Decode still requires its runtime/ticket authority. A declared
             * grouped-prefill M=1 has the same cold prepared router resources
             * and tensor publication as wider prefill; physical row count
             * alone cannot reclassify that explicit phase as decode.
             */
            LOG_ERROR("[MoERoutingStage] GPU single-row MoE routing requires "
                      "the runtime-table decode path, a declared grouped-prefill "
                      "policy, or an explicit fixed-capacity ExpertOverlay ticket on "
                      << params_.device_id.toString());
            return false;
        }

        const int32_t *device_active_rows =
            params_.device_id.is_gpu()
                ? params_.active_row_count_device
                : nullptr;
        if (device_active_rows &&
            PerfStatsCollector::isDomainEnabled("moe"))
        {
            /*
             * The stage deliberately does not read this scalar on the host.
             * Request admission or verifier preparation publishes it before
             * graph consumption, and the backend kernel masks the physical
             * suffix on every capture and replay, including a full first use.
             */
            PerfStatsCollector::addCounter(
                "moe",
                "routing_device_row_count_execute",
                1.0,
                "prefill",
                params_.device_id.toString(),
                PerfStatsCollector::Tags{
                    {"physical_rows", std::to_string(seq_len)},
                    {"row_count_source", "device_request_geometry"},
                    {"layer", std::to_string(params_.layer_idx)}});
        }

        bool routed = false;
        const bool try_single_rank_fused_router =
            (!sp_prefill_tp_ctx_ && seq_len >= 4 && params_.device_id.is_cpu() && !device_active_rows &&
             params_.scoring_function == MoERouterScoringPolicy::Function::Softmax &&
             !params_.scoring_selection_bias && !params_.scoring_hash_table &&
             params_.scoring_route_scale == 1.0f &&
             params_.input->native_type() == TensorType::FP32 &&
             params_.output_indices->native_type() == TensorType::FP32 &&
             params_.output_weights->native_type() == TensorType::FP32);
        if ((sp_prefill_tp_ctx_ || try_single_rank_fused_router) &&
            params_.device_id.is_cpu() && !device_active_rows &&
            params_.scoring_function == MoERouterScoringPolicy::Function::Softmax &&
            params_.input->native_type() == TensorType::FP32 &&
            params_.output_indices->native_type() == TensorType::FP32 &&
            params_.output_weights->native_type() == TensorType::FP32)
        {
            const TensorType gate_type = params_.gate_weights->native_type();
            const auto *half_gate = dynamic_cast<const FP16Tensor *>(params_.gate_weights);
            const auto *bfloat_gate = dynamic_cast<const BF16Tensor *>(params_.gate_weights);
            const bool gate_format_ok =
                gate_type == TensorType::FP32 ||
                ((gate_type == TensorType::FP16 && half_gate != nullptr) &&
                 params_.input->cols() == static_cast<size_t>(d_model) &&
                 params_.gate_weights->cols() == static_cast<size_t>(d_model)) ||
                ((gate_type == TensorType::BF16 && bfloat_gate != nullptr) &&
                 params_.input->cols() == static_cast<size_t>(d_model) &&
                 params_.gate_weights->cols() == static_cast<size_t>(d_model));
            auto *cpu_kernel = dynamic_cast<CPUMoEKernel *>(kernel);
            const float *hidden = params_.input->data();
            const void *gate_data = half_gate ? static_cast<const void *>(half_gate->typed_data())
                                  : bfloat_gate ? static_cast<const void *>(bfloat_gate->typed_data())
                                                : static_cast<const void *>(params_.gate_weights->data());
            float *out_idx = params_.output_indices->mutable_data();
            float *out_wt = params_.output_weights->mutable_data();
            const size_t route_count =
                static_cast<size_t>(seq_len) * static_cast<size_t>(top_k);
            if (gate_format_ok && cpu_kernel && hidden && gate_data && out_idx && out_wt &&
                params_.input->numel() >= static_cast<size_t>(seq_len) * static_cast<size_t>(d_model) &&
                params_.gate_weights->numel() >= static_cast<size_t>(num_experts) * static_cast<size_t>(d_model) &&
                params_.output_indices->numel() >= route_count &&
                params_.output_weights->numel() >= route_count)
            {
                const auto slice = sp_prefill_tp_ctx_
                    ? computeQwen4ExpSPRowSlice(seq_len, sp_prefill_rank_, sp_prefill_tp_ctx_->degree())
                    : computeQwen4ExpSPRowSlice(seq_len, 0, 1);
                const int row_start = slice.row_start;
                const int row_count = slice.row_count;
                const size_t packed_width = static_cast<size_t>(top_k) * 2u;
                bool used_fused_sp_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                Q8_1Block *const q8_dst = cpu_kernel->routerQ8HiddenDestination(seq_len, d_model);
                if (q8_dst &&
                    activeISALevel() >= ISALevel::AVX512 &&
                    (gate_type == TensorType::FP16 || gate_type == TensorType::BF16) &&
                    d_model >= 256 && (d_model % 256) == 0 && d_model <= 4096 &&
                    num_experts >= 4 && (num_experts % 4) == 0 && num_experts <= 512 &&
                    top_k <= num_experts)
                {
                    OMP_SINGLE([&]() {
                        if (sp_packed_routes_.size() < static_cast<size_t>(seq_len) * packed_width)
                            sp_packed_routes_.resize(static_cast<size_t>(seq_len) * packed_width);
#ifdef ENABLE_PIPELINE_SNAPSHOTS
                        cached_routing_.router_logits.resize(
                            static_cast<size_t>(seq_len) * static_cast<size_t>(num_experts));
#else
                        cached_routing_.router_logits.clear();
#endif
                        if (!sp_router_scratch_)
                            sp_router_scratch_ = std::make_shared<SPPrefillRouterScratch>();
                        const size_t need_a = static_cast<size_t>((row_count + 3) / 4) * 4u * static_cast<size_t>(d_model) + 16u;
                        const size_t need_l = static_cast<size_t>(std::max(1, row_count)) * static_cast<size_t>(num_experts);
                        if (sp_router_scratch_->a_packed.size() < need_a)
                            sp_router_scratch_->a_packed.resize(need_a);
                        if (sp_router_scratch_->logits.size() < need_l)
                            sp_router_scratch_->logits.resize(need_l);
                    });
                    float *const packed_all = sp_packed_routes_.data();
#ifdef ENABLE_PIPELINE_SNAPSHOTS
                    float *const snapshot_logits = cached_routing_.router_logits.data();
#else
                    float *const snapshot_logits = nullptr;
#endif
                    const auto *gate_u16 = static_cast<const uint16_t *>(gate_data);
                    const uintptr_t raw_a = reinterpret_cast<uintptr_t>(sp_router_scratch_->a_packed.data());
                    float *const a_packed_aligned = reinterpret_cast<float *>((raw_a + 63u) & ~uintptr_t{63u});
                    float *const logits_buf = sp_router_scratch_->logits.data();
                    if (gate_type == TensorType::FP16)
                    {
                        runFusedSPRouterAVX512<TensorType::FP16, true>(
                            hidden, gate_u16, q8_dst, a_packed_aligned, logits_buf, packed_all, snapshot_logits,
                            seq_len, row_start, row_count, d_model, num_experts, top_k,
                            params_.norm_topk_prob);
                    }
                    else
                    {
                        runFusedSPRouterAVX512<TensorType::BF16, false>(
                            hidden, gate_u16, q8_dst, a_packed_aligned, logits_buf, packed_all, snapshot_logits,
                            seq_len, row_start, row_count, d_model, num_experts, top_k,
                            params_.norm_topk_prob);
                    }
                    OMP_SINGLE([&]() {
                        cpu_kernel->markRouterQ8HiddenPublished(hidden, seq_len, d_model);
                        if (PerfStatsCollector::isDomainEnabled("kernel"))
                        {
                            if (gate_type == TensorType::FP16)
                            {
                                PerfStatsCollector::addCounter(
                                    "kernel", "cpu_moe_fp16_operand_router_calls", 1.0,
                                    "router", "cpu",
                                    {{"rows", std::to_string(row_count)},
                                     {"num_experts", std::to_string(num_experts)},
                                     {"hidden_operand", "half_rne"},
                                     {"gate_weights", "fp16"},
                                     {"accumulation", "fp32"},
                                     {"expert_q8_source", "original_fp32_hidden"},
                                     {"reduction", "fixed_256_lane_tree"},
                                     {"schedule", sp_prefill_tp_ctx_ ? "sp_single_team_l1d_4x4" : "single_rank_l1d_4x4"}});
                            }
                            else
                            {
                                PerfStatsCollector::addCounter(
                                    "kernel", "cpu_moe_bf16_router_calls", 1.0,
                                    "router", "cpu",
                                    {{"rows", std::to_string(row_count)},
                                     {"num_experts", std::to_string(num_experts)},
                                     {"hidden_operand", "fp32"},
                                     {"gate_weights", "bf16"},
                                     {"accumulation", "fp32"},
                                     {"reduction", "fixed_256_lane_tree"},
                                     {"schedule", sp_prefill_tp_ctx_ ? "sp_single_team_l1d_4x4" : "single_rank_l1d_4x4"}});
                            }
                        }
                    });
                    used_fused_sp_avx512 = true;
                }
#endif

                if (used_fused_sp_avx512 || sp_prefill_tp_ctx_)
                {
                    if (!used_fused_sp_avx512 && sp_packed_routes_.size() < static_cast<size_t>(seq_len) * packed_width)
                        sp_packed_routes_.resize(static_cast<size_t>(seq_len) * packed_width);
                    float *const packed_all = sp_packed_routes_.data();
                    thread_local MoERoutingResult local_routing;
                    if (!used_fused_sp_avx512)
                    {
                        if (row_count > 0)
                        {
                            struct BorrowedFP32SliceTensor final : ITensor
                            {
                                const float *ro_ptr = nullptr;
                                float *rw_ptr = nullptr;
                                std::vector<size_t> dims;
                                size_t count = 0;

                                BorrowedFP32SliceTensor(const float *ro, float *rw, size_t r, size_t c)
                                    : ro_ptr(ro), rw_ptr(rw), dims{r, c}, count(r * c) {}
                                int native_type_id() const override { return static_cast<int>(TensorType::FP32); }
                                const std::vector<size_t> &shape() const override { return dims; }
                                size_t numel() const override { return count; }
                                size_t size_bytes() const override { return count * sizeof(float); }
                                DeviceId home_device() const override { return DeviceId::cpu(); }
                                const float *data() const override { return ro_ptr; }
                                float *mutable_data() override { return rw_ptr; }
                                const void *raw_data() const override { return ro_ptr; }
                                void *raw_mutable_data() override { return rw_ptr; }
                                const void *gpu_data_ptr() const override { return nullptr; }
                                void *gpu_data_ptr() override { return nullptr; }
                                void to_fp32(float *dst) const override
                                {
                                    if (dst && ro_ptr && count > 0)
                                        std::memcpy(dst, ro_ptr, count * sizeof(float));
                                }
                            };
                            const float *slice_hidden =
                                hidden + static_cast<size_t>(row_start) * static_cast<size_t>(d_model);
                            float *slice_idx =
                                out_idx + static_cast<size_t>(row_start) * static_cast<size_t>(top_k);
                            float *slice_wt =
                                out_wt + static_cast<size_t>(row_start) * static_cast<size_t>(top_k);
                            BorrowedFP32SliceTensor hidden_view(
                                slice_hidden, nullptr, static_cast<size_t>(row_count), static_cast<size_t>(d_model));
                            BorrowedFP32SliceTensor idx_view(
                                slice_idx, slice_idx, static_cast<size_t>(row_count), static_cast<size_t>(top_k));
                            BorrowedFP32SliceTensor wt_view(
                                slice_wt, slice_wt, static_cast<size_t>(row_count), static_cast<size_t>(top_k));
                            if (!kernel->routeWithTensors(
                                    &hidden_view,
                                    params_.gate_weights,
                                    row_count, d_model, num_experts, top_k,
                                    params_.norm_topk_prob,
                                    &idx_view, &wt_view,
                                    local_routing))
                            {
                                LOG_ERROR("[MoERoutingStage] Sequence-Parallel CPU prefill routeWithTensors failed");
                                return false;
                            }
                            for (int rl = 0; rl < row_count; ++rl)
                            {
                                const int rg = row_start + rl;
                                const size_t lbase = static_cast<size_t>(rl) * static_cast<size_t>(top_k);
                                float *dst_pack = packed_all + static_cast<size_t>(rg) * packed_width;
                                for (int k = 0; k < top_k; ++k)
                                {
                                    dst_pack[static_cast<size_t>(k)] =
                                        static_cast<float>(local_routing.expert_indices[lbase + static_cast<size_t>(k)]);
                                    dst_pack[static_cast<size_t>(top_k + k)] =
                                        local_routing.expert_weights[lbase + static_cast<size_t>(k)];
                                }
                            }
                        }

                        // Publish complete seq_len-row router Q8_1 hidden bank for downstream tensor-sharded experts.
                        if (!cpu_kernel->publishTransportedRouterQ8Hidden(hidden, seq_len, d_model))
                        {
                            LOG_ERROR("[MoERoutingStage] Sequence-Parallel CPU prefill Q8 hidden publication failed");
                            return false;
                        }
                    }

                    if (sp_prefill_tp_ctx_ &&
                        !sp_prefill_tp_ctx_->allgatherRowSlicesFloats(
                            packed_all, seq_len, static_cast<int>(packed_width)))
                    {
                        LOG_ERROR("[MoERoutingStage] Sequence-Parallel CPU prefill route allgather failed");
                        return false;
                    }

                    OMP_SINGLE([&]() {
                        cached_routing_.expert_indices.resize(route_count);
                        cached_routing_.expert_weights.resize(route_count);
#ifdef ENABLE_PIPELINE_SNAPSHOTS
                        if (!used_fused_sp_avx512)
                        {
                            cached_routing_.router_logits.resize(
                                static_cast<size_t>(seq_len) * static_cast<size_t>(num_experts));
                            if (row_count > 0)
                            {
                                std::memcpy(
                                    cached_routing_.router_logits.data() +
                                        static_cast<size_t>(row_start) * static_cast<size_t>(num_experts),
                                    local_routing.router_logits.data(),
                                    static_cast<size_t>(row_count) * static_cast<size_t>(num_experts) * sizeof(float));
                            }
                        }
#else
                        cached_routing_.router_logits.clear();
#endif
                        for (int r = 0; r < seq_len; ++r)
                        {
                            const float *src_pack = packed_all + static_cast<size_t>(r) * packed_width;
                            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(top_k);
                            for (int k = 0; k < top_k; ++k)
                            {
                                const float f_idx = src_pack[static_cast<size_t>(k)];
                                const float wt = src_pack[static_cast<size_t>(top_k + k)];
                                out_idx[base + static_cast<size_t>(k)] = f_idx;
                                out_wt[base + static_cast<size_t>(k)] = wt;
                                cached_routing_.expert_indices[base + static_cast<size_t>(k)] = static_cast<int>(f_idx);
                                cached_routing_.expert_weights[base + static_cast<size_t>(k)] = wt;
                            }
                        }
                    });
#ifdef ENABLE_PIPELINE_SNAPSHOTS
                    if (sp_prefill_tp_ctx_ &&
                        !sp_prefill_tp_ctx_->allgatherRowSlicesFloats(
                            cached_routing_.router_logits.data(), seq_len, num_experts))
                    {
                        LOG_ERROR("[MoERoutingStage] Sequence-Parallel CPU prefill snapshot logit allgather failed");
                        return false;
                    }
#endif
                    routed = true;
                }
            }
        }
        if (!routed)
        {
            routed = device_active_rows
                         ? kernel->routeWithTensorsEffectiveSeqLen(
                               params_.input, params_.gate_weights,
                               seq_len, d_model, num_experts, top_k,
                               params_.norm_topk_prob,
                               params_.output_indices, params_.output_weights,
                               cached_routing_,
                               device_active_rows)
                         : kernel->routeWithTensors(
                               params_.input, params_.gate_weights,
                               seq_len, d_model, num_experts, top_k,
                               params_.norm_topk_prob,
                               params_.output_indices, params_.output_weights,
                               cached_routing_);
        }
        if (!routed)
        {
            LOG_ERROR("[MoERoutingStage] Routing failed");
            return false;
        }

        OMP_SINGLE([&]() {
            team_post_ok_ = true;
#ifdef ENABLE_PIPELINE_SNAPSHOTS
            /*
             * GPU routing always publishes device-authoritative tensors. Snapshot
             * collection drains those tensors only at its explicit observation
             * boundary; live routing never manufactures or adopts a host mirror.
             */
            if (!cached_routing_.router_logits.empty())
                router_logits_ = std::move(cached_routing_.router_logits);
            else
                router_logits_.clear();

            const size_t expected_topk =
                static_cast<size_t>(seq_len) * static_cast<size_t>(top_k);
            if (cached_routing_.expert_indices.size() >= expected_topk &&
                cached_routing_.expert_weights.size() >= expected_topk)
            {
                stashRoutingResults(cached_routing_.expert_indices,
                                    cached_routing_.expert_weights,
                                    seq_len,
                                    top_k);
            }
            else
            {
                routing_indices_f32_.clear();
                routing_weights_.clear();
                invalidateDumpInfoCache();
            }
#endif

            // Publish exact host-owned routing evidence. Multi-row CPU execution
            // contributes every logical row at once; GPU evidence remains in its
            // device runtime table until an explicit maintenance boundary.
            if (params_.decode_histogram && params_.device_id.is_cpu())
            {
                if (!publishCPURoutingEvidence())
                {
                    team_post_ok_ = false;
                    return;
                }
            }
            else if (params_.decode_histogram && params_.layer_idx >= 0 && seq_len == 1)
            {
                if (cached_routing_.expert_indices.size() >= static_cast<size_t>(top_k) &&
                    cached_routing_.expert_weights.size() >= static_cast<size_t>(top_k))
                {
                    params_.decode_histogram->record(
                        params_.layer_idx,
                        cached_routing_.expert_indices.data(),
                        cached_routing_.expert_weights.data(),
                        top_k);
                }
            }

            if (params_.device_id.is_cpu() &&
                params_.cpu_expert_storage_cache &&
                params_.layer_idx >= 0 &&
                params_.cpu_expert_storage_cache->managesLayer(params_.layer_idx) &&
                params_.output_indices && params_.output_weights)
            {
                const float *idx_data = params_.output_indices->data();
                const float *wt_data = params_.output_weights->data();
                if (idx_data && wt_data)
                {
                    const int logical_rows =
                        params_.host_logical_row_count > 0
                            ? std::min(params_.host_logical_row_count, seq_len)
                            : seq_len;
                    const std::size_t max_wave =
                        params_.cpu_expert_storage_cache->maxBatchPinSlots(params_.layer_idx);
                    std::vector<int> wave_experts;
                    wave_experts.reserve(std::min<std::size_t>(
                        max_wave, static_cast<std::size_t>(logical_rows) * static_cast<std::size_t>(top_k)));
                    for (int r = 0; r < logical_rows && wave_experts.size() < max_wave; ++r)
                    {
                        for (int k = 0; k < top_k && wave_experts.size() < max_wave; ++k)
                        {
                            const std::size_t slot =
                                static_cast<std::size_t>(r) * static_cast<std::size_t>(top_k) +
                                static_cast<std::size_t>(k);
                            if (wt_data[slot] == 0.0f)
                                continue;
                            const int eid = static_cast<int>(idx_data[slot]);
                            if (eid < 0 || eid >= num_experts)
                                continue;
                            if (std::find(wave_experts.begin(), wave_experts.end(), eid) == wave_experts.end())
                                wave_experts.push_back(eid);
                        }
                    }
                    if (!wave_experts.empty())
                    {
                        params_.cpu_expert_storage_cache->prefetchExact(params_.layer_idx, wave_experts);
                    }
                }
            }
        });
        if (!team_post_ok_)
            return false;

        LOG_TRACE("[MoERoutingStage] Routed " << seq_len << " tokens to top-"
                                              << top_k << " of " << num_experts << " experts");
        return true;
    }

    size_t MoERoutingStage::estimatedFlops() const
    {
        // Gate GEMV: seq_len * d_model * num_experts
        // Top-k: seq_len * num_experts * log2(num_experts)
        const size_t gate_flops = static_cast<size_t>(params_.seq_len) * params_.d_model * params_.num_experts;
        const int log2_experts = (params_.num_experts > 0)
                                     ? static_cast<int>(std::ceil(std::log2(params_.num_experts)))
                                     : 0;
        const size_t topk_flops = static_cast<size_t>(params_.seq_len) * params_.num_experts * log2_experts;
        return gate_flops + topk_flops;
    }

    bool MoERoutingStage::isGraphCapturable() const
    {
        if (params_.force_decode_equivalent_verifier_prefill)
            return isDecodeEquivalentVerifierPrefillGraphCapturable();

        if (params_.force_grouped_verifier_prefill_for_decode)
            return isDeviceRoutedPrefillGraphCapturable();

        return isDeviceRoutedDecodeGraphCapturable() ||
               isDeviceRoutedPrefillGraphCapturable();
    }

    bool MoERoutingStage::supportsGraphCaptureAfterLaunchPreparation() const
    {
#if !defined(HAVE_ROCM) && !defined(HAVE_CUDA)
        return false;
#else
        if (params_.force_decode_equivalent_verifier_prefill)
            return isDecodeEquivalentVerifierPrefillGraphCaptureSupported();

        const bool decode_shape_supported =
            !params_.force_grouped_verifier_prefill_for_decode &&
            supportsDeviceRoutedDecodeGraphCaptureBackend(params_.device_id) &&
            params_.seq_len == 1 &&
            params_.d_model > 0 &&
            params_.num_experts > 0 &&
            params_.top_k > 0 &&
            params_.top_k <= params_.num_experts &&
            params_.top_k <= DecodeExpertHistogram::MAX_TOP_K &&
            params_.input &&
            params_.gate_weights &&
            params_.output_indices &&
            params_.output_weights;
        const bool decode_supported =
            decode_shape_supported &&
            ((params_.decode_route_publication ==
                  MoEDecodeRoutePublicationPolicy::DeviceRuntimeTable &&
              params_.moe_runtime_table &&
              params_.layer_idx >= 0) ||
             (params_.decode_route_publication ==
                  MoEDecodeRoutePublicationPolicy::FixedCapacityOverlayTicket &&
              !params_.moe_runtime_table &&
              params_.layer_idx >= 0));

        return decode_supported || isDeviceRoutedPrefillGraphCaptureSupported();
#endif
    }

    std::string MoERoutingStage::graphCaptureReadinessDebugString() const
    {
        const bool decode_equivalent_supported =
            isDecodeEquivalentVerifierPrefillGraphCaptureSupported();
        const bool decode_equivalent_ready =
            isDecodeEquivalentVerifierPrefillGraphCapturable();
        const bool runtime_decode_ready =
            isDeviceRoutedDecodeGraphCapturable();
        const bool prefill_supported =
            isDeviceRoutedPrefillGraphCaptureSupported();
        const bool prefill_ready =
            isDeviceRoutedPrefillGraphCapturable();

        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.layer_idx
            << " seq_len=" << params_.seq_len
            << " d_model=" << params_.d_model
            << " num_experts=" << params_.num_experts
            << " top_k=" << params_.top_k
            << " row_execution_policy="
            << routedExpertRowExecutionPolicyToString(
                   params_.routed_row_execution_policy)
            << " force_grouped_verifier="
            << (params_.force_grouped_verifier_prefill_for_decode ? "true" : "false")
            << " force_decode_equivalent="
            << (params_.force_decode_equivalent_verifier_prefill ? "true" : "false")
            << " input=" << (params_.input ? "true" : "false")
            << " gate=" << (params_.gate_weights ? "true" : "false")
            << " indices=" << (params_.output_indices ? "true" : "false")
            << " weights=" << (params_.output_weights ? "true" : "false")
            << " kernel=" << (moe_kernel_ ? "true" : "false")
            << " runtime_table=" << (params_.moe_runtime_table ? "true" : "false")
            << " decode_route_publication="
            << (params_.decode_route_publication ==
                        MoEDecodeRoutePublicationPolicy::DeviceRuntimeTable
                    ? "device-runtime-table"
                    : "fixed-capacity-overlay-ticket")
            << " runtime_layer=" << (moe_runtime_layer_ ? "true" : "false")
            << " active_row_count_device="
            << (params_.active_row_count_device ? "true" : "false")
            << " runtime_decode_ready="
            << (runtime_decode_ready ? "true" : "false")
            << " grouped_prefill_supported="
            << (prefill_supported ? "true" : "false")
            << " grouped_prefill_ready="
            << (prefill_ready ? "true" : "false")
            << " decode_equivalent_supported="
            << (decode_equivalent_supported ? "true" : "false")
            << " decode_equivalent_ready="
            << (decode_equivalent_ready ? "true" : "false");
        return out.str();
    }

    bool MoERoutingStage::supportsLazyPrefillGraphCapturePreflight() const
    {
        if (params_.force_decode_equivalent_verifier_prefill)
            return isDecodeEquivalentVerifierPrefillGraphCaptureSupported();
        return isDeviceRoutedPrefillGraphCaptureSupported();
    }

    bool MoERoutingStage::supportsPaddedPrefillGraphCapturePreflight() const
    {
        return supportsLazyPrefillGraphCapturePreflight() &&
               params_.active_row_count_device != nullptr;
    }

    bool MoERoutingStage::supportsPaddedPrefillRealLengthContract() const
    {
        return isDeviceRoutedPrefillGraphCaptureSupported() &&
               params_.active_row_count_device != nullptr;
    }

    bool MoERoutingStage::isDeviceRoutedDecodeGraphCapturable() const
    {
        return isRuntimeTableDecodeGraphCapturable() ||
               isOverlayTicketDecodeGraphCapturable();
    }

    bool MoERoutingStage::isRuntimeTableDecodeGraphCapturable() const
    {
#if !defined(HAVE_ROCM) && !defined(HAVE_CUDA)
        return false;
#else
        if (params_.force_decode_equivalent_verifier_prefill)
            return false;

        if (params_.decode_route_publication !=
            MoEDecodeRoutePublicationPolicy::DeviceRuntimeTable)
        {
            return false;
        }

        // Runtime-table decode routing is capture-safe when the GPU backend
        // keeps top-k routing tensors device-resident. Snapshot builds drain
        // tensor outputs after replay instead of forcing host top-k/logit
        // materialization during capture.
        return supportsDeviceRoutedDecodeGraphCaptureBackend(params_.device_id) &&
               !params_.force_grouped_verifier_prefill_for_decode &&
               params_.seq_len == 1 &&
               params_.d_model > 0 &&
               params_.num_experts > 0 &&
               params_.top_k > 0 &&
               params_.top_k <= params_.num_experts &&
               params_.top_k <= DecodeExpertHistogram::MAX_TOP_K &&
               params_.input &&
               params_.gate_weights &&
               params_.output_indices &&
               params_.output_weights &&
               params_.moe_runtime_table &&
               hasInitializedRuntimeTableIfProvided();
#endif
    }

    bool MoERoutingStage::isOverlayTicketDecodeGraphCaptureSupported() const
    {
#if !defined(HAVE_ROCM) && !defined(HAVE_CUDA)
        return false;
#else
        return params_.decode_route_publication ==
                   MoEDecodeRoutePublicationPolicy::FixedCapacityOverlayTicket &&
               !params_.force_decode_equivalent_verifier_prefill &&
               !params_.force_grouped_verifier_prefill_for_decode &&
               supportsDeviceRoutedDecodeGraphCaptureBackend(params_.device_id) &&
               params_.seq_len == 1 &&
               params_.d_model > 0 &&
               params_.num_experts > 0 &&
               params_.top_k > 0 &&
               params_.top_k <= params_.num_experts &&
               params_.top_k <= DecodeExpertHistogram::MAX_TOP_K &&
               params_.input &&
               params_.gate_weights &&
               params_.output_indices &&
               params_.output_weights &&
               !params_.moe_runtime_table &&
               params_.layer_idx >= 0;
#endif
    }

    bool MoERoutingStage::isOverlayTicketDecodeGraphCapturable() const
    {
        /*
         * The ticket publisher consumes the ordinary device-authoritative
         * top-k tensors.  Launch preparation must already have resolved the
         * backend wrapper and every persistent router scratch address before
         * this stage can be admitted to a captured segment.
         */
        return isOverlayTicketDecodeGraphCaptureSupported() &&
               moe_kernel_ != nullptr;
    }

    bool MoERoutingStage::isDeviceRoutedPrefillExecutionSupported() const
    {
        if (params_.force_decode_equivalent_verifier_prefill)
            return false;

        /*
         * Physical row count is not an execution-phase discriminator. A
         * one-row prefix-cache suffix is still a prefill transaction and owns
         * the same device-published real-row scalar as every larger bucket.
         * Treating M=1 as decode-only made the smallest serving bucket
         * impossible to pre-materialize, even though its runtime-table route
         * is already graph-safe. The device pointer is the typed prefill
         * authority; no host scalar or test-only mode is consulted here.
         */
        const bool device_owned_prefill_geometry =
            params_.active_row_count_device != nullptr;
        const bool forced_decode_replay =
            params_.force_grouped_verifier_prefill_for_decode && params_.seq_len == 1;
        return supportsGroupedPrefillExecutionBackend(params_.device_id) &&
               (params_.seq_len > 1 || forced_decode_replay ||
                device_owned_prefill_geometry) &&
               params_.d_model > 0 &&
               params_.num_experts > 0 &&
               params_.top_k > 0 &&
               params_.top_k <= params_.num_experts &&
               params_.input &&
               params_.gate_weights &&
               params_.output_indices &&
               params_.output_weights;
    }

    bool MoERoutingStage::isDeviceRoutedPrefillGraphCaptureSupported() const
    {
        // Cold padded-bucket preflight can run before ensureMoEKernel() has
        // been called. Validate the backend, shape, and tensor contract here;
        // isDeviceRoutedPrefillGraphCapturable() adds prepared-kernel readiness.
        return supportsGroupedPrefillGraphCaptureBackend(params_.device_id) &&
               isDeviceRoutedPrefillExecutionSupported();
    }

    bool MoERoutingStage::isDeviceRoutedPrefillGraphCapturable() const
    {
        // Prefill routing is graph-capturable on supported GPU backends when
        // the full path is device-only and explicit launch preparation has
        // resolved the lazy MoE kernel. routeWithTensors() in non-snapshot
        // Release builds performs no D2H or backend stream synchronization.
        return isDeviceRoutedPrefillGraphCaptureSupported() && moe_kernel_ != nullptr;
    }

    bool MoERoutingStage::isDecodeEquivalentVerifierPrefillExecutionSupported() const
    {
        return params_.force_decode_equivalent_verifier_prefill &&
               params_.device_id.is_gpu() &&
               supportsGroupedPrefillExecutionBackend(params_.device_id) &&
               params_.seq_len >= 1 &&
               params_.d_model > 0 &&
               params_.num_experts > 0 &&
               params_.top_k > 0 &&
               params_.top_k <= params_.num_experts &&
               params_.input &&
               params_.gate_weights &&
               params_.output_indices &&
               params_.output_weights &&
               hasCompleteOverlayVerifierLedgerBinding();
    }

    bool MoERoutingStage::isDecodeEquivalentVerifierPrefillGraphCaptureSupported() const
    {
        return supportsGroupedPrefillGraphCaptureBackend(params_.device_id) &&
               isDecodeEquivalentVerifierPrefillExecutionSupported();
    }

    bool MoERoutingStage::isDecodeEquivalentVerifierPrefillGraphCapturable() const
    {
        return isDecodeEquivalentVerifierPrefillGraphCaptureSupported() &&
               moe_kernel_ != nullptr;
    }

    bool MoERoutingStage::hasCompleteOverlayVerifierLedgerBinding() const
    {
        if (params_.grouped_verifier_histogram_role !=
            MoEGroupedVerifierHistogramRole::DeferredAcceptedRows)
            return true;
        if (!params_.device_id.is_gpu() ||
            !params_.force_decode_equivalent_verifier_prefill ||
            !params_.moe_runtime_table ||
            !moe_runtime_layer_ ||
            params_.layer_idx < 0 ||
            params_.seq_len <= 1 ||
            params_.top_k <= 0)
        {
            return false;
        }

        const auto &host_layer =
            params_.moe_runtime_table->hostLayerState(params_.layer_idx);
        const uint64_t required_routes =
            static_cast<uint64_t>(params_.seq_len) *
            static_cast<uint64_t>(params_.top_k);
        return host_layer.deferred_verifier_route_expert_ids != nullptr &&
               host_layer.deferred_verifier_route_participant_ids != nullptr &&
               static_cast<uint64_t>(
                   host_layer.deferred_verifier_route_capacity) >=
                   required_routes;
    }

    bool MoERoutingStage::hasInitializedRuntimeTableIfProvided() const
    {
        if (!params_.moe_runtime_table)
            return false;
        if (!moe_runtime_layer_ || params_.layer_idx < 0)
            return false;
        if (params_.moe_runtime_table->decodeRuntimePublicationRequired(params_.layer_idx))
            return false;

        const auto &state = params_.moe_runtime_table->hostLayerState(params_.layer_idx);
        return state.active_bank <= 1 &&
               state.active_epoch > 0 &&
               state.expert_count == static_cast<uint32_t>(params_.num_experts) &&
               state.top_k == static_cast<uint32_t>(params_.top_k) &&
               state.banks[state.active_bank].epoch == state.active_epoch &&
               state.banks[state.active_bank].expert_count == static_cast<uint32_t>(params_.num_experts);
    }

    bool MoERoutingStage::supportsBackend(ComputeBackendType backend) const
    {
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
#if defined(HAVE_CUDA)
        case ComputeBackendType::GPU_CUDA:
            return true;
#endif
#if defined(HAVE_ROCM)
        case ComputeBackendType::GPU_ROCM:
            return true;
#endif
        default:
            return false;
        }
    }

    StageBufferRequirements MoERoutingStage::getBufferRequirements() const
    {
        StageBufferRequirements reqs;
        if (params_.input)
            reqs.addInput("input", params_.input->shape(), toBufferTensorType(params_.input->native_type()));
        if (params_.owned_rows)
        {
            auto *packet = params_.owned_rows->packet;
            reqs.addOutput("router_packet", packet->shape(), toBufferTensorType(packet->native_type()));
            return reqs;
        }
        if (params_.output_indices)
            reqs.addOutput("output_indices", params_.output_indices->shape(), toBufferTensorType(params_.output_indices->native_type()));
        if (params_.output_weights)
            reqs.addOutput("output_weights", params_.output_weights->shape(), toBufferTensorType(params_.output_weights->native_type()));
        return reqs;
    }

    StageBufferContract MoERoutingStage::bufferContract() const
    {
        auto contract = StageBufferContract::build();

        contract.addInput(params_.input_buffer_id);
        if (params_.owned_rows)
            contract.addOutput(params_.owned_rows->packet_id);
        else
        {
            contract.addOutput(params_.output_indices_buffer_id);
            contract.addOutput(params_.output_weights_buffer_id);
        }

        // Gate weights are model weights, not arena-managed
        if (params_.gate_weights)
            contract.addWeight(params_.gate_weights);
        if (params_.scoring_selection_bias)
            contract.addWeight(const_cast<TensorBase *>(params_.scoring_selection_bias));
        if (params_.scoring_hash_table)
            contract.addWeight(const_cast<TensorBase *>(params_.scoring_hash_table));
        if (params_.scoring_image_bias)
            contract.addWeight(const_cast<TensorBase *>(params_.scoring_image_bias));

        return contract;
    }

    StageDumpInfo MoERoutingStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.input)
            info.addInput("input", params_.input, params_.seq_len, params_.d_model);
        if (params_.gate_weights)
            info.addWeight("gate_weights", params_.gate_weights);

        /*
         * CPU routing may retain host results. GPU routing instead exposes the
         * canonical workspace through a pure-device tensor view so captured
         * diagnostics copy the exact post-softmax router probabilities D2D on
         * the producer stream. The workspace name is historical; every backend
         * publishes the interface-level probability contract after routing.
         */
        if (router_logits_device_view_)
        {
            info.addOutput("router_logits", router_logits_device_view_.get(),
                           router_logits_device_view_->rows(),
                           static_cast<size_t>(params_.num_experts));
            if (params_.owned_rows)
                info.outputs.back().row_layout = SnapshotCompactRows{
                    params_.owned_rows->layout.partition, params_.seq_len};
            else if (params_.probability_snapshot_partition)
                info.outputs.back().row_layout = SnapshotCompactRows{
                    *params_.probability_snapshot_partition, params_.seq_len, SnapshotRowStorage::CompleteReplicated};
        }
        else if (!router_logits_.empty())
            info.addOutput("router_logits", router_logits_.data(),
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.num_experts));
        if (!routing_indices_f32_.empty())
            info.addOutput("routing_indices", routing_indices_f32_.data(),
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.top_k));
        if (!routing_weights_.empty())
            info.addOutput("routing_weights", routing_weights_.data(),
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.top_k));

        // Output tensors
        if (params_.output_indices && !params_.owned_rows)
            info.addOutput("output_indices_tensor", params_.output_indices,
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.top_k));
        if (params_.output_weights && !params_.owned_rows)
            info.addOutput("output_weights_tensor", params_.output_weights,
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.top_k));

        info.addScalarInt("num_experts", params_.num_experts);
        info.addScalarInt("top_k", params_.top_k);
        return info;
    }

    WorkspaceRequirements MoERoutingStage::getWorkspaceRequirements(
        int m,
        int,
        int) const
    {
        if (params_.device_id.is_cpu())
        {
            WorkspaceRequirements reqs;
            reqs.cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
                CPURouterQ8StorageLayout::declare(
                    std::max({1,m,params_.seq_len}),params_.d_model,params_.device_id));
            return reqs;
        }
        if (!params_.device_id.is_cuda() && !params_.device_id.is_rocm())
            return WorkspaceRequirements{};

        /*
         * A stage's tensors describe one concrete graph bucket, whereas `m`
         * describes the stable-address envelope shared by the complete serial
         * graph family.  Neither may weaken the other.  In particular, the
         * server can first capture a 39-row chat request and then admit a
         * 68-row multi-turn request; using only `params_.seq_len` would publish
         * 39 rows of router storage and make the second request impossible.
         */
        const int workspace_rows =
            std::max({1, m, params_.seq_len});
        WorkspaceRequirements reqs =
            params_.device_id.is_rocm()
                ? MoEWorkspaceBuffers::rocmRouting(
                      workspace_rows,
                      params_.d_model,
                      params_.num_experts)
                : MoEWorkspaceBuffers::cudaRouting(
                      workspace_rows,
                      params_.d_model,
                      params_.num_experts,
                      // Only an FP32 prepared gate binds the Q8 gate cache;
                      // an unbound gate keeps the conservative declaration.
                      !params_.gate_weights ||
                              (params_.gate_weights->native_type() == TensorType::FP32 &&
                               debugEnv().gemm.cuda_moe_router_q8)
                          ? MoEWorkspaceBuffers::CUDARouterGateCache::Q8
                          : MoEWorkspaceBuffers::CUDARouterGateCache::None);

        if (params_.device_rebalance_route_apply)
        {
            const std::string &workspace_name =
                params_.device_rebalance_workspace_name;
            const size_t command_buffer_count =
                static_cast<size_t>(std::max<uint32_t>(
                    1u,
                    params_.device_rebalance_command_buffer_count));
            const size_t plan_capacity =
                static_cast<size_t>(params_.device_rebalance_plan_capacity);
            reqs.buffers.push_back({
                MoEDeviceRebalanceStage::workspaceBufferName(
                    MoEDeviceRebalanceStage::WS_TRANSFER_PLAN,
                    workspace_name),
                command_buffer_count * plan_capacity *
                    sizeof(DeviceMoERebalancePlanEntry),
                256,
                true});
            reqs.buffers.push_back({
                MoEDeviceRebalanceStage::workspaceBufferName(
                    MoEDeviceRebalanceStage::WS_COMMAND_HEADER,
                    workspace_name),
                command_buffer_count *
                    sizeof(DeviceMoERebalanceCommandBufferHeader),
                256,
                true});
            reqs.buffers.push_back({
                MoEDeviceRebalanceStage::workspaceBufferName(
                    MoEDeviceRebalanceStage::WS_APPLY_STATUS,
                    workspace_name),
                sizeof(DeviceMoERebalanceApplyStatus),
                256,
                true});
            reqs.buffers.push_back({
                MoEDeviceRebalanceStage::workspaceBufferName(
                    MoEDeviceRebalanceStage::WS_CONTROLLER_STATE,
                    workspace_name),
                sizeof(DeviceMoERebalanceGraphControllerState),
                256,
                true});
        }
        return reqs;
    }

    void MoERoutingStage::bindWorkspace(DeviceWorkspaceManager *workspace)
    {
        /*
         * The view must never outlive the workspace address it describes.
         * Drop it before replacing either the workspace or the backend
         * kernel's scratch binding. Null is the interface's explicit unbind:
         * retain backing owners while revoking manager and device-view borrows.
         */
        if (params_.device_id.is_cpu() && workspace)
        {
            const auto requested = std::make_shared<const CPURouterQ8StorageLayout>(
                CPURouterQ8StorageLayout::declare(
                    std::max(1,params_.seq_len),params_.d_model,params_.device_id));
            workspace->requireCPURouterQ8Storage(requested);
            const auto storage = workspace->cpuRouterQ8Storage();
            if (!storage)
                throw std::logic_error("CPU router requires declared publication storage");
            auto *kernel = dynamic_cast<CPUMoEKernel *>(acquireMoEKernelObject());
            if (!kernel)
                throw std::logic_error("CPU router has no CPU kernel");
            kernel->bindRouterQ8HiddenStorage(storage);
        }
        router_logits_device_view_.reset();
        bound_workspace_ = workspace;
        if (moe_kernel_)
        {
            if (auto *consumer = dynamic_cast<IWorkspaceConsumer *>(moe_kernel_))
            {
                if (workspace)
                    consumer->bindWorkspace(workspace);
                else
                    consumer->unbindWorkspace();
            }
        }

        if (!bindRouterLogitsDeviceView() && workspace && params_.device_id.is_gpu())
        {
            LOG_ERROR("[MoERoutingStage] GPU workspace does not expose the "
                      "complete canonical router-logit buffer"
                      << " device=" << params_.device_id.toString()
                      << " layer=" << params_.layer_idx
                      << " rows=" << params_.seq_len
                      << " experts=" << params_.num_experts);
        }
        invalidateDumpInfoCache();
    }

    bool MoERoutingStage::bindRouterLogitsDeviceView()
    {
        if (!params_.device_id.is_gpu() || !bound_workspace_)
            return true;

        if (params_.seq_len <= 0 || params_.num_experts <= 0 ||
            bound_workspace_->device() != params_.device_id)
        {
            router_logits_device_view_.reset();
            return false;
        }

        const size_t rows = params_.owned_rows
            ? static_cast<size_t>(params_.owned_rows->layout.partition.capacityFor(params_.seq_len))
            : static_cast<size_t>(params_.seq_len);
        const size_t experts = static_cast<size_t>(params_.num_experts);
        if (rows > std::numeric_limits<size_t>::max() / experts ||
            rows * experts > std::numeric_limits<size_t>::max() / sizeof(float))
        {
            router_logits_device_view_.reset();
            return false;
        }

        const size_t required_bytes = rows * experts * sizeof(float);
        void *const route_logits =
            bound_workspace_->getBuffer(MoEWorkspaceBuffers::ROUTE_LOGITS);
        const size_t available_bytes =
            bound_workspace_->getBufferSize(MoEWorkspaceBuffers::ROUTE_LOGITS);
        if (!route_logits || available_bytes < required_bytes)
        {
            router_logits_device_view_.reset();
            return false;
        }

        if (router_logits_device_view_ &&
            router_logits_device_view_->gpu_data_ptr() == route_logits &&
            router_logits_device_view_->shape() ==
                std::vector<size_t>{rows, experts})
        {
            return true;
        }

        router_logits_device_view_ = std::make_unique<GpuTensorView>(
            route_logits,
            rows,
            experts,
            TensorType::FP32,
            params_.device_id);
        invalidateDumpInfoCache();
        return true;
    }

    void MoERoutingStage::unbindWorkspace()
    {
        bindWorkspace(nullptr);
    }

    bool MoERoutingStage::hasWorkspace() const
    {
        return bound_workspace_ != nullptr;
    }

    DeviceWorkspaceManager *MoERoutingStage::getWorkspace() const
    {
        return bound_workspace_;
    }

} // namespace llaminar2
