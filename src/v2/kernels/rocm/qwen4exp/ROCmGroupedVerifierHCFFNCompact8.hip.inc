/**
 * @file ROCmGroupedVerifierHCFFNCompact8.hip.inc
 * @brief L1I-compact (<= 48 KB), 0-spill, PRIV=0, RMax=8 persistent cooperative MI50
 *        megakernel for canonical QFN grouped MTP verification (`M <= 8`, `H = 2560`,
 *        `R = 320`, `E = 512`, `top_k = 10`, `gdim = 60`, `FP32` router, `direct_ok`).
 *
 * Key silicon advances over general `groupedVerifierHCFFNKernel` (`127 KB`, `RMax = 4`):
 *   - Phases 1..3: `executeVerifierHCPrefix1024Compact8<false, true, true>` defers `FP32`
 *     Injection to Phase 7 idle `waves 4..7` (`0.00 us` critical path).
 *   - Phase 4a: FP32-only `1W` Router with `w0_0, w1_0` / `w0_3, w1_3` prefetched BEFORE LDS
 *     staging and paired zero-spill `accLds8` (`~35 VGPR`, `0 Vsp`), overlapping `SharedGateDot`
 *     and `mixed_q8` on free `waves 12..15`.
 *   - Phase 4bc: `selectExact512Wave1PerRow` + 2-bucket ActiveDir on CTA 0, single-pass
 *     1.00x-HBM2 `Shared GU` on CTAs `1..fs_quarters` (strips `selectExactPortable1024`).
 *   - Phase 5 (`P5_RoutedGU`): 1-pass `RMax = 8` `Pipe = 1` split-4+4 unpack (`Q4_K`/`IQ4_XS`
 *     /`Q5_1`/`Q8_0`, `0 Vsp`, `PRIV = 0`), halving HBM2 weight reads on `count = 5..8` experts,
 *     with 3-in-flight unrolled 5-block `count == 1` fast path and `aux = 2` superblock scales.
 *   - Phase 6 (`P6_Down`): Wave64 `Batch = 1` dynamic claim with always-LDS `RMax = 8`
 *     (`Pipe = 1` for `Q5_1`/`Q6_K`/`IQ2_S`, `Pipe = 2` for `Q5_0`/`Q8_0`/`IQ4_NL`/`Q2_0`).
 *   - Phase 7 (`P7_Fold`): Single-pass `waves 8..15` deterministic ascending `RouteFold +
 *     SharedGateAdd` running 100% concurrently with deferred `FP32 Injection` on `waves 4..7`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    /** @brief Lean single-pass 4-col Shared Gate+Up+SwiGLU for `M <= 8, H = 2560, actual_parts <= 16`. */
    template <int FixedCB>
    __device__ __forceinline__ void fusedSharedGateUp4ColCompact8(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fs,
        int r_count, // <= 8
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold,
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
        constexpr int bpr = 80;
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = __builtin_amdgcn_readfirstlane(wave >= 8) != 0;
        const int p_slot = __builtin_amdgcn_readfirstlane(wave & 7);
        const int lane = tid & 63;
        const int r_loc = lane >> 3;
        const int p_lane = (p_slot << 1) | ((lane >> 2) & 1);
        const int c_local = lane & 3;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const bool r_act = (r_loc < r_count);
        const int src_row = r_act ? r_loc : 0;
        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
        const auto *rx_q8_i4 = reinterpret_cast<const int4 *>(act_q8 + static_cast<std::size_t>(src_row) * 2560u);
        const float2 *rx_meta = act_meta + static_cast<std::size_t>(src_row) * 80u;

        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
        float acc = 0.0f;

        if (r_act && p_lane < actual_parts && b0 < b1)
        {
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                        static_cast<std::uint32_t>(col));
                    auto consumeShSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return rx_meta[bk]; },
                            static_cast<std::uint32_t>(bk), hsb);
                    };
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                        consumeShSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                }
                else
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, -1>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return rx_meta[b]; });
                    }
                }
            }
            else
            {
                auto consumeSh = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                        acc, raw, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                        [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return rx_meta[bk]; });
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                int b = b0;
#pragma unroll 1
                for (; b + 1 < b1; b += 2)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeSh(b, rA);
                    if (b + 2 < b1)
                        rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                    consumeSh(b + 1, rB);
                }
                if (b < b1)
                    consumeSh(b, rA);
            }
        }
        if (r_act)
            lds_fold[(r_loc * 2 + (is_up ? 1 : 0)) * 64 + p_lane * 4 + c_local] = acc;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        if (tid < r_count * 4)
        {
            const int lr = tid >> 2;
            const int cl = tid & 3;
            const float *gp = lds_fold + (lr * 2 + 0) * 64 + cl;
            const float *up_p = lds_fold + (lr * 2 + 1) * 64 + cl;
            float run_g = 0.0f;
            float run_u = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            for (; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 4]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 4]);
            }
            const std::size_t off = static_cast<std::size_t>(lr) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            if (shared_gate_scratch) shared_gate_scratch[off] = run_g;
            if (shared_up_scratch) shared_up_scratch[off] = run_u;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
    }

    /** @brief Lean 1-pass `count == 1` Routed Gate+Up (`H = 2560`, `actual_parts <= 16`, 3-in-flight 5-blk!). */
    template <int FixedCB>
    __device__ __forceinline__ void fusedGateUpSingleRowCompact8(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fr,
        int src_row,
        int dst_slot,
        int blk,
        int fr_blocks,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        std::int8_t *routed_q8,
        float2 *routed_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold) noexcept
    {
        constexpr int bpr = 80;
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;
        const int c_local = lt & 31;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto *rx_q8_i4 = reinterpret_cast<const int4 *>(act_q8 + static_cast<std::size_t>(src_row) * 2560u);
        const float2 *rx_meta = act_meta + static_cast<std::size_t>(src_row) * 80u;
        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fr));

        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
        float acc = 0.0f;

        if (p_lane < actual_parts && b0 < b1)
        {
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                        static_cast<std::uint32_t>(col));
                    auto consumeSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                            acc, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return rx_meta[bk]; },
                            static_cast<std::uint32_t>(bk), hsb);
                    };
                    if constexpr (FixedCB == 5 || FixedCB == 24 || FixedCB == 12)
                    {
                        if (__builtin_expect((b1 - b0) == 5, 1))
                        {
                            auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                            auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                            auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
                            consumeSb(b0 + 0, r0);
                            r0 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 3), static_cast<std::uint32_t>(col));
                            consumeSb(b0 + 1, r1);
                            r1 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 4), static_cast<std::uint32_t>(col));
                            consumeSb(b0 + 2, r2);
                            consumeSb(b0 + 3, r0);
                            consumeSb(b0 + 4, r1);
                        }
                        else
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                consumeSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            consumeSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                }
                else
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, -1>(
                            acc, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return rx_meta[b]; });
                    }
                }
            }
            else
            {
                auto consumeFlat = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                        acc, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                        [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                        [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return rx_meta[bk]; });
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                int b = b0;
#pragma unroll 1
                for (; b + 1 < b1; b += 2)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeFlat(b, rA);
                    if (b + 2 < b1)
                        rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                    consumeFlat(b + 1, rB);
                }
                if (b < b1)
                    consumeFlat(b, rA);
            }
        }
        {
            int t_fold = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_fold));
            lds_fold[t_fold] = acc;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < 32)
        {
            int t_r = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_r));
            float run_g = 0.0f;
            float run_u = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float g0 = lds_fold[(pi + 0) * 32 + t_r], g1 = lds_fold[(pi + 1) * 32 + t_r];
                float g2 = lds_fold[(pi + 2) * 32 + t_r], g3 = lds_fold[(pi + 3) * 32 + t_r];
                float u0 = lds_fold[512 + (pi + 0) * 32 + t_r], u1 = lds_fold[512 + (pi + 1) * 32 + t_r];
                float u2 = lds_fold[512 + (pi + 2) * 32 + t_r], u3 = lds_fold[512 + (pi + 3) * 32 + t_r];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            for (; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, lds_fold[pi * 32 + t_r]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, lds_fold[512 + pi * 32 + t_r]);
            }
            const float sw = rocm::decode_equivalent::swigluValue(run_g, run_u);
            const std::size_t elem_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(Fr) +
                static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(col_base) + t_r);
            const std::size_t blk_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(fr_blocks) +
                static_cast<std::size_t>(blk);
            quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
        }
    }

    /**
     * @brief Lean 1-pass `RMax = 8` (or `4` for `Q6_K`/`IQ2_S`) `Pipe = 1` split-4+4 Routed Gate+Up.
     *
     * Eliminates 2x HBM2 weight passes on `count = 5..8` experts while compiling with 0B spills
     * (`61..62 VGPR`, `PRIV = 0`, `544 GB/s` on `Q4_K` and `443 GB/s` on `IQ4_XS`).
     */
    template <int FixedCB, int RMax, typename EpilogueFn>
    __device__ __forceinline__ void fusedGateUpMultiRowCompact8(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold,
        EpilogueFn epilogue_fn) noexcept
    {
        constexpr int bpr = 80;
        constexpr int i4_stride = 160;
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;
        const int c_local = lt & 31;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(N));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);

        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
        float acc[RMax]{};

        if (p_lane < actual_parts && b0 < b1)
        {
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                        static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, 2, RMax>(
                            acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                            [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; },
                            static_cast<std::uint32_t>(b), hsb);
                    }
                }
                else
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, -1, RMax>(
                            acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                            [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                    }
                }
            }
            else
            {
#pragma unroll 1
                for (int b = b0; b < b1; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<FixedCB, true>(
                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, 0, RMax>(
                        acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                        [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                        [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                        [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                }
            }
        }

        // Single-pass 1-barrier LDS fold (`RMax * 4 KB <= avail_fold_bytes` guaranteed for all M <= 8!).
        {
            int t_fold = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_fold));
#pragma unroll
            for (int r = 0; r < RMax; ++r)
            {
                if (r < r_count)
                    lds_fold[r * 1024 + t_fold] = acc[r];
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < r_count * 32)
        {
            int t_r = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_r));
            const int lr = t_r >> 5;
            const int cl = t_r & 31;
            const float *gp = lds_fold + (lr * 2 + 0) * 512 + cl;
            const float *up_p = lds_fold + (lr * 2 + 1) * 512 + cl;
            float run_g = 0.0f;
            float run_u = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float g0 = gp[(pi + 0) * 32], g1 = gp[(pi + 1) * 32], g2 = gp[(pi + 2) * 32], g3 = gp[(pi + 3) * 32];
                float u0 = up_p[(pi + 0) * 32], u1 = up_p[(pi + 1) * 32], u2 = up_p[(pi + 2) * 32], u3 = up_p[(pi + 3) * 32];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            for (; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
            }
            epilogue_fn(lr, cl, run_g, run_u);
        }
    }

    /**
     * @brief Always-LDS zero-barrier Wave64 Direct Down (`K <= 256`, `RMax = 8` or `4`, `aux = 2`).
     *
     * Strips `!use_lds`, `accumDownGmem`, and `fallbackDownProjRow1024`, keeping `Pipe = 1` for
     * `Q5_1`/`Q6_K`/`IQ2_S` (`535 GB/s` on `Q5_1`, `46 VGPR`) and `Pipe = 2` Ping-Pong A/B for
     * `Q5_0`/`Q8_0`/`IQ4_NL`/`Q2_0` (`499 GB/s` on `Q5_0`, `63 VGPR`) with `0 Vsp` and `PRIV = 0`!
     */
    template <int FixedCB, int RMax, typename StoreFn>
    __device__ __forceinline__ void directDownCompact8(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int K,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        int lane_w,
        std::uint8_t *wave_lds, // 3,840 B/wave >= 8 * 8 * 40 B = 2,560 B
        rocm_q8_residual::NativeDecoder &decoder,
        StoreFn store_fn) noexcept
    {
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int i4_row = bpr << 1;
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(wave_lds);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(wave_lds);
        auto *lds_meta_u2 = reinterpret_cast<uint2 *>(wave_lds + static_cast<std::size_t>(r_count * bpr) * 32u);
        const auto *lds_meta_f2 = reinterpret_cast<const float2 *>(lds_meta_u2);

        // Stage `src_rows[0..r_count-1]` in spare top 32 B of 3,840 B wave-private LDS (`2,560 B` max act)
        // so all 64 lanes issue coalesced loads with ZERO private stack frame (`PRIV = 0`)!
        auto *lds_srows = reinterpret_cast<int *>(wave_lds + 3776u);
        prefill_universal::staticFor<RMax>([&](auto R) {
            constexpr int rr = R.value;
            if (rr < r_count && lane_w == rr)
                lds_srows[rr] = src_rows[rr];
        });
        __builtin_amdgcn_wave_barrier();

        const int total_u4 = r_count * i4_row;
        for (int idx = lane_w; idx < total_u4; idx += 64)
        {
            const int rr = (bpr == 5) ? (idx / 10) : (idx / i4_row);
            const int j = idx - rr * i4_row;
            lds_q8_u4[idx] = fast_cb::loadG4<false>(
                x_q8 + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(K) +
                static_cast<std::size_t>(j) * 16u);
        }
        const int total_m = r_count * bpr;
        for (int idx = lane_w; idx < total_m; idx += 64)
        {
            const int rr = (bpr == 5) ? (idx / 5) : (idx / bpr);
            const int b = idx - rr * bpr;
            lds_meta_u2[idx] = fast_cb::loadG2<false>(
                x_meta + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(bpr) + b);
        }
        __builtin_amdgcn_wave_barrier();

        const auto up = fast_cb::hoistUniformPlanes(desc, 2560u);
        constexpr bool kDownSingleOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13);
        constexpr bool kDownMultiOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13 || RMax > 4);

        if (__builtin_expect(r_count == 1, 1))
        {
            float acc = 0.0f;
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; },
                            static_cast<std::uint32_t>(b), hsb);
                    }
                    store_fn(0, col, acc);
                    return;
                }
            }
            if constexpr (kDownSingleOneInFlight)
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(
                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, -1>(
                        acc, raw, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                }
            }
            else
            {
                auto consume1 = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, -1>(
                        acc, raw, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2]; },
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return lds_meta_f2[bk]; });
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, 0u, static_cast<std::uint32_t>(col));
                int b = 0;
#pragma unroll 1
                for (; b + 1 < bpr; b += 2)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consume1(b, rA);
                    if (b + 2 < bpr)
                        rA = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                    consume1(b + 1, rB);
                }
                if (b < bpr)
                    consume1(b, rA);
            }
            store_fn(0, col, acc);
            return;
        }

        float acc[RMax]{};
        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
        {
            if (__builtin_expect(up.is_sb != 0u, 1))
            {
                const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                    up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                    fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, 2, RMax>(
                        acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                        [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; },
                        [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; },
                        [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; },
                        static_cast<std::uint32_t>(b), hsb);
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
        if constexpr (kDownMultiOneInFlight)
        {
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(
                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, -1, RMax>(
                    acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; },
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; });
            }
        }
        else
        {
            auto consumeM = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowSplit44<FixedCB, -1, RMax>(
                    acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + bk * 2]; },
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + bk * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + bk]; });
            };
            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, 0u, static_cast<std::uint32_t>(col));
            int b = 0;
#pragma unroll 1
            for (; b + 1 < bpr; b += 2)
            {
                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                consumeM(b, rA);
                if (b + 2 < bpr)
                    rA = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                consumeM(b + 1, rB);
            }
            if (b < bpr)
                consumeM(b, rA);
        }
#pragma unroll
        for (int r = 0; r < RMax; ++r)
            if (r < r_count) store_fn(r, col, acc[r]);
    }

    /**
     * @brief L1I-compact (<= 48 KB), 0-spill, PRIV=0, RMax=8 persistent MI50 HCFFN megakernel.
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNCompact8Kernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8 HCFFN requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<ShGuCB> && fast_cb::kHasFastPath<ShDnCB> &&
                      fast_cb::kHasFastPath<RoutedGuCB> && fast_cb::kHasFastPath<RoutedDnCB>,
                      "Compact8 HCFFN requires fast codebooks");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 60;
        __shared__ VerifierHCFFN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;

        const auto *rt = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer));
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                inv.combined_out[idx] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, kTopK, Fr, Fs};
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1..3: Compact8 HC Prefix (produces mixed_out + mixed_q8 in 1 pass;
        //              FP32 Injection deferred to Phase 7 idle waves 4..7!)
        // =====================================================================
        executeVerifierHCPrefix1024Compact8<true, true, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

        // =====================================================================
        // Phase 4a: Zero-Spill Pre-Prefetched 1W FP32 Router + Overlapped Aux (`waves 12..15`)
        // =====================================================================
        {
            const int e_begin = __builtin_amdgcn_readfirstlane((bid * E) / kGrid);
            const int e_end = __builtin_amdgcn_readfirstlane(((bid + 1) * E) / kGrid);
            const int nl = e_end - e_begin; // 8 or 9 <= 12
            const bool w_act = (wave < nl);
            const int e = e_begin + wave;
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const float *gate_base = fast_cb::uniformPtr(static_cast<const float *>(inv.router_weights.floating_weights));
            const float *w_row = gate_base + static_cast<std::size_t>(w_act ? e : 0) * 2560u;
            const auto r_w = fast_cb::makeSlcBufferRsrc(w_row);
            const std::uint32_t voff_w = static_cast<std::uint32_t>(wlane) * 16u;
            auto *lds_x4 = reinterpret_cast<float4 *>(shared.u.raw);
            const auto *x_src4 = reinterpret_cast<const uint4 *>(mixed_base);
            float sum0[8]{};
            float sum1[8]{};

            // Stage 0: prefetch w0_0, w1_0 (`glc|slc` aux=3 contiguous 1024B/wave!) BEFORE LDS staging!
            {
                uint4 w0_0{}, w1_0{};
                if (w_act)
                {
                    w0_0 = fast_cb::loadBufNt4(r_w, voff_w, 0u);
                    w1_0 = fast_cb::loadBufNt4(r_w, voff_w, 1024u);
                }
                const int total0 = live * 384;
                for (int idx = tid; idx < total0; idx += kThreads1024)
                {
                    const unsigned b128 = static_cast<unsigned>(idx) >> 7u;
                    const int r = static_cast<int>((b128 * 21846u) >> 16u);
                    const int ii = idx - r * 384;
                    const uint4 xv = fast_cb::loadG4<false>(x_src4 + r * 640 + ii);
                    lds_x4[idx] = make_float4(
                        __uint_as_float(xv.x), __uint_as_float(xv.y),
                        __uint_as_float(xv.z), __uint_as_float(xv.w));
                }
                if (tid == 0)
                    reinterpret_cast<std::uint32_t *>(reinterpret_cast<float *>(shared.u.raw) + 12292)[0] = 0u;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (w_act)
                {
                    auto accHalf0 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                        const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                        const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
#pragma unroll
                        for (int rp = 0; rp < 8; rp += 2)
                        {
                            if (rp < live)
                            {
                                const float4 x0 = lds_x4[rp * 384 + off];
                                float d0 = dst[rp] + (x0.x * wx + x0.y * wy + x0.z * wz + x0.w * ww);
                                float d1 = dst[rp + 1];
                                if (rp + 1 < live)
                                {
                                    const float4 x1 = lds_x4[(rp + 1) * 384 + off];
                                    d1 += (x1.x * wx + x1.y * wy + x1.z * wz + x1.w * ww);
                                }
                                asm volatile("" : "+v"(d0), "+v"(d1));
                                dst[rp] = d0;
                                dst[rp + 1] = d1;
                            }
                        }
                    };
                    accHalf0(sum0, wlane, w0_0);
                    const uint4 w0_1 = fast_cb::loadBufNt4(r_w, voff_w, 2048u);
                    accHalf0(sum1, 64 + wlane, w1_0);
                    const uint4 w1_1 = fast_cb::loadBufNt4(r_w, voff_w, 3072u);
                    accHalf0(sum0, 128 + wlane, w0_1);
                    const uint4 w0_2 = fast_cb::loadBufNt4(r_w, voff_w, 4096u);
                    accHalf0(sum1, 192 + wlane, w1_1);
                    const uint4 w1_2 = fast_cb::loadBufNt4(r_w, voff_w, 5120u);
                    accHalf0(sum0, 256 + wlane, w0_2);
                    accHalf0(sum1, 320 + wlane, w1_2);
                }
                else if (wave >= 12 && bid < live)
                {
                    runRouterOverlapAux1024(
                        bid, kGrid, live, mixed_base, inv.shared_gate_inp,
                        sc.sharedGateVals(), sc.hc.mixed_q8, sc.hc.mixed_meta,
                        reinterpret_cast<float *>(shared.u.raw) + 12288);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            // Stage 1: prefetch w0_3, w1_3 BEFORE Stage 1 LDS staging!
            {
                uint4 w0_3{}, w1_3{};
                if (w_act)
                {
                    w0_3 = fast_cb::loadBufNt4(r_w, voff_w, 6144u);
                    w1_3 = fast_cb::loadBufNt4(r_w, voff_w, 7168u);
                }
                const int total1 = live * 256;
                for (int idx = tid; idx < total1; idx += kThreads1024)
                {
                    const int r = idx >> 8;
                    const int ii = idx & 255;
                    const uint4 xv = fast_cb::loadG4<false>(x_src4 + r * 640 + 384 + ii);
                    lds_x4[idx] = make_float4(
                        __uint_as_float(xv.x), __uint_as_float(xv.y),
                        __uint_as_float(xv.z), __uint_as_float(xv.w));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (w_act)
                {
                    auto accHalf1 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                        const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                        const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
#pragma unroll
                        for (int rp = 0; rp < 8; rp += 2)
                        {
                            if (rp < live)
                            {
                                const float4 x0 = lds_x4[rp * 256 + off];
                                float d0 = dst[rp] + (x0.x * wx + x0.y * wy + x0.z * wz + x0.w * ww);
                                float d1 = dst[rp + 1];
                                if (rp + 1 < live)
                                {
                                    const float4 x1 = lds_x4[(rp + 1) * 256 + off];
                                    d1 += (x1.x * wx + x1.y * wy + x1.z * wz + x1.w * ww);
                                }
                                asm volatile("" : "+v"(d0), "+v"(d1));
                                dst[rp] = d0;
                                dst[rp + 1] = d1;
                            }
                        }
                    };
                    accHalf1(sum0, wlane, w0_3);
                    const uint4 w0_4 = fast_cb::loadBufNt4(r_w, voff_w, 8192u);
                    accHalf1(sum1, 64 + wlane, w1_3);
                    const uint4 w1_4 = fast_cb::loadBufNt4(r_w, voff_w, 9216u);
                    accHalf1(sum0, 128 + wlane, w0_4);
                    accHalf1(sum1, 192 + wlane, w1_4);
                    float *logits_out = sc.routerLogits();
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < live)
                        {
                            const float sr0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum0[r]);
                            const float sr1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum1[r]);
                            if (wlane == 0)
                                logits_out[static_cast<std::size_t>(r) * 512u + static_cast<std::size_t>(e)] = sr0 + sr1;
                        }
                    }
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Persistent 64 KB AS3 LDS Layout for Phase 5 (`live <= 8`, `H = 2560`)
        // =====================================================================
        constexpr std::size_t kIQGridBytes =
            (RoutedGuCB == 12) ? (256u * sizeof(std::uint32_t)) :
            (RoutedGuCB == 13) ? (1024u * sizeof(std::uint64_t)) : 0u;
        const std::size_t mixed_q8_bytes = align64(static_cast<std::size_t>(live) * 2560u);
        const std::size_t mixed_meta_bytes = align64(static_cast<std::size_t>(live) * 80u * sizeof(float2));
        const std::size_t iq_off = mixed_q8_bytes + mixed_meta_bytes;
        const std::size_t fold_off = iq_off + align64(kIQGridBytes);
        auto *p5_mixed_q8 = reinterpret_cast<std::int8_t *>(shared.u.raw);
        auto *p5_mixed_meta = reinterpret_cast<float2 *>(shared.u.raw + mixed_q8_bytes);
        float *p5_fold = reinterpret_cast<float *>(shared.u.raw + fold_off);
        const std::uint32_t *iq3_lds =
            (RoutedGuCB == 12) ? reinterpret_cast<const std::uint32_t *>(shared.u.raw + iq_off) : nullptr;
        const std::uint64_t *iq2_lds =
            (RoutedGuCB == 13) ? reinterpret_cast<const std::uint64_t *>(shared.u.raw + iq_off) : nullptr;

        auto stageMixedAndIQToLds = [&]() __attribute__((always_inline)) {
            const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
            auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
            const int q8_u4_cnt = live * 160;
            for (int i = tid; i < q8_u4_cnt; i += kThreads1024)
                dst_q8_u4[i] = fast_cb::loadG4<false>(src_q8_u4 + i);
            const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
            auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
            const int meta_u4_cnt = live * 40;
            for (int i = tid; i < meta_u4_cnt; i += kThreads1024)
                dst_meta_u4[i] = fast_cb::loadG4<false>(src_meta_u4 + i);
            if constexpr (RoutedGuCB == 12)
            {
                auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + iq_off);
                if (tid < 256)
                    dst[tid] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + tid);
            }
            else if constexpr (RoutedGuCB == 13)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                dst[tid] = decoder.d_iq2s_grid[tid];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };

        // =====================================================================
        // Phase 4bc: Exact 512-Expert Top-K + 2-Bucket ActiveDir (CTA 0)
        //            || Overlapped Single-Pass Shared GU (CTAs 1..fs_quarters)
        // =====================================================================
        const int fs_blocks = __builtin_amdgcn_readfirstlane(Fs >> 5);
        const int fs_quarters = __builtin_amdgcn_readfirstlane(Fs >> 2); // 40 for Fs=160, <= 64 for Fs<=256
        std::int8_t *shared_q8 = sc.sharedQ8();
        float2 *shared_meta = sc.sharedMeta();
        float *shared_sw_tmp = sc.sharedRaw();

        if (bid == 0)
        {
            // Place TopK `dir` + `lds_row_p[8][512]` disjointly above `p5_mixed_q8 + p5_mixed_meta + iq_grid`
            // (`fold_off <= 33,792 B`, `dir + row_p = 24,768 B`, sum <= 58,560 B <= 64,000 B!) so idle
            // `waves 8..15` on CTA 0 stage 100% of `mixed_q8 + mixed_meta + iq_grid` CONCURRENTLY with TopK!
            constexpr std::size_t kDirAlignedSize = (sizeof(shared.u.dir) + 63u) & ~std::size_t{63u};
            auto &dir0 = *reinterpret_cast<decltype(shared.u.dir) *>(shared.u.raw + fold_off);
            float *row_p_base = reinterpret_cast<float *>(shared.u.raw + fold_off + kDirAlignedSize);

            const float *router_logits = sc.routerLogits();
            std::int32_t *g_slot_eid = sc.slotExpertId();
            float *g_slot_wt = sc.slotWeight();
            std::uint8_t *g_slot_loc = sc.slotIsLocal();

            if (tid < 16)
            {
                dir0.mask_all[tid] = 0u;
                dir0.mask[tid] = 0u;
                dir0.mask_heavy[tid] = 0u;
            }
            if (wave < live)
            {
                selectExact512Wave1PerRow(
                    router_logits + static_cast<std::size_t>(wave) * 512u,
                    wave, kTopK, inv.norm_topk_prob, rt, bank,
                    inv.routing_indices_out, inv.routing_weights_out,
                    g_slot_eid, g_slot_wt, g_slot_loc,
                    dir0.slot_eid, dir0.slot_loc, row_p_base + wave * 512);
            }
            else if (wave >= 8)
            {
                // 512 free threads stage CTA 0's persistent Phase-5 LDS (0.00 us critical path!).
                const int t512 = tid - 512;
                const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
                const int q8_u4_cnt = live * 160;
                for (int i = t512; i < q8_u4_cnt; i += 512)
                    dst_q8_u4[i] = fast_cb::loadG4<false>(src_q8_u4 + i);
                const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
                auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
                const int meta_u4_cnt = live * 40;
                for (int i = t512; i < meta_u4_cnt; i += 512)
                    dst_meta_u4[i] = fast_cb::loadG4<false>(src_meta_u4 + i);
                if constexpr (RoutedGuCB == 12)
                {
                    auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + iq_off);
                    if (t512 < 256)
                        dst[t512] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + t512);
                }
                else if constexpr (RoutedGuCB == 13)
                {
                    auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                    dst[t512] = decoder.d_iq2s_grid[t512];
                    dst[t512 + 512] = decoder.d_iq2s_grid[t512 + 512];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int total_slots = live * kTopK;
            std::int32_t *g_act_eid = sc.activeExpertIds();
            std::int32_t *g_act_cnt = sc.activeSlotCounts();
            std::int16_t *g_act_slots = sc.activeSlots();
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);

            if (tid < total_slots)
            {
                const int eid = dir0.slot_eid[tid];
                const std::uint32_t bit = 1u << (eid & 31);
                atomicOr(&dir0.mask_all[eid >> 5], bit);
                const std::uint8_t is_loc = (local_mask_ptr[eid] != 0u) ? std::uint8_t{1} : std::uint8_t{0};
                g_slot_loc[tid] = is_loc;
                dir0.slot_loc[tid] = is_loc;
                if (is_loc)
                {
                    const std::uint32_t old = atomicOr(&dir0.mask[eid >> 5], bit);
                    if (old & bit)
                        atomicOr(&dir0.mask_heavy[eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
            {
                reinterpret_cast<std::uint32_t *>(sc.routerLogits())[tid] = dir0.mask_all[tid];
                const std::uint32_t mh = dir0.mask_heavy[tid];
                const std::uint32_t ms = dir0.mask[tid] & ~mh;
                const std::uint32_t ch = __popc(mh);
                const std::uint32_t cs = __popc(ms);
                std::uint32_t inc_h = ch;
                std::uint32_t inc_s = cs;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t up_h = __shfl_up(inc_h, d, 16);
                    const std::uint32_t up_s = __shfl_up(inc_s, d, 16);
                    if (tid >= d) { inc_h += up_h; inc_s += up_s; }
                }
                const std::uint32_t n_heavy = __shfl(inc_h, 15, 16);
                dir0.word_off_heavy[tid] = inc_h - ch;
                dir0.word_off_single[tid] = n_heavy + (inc_s - cs);
                if (tid == 15) dir0.n_active = static_cast<int>(n_heavy + inc_s);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < E)
            {
                const int w_idx = tid >> 5;
                const std::uint32_t mh = dir0.mask_heavy[w_idx];
                const std::uint32_t ms = dir0.mask[w_idx] & ~mh;
                const int bit = tid & 31;
                const std::uint32_t below_mask = (1u << bit) - 1u;
                if ((mh >> bit) & 1u)
                {
                    const int b = static_cast<int>(dir0.word_off_heavy[w_idx]) + __popc(mh & below_mask);
                    dir0.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    dir0.act_cnt[b] = 0u;
                }
                else if ((ms >> bit) & 1u)
                {
                    const int b = static_cast<int>(dir0.word_off_single[w_idx]) + __popc(ms & below_mask);
                    dir0.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    dir0.act_cnt[b] = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots && dir0.slot_loc[tid])
            {
                const int b = static_cast<int>(dir0.expert_to_bucket[dir0.slot_eid[tid]]);
                const std::uint32_t pos = atomicAdd(&dir0.act_cnt[b], 1u);
                g_act_slots[b * cap + static_cast<int>(pos)] = static_cast<std::int16_t>(tid);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int na = dir0.n_active;
            if (tid < na)
                g_act_cnt[tid] = static_cast<std::int32_t>(dir0.act_cnt[tid]);
            if (tid == 0)
            {
                *sc.numActiveExperts() = static_cast<std::uint32_t>(na);
                *sc.phase5TileCounter() = 0u;
                *sc.phase6TileCounter() = 0u;
            }
        }
        else
        {
            stageMixedAndIQToLds();
#pragma unroll 1
            for (int tile = bid - 1; tile < fs_quarters; tile += (kGrid - 1))
            {
                fusedSharedGateUp4ColCompact8<ShGuCB>(
                    inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                    tile << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                    decoder, p5_fold, shared_sw_tmp, inv.shared_gate_scratch, inv.shared_up_scratch);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, (bid == 0) || ((bid - 1) < fs_quarters));

        const auto *scratch_origin = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto r_scratch = fast_cb::makeSlcBufferRsrc(scratch_origin);
        auto scLoad32 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint32_t {
            return fast_cb::loadBufL1D32(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 2u));
        };
        auto scLoad16 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint16_t {
            return fast_cb::loadBufL1D16(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 1u));
        };
        auto scLoad8 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint8_t {
            return fast_cb::loadBufL1D8(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + idx);
        };

        // Quantize compact 5 KB `shared_sw_tmp` -> `shared_q8/meta` (0.3 us across CTAs 1..2; CTA 0 already staged LDS!).
        // `selectMoEIntermediateShardRow` validation is overlapped on idle `waves 0..3` in Phase 7 (0.00 us!).
        if (bid > 0)
        {
            const int sh_q8_blks = live * fs_blocks;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            const int b = (bid - 1) * 32 + sg;
            if (b < sh_q8_blks)
            {
                const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                const float sw = __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff));
                quantizeBlock32MoE1024(sw, shared_q8, shared_meta, eoff, static_cast<std::size_t>(b));
            }
        }

        // =====================================================================
        // Phase 5: 1-Pass `RMax = 8` `Pipe = 1` Persistent-LDS Routed Gate+Up!
        // =====================================================================
        const int n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(
            scLoad32(fast_cb::uniformPtr(sc.numActiveExperts()), 0u)));
        {
            const std::int32_t *g_act_eid = fast_cb::uniformPtr(sc.activeExpertIds());
            const std::int32_t *g_act_cnt = fast_cb::uniformPtr(sc.activeSlotCounts());
            const std::int16_t *g_act_slots = fast_cb::uniformPtr(sc.activeSlots());
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            const int fr_blocks = __builtin_amdgcn_readfirstlane(Fr >> 5);
            const int routed_tiles = n_active * fr_blocks;
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            constexpr int kP5RMax = (RoutedGuCB == 8 || RoutedGuCB == 13) ? 4 : 8;

            int rt_tile = (bid < routed_tiles) ? bid : -1;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
                const int blk = rt_tile - u * fr_blocks;
                const int col_base = blk << 5;
                const int eid = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_eid, static_cast<std::uint32_t>(u))));
                const int count = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_cnt, static_cast<std::uint32_t>(u))));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

                if (count == 1)
                {
                    const int sl = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                        scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap)))));
                    fusedGateUpSingleRowCompact8<RoutedGuCB>(
                        ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr,
                        sl / kTopK, sl, blk, fr_blocks, p5_mixed_q8, p5_mixed_meta,
                        routed_q8, routed_meta, decoder, iq3_lds, iq2_lds, p5_fold);
                }
                else
                {
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP5RMax)
                    {
                        const int rc = (count - r0 < kP5RMax) ? (count - r0) : kP5RMax;
                        int src_rows[kP5RMax]{};
#pragma unroll
                        for (int r = 0; r < kP5RMax; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                                    scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + r)))));
                                src_rows[r] = sl / kTopK;
                            }
                        }
                        fusedGateUpMultiRowCompact8<RoutedGuCB, kP5RMax>(
                            ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr,
                            rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                            decoder, iq3_lds, iq2_lds, p5_fold,
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const int sl = static_cast<int>(static_cast<std::int16_t>(
                                    scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + lane_r))));
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            });
                        if (r0 + kP5RMax < count)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                if (routed_tiles <= kGrid)
                {
                    rt_tile = -1;
                }
                else
                {
                    const int nxt = claimNextTile1024<1u>(p5_ctr, routed_tiles - kGrid, shared.dyn_tile);
                    rt_tile = (nxt >= 0) ? (kGrid + nxt) : -1;
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6: Wave64 Batch=1 Zero-Barrier Always-LDS `RMax = 8` Direct Down!
        // =====================================================================
        {
            const std::int32_t *g_act_eid = fast_cb::uniformPtr(sc.activeExpertIds());
            const std::int32_t *g_act_cnt = fast_cb::uniformPtr(sc.activeSlotCounts());
            const std::int16_t *g_act_slots = fast_cb::uniformPtr(sc.activeSlots());
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            float *shared_raw = sc.sharedRaw();

            constexpr int kP6Waves = 16;
            constexpr int kHTiles = 40;
            constexpr std::size_t kP6WaveLdsBytes = 3840u;
            constexpr int kP6ShRMax = (ShDnCB == 19) ? 8 : 4;
            constexpr int kP6RtRMax = (RoutedDnCB == 8 || RoutedDnCB == 13) ? 4 : 8;
            constexpr int kTotalWaves = kGrid * kP6Waves; // 960
            std::uint8_t *my_wave_lds = shared.u.raw + static_cast<std::size_t>(wave) * kP6WaveLdsBytes;
            const int sh_dn_rg = (live + kP6ShRMax - 1) / kP6ShRMax;
            const int sh_dn_tiles = kHTiles * sh_dn_rg;
            const int routed_tiles = n_active * kHTiles;
            std::uint32_t *p6_ctr = sc.phase6TileCounter();
            const int wave_gid = wave * kGrid + bid;
            const int initial_routed = kTotalWaves - sh_dn_tiles;

            int rt_tile = -1;
            if (wave_gid < sh_dn_tiles)
            {
                const int rh = wave_gid / kHTiles;
                const int ht = wave_gid - rh * kHTiles;
                const int col = ht * 64 + wlane;
                const int r0 = rh * kP6ShRMax;
                const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                int rows_sh[kP6ShRMax]{};
#pragma unroll
                for (int r = 0; r < kP6ShRMax; ++r)
                    rows_sh[r] = r0 + r;
                directDownCompact8<ShDnCB, kP6ShRMax>(
                    inv.shared_down.quantised, col, Fs, rc, rows_sh, shared_q8, shared_meta,
                    wlane, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        const float val = rocm_native_quantised_accumulate_rn(
                            0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                        shared_raw[static_cast<std::size_t>(r0 + r) * 2560u + c] = val;
                    });
                if (initial_routed < routed_tiles)
                {
                    int nxt = 0;
                    if (wlane == 0)
                        nxt = initial_routed + static_cast<int>(atomicAdd(p6_ctr, 1u));
                    nxt = __builtin_amdgcn_readfirstlane(nxt);
                    if (nxt < routed_tiles)
                        rt_tile = nxt;
                }
            }
            else
            {
                const int init_t = wave_gid - sh_dn_tiles;
                if (init_t < routed_tiles)
                    rt_tile = init_t;
            }

#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = rt_tile / kHTiles;
                const int ht = rt_tile - u * kHTiles;
                const int col = ht * 64 + wlane;
                const int eid = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_eid, static_cast<std::uint32_t>(u))));
                const int count = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_cnt, static_cast<std::uint32_t>(u))));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

#pragma unroll 1
                for (int r0 = 0; r0 < count; r0 += kP6RtRMax)
                {
                    const int rc = (count - r0 < kP6RtRMax) ? (count - r0) : kP6RtRMax;
                    int slots_k[kP6RtRMax]{};
#pragma unroll
                    for (int r = 0; r < kP6RtRMax; ++r)
                    {
                        if (r < rc)
                        {
                            slots_k[r] = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                                scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + r)))));
                        }
                    }
                    directDownCompact8<RoutedDnCB, kP6RtRMax>(
                        ed.down, col, Fr, rc, slots_k, routed_q8, routed_meta,
                        wlane, my_wave_lds, decoder,
                        [&](int r, int c, float raw) __attribute__((always_inline)) {
                            const int sl = slots_k[r];
                            const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                            inv.route_partials[static_cast<std::size_t>(sl) * 2560u + c] =
                                rocm_native_quantised_weight_route_rn(wt, raw);
                        });
                }
                if (initial_routed >= routed_tiles)
                {
                    rt_tile = -1;
                }
                else
                {
                    int nxt = 0;
                    if (wlane == 0)
                        nxt = initial_routed + static_cast<int>(atomicAdd(p6_ctr, 1u));
                    nxt = __builtin_amdgcn_readfirstlane(nxt);
                    rt_tile = (nxt < routed_tiles) ? nxt : -1;
                }
            }
            // Arm arrival counter for deferred FP32 Injection on `waves 4..7` in Phase 7!
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.u.prefix + 256)[0] = 0u;
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 7: Single-Pass `waves 8..15` 4-Wide RouteFold + SharedGateAdd
        //          || 100%-Overlapped Deferred `FP32 Injection` on `waves 4..7`
        //          || 100%-Overlapped `selectMoEIntermediateShardRow` on `wave 0`!
        // =====================================================================
        if (wave < 4)
        {
            const auto *g_mask_all = fast_cb::uniformPtr(reinterpret_cast<const std::uint32_t *>(sc.routerLogits()));
            const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
            const int participant_id = __builtin_amdgcn_readfirstlane(
                static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
            const int eid = bid + ((wave << 6) | wlane) * kGrid;
            if (eid < E)
            {
                const std::uint32_t mw = scLoad32(g_mask_all, static_cast<std::uint32_t>(eid >> 5));
                if ((mw >> (eid & 31)) & 1u)
                {
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid, participant_id);
                    const bool expect_loc = (local_mask_ptr[eid] != 0u);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                        __builtin_trap();
                }
            }
        }
        runDeferredFP32Injection4Wave1024(inv.hc, live, shared.u.prefix);
        if (wave >= 8)
        {
            const int w_gid = bid * 8 + (wave - 8); // 0..479 >= cap * 40 (<= 320)!
            if (w_gid < cap * 40)
            {
                const int row = static_cast<int>((static_cast<unsigned>(w_gid) * 1639u) >> 16u);
                const int col = (w_gid - row * 40) * 64 + wlane;
                const int idx = row * 2560 + col;
                if (row < live)
                {
                    const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
                    const float *shared_gate_vals = fast_cb::uniformPtr(sc.sharedGateVals());
                    const float *shared_raw = fast_cb::uniformPtr(sc.sharedRaw());
                    const int slot_base = row * kTopK;
                    const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                    const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                        scLoad32(shared_gate_vals, static_cast<std::uint32_t>(row))));
                    std::uint32_t loc_mask = 0u;
#pragma unroll
                    for (int route = 0; route < kTopK; ++route)
                    {
                        if (__builtin_amdgcn_readfirstlane(
                                scLoad8(slot_loc, static_cast<std::uint32_t>(slot_base + route))) != 0u)
                            loc_mask |= (1u << static_cast<unsigned>(route));
                    }
                    const float *rp_base = inv.route_partials +
                        static_cast<std::size_t>(slot_base) * 2560u + static_cast<std::size_t>(col);
                    auto loadRoute = [&](int rt_i) __attribute__((always_inline)) -> float {
                        return ((loc_mask >> static_cast<unsigned>(rt_i)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(rt_i) * 2560u))
                            : 0.0f;
                    };
                    float routed = 0.0f;
                    {
                        float c0 = loadRoute(0), c1 = loadRoute(1), c2 = loadRoute(2), c3 = loadRoute(3);
                        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                        routed = rocm_native_quantised_accumulate_rn(routed, c0);
                        routed = rocm_native_quantised_accumulate_rn(routed, c1);
                        routed = rocm_native_quantised_accumulate_rn(routed, c2);
                        routed = rocm_native_quantised_accumulate_rn(routed, c3);
                    }
                    {
                        float c4 = loadRoute(4), c5 = loadRoute(5), c6 = loadRoute(6), c7 = loadRoute(7);
                        asm volatile("" : "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7));
                        routed = rocm_native_quantised_accumulate_rn(routed, c4);
                        routed = rocm_native_quantised_accumulate_rn(routed, c5);
                        routed = rocm_native_quantised_accumulate_rn(routed, c6);
                        routed = rocm_native_quantised_accumulate_rn(routed, c7);
                    }
                    {
                        float c8 = loadRoute(8), c9 = loadRoute(9);
                        asm volatile("" : "+v"(c8), "+v"(c9));
                        routed = rocm_native_quantised_accumulate_rn(routed, c8);
                        routed = rocm_native_quantised_accumulate_rn(routed, c9);
                    }
                    const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
                    if (inv.routed_out) inv.routed_out[idx] = routed;
                    if (inv.shared_output) inv.shared_output[idx] = sh_gated;
                    inv.combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                }
                else
                {
                    if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                    if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                    inv.combined_out[idx] = 0.0f;
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
