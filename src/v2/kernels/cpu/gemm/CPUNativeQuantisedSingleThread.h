/**
 * @file CPUNativeQuantisedSingleThread.h
 * @brief Zero-fork single-thread pre-quantized projection runner for per-expert-threaded MoE prefill.
 *
 * Executes one `[m, k] x [n, k]^T -> [m, n]` projection strictly on the calling thread with
 * zero OpenMP barriers, reusing the exact 0-ULP AMX-INT8, AVX-512, AVX2, and scalar microkernels
 * across all 23 NativeQuantised codebooks.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "CPUNativeQuantisedGemv.h"
#include "utils/CPUFeatures.h"
#if !(defined(__aarch64__) && defined(__ARM_NEON))
#include "CPUNativeQuantisedCodebookPanelsAMX.h"
#include "CPUNativeQuantisedCodebookPanelsAVX2.h"
#include "CPUNativeQuantisedCodebookPanelsAVX512.h"
#include "CPUNativeQuantisedE8M0Streaming.h"
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedQ6Kernels.h"
#endif

namespace llaminar2::cpu::native_quantised::detail
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    inline bool projectPrequantizedSingleThreadImpl(
        const Q8_1Block *q8_input,
        int m,
        int k,
        const CPUNativeQuantisedPackedWeights &packed,
        float *output,
        bool caller_holds_amx_guard) noexcept
    {
        (void)caller_holds_amx_guard;
        if (!q8_input || !output || m <= 0 || k <= 0 || !packed.hasInterleavedData())
            return false;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        if (packed.K != k || packed.blocks_per_row != k_blocks)
            return false;
        try
        {
            const auto dot = neon_execution::instruction(ISAPath::AUTO);
            const auto batch = neon_execution::bind(
                packed, q8_input, output, m, packed.N, NEONProjectionRowTile::Four, 1);
            const auto tasks = batch.taskCount();
            for (std::int64_t t = 0; t < tasks; ++t)
            {
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
                if (dot == multi_scale::NEONByteDot::I8MM)
                {
                    batch.runTask<multi_scale::NEONByteDot::I8MM>(t);
                    continue;
                }
#endif
#if defined(__ARM_FEATURE_DOTPROD)
                if (dot == multi_scale::NEONByteDot::DotProd)
                {
                    batch.runTask<multi_scale::NEONByteDot::DotProd>(t);
                    continue;
                }
#endif
                batch.runTask<multi_scale::NEONByteDot::ASIMD>(t);
            }
            return true;
        }
        catch (...)
        {
            return false;
        }
    }
#else
    inline void runSingleRowGemvSerial(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        float *dst,
        int k_tiles,
        int bpt) noexcept
    {
        const int N = packed.N;
        const int k_blocks = packed.blocks_per_row;
        const int n_chunks = (N + 63) / 64;
        const ISALevel isa = activeISALevel();

        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        use_avx512 = (isa >= ISALevel::AVX512);
        __m512i decode_lut_512 = _mm512_setzero_si512();
        if (use_avx512 && packed.usesNibbleLUT())
            decode_lut_512 = build_decode_lut(packed.codebook_id);
#endif
        bool use_avx2 = false;
#if defined(__AVX2__)
        use_avx2 = (!use_avx512 && isa >= ISALevel::AVX2);
        __m256i decode_lut_256 = _mm256_setzero_si256();
        if (use_avx2 && packed.usesNibbleLUT())
            decode_lut_256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);
#endif

        if (!use_avx512 && !use_avx2 && k_tiles <= 1)
        {
            gemv_native_quantised_scalar(packed, a_q8, dst, N, k_blocks);
            return;
        }

#if defined(__AVX2__)
        if (use_avx2 && isDirectE8M0MXFP4Supported(packed))
        {
            runSingleRowE8M0U5AVX2(packed, a_q8, dst, k_tiles, bpt);
            return;
        }
#endif

        if (k_tiles <= 1)
        {
            const uint8_t *base_ptr = packed.interleavedBase();
            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int n_start = chunk * 64;
                const int cols = std::min(64, N - n_start);
                alignas(64) float tmp[64];
                float *out_ptr = (cols == 64) ? (dst + n_start) : tmp;
                const uint8_t *next_data =
                    (chunk + 1 < n_chunks)
                        ? (base_ptr + packed.blockOffset(chunk + 1, 0))
                        : nullptr;
                const int next_chunk_idx = (chunk + 1 < n_chunks) ? (chunk + 1) : -1;
                if (use_avx512)
                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (packed.usesNibbleLUT())
                    {
                        gemv_native_quantised_avx512_chunk_native(
                            packed, a_q8, out_ptr, chunk, 0, k_blocks, decode_lut_512, false, 64, next_data);
                    }
                    else
                    {
                        gemv_native_quantised_avx512_chunk_non_nibble(
                            packed, a_q8, out_ptr, chunk, 0, k_blocks, false, 64, next_chunk_idx, next_data);
                    }
#endif
                }
                else
                {
#if defined(__AVX2__)
                    if (packed.usesNibbleLUT())
                        gemv_avx2_chunk_native(packed, a_q8, out_ptr, chunk, 0, k_blocks, decode_lut_256, false, 64, next_data);
                    else
                        gemv_avx2_chunk_non_nibble(packed, a_q8, out_ptr, chunk, 0, k_blocks, false, 64, next_data);
#endif
                }
                if (cols < 64)
                    std::memcpy(dst + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
            }
            return;
        }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        // Single-pass K-partitioned streaming GEMV for E8M0 (MXFP4) nibble-LUT weights:
        // preserves exact 0-ULP per-kt addOrderedAVX512 reduction in ZMM registers while
        // streaming every chunk sequentially with uninterrupted T1/T0 prefetch into chunk + 1.
        if (use_avx512 && packed.usesNibbleLUT() && !packed.is_asymmetric &&
            packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
            packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
            packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
        {
            const uint8_t *const base_ptr = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
            const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
            const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
            const __m512i mask_0F = _mm512_set1_epi8(0x0F);
            const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const int active_kb_end = std::min(k_blocks, k_tiles * bpt);
            const int active_tiles = (active_kb_end + bpt - 1) / bpt;
            const bool has_empty_tail = (active_tiles < k_tiles);

            auto emit_pf = [&](const char *p1, const char *p0, size_t off) noexcept {
                if (use_t1)
                {
                    if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                    if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
                }
                else if (p1 != nullptr)
                {
                    _mm_prefetch(p1 + off, _MM_HINT_T0);
                }
            };

            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int n_start = chunk * 64;
                const int cols = std::min(64, N - n_start);
                const uint8_t *const chunk_base = base_ptr + packed.blockOffset(chunk, 0);
                const uint8_t *const next_data =
                    (chunk + 1 < n_chunks) ? (base_ptr + packed.blockOffset(chunk + 1, 0)) : nullptr;

                __m512 tot0 = _mm512_setzero_ps(), tot1 = _mm512_setzero_ps();
                __m512 tot2 = _mm512_setzero_ps(), tot3 = _mm512_setzero_ps();
                __m512 fp0 = _mm512_setzero_ps(), fp1 = _mm512_setzero_ps();
                __m512 fp2 = _mm512_setzero_ps(), fp3 = _mm512_setzero_ps();
                bool tot_init = false;
                int in_tile = 0;

                for (int kb = 0; kb < active_kb_end; ++kb)
                {
                    const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                    const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                        unit, next_data, kb, active_kb_end, k_blocks, pf_dist, block_stride);
                    const char *const pf_t0 = use_t1
                        ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                              unit, next_data, kb, active_kb_end, k_blocks, pf_l1, block_stride)
                        : nullptr;
                    const Q8_1Block &a_blk = a_q8[kb];
                    const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
                    const __m512i init_bias = _mm512_set1_epi32(-128 * static_cast<int>(a_blk.sum_qs));
                    __m512i int0 = init_bias, int1 = init_bias, int2 = init_bias, int3 = init_bias;
                    for (int group = 0; group < 4; ++group)
                    {
                        const size_t goff = static_cast<size_t>(group) * 256u;
                        emit_pf(pf_t1, pf_t0, goff + 0u);
                        emit_pf(pf_t1, pf_t0, goff + 64u);
                        emit_pf(pf_t1, pf_t0, goff + 128u);
                        emit_pf(pf_t1, pf_t0, goff + 192u);
                        const __m512i a_low = _mm512_set1_epi32(nativeActivationWord(a_blk, group * 4));
                        const __m512i a_high = _mm512_set1_epi32(nativeActivationWord(a_blk, group * 4 + 16));
                        const uint8_t *const gp = unit + goff;
                        auto step_z = [&](int z, __m512i &acc) noexcept {
                            const __m512i raw = _mm512_loadu_si512(gp + static_cast<size_t>(z) * 64u);
                            acc = _mm512_dpbusd_epi32(acc, decode_low_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut_512, mask_0F), a_low);
                            acc = _mm512_dpbusd_epi32(acc, decode_high_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut_512, mask_0F), a_high);
                        };
                        step_z(0, int0); step_z(1, int1); step_z(2, int2); step_z(3, int3);
                    }
                    emit_pf(pf_t1, pf_t0, data_off);
                    const uint8_t *const meta = unit + data_off;
                    fp0 = accumulateSingleScaleBlockAVX512(fp0, int0, loadUniformNibbleScale512<true>(meta, 0), a_scale, packed.numerical_policy);
                    fp1 = accumulateSingleScaleBlockAVX512(fp1, int1, loadUniformNibbleScale512<true>(meta, 1), a_scale, packed.numerical_policy);
                    fp2 = accumulateSingleScaleBlockAVX512(fp2, int2, loadUniformNibbleScale512<true>(meta, 2), a_scale, packed.numerical_policy);
                    fp3 = accumulateSingleScaleBlockAVX512(fp3, int3, loadUniformNibbleScale512<true>(meta, 3), a_scale, packed.numerical_policy);

                    ++in_tile;
                    if (in_tile == bpt || kb + 1 == active_kb_end)
                    {
                        if (!tot_init)
                        {
                            tot0 = fp0; tot1 = fp1; tot2 = fp2; tot3 = fp3;
                            tot_init = true;
                        }
                        else if (gpu_aligned)
                        {
                            tot0 = addOrderedAVX512(tot0, fp0);
                            tot1 = addOrderedAVX512(tot1, fp1);
                            tot2 = addOrderedAVX512(tot2, fp2);
                            tot3 = addOrderedAVX512(tot3, fp3);
                        }
                        else
                        {
                            tot0 = _mm512_add_ps(tot0, fp0);
                            tot1 = _mm512_add_ps(tot1, fp1);
                            tot2 = _mm512_add_ps(tot2, fp2);
                            tot3 = _mm512_add_ps(tot3, fp3);
                        }
                        fp0 = _mm512_setzero_ps(); fp1 = _mm512_setzero_ps();
                        fp2 = _mm512_setzero_ps(); fp3 = _mm512_setzero_ps();
                        in_tile = 0;
                    }
                }
                if (gpu_aligned && has_empty_tail)
                {
                    const __m512 z0 = _mm512_setzero_ps();
                    tot0 = addOrderedAVX512(tot0, z0);
                    tot1 = addOrderedAVX512(tot1, z0);
                    tot2 = addOrderedAVX512(tot2, z0);
                    tot3 = addOrderedAVX512(tot3, z0);
                }
                alignas(64) float tmp[64];
                float *out_ptr = (cols == 64) ? (dst + n_start) : tmp;
                _mm512_storeu_ps(out_ptr + 0, tot0);
                _mm512_storeu_ps(out_ptr + 16, tot1);
                _mm512_storeu_ps(out_ptr + 32, tot2);
                _mm512_storeu_ps(out_ptr + 48, tot3);
                if (cols < 64)
                    std::memcpy(dst + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
            }
            return;
        }
#endif

#if defined(__AVX2__)
        // Single-pass ordered-partition streaming GEMV on AVX2 across all codebooks
        // (eliminates k_tiles-way restart overhead and enables cross-chunk prefetching).
        if (use_avx2 && packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const uint8_t *const base_ptr = packed.interleavedBase();
            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int n_start = chunk * 64;
                const int cols = std::min(64, N - n_start);
                alignas(32) float tmp[64];
                float *out_ptr = (cols == 64) ? (dst + n_start) : tmp;
                const uint8_t *const next_chunk =
                    (chunk + 1 < n_chunks) ? (base_ptr + packed.blockOffset(chunk + 1, 0)) : nullptr;
                gemvAVX2OrderedPartitions(
                    packed, a_q8, out_ptr, chunk, k_blocks, k_tiles, bpt, decode_lut_256, next_chunk);
                if (cols < 64)
                    std::memcpy(dst + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
            }
            return;
        }
#endif

        // K-partitioned exact reduction matching gemv_native_quantised_preq() bit-for-bit.
        thread_local std::vector<float> kt_buf;
        const int active_tiles = std::min(k_tiles, (k_blocks + bpt - 1) / bpt);
        const int reduce_tiles = (active_tiles < k_tiles) ? (active_tiles + 1) : active_tiles;
        const size_t kt_need = static_cast<size_t>(reduce_tiles) * 64u;
        if (kt_buf.size() < kt_need)
            kt_buf.resize(kt_need);
        if (active_tiles < k_tiles)
            std::memset(kt_buf.data() + static_cast<size_t>(active_tiles) * 64u, 0, 64u * sizeof(float));
        const uint8_t *const base_ptr = packed.interleavedBase();
        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const int n_start = chunk * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const next_chunk =
                (chunk + 1 < n_chunks) ? (base_ptr + packed.blockOffset(chunk + 1, 0)) : nullptr;
            for (int kt = 0; kt < active_tiles; ++kt)
            {
                const int kb_start = orderedKTileBegin(kt, bpt, k_blocks);
                const int kb_end = std::min(kb_start + bpt, k_blocks);
                float *kt_dst = kt_buf.data() + static_cast<size_t>(kt) * 64u;
                const bool is_last_kt = (kt + 1 == active_tiles);
                const uint8_t *const next_nibble_ptr = is_last_kt
                    ? next_chunk
                    : (packed.is_superblock ? nullptr : (base_ptr + packed.blockOffset(chunk, kb_end)));
                const uint8_t *const next_non_nibble_ptr = is_last_kt ? next_chunk : nullptr;
                const int next_non_nibble_chunk = (is_last_kt && next_chunk != nullptr) ? (chunk + 1) : -1;
                if (use_avx512)
                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (packed.usesNibbleLUT())
                        gemv_native_quantised_avx512_chunk_native(packed, a_q8, kt_dst, chunk, kb_start, kb_end, decode_lut_512, false, 64, next_nibble_ptr);
                    else
                        gemv_native_quantised_avx512_chunk_non_nibble(packed, a_q8, kt_dst, chunk, kb_start, kb_end, false, 64, next_non_nibble_chunk, next_non_nibble_ptr);
#endif
                }
                else if (use_avx2)
                {
#if defined(__AVX2__)
                    if (packed.usesNibbleLUT())
                        gemv_avx2_chunk_native(packed, a_q8, kt_dst, chunk, kb_start, kb_end, decode_lut_256, false, 64, next_nibble_ptr);
                    else
                        gemv_avx2_chunk_non_nibble(packed, a_q8, kt_dst, chunk, kb_start, kb_end, false, 64, next_non_nibble_ptr);
#endif
                }
                else
                {
                    gemv_native_quantised_scalar_chunk(packed, a_q8, kt_dst, chunk, kb_start, kb_end, cols);
                }
            }
            reduceNativeQuantisedKTilePartialsExact(
                kt_buf.data(), dst + n_start, cols, reduce_tiles, use_avx512, packed.numerical_policy);
        }
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Single-pass register-direct E8M0 (MXFP4) streaming GEMM for small DRAM-bound batches (m = 2..6):
    // streams each 64-col chunk ONCE sequentially with uninterrupted T1/T0 prefetch into chunk + 1,
    // decoding every nibble vector once across all R rows with zero panel_h stack unpack and 0-ULP parity.
    template <int R>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void runSmallBatchE8M0StreamingAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int k_tiles,
        int bpt) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 2 && R <= 6);
        const int N = packed.N;
        const int k_blocks = packed.blocks_per_row;
        const int n_chunks = (N + 63) / 64;
        const uint8_t *const base_ptr = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const __m512i decode_lut = build_decode_lut(packed.codebook_id);
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const int eff_bpt = (k_tiles <= 1) ? k_blocks : bpt;
        const int active_kb_end = (k_tiles <= 1) ? k_blocks : std::min(k_blocks, k_tiles * bpt);
        const int active_tiles = (k_tiles <= 1) ? 1 : ((active_kb_end + bpt - 1) / bpt);
        const bool has_empty_tail = (k_tiles > 1) && (active_tiles < k_tiles);

        const Q8_1Block *a_rows[R];
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r)
            a_rows[r] = q8_input + static_cast<size_t>(r) * static_cast<size_t>(k_blocks);

        auto emit_pf = [&](const char *p1, const char *p0, size_t off) noexcept {
            if (use_t1)
            {
                if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
            }
            else if (p1 != nullptr)
            {
                _mm_prefetch(p1 + off, _MM_HINT_T0);
            }
        };

        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const int n_start = chunk * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const chunk_base = base_ptr + packed.blockOffset(chunk, 0);
            const uint8_t *const next_data =
                (chunk + 1 < n_chunks) ? (base_ptr + packed.blockOffset(chunk + 1, 0)) : nullptr;

            alignas(64) float tot_buf[R][4][16];
            alignas(64) float fp_buf[R][4][16];
            const __m512 vzero = _mm512_setzero_ps();
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                for (int z = 0; z < 4; ++z)
                {
                    _mm512_store_ps(tot_buf[r][z], vzero);
                    _mm512_store_ps(fp_buf[r][z], vzero);
                }
            }
            bool tot_init = false;
            int in_tile = 0;

            for (int kb = 0; kb < active_kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                    unit, next_data, kb, active_kb_end, k_blocks, pf_dist, block_stride);
                const char *const pf_t0 = use_t1
                    ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                          unit, next_data, kb, active_kb_end, k_blocks, pf_l1, block_stride)
                    : nullptr;

                __m512i acc[R][4];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512i nb = _mm512_set1_epi32(-128 * static_cast<int>(a_rows[r][kb].sum_qs));
                    acc[r][0] = nb; acc[r][1] = nb; acc[r][2] = nb; acc[r][3] = nb;
                }

                for (int group = 0; group < 4; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u;
                    emit_pf(pf_t1, pf_t0, goff + 0u);
                    emit_pf(pf_t1, pf_t0, goff + 64u);
                    emit_pf(pf_t1, pf_t0, goff + 128u);
                    emit_pf(pf_t1, pf_t0, goff + 192u);
                    int32_t a_lo[R], a_hi[R];
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        a_lo[r] = nativeActivationWord(a_rows[r][kb], group * 4);
                        a_hi[r] = nativeActivationWord(a_rows[r][kb], group * 4 + 16);
                    }
                    const uint8_t *const gp = unit + goff;
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                    {
                        const __m512i raw = _mm512_loadu_si512(gp + static_cast<size_t>(z) * 64u);
                        const __m512i w_lo = decode_low_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut, mask_0F);
                        const __m512i w_hi = decode_high_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut, mask_0F);
#pragma GCC unroll 6
                        for (int r = 0; r < R; ++r)
                        {
                            acc[r][z] = _mm512_dpbusd_epi32(acc[r][z], w_lo, _mm512_set1_epi32(a_lo[r]));
                            acc[r][z] = _mm512_dpbusd_epi32(acc[r][z], w_hi, _mm512_set1_epi32(a_hi[r]));
                        }
                    }
                }

                emit_pf(pf_t1, pf_t0, data_off);
                const uint8_t *const meta = unit + data_off;
                const __m512 sc0 = loadUniformNibbleScale512<true>(meta, 0);
                const __m512 sc1 = loadUniformNibbleScale512<true>(meta, 1);
                const __m512 sc2 = loadUniformNibbleScale512<true>(meta, 2);
                const __m512 sc3 = loadUniformNibbleScale512<true>(meta, 3);
                ++in_tile;
                const bool fold_now = (in_tile == eff_bpt || kb + 1 == active_kb_end);

#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const float a_scale = nativeQuantisedFP16ScaleToFP32(a_rows[r][kb].d);
                    const __m512 f0 = accumulateSingleScaleBlockAVX512(_mm512_load_ps(fp_buf[r][0]), acc[r][0], sc0, a_scale, packed.numerical_policy);
                    const __m512 f1 = accumulateSingleScaleBlockAVX512(_mm512_load_ps(fp_buf[r][1]), acc[r][1], sc1, a_scale, packed.numerical_policy);
                    const __m512 f2 = accumulateSingleScaleBlockAVX512(_mm512_load_ps(fp_buf[r][2]), acc[r][2], sc2, a_scale, packed.numerical_policy);
                    const __m512 f3 = accumulateSingleScaleBlockAVX512(_mm512_load_ps(fp_buf[r][3]), acc[r][3], sc3, a_scale, packed.numerical_policy);
                    if (fold_now)
                    {
                        if (!tot_init)
                        {
                            _mm512_store_ps(tot_buf[r][0], f0); _mm512_store_ps(tot_buf[r][1], f1);
                            _mm512_store_ps(tot_buf[r][2], f2); _mm512_store_ps(tot_buf[r][3], f3);
                        }
                        else if (gpu_aligned)
                        {
                            _mm512_store_ps(tot_buf[r][0], addOrderedAVX512(_mm512_load_ps(tot_buf[r][0]), f0));
                            _mm512_store_ps(tot_buf[r][1], addOrderedAVX512(_mm512_load_ps(tot_buf[r][1]), f1));
                            _mm512_store_ps(tot_buf[r][2], addOrderedAVX512(_mm512_load_ps(tot_buf[r][2]), f2));
                            _mm512_store_ps(tot_buf[r][3], addOrderedAVX512(_mm512_load_ps(tot_buf[r][3]), f3));
                        }
                        else
                        {
                            _mm512_store_ps(tot_buf[r][0], _mm512_add_ps(_mm512_load_ps(tot_buf[r][0]), f0));
                            _mm512_store_ps(tot_buf[r][1], _mm512_add_ps(_mm512_load_ps(tot_buf[r][1]), f1));
                            _mm512_store_ps(tot_buf[r][2], _mm512_add_ps(_mm512_load_ps(tot_buf[r][2]), f2));
                            _mm512_store_ps(tot_buf[r][3], _mm512_add_ps(_mm512_load_ps(tot_buf[r][3]), f3));
                        }
                        _mm512_store_ps(fp_buf[r][0], vzero); _mm512_store_ps(fp_buf[r][1], vzero);
                        _mm512_store_ps(fp_buf[r][2], vzero); _mm512_store_ps(fp_buf[r][3], vzero);
                    }
                    else
                    {
                        _mm512_store_ps(fp_buf[r][0], f0); _mm512_store_ps(fp_buf[r][1], f1);
                        _mm512_store_ps(fp_buf[r][2], f2); _mm512_store_ps(fp_buf[r][3], f3);
                    }
                }
                if (fold_now)
                {
                    tot_init = true;
                    in_tile = 0;
                }
            }

#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                __m512 t0 = _mm512_load_ps(tot_buf[r][0]);
                __m512 t1 = _mm512_load_ps(tot_buf[r][1]);
                __m512 t2 = _mm512_load_ps(tot_buf[r][2]);
                __m512 t3 = _mm512_load_ps(tot_buf[r][3]);
                if (gpu_aligned && has_empty_tail)
                {
                    t0 = addOrderedAVX512(t0, vzero);
                    t1 = addOrderedAVX512(t1, vzero);
                    t2 = addOrderedAVX512(t2, vzero);
                    t3 = addOrderedAVX512(t3, vzero);
                }
                float *dst_row = output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start;
                if (cols == 64)
                {
                    _mm512_storeu_ps(dst_row + 0, t0);
                    _mm512_storeu_ps(dst_row + 16, t1);
                    _mm512_storeu_ps(dst_row + 32, t2);
                    _mm512_storeu_ps(dst_row + 48, t3);
                }
                else
                {
                    alignas(64) float tmp[64];
                    _mm512_store_ps(tmp + 0, t0);
                    _mm512_store_ps(tmp + 16, t1);
                    _mm512_store_ps(tmp + 32, t2);
                    _mm512_store_ps(tmp + 48, t3);
                    std::memcpy(dst_row, tmp, static_cast<size_t>(cols) * sizeof(float));
                }
            }
        }
    }
#endif

    inline bool projectPrequantizedSingleThreadImpl(
        const Q8_1Block *q8_input,
        int m,
        int k,
        const CPUNativeQuantisedPackedWeights &packed,
        float *output,
        bool caller_holds_amx_guard) noexcept
    {
        (void)caller_holds_amx_guard;
        if (!q8_input || !output || m <= 0 || k <= 0 || !packed.hasInterleavedData())
            return false;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        if (packed.K != k || packed.blocks_per_row != k_blocks)
            return false;

        const int N = packed.N;
        const int n_chunks = (N + 63) / 64;
        const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
        const auto serial_cfg = serialTileConfigForPackedMatrix(packed, N, k, workers);
        const int k_tiles = nativeQuantisedUsesKPartitions(serial_cfg.k_tiles) ? serial_cfg.k_tiles : 1;
        const int bpt = (k_blocks + k_tiles - 1) / k_tiles;

        if (m == 1)
        {
            runSingleRowGemvSerial(packed, q8_input, output, k_tiles, bpt);
            return true;
        }

        const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
        const ISALevel isa = activeISALevel();

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            const bool is_e8m0_nibble =
                packed.usesNibbleLUT() && !packed.is_asymmetric &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
                packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale;

            if (m >= 2 && m <= 6 && is_e8m0_nibble)
            {
                if (m == 2) runSmallBatchE8M0StreamingAVX512<2>(packed, q8_input, output, k_tiles, bpt);
                else if (m == 3) runSmallBatchE8M0StreamingAVX512<3>(packed, q8_input, output, k_tiles, bpt);
                else if (m == 4) runSmallBatchE8M0StreamingAVX512<4>(packed, q8_input, output, k_tiles, bpt);
                else if (m == 5) runSmallBatchE8M0StreamingAVX512<5>(packed, q8_input, output, k_tiles, bpt);
                else runSmallBatchE8M0StreamingAVX512<6>(packed, q8_input, output, k_tiles, bpt);
                return true;
            }

            const bool use_amx =
                codebook_panels_amx::canUseAMXInt8(ISALevel::AVX512) &&
                codebook_panels_amx::supportsCodebookPanelAMX(packed) &&
                m >= codebook_panels_amx::codebookPanelMinRowsAMX(packed);

            if (use_amx)
            {
#if LLAMINAR_COMPILED_WITH_AMX
                thread_local std::vector<float> dr_buf;
                thread_local std::vector<int16_t> low_buf;
                thread_local codebook_panels_amx::AMXPrepackBuffer amx_buf;

                const bool needs_low = codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed);
                const bool needs_sum = codebook_panels_amx::codebookPanelNeedsSumAMX(packed);
                if (dr_buf.size() < total_blocks)
                    dr_buf.resize(total_blocks);
                if (needs_low && low_buf.size() < total_blocks)
                    low_buf.resize(total_blocks);

                for (size_t idx = 0; idx < total_blocks; ++idx)
                {
                    dr_buf[idx] = nativeQuantisedFP16ScaleToFP32(q8_input[idx].d);
                    if (needs_low)
                        low_buf[idx] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(q8_input[idx]));
                }

                const int amx_num_tiles = (m + 15) >> 4;
                const size_t nblk = static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(k_blocks);
                amx_buf.ensure(nblk, needs_sum, needs_low);
                for (int t = 0; t < amx_num_tiles; ++t)
                {
                    const int r0 = t * 16;
                    const int tr = std::min(16, m - r0);
                    const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(k_blocks);
                    const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                    codebook_panels_amx::packAMXContiguousTile(
                        q8_input + src_off,
                        needs_low ? (low_buf.data() + src_off) : nullptr,
                        dr_buf.data() + src_off,
                        tr, k_blocks, static_cast<size_t>(k_blocks),
                        amx_buf.a_q8.data() + dst_blk * 512u,
                        amx_buf.sa.data() + dst_blk * 16u,
                        needs_sum ? (amx_buf.sf.data() + dst_blk * 16u) : nullptr,
                        needs_sum ? (amx_buf.ssa.data() + dst_blk * 16u) : nullptr,
                        needs_low ? (amx_buf.s0.data() + dst_blk * 16u) : nullptr,
                        needs_low ? (amx_buf.s1.data() + dst_blk * 16u) : nullptr);
                }
                const auto prepacked_view = amx_buf.sliceView(0u, m, k_blocks, needs_sum, needs_low);
                std::optional<codebook_panels_amx::AMXWorkerRegionGuard> local_guard;
                if (!caller_holds_amx_guard)
                    local_guard.emplace();

                if (m >= 7 && isDirectE8M0MXFP4Supported(packed) &&
                    codebook_panels_amx::runDirectE8M0KbOuter4zAMX(
                        packed, prepacked_view, m, output, k_tiles, bpt))
                {
                    return true;
                }

                for (int chunk = 0; chunk < n_chunks; ++chunk)
                {
                    const int cols = std::min(64, N - chunk * 64);
                    codebook_panels_amx::runCodebookContiguousBandPanelAMX(
                        packed, q8_input, needs_low ? low_buf.data() : nullptr, dr_buf.data(),
                        m, k_blocks, output, static_cast<size_t>(N), nullptr,
                        chunk, k_tiles, bpt, cols, /*use_nt_store=*/false, &prepacked_view);
                }
                return true;
#endif
            }

            if (m >= 7 && is_e8m0_nibble)
            {
                runSpreadPrefetchE8M0AVX512(packed, q8_input, output, m, k_tiles, bpt);
                return true;
            }

            if (codebook_panels::supportsCodebookPanelAVX512(packed))
            {
                thread_local std::vector<float> dr_buf;
                thread_local std::vector<int16_t> low_buf;
                thread_local std::vector<int16_t> q5_buf;
                thread_local std::vector<std::array<int16_t, 4>> qsums_buf;

                const bool needs_low = codebook_panels::codebookPanelNeedsLowHalfSumAVX512(packed);
                const bool needs_q5 = codebook_panels::codebookPanelNeedsQ5SumAVX512(packed);
                const bool needs_qs = codebook_panels::codebookPanelNeedsQuarterSumAVX512(packed);

                if (dr_buf.size() < total_blocks)
                    dr_buf.resize(total_blocks);
                if (needs_low && low_buf.size() < total_blocks)
                    low_buf.resize(total_blocks);
                if (needs_q5 && q5_buf.size() < total_blocks)
                    q5_buf.resize(total_blocks);
                if (needs_qs && qsums_buf.size() < total_blocks)
                    qsums_buf.resize(total_blocks);

                for (size_t idx = 0; idx < total_blocks; ++idx)
                {
                    dr_buf[idx] = nativeQuantisedFP16ScaleToFP32(q8_input[idx].d);
                    if (needs_low)
                        low_buf[idx] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(q8_input[idx]));
                    if (needs_q5)
                        q5_buf[idx] = static_cast<int16_t>(q5::sumQ8(q8_input[idx].qs));
                    if (needs_qs)
                    {
                        const auto qs = activationQuarterSums(q8_input[idx].qs);
                        qsums_buf[idx] = {
                            static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                            static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                        };
                    }
                }

                for (int chunk = 0; chunk < n_chunks; ++chunk)
                {
                    const int cols = std::min(64, N - chunk * 64);
                    codebook_panels::runCodebookContiguousBandPanelAVX512(
                        packed, q8_input,
                        needs_low ? low_buf.data() : nullptr,
                        dr_buf.data(),
                        m, k_blocks, output, static_cast<size_t>(N), nullptr,
                        chunk, k_tiles, bpt, cols, /*use_nt_store=*/false,
                        needs_q5 ? q5_buf.data() : nullptr,
                        needs_qs ? qsums_buf.data() : nullptr);
                }
                return true;
            }
        }
#endif

#if defined(__AVX2__)
        if (isa == ISALevel::AVX2 && isDirectE8M0MXFP4Supported(packed))
        {
            if (m == 2) runSmallBatchE8M0U5AVX2<2>(packed, q8_input, output, k_tiles, bpt);
            else if (m == 3) runSmallBatchE8M0U5AVX2<3>(packed, q8_input, output, k_tiles, bpt);
            else if (m == 4) runSmallBatchE8M0U5AVX2<4>(packed, q8_input, output, k_tiles, bpt);
            else runL1PanelE8M0U5AVX2(packed, q8_input, output, m, k_tiles, bpt);
            return true;
        }
        if (isa == ISALevel::AVX2 && codebook_panels_avx2::supportsCodebookPanelAVX2(packed))
        {
            thread_local std::vector<float> dr_buf;
            thread_local std::vector<int16_t> low_buf;

            const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(packed);
            if (dr_buf.size() < total_blocks)
                dr_buf.resize(total_blocks);
            if (needs_low && low_buf.size() < total_blocks)
                low_buf.resize(total_blocks);

            for (size_t idx = 0; idx < total_blocks; ++idx)
            {
                dr_buf[idx] = nativeQuantisedFP16ScaleToFP32(q8_input[idx].d);
                if (needs_low)
                    low_buf[idx] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(q8_input[idx]));
            }

            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int cols = std::min(64, N - chunk * 64);
                codebook_panels_avx2::runCodebookContiguousBandPanelAVX2(
                    packed, q8_input,
                    needs_low ? low_buf.data() : nullptr,
                    dr_buf.data(),
                    m, k_blocks, output, static_cast<size_t>(N), nullptr,
                    chunk, k_tiles, bpt, cols, m);
            }
            return true;
        }
#endif

        (void)caller_holds_amx_guard;
        for (int r = 0; r < m; ++r)
        {
            runSingleRowGemvSerial(
                packed,
                q8_input + static_cast<size_t>(r) * static_cast<size_t>(k_blocks),
                output + static_cast<size_t>(r) * static_cast<size_t>(N),
                k_tiles, bpt);
        }
        return true;
    }
#endif
} // namespace llaminar2::cpu::native_quantised::detail
