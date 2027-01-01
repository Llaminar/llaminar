/**
 * @file CPUNativeQuantisedGroupedMoEPrepack.h
 * @brief Unified AMX / AVX-512 / AVX2 activation prepacking buffers and views
 *        for GroupedMoE prefill, shared-expert, hybrid hot-band, cold/whole-expert,
 *        and multi-row verifier paths across all NativeQuantised codebooks.
 */
#pragma once

#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAVX512.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAVX2.h"
#include "utils/CPUFeatures.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace llaminar2::cpu::native_quantised::grouped_moe_prepack
{
    /** @brief Non-owning bundle of optional prepacked activation views across active x86 ISAs. */
    struct GroupedPrepackViews
    {
#if LLAMINAR_COMPILED_WITH_AMX
        const codebook_panels_amx::PrepackedAMXInputView *amx = nullptr;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const codebook_panels::PrepackedAVX512InputView *avx512 = nullptr;
#endif
#if defined(__AVX2__)
        const codebook_panels_avx2::PrepackedAVX2InputView *avx2 = nullptr;
#endif
    };

    /** @brief Value storage for views populated by `GroupedPrepackBuffer::tryPack*`. */
    struct GroupedPrepackViewStorage
    {
#if LLAMINAR_COMPILED_WITH_AMX
        codebook_panels_amx::PrepackedAMXInputView amx{};
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        codebook_panels::PrepackedAVX512InputView avx512{};
#endif
#if defined(__AVX2__)
        codebook_panels_avx2::PrepackedAVX2InputView avx2{};
#endif
    };

    /** @brief Minimal 64-byte aligned persistent scratch array (zero per-call mallocs). */
    template <typename T>
    struct AlignedPrepackVec
    {
        T *ptr = nullptr;
        size_t cap = 0;

        AlignedPrepackVec() noexcept = default;
        ~AlignedPrepackVec() noexcept
        {
            if (ptr)
                ::operator delete[](ptr, std::align_val_t{64});
        }
        AlignedPrepackVec(const AlignedPrepackVec &) = delete;
        AlignedPrepackVec &operator=(const AlignedPrepackVec &) = delete;

        [[nodiscard]] T *ensure(size_t count) noexcept
        {
            if (count == 0)
                return ptr;
            if (count <= cap)
                return ptr;
            const size_t new_cap = std::max(count, cap + (cap >> 1));
            T *fresh = static_cast<T *>(::operator new[](new_cap * sizeof(T), std::align_val_t{64}, std::nothrow));
            if (!fresh)
                return nullptr;
            if (ptr)
                ::operator delete[](ptr, std::align_val_t{64});
            ptr = fresh;
            cap = new_cap;
            return ptr;
        }

        [[nodiscard]] T *data() noexcept { return ptr; }
        [[nodiscard]] const T *data() const noexcept { return ptr; }
    };

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    struct GroupedPrepackSpec512
    {
        bool eligible = false;
        int ss_center = 0;
        int ds_center = 0;
        bool use_q5_sum = false;
        bool need_ssa = false;
        bool need_sf = false;
        bool need_f01 = false;
        bool need_qf = false;

        void absorb(const CPUNativeQuantisedPackedWeights &w) noexcept
        {
            const bool ds = codebook_panels::codebookPanelIsDualScaleAVX512(w);
            const int ctr = codebook_panels::codebookPanelCenterAVX512(w);
            if (ctr != 0)
            {
                if (ds)
                {
                    if (ds_center == 0)
                        ds_center = ctr;
                }
                else if (ss_center == 0)
                {
                    ss_center = ctr;
                    use_q5_sum = codebook_panels::codebookPanelNeedsQ5SumAVX512(w);
                }
            }
            need_ssa = need_ssa || codebook_panels::codebookPanelNeedsSsaAVX512(w);
            need_sf = need_sf || codebook_panels::codebookPanelNeedsSfAVX512(w);
            need_f01 = need_f01 || codebook_panels::codebookPanelNeedsQ2KSumsAVX512(w);
            need_qf = need_qf || codebook_panels::codebookPanelNeedsQuarterSumAVX512(w);
            eligible = true;
        }
    };

    struct AVX512PrepackBuffer
    {
        AlignedPrepackVec<int32_t> a_q8;
        AlignedPrepackVec<float> sa;
        AlignedPrepackVec<int32_t> bias0;
        AlignedPrepackVec<int32_t> ds_bias0;
        AlignedPrepackVec<int32_t> ds_bias1;
        AlignedPrepackVec<float> ssa;
        AlignedPrepackVec<float> sf;
        AlignedPrepackVec<float> f0;
        AlignedPrepackVec<float> f1;
        AlignedPrepackVec<std::array<float, 4>> qf;
        AlignedPrepackVec<uint8_t> tile_safe;

        bool ensure(size_t total_tile_blocks, const GroupedPrepackSpec512 &spec, size_t total_tiles = 0) noexcept
        {
            if (total_tile_blocks == 0)
                return true;
            if (!a_q8.ensure(total_tile_blocks * 48u) || !sa.ensure(total_tile_blocks * 6u))
                return false;
            if (total_tiles > 0 && !tile_safe.ensure(total_tiles))
                return false;
            if (spec.ss_center != 0 && !bias0.ensure(total_tile_blocks * 6u))
                return false;
            if (spec.ds_center != 0 && (!ds_bias0.ensure(total_tile_blocks * 6u) || !ds_bias1.ensure(total_tile_blocks * 6u)))
                return false;
            if (spec.need_ssa && !ssa.ensure(total_tile_blocks * 6u))
                return false;
            if (spec.need_sf && !sf.ensure(total_tile_blocks * 6u))
                return false;
            if (spec.need_f01 && (!f0.ensure(total_tile_blocks * 6u) || !f1.ensure(total_tile_blocks * 6u)))
                return false;
            if (spec.need_qf && !qf.ensure(total_tile_blocks * 6u))
                return false;
            return true;
        }

        void packIndexedAt(
            size_t blk_offset,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            const GroupedPrepackSpec512 &spec,
            size_t tile_offset = 0) noexcept
        {
            const int nt = (rows + 5) / 6;
            for (int t = 0; t < nt; ++t)
            {
                const int r0 = t * 6;
                const int tr = std::min(6, rows - r0);
                const size_t db = blk_offset + static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                const bool safe = codebook_panels::packAVX512IndexedTile(
                    row_ptrs + r0,
                    low_ptrs ? (low_ptrs + r0) : nullptr,
                    scale_ptrs ? (scale_ptrs + r0) : nullptr,
                    tr, k_blocks, spec.ss_center, spec.ds_center, spec.use_q5_sum,
                    a_q8.data() + db * 48u,
                    sa.data() + db * 6u,
                    (spec.ss_center != 0) ? (bias0.data() + db * 6u) : nullptr,
                    (spec.ds_center != 0) ? (ds_bias0.data() + db * 6u) : nullptr,
                    (spec.ds_center != 0) ? (ds_bias1.data() + db * 6u) : nullptr,
                    spec.need_ssa ? (ssa.data() + db * 6u) : nullptr,
                    spec.need_sf ? (sf.data() + db * 6u) : nullptr,
                    spec.need_f01 ? (f0.data() + db * 6u) : nullptr,
                    spec.need_f01 ? (f1.data() + db * 6u) : nullptr,
                    spec.need_qf ? (qf.data() + db * 6u) : nullptr);
                if (tile_safe.data())
                    tile_safe.data()[tile_offset + static_cast<size_t>(t)] = safe ? 1u : 0u;
            }
        }

        void packContiguousTileAt(
            size_t blk_offset,
            const Q8_1Block *src_q8,
            const int16_t *src_low,
            const float *src_dr,
            int m_tile,
            int k_blocks,
            size_t src_row_stride,
            const GroupedPrepackSpec512 &spec,
            size_t tile_index = 0) noexcept
        {
            const Q8_1Block *q8_p[6];
            const int16_t *low_p[6];
            const float *dr_p[6];
            for (int r = 0; r < m_tile; ++r)
            {
                const size_t ro = static_cast<size_t>(r) * src_row_stride;
                q8_p[r] = src_q8 + ro;
                low_p[r] = src_low ? (src_low + ro) : nullptr;
                dr_p[r] = src_dr ? (src_dr + ro) : nullptr;
            }
            const bool safe = codebook_panels::packAVX512IndexedTile(
                q8_p, src_low ? low_p : nullptr, src_dr ? dr_p : nullptr,
                m_tile, k_blocks, spec.ss_center, spec.ds_center, spec.use_q5_sum,
                a_q8.data() + blk_offset * 48u,
                sa.data() + blk_offset * 6u,
                (spec.ss_center != 0) ? (bias0.data() + blk_offset * 6u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias0.data() + blk_offset * 6u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias1.data() + blk_offset * 6u) : nullptr,
                spec.need_ssa ? (ssa.data() + blk_offset * 6u) : nullptr,
                spec.need_sf ? (sf.data() + blk_offset * 6u) : nullptr,
                spec.need_f01 ? (f0.data() + blk_offset * 6u) : nullptr,
                spec.need_f01 ? (f1.data() + blk_offset * 6u) : nullptr,
                spec.need_qf ? (qf.data() + blk_offset * 6u) : nullptr);
            if (tile_safe.data())
                tile_safe.data()[tile_index] = safe ? 1u : 0u;
        }

        [[nodiscard]] codebook_panels::PrepackedAVX512InputView sliceView(
            size_t blk_offset, int rows, int k_blocks, const GroupedPrepackSpec512 &spec,
            int row_tile_offset = 0, size_t tile_offset = 0) const noexcept
        {
            return codebook_panels::PrepackedAVX512InputView{
                a_q8.data() + blk_offset * 48u,
                sa.data() + blk_offset * 6u,
                (spec.ss_center != 0) ? (bias0.data() + blk_offset * 6u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias0.data() + blk_offset * 6u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias1.data() + blk_offset * 6u) : nullptr,
                spec.need_ssa ? (ssa.data() + blk_offset * 6u) : nullptr,
                spec.need_sf ? (sf.data() + blk_offset * 6u) : nullptr,
                spec.need_f01 ? (f0.data() + blk_offset * 6u) : nullptr,
                spec.need_f01 ? (f1.data() + blk_offset * 6u) : nullptr,
                spec.need_qf ? (qf.data() + blk_offset * 6u) : nullptr,
                rows, k_blocks, row_tile_offset, spec.ss_center, spec.ds_center, spec.use_q5_sum,
                tile_safe.data() ? (tile_safe.data() + tile_offset) : nullptr
            };
        }
    };
#endif

#if defined(__AVX2__)
    struct GroupedPrepackSpecAVX2
    {
        bool eligible = false;
        bool need_a_q8 = false;
        bool need_a_i16 = false;
        int ss_center = 0;
        int ds_center = 0;
        bool use_q5_sum = false;
        bool need_ssa = false;
        bool need_sf = false;
        bool need_f01 = false;
        bool need_qf = false;

        void absorb(const CPUNativeQuantisedPackedWeights &w, int rows = 12) noexcept
        {
            if (codebook_panels_avx2::classifyCodebookPanelAVX2(w) ==
                codebook_panels_avx2::PanelCodebookKindAVX2::Q8_Direct)
            {
                if (rows >= 12)
                {
                    need_a_i16 = true;
                    eligible = true;
                }
                return;
            }
            if (codebook_panels_avx2::codebookPanelIsNibbleSplitAVX2(w))
                return;
            need_a_q8 = true;
            const bool ds = codebook_panels_avx2::codebookPanelIsDualScaleAVX2(w);
            const int ctr = codebook_panels_avx2::codebookPanelCenterAVX2(w);
            if (ctr != 0)
            {
                if (ds)
                {
                    if (ds_center == 0)
                        ds_center = ctr;
                }
                else if (ss_center == 0)
                {
                    ss_center = ctr;
                    use_q5_sum = codebook_panels_avx2::codebookPanelNeedsQ5SumAVX2(w);
                }
            }
            need_ssa = need_ssa || codebook_panels_avx2::codebookPanelNeedsSsaAVX2(w);
            need_sf = need_sf || codebook_panels_avx2::codebookPanelNeedsSfAVX2(w);
            need_f01 = need_f01 || codebook_panels_avx2::codebookPanelNeedsQ2KSumsAVX2(w);
            need_qf = need_qf || codebook_panels_avx2::codebookPanelNeedsQuarterSumAVX2(w);
            eligible = true;
        }
    };

    struct AVX2PrepackBuffer
    {
        AlignedPrepackVec<int32_t> a_q8;
        AlignedPrepackVec<int32_t> a_i16;
        AlignedPrepackVec<float> sa;
        AlignedPrepackVec<int32_t> bias0;
        AlignedPrepackVec<int32_t> ds_bias0;
        AlignedPrepackVec<int32_t> ds_bias1;
        AlignedPrepackVec<float> ssa;
        AlignedPrepackVec<float> sf;
        AlignedPrepackVec<float> f0;
        AlignedPrepackVec<float> f1;
        AlignedPrepackVec<std::array<float, 4>> qf;
        AlignedPrepackVec<uint16_t> blk_flags;

        bool ensure(size_t total_tile_blocks, const GroupedPrepackSpecAVX2 &spec) noexcept
        {
            if (total_tile_blocks == 0)
                return true;
            if (spec.need_a_q8 && !a_q8.ensure(total_tile_blocks * 32u))
                return false;
            if (spec.need_a_i16 && !a_i16.ensure(total_tile_blocks * 64u))
                return false;
            if (!sa.ensure(total_tile_blocks * 4u) || !blk_flags.ensure(total_tile_blocks))
                return false;
            if (spec.ss_center != 0 && !bias0.ensure(total_tile_blocks * 4u))
                return false;
            if (spec.ds_center != 0 && (!ds_bias0.ensure(total_tile_blocks * 4u) || !ds_bias1.ensure(total_tile_blocks * 4u)))
                return false;
            if (spec.need_ssa && !ssa.ensure(total_tile_blocks * 4u))
                return false;
            if (spec.need_sf && !sf.ensure(total_tile_blocks * 4u))
                return false;
            if (spec.need_f01 && (!f0.ensure(total_tile_blocks * 4u) || !f1.ensure(total_tile_blocks * 4u)))
                return false;
            if (spec.need_qf && !qf.ensure(total_tile_blocks * 4u))
                return false;
            return true;
        }

        void packIndexedAt(
            size_t blk_offset,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            const GroupedPrepackSpecAVX2 &spec) noexcept
        {
            const int nt = (rows + 3) >> 2;
            for (int t = 0; t < nt; ++t)
            {
                const int r0 = t * 4;
                const int tr = std::min(4, rows - r0);
                const size_t db = blk_offset + static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                codebook_panels_avx2::packAVX2IndexedTile(
                    row_ptrs + r0,
                    low_ptrs ? (low_ptrs + r0) : nullptr,
                    scale_ptrs ? (scale_ptrs + r0) : nullptr,
                    tr, k_blocks, spec.ss_center, spec.ds_center, spec.use_q5_sum,
                    spec.need_a_q8 ? (a_q8.data() + db * 32u) : nullptr,
                    sa.data() + db * 4u,
                    (spec.ss_center != 0) ? (bias0.data() + db * 4u) : nullptr,
                    (spec.ds_center != 0) ? (ds_bias0.data() + db * 4u) : nullptr,
                    (spec.ds_center != 0) ? (ds_bias1.data() + db * 4u) : nullptr,
                    spec.need_ssa ? (ssa.data() + db * 4u) : nullptr,
                    spec.need_sf ? (sf.data() + db * 4u) : nullptr,
                    spec.need_f01 ? (f0.data() + db * 4u) : nullptr,
                    spec.need_f01 ? (f1.data() + db * 4u) : nullptr,
                    spec.need_qf ? (qf.data() + db * 4u) : nullptr,
                    spec.need_a_i16 ? (a_i16.data() + db * 64u) : nullptr,
                    blk_flags.data() + db);
            }
        }

        void packContiguousTileAt(
            size_t blk_offset,
            const Q8_1Block *src_q8,
            const int16_t *src_low,
            const float *src_dr,
            int m_tile,
            int k_blocks,
            size_t src_row_stride,
            const GroupedPrepackSpecAVX2 &spec) noexcept
        {
            const Q8_1Block *q8_p[4];
            const int16_t *low_p[4];
            const float *dr_p[4];
            for (int r = 0; r < m_tile; ++r)
            {
                const size_t ro = static_cast<size_t>(r) * src_row_stride;
                q8_p[r] = src_q8 + ro;
                low_p[r] = src_low ? (src_low + ro) : nullptr;
                dr_p[r] = src_dr ? (src_dr + ro) : nullptr;
            }
            codebook_panels_avx2::packAVX2IndexedTile(
                q8_p, src_low ? low_p : nullptr, src_dr ? dr_p : nullptr,
                m_tile, k_blocks, spec.ss_center, spec.ds_center, spec.use_q5_sum,
                spec.need_a_q8 ? (a_q8.data() + blk_offset * 32u) : nullptr,
                sa.data() + blk_offset * 4u,
                (spec.ss_center != 0) ? (bias0.data() + blk_offset * 4u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias0.data() + blk_offset * 4u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias1.data() + blk_offset * 4u) : nullptr,
                spec.need_ssa ? (ssa.data() + blk_offset * 4u) : nullptr,
                spec.need_sf ? (sf.data() + blk_offset * 4u) : nullptr,
                spec.need_f01 ? (f0.data() + blk_offset * 4u) : nullptr,
                spec.need_f01 ? (f1.data() + blk_offset * 4u) : nullptr,
                spec.need_qf ? (qf.data() + blk_offset * 4u) : nullptr,
                spec.need_a_i16 ? (a_i16.data() + blk_offset * 64u) : nullptr,
                blk_flags.data() + blk_offset);
        }

        [[nodiscard]] codebook_panels_avx2::PrepackedAVX2InputView sliceView(
            size_t blk_offset, int rows, int k_blocks, const GroupedPrepackSpecAVX2 &spec,
            int row_tile_offset = 0) const noexcept
        {
            return codebook_panels_avx2::PrepackedAVX2InputView{
                spec.need_a_q8 ? (a_q8.data() + blk_offset * 32u) : nullptr,
                sa.data() + blk_offset * 4u,
                (spec.ss_center != 0) ? (bias0.data() + blk_offset * 4u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias0.data() + blk_offset * 4u) : nullptr,
                (spec.ds_center != 0) ? (ds_bias1.data() + blk_offset * 4u) : nullptr,
                spec.need_ssa ? (ssa.data() + blk_offset * 4u) : nullptr,
                spec.need_sf ? (sf.data() + blk_offset * 4u) : nullptr,
                spec.need_f01 ? (f0.data() + blk_offset * 4u) : nullptr,
                spec.need_f01 ? (f1.data() + blk_offset * 4u) : nullptr,
                spec.need_qf ? (qf.data() + blk_offset * 4u) : nullptr,
                spec.need_a_i16 ? (a_i16.data() + blk_offset * 64u) : nullptr,
                blk_flags.data() + blk_offset,
                rows, k_blocks, row_tile_offset, spec.ss_center, spec.ds_center, spec.use_q5_sum
            };
        }
    };
#endif

    /**
     * @brief Unified thread-local activation prepack buffer across AMX, AVX-512, and AVX2.
     */
    struct GroupedPrepackBuffer
    {
#if LLAMINAR_COMPILED_WITH_AMX
        codebook_panels_amx::AMXPrepackBuffer amx_buf;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        AVX512PrepackBuffer avx512_buf;
#endif
#if defined(__AVX2__)
        AVX2PrepackBuffer avx2_buf;
#endif

        [[nodiscard]] GroupedPrepackViews tryPackPair(
            const CPUNativeQuantisedPackedWeights *w0,
            const CPUNativeQuantisedPackedWeights *w1,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            ISALevel isa,
            GroupedPrepackViewStorage &storage) noexcept
        {
            GroupedPrepackViews views{};
            bool w0_amx = false;
            bool w1_amx = false;
#if LLAMINAR_COMPILED_WITH_AMX
            w0_amx = w0 && codebook_panels_amx::canUseCodebookPanelAMX(*w0, isa) &&
                     rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*w0);
            w1_amx = w1 && codebook_panels_amx::canUseCodebookPanelAMX(*w1, isa) &&
                     rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*w1);
            if (w0_amx || w1_amx)
            {
                views.amx = amx_buf.tryPackPair(
                    w0, w1, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, isa, storage.amx);
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512 && rows >= 3 && (!w0_amx || !w1_amx))
            {
                GroupedPrepackSpec512 spec{};
                if (!w0_amx && w0 && codebook_panels::supportsCodebookPanelAVX512(*w0) &&
                    rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*w0))
                    spec.absorb(*w0);
                if (!w1_amx && w1 && codebook_panels::supportsCodebookPanelAVX512(*w1) &&
                    rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*w1))
                    spec.absorb(*w1);
                if (spec.eligible)
                {
                    const size_t nt = static_cast<size_t>((rows + 5) / 6);
                    const size_t nblk = nt * static_cast<size_t>(k_blocks);
                    if (avx512_buf.ensure(nblk, spec, nt))
                    {
                        avx512_buf.packIndexedAt(0u, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, spec, 0u);
                        storage.avx512 = avx512_buf.sliceView(0u, rows, k_blocks, spec, 0, 0u);
                        views.avx512 = &storage.avx512;
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 && rows >= 3)
            {
                GroupedPrepackSpecAVX2 spec{};
                if (w0 && codebook_panels_avx2::supportsCodebookPanelAVX2(*w0) &&
                    rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*w0))
                    spec.absorb(*w0, rows);
                if (w1 && codebook_panels_avx2::supportsCodebookPanelAVX2(*w1) &&
                    rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*w1))
                    spec.absorb(*w1, rows);
                if (spec.eligible)
                {
                    const size_t nblk = static_cast<size_t>((rows + 3) >> 2) * static_cast<size_t>(k_blocks);
                    if (avx2_buf.ensure(nblk, spec))
                    {
                        avx2_buf.packIndexedAt(0u, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, spec);
                        storage.avx2 = avx2_buf.sliceView(0u, rows, k_blocks, spec);
                        views.avx2 = &storage.avx2;
                    }
                }
            }
#endif
            (void)w0; (void)w1; (void)row_ptrs; (void)low_ptrs; (void)scale_ptrs;
            (void)rows; (void)k_blocks; (void)isa; (void)storage;
            (void)w0_amx; (void)w1_amx;
            return views;
        }

        [[nodiscard]] GroupedPrepackViews tryPackSingle(
            const CPUNativeQuantisedPackedWeights *w,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            int chunk_count,
            ISALevel isa,
            GroupedPrepackViewStorage &storage) noexcept
        {
            GroupedPrepackViews views{};
            if (chunk_count < 2 || !w)
                return views;
#if LLAMINAR_COMPILED_WITH_AMX
            if (codebook_panels_amx::canUseCodebookPanelAMX(*w, isa) &&
                rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*w))
            {
                views.amx = amx_buf.tryPackSingle(
                    w, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, chunk_count, isa, storage.amx);
                return views;
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512 && rows >= 3 &&
                codebook_panels::supportsCodebookPanelAVX512(*w) &&
                rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*w))
            {
                GroupedPrepackSpec512 spec{};
                spec.absorb(*w);
                if (spec.eligible)
                {
                    const size_t nt = static_cast<size_t>((rows + 5) / 6);
                    const size_t nblk = nt * static_cast<size_t>(k_blocks);
                    if (avx512_buf.ensure(nblk, spec, nt))
                    {
                        avx512_buf.packIndexedAt(0u, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, spec, 0u);
                        storage.avx512 = avx512_buf.sliceView(0u, rows, k_blocks, spec, 0, 0u);
                        views.avx512 = &storage.avx512;
                    }
                }
                return views;
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 && rows >= 3 &&
                codebook_panels_avx2::supportsCodebookPanelAVX2(*w) &&
                rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*w))
            {
                GroupedPrepackSpecAVX2 spec{};
                spec.absorb(*w, rows);
                if (spec.eligible)
                {
                    const size_t nblk = static_cast<size_t>((rows + 3) >> 2) * static_cast<size_t>(k_blocks);
                    if (avx2_buf.ensure(nblk, spec))
                    {
                        avx2_buf.packIndexedAt(0u, row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, spec);
                        storage.avx2 = avx2_buf.sliceView(0u, rows, k_blocks, spec);
                        views.avx2 = &storage.avx2;
                    }
                }
                return views;
            }
#endif
            (void)row_ptrs; (void)low_ptrs; (void)scale_ptrs; (void)rows; (void)k_blocks; (void)isa; (void)storage;
            return views;
        }

        [[nodiscard]] GroupedPrepackViews tryPackBundle(
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            int num_projs,
            const Q8_1Block *const *row_ptrs,
            int rows,
            int k_blocks,
            int total_chunks,
            ISALevel isa,
            GroupedPrepackViewStorage &storage) noexcept
        {
            GroupedPrepackViews views{};
            if (total_chunks < 2 || num_projs <= 0 || !packed_ptrs || rows <= 0 || k_blocks <= 0)
                return views;
#if LLAMINAR_COMPILED_WITH_AMX
            bool any_amx = false, need_low = false, need_sum = false, need_qsums = false;
            for (int p = 0; p < num_projs; ++p)
            {
                const auto *w = packed_ptrs[p];
                if (w && codebook_panels_amx::canUseCodebookPanelAMX(*w, isa) &&
                    rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*w))
                {
                    any_amx = true;
                    need_low |= codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*w);
                    need_sum |= codebook_panels_amx::codebookPanelNeedsSumAMX(*w);
                    need_qsums |= codebook_panels_amx::codebookPanelNeedsQuarterSumAMX(*w);
                }
            }
            if (any_amx)
            {
                storage.amx = amx_buf.packIndexed(
                    row_ptrs, nullptr, nullptr, rows, k_blocks, need_low, need_sum, need_qsums);
                views.amx = &storage.amx;
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512 && rows >= 3)
            {
                GroupedPrepackSpec512 spec{};
                for (int p = 0; p < num_projs; ++p)
                {
                    const auto *w = packed_ptrs[p];
                    if (!w) continue;
#if LLAMINAR_COMPILED_WITH_AMX
                    if (codebook_panels_amx::canUseCodebookPanelAMX(*w, isa) &&
                        rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*w))
                        continue;
#endif
                    if (codebook_panels::supportsCodebookPanelAVX512(*w) &&
                        rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*w))
                        spec.absorb(*w);
                }
                if (spec.eligible)
                {
                    const size_t nt = static_cast<size_t>((rows + 5) / 6);
                    const size_t nblk = nt * static_cast<size_t>(k_blocks);
                    if (avx512_buf.ensure(nblk, spec, nt))
                    {
                        avx512_buf.packIndexedAt(0u, row_ptrs, nullptr, nullptr, rows, k_blocks, spec, 0u);
                        storage.avx512 = avx512_buf.sliceView(0u, rows, k_blocks, spec, 0, 0u);
                        views.avx512 = &storage.avx512;
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 && rows >= 3)
            {
                GroupedPrepackSpecAVX2 spec{};
                for (int p = 0; p < num_projs; ++p)
                {
                    const auto *w = packed_ptrs[p];
                    if (w && codebook_panels_avx2::supportsCodebookPanelAVX2(*w) &&
                        rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*w))
                        spec.absorb(*w, rows);
                }
                if (spec.eligible)
                {
                    const size_t nblk = static_cast<size_t>((rows + 3) >> 2) * static_cast<size_t>(k_blocks);
                    if (avx2_buf.ensure(nblk, spec))
                    {
                        avx2_buf.packIndexedAt(0u, row_ptrs, nullptr, nullptr, rows, k_blocks, spec);
                        storage.avx2 = avx2_buf.sliceView(0u, rows, k_blocks, spec);
                        views.avx2 = &storage.avx2;
                    }
                }
            }
#endif
            (void)row_ptrs; (void)isa; (void)storage;
            return views;
        }
    };

    /** @brief Per-hot-band prepack descriptor across AMX (with IQ1_M qsums), AVX-512, and AVX2. */
    struct HotBandPrepackMeta
    {
        int expert_idx = 0;
        int strip_begin = 0;
        int strip_rows = 0;
        int gu_k_blocks = 0;
        int dn_k_blocks = 0;
#if LLAMINAR_COMPILED_WITH_AMX
        size_t gu_amx_blk_off = 0;
        size_t dn_amx_blk_off = 0;
        bool gu_amx = false;
        bool gu_amx_sum = false;
        bool gu_amx_low = false;
        bool gu_amx_qsums = false;
        bool dn_amx = false;
        bool dn_amx_sum = false;
        bool dn_amx_low = false;
        bool dn_amx_qsums = false;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        size_t gu_512_blk_off = 0;
        size_t dn_512_blk_off = 0;
        size_t gu_512_tile_off = 0;
        size_t dn_512_tile_off = 0;
        GroupedPrepackSpec512 gu_512_spec{};
        GroupedPrepackSpec512 dn_512_spec{};
#endif
#if defined(__AVX2__)
        size_t gu_avx2_blk_off = 0;
        size_t dn_avx2_blk_off = 0;
        GroupedPrepackSpecAVX2 gu_avx2_spec{};
        GroupedPrepackSpecAVX2 dn_avx2_spec{};
#endif
    };

    /** @brief Master-owned hot-band prepack pool shared by all workers in the Hybrid schedule. */
    struct HotBandPrepackPool
    {
        std::vector<HotBandPrepackMeta> metas;
        std::vector<GroupedPrepackViewStorage> gu_views;
        std::vector<GroupedPrepackViewStorage> dn_views;
        bool any_gu_pre = false;
#if LLAMINAR_COMPILED_WITH_AMX
        codebook_panels_amx::AMXPrepackBuffer gu_amx_buf, dn_amx_buf;
        size_t gu_amx_total_blk = 0, dn_amx_total_blk = 0;
        bool any_gu_amx = false, any_gu_amx_sum = false, any_gu_amx_low = false, any_gu_amx_qsums = false;
        bool any_dn_amx = false, any_dn_amx_sum = false, any_dn_amx_low = false, any_dn_amx_qsums = false;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        AVX512PrepackBuffer gu_512_buf, dn_512_buf;
        size_t gu_512_total_blk = 0, dn_512_total_blk = 0;
        size_t gu_512_total_tiles = 0, dn_512_total_tiles = 0;
        GroupedPrepackSpec512 gu_512_all{}, dn_512_all{};
#endif
#if defined(__AVX2__)
        AVX2PrepackBuffer gu_avx2_buf, dn_avx2_buf;
        size_t gu_avx2_total_blk = 0, dn_avx2_total_blk = 0;
        GroupedPrepackSpecAVX2 gu_avx2_all{}, dn_avx2_all{};
#endif

        void reset() noexcept
        {
            metas.clear();
            any_gu_pre = false;
#if LLAMINAR_COMPILED_WITH_AMX
            gu_amx_total_blk = 0; dn_amx_total_blk = 0;
            any_gu_amx = any_gu_amx_sum = any_gu_amx_low = any_gu_amx_qsums = false;
            any_dn_amx = any_dn_amx_sum = any_dn_amx_low = any_dn_amx_qsums = false;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            gu_512_total_blk = 0; dn_512_total_blk = 0;
            gu_512_total_tiles = 0; dn_512_total_tiles = 0;
            gu_512_all = {}; dn_512_all = {};
#endif
#if defined(__AVX2__)
            gu_avx2_total_blk = 0; dn_avx2_total_blk = 0;
            gu_avx2_all = {}; dn_avx2_all = {};
#endif
        }

        void addBand(
            int expert_idx, int sb, int sr,
            const CPUNativeQuantisedPackedWeights *g_w, int g_kb,
            const CPUNativeQuantisedPackedWeights *u_w, int u_kb,
            const CPUNativeQuantisedPackedWeights *d_w, int d_kb,
            ISALevel isa)
        {
            HotBandPrepackMeta hm{};
            hm.expert_idx = expert_idx;
            hm.strip_begin = sb;
            hm.strip_rows = sr;
            hm.gu_k_blocks = std::max(g_kb, u_kb);
            hm.dn_k_blocks = d_kb;
            bool g_amx = false, u_amx = false, d_amx = false;
#if LLAMINAR_COMPILED_WITH_AMX
            g_amx = g_w && codebook_panels_amx::canUseCodebookPanelAMX(*g_w, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*g_w);
            u_amx = u_w && codebook_panels_amx::canUseCodebookPanelAMX(*u_w, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*u_w);
            d_amx = d_w && codebook_panels_amx::canUseCodebookPanelAMX(*d_w, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_w);
            const size_t nt16 = static_cast<size_t>((sr + 15) >> 4);
            if (g_amx || u_amx)
            {
                hm.gu_amx = true;
                hm.gu_amx_blk_off = gu_amx_total_blk;
                hm.gu_amx_sum = (g_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*g_w)) ||
                                (u_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*u_w));
                hm.gu_amx_low = (g_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*g_w)) ||
                                (u_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*u_w));
                hm.gu_amx_qsums = (g_amx && codebook_panels_amx::codebookPanelNeedsQuarterSumAMX(*g_w)) ||
                                  (u_amx && codebook_panels_amx::codebookPanelNeedsQuarterSumAMX(*u_w));
                gu_amx_total_blk += nt16 * static_cast<size_t>(hm.gu_k_blocks);
                any_gu_amx = true; any_gu_pre = true;
                any_gu_amx_sum |= hm.gu_amx_sum; any_gu_amx_low |= hm.gu_amx_low; any_gu_amx_qsums |= hm.gu_amx_qsums;
            }
            if (d_amx)
            {
                hm.dn_amx = true;
                hm.dn_amx_blk_off = dn_amx_total_blk;
                hm.dn_amx_sum = codebook_panels_amx::codebookPanelNeedsSumAMX(*d_w);
                hm.dn_amx_low = codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*d_w);
                hm.dn_amx_qsums = codebook_panels_amx::codebookPanelNeedsQuarterSumAMX(*d_w);
                dn_amx_total_blk += nt16 * static_cast<size_t>(hm.dn_k_blocks);
                any_dn_amx = true;
                any_dn_amx_sum |= hm.dn_amx_sum; any_dn_amx_low |= hm.dn_amx_low; any_dn_amx_qsums |= hm.dn_amx_qsums;
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512 && sr >= 3)
            {
                const size_t nt6 = static_cast<size_t>((sr + 5) / 6);
                if (!g_amx && g_w && codebook_panels::supportsCodebookPanelAVX512(*g_w) &&
                    sr >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*g_w))
                    hm.gu_512_spec.absorb(*g_w);
                if (!u_amx && u_w && codebook_panels::supportsCodebookPanelAVX512(*u_w) &&
                    sr >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*u_w))
                    hm.gu_512_spec.absorb(*u_w);
                if (hm.gu_512_spec.eligible)
                {
                    hm.gu_512_blk_off = gu_512_total_blk;
                    hm.gu_512_tile_off = gu_512_total_tiles;
                    gu_512_total_blk += nt6 * static_cast<size_t>(hm.gu_k_blocks);
                    gu_512_total_tiles += nt6;
                    any_gu_pre = true;
                    gu_512_all.eligible = true;
                    if (hm.gu_512_spec.ss_center != 0) gu_512_all.ss_center = 1;
                    if (hm.gu_512_spec.ds_center != 0) gu_512_all.ds_center = 1;
                    gu_512_all.need_ssa |= hm.gu_512_spec.need_ssa;
                    gu_512_all.need_sf |= hm.gu_512_spec.need_sf;
                    gu_512_all.need_f01 |= hm.gu_512_spec.need_f01;
                    gu_512_all.need_qf |= hm.gu_512_spec.need_qf;
                }
                if (!d_amx && d_w && codebook_panels::supportsCodebookPanelAVX512(*d_w) &&
                    sr >= codebook_panels::codebookPanelMinPrefillRowsAVX512(*d_w))
                {
                    hm.dn_512_spec.absorb(*d_w);
                    if (hm.dn_512_spec.eligible)
                    {
                        hm.dn_512_blk_off = dn_512_total_blk;
                        hm.dn_512_tile_off = dn_512_total_tiles;
                        dn_512_total_blk += nt6 * static_cast<size_t>(hm.dn_k_blocks);
                        dn_512_total_tiles += nt6;
                        dn_512_all.eligible = true;
                        if (hm.dn_512_spec.ss_center != 0) dn_512_all.ss_center = 1;
                        if (hm.dn_512_spec.ds_center != 0) dn_512_all.ds_center = 1;
                        dn_512_all.need_ssa |= hm.dn_512_spec.need_ssa;
                        dn_512_all.need_sf |= hm.dn_512_spec.need_sf;
                        dn_512_all.need_f01 |= hm.dn_512_spec.need_f01;
                        dn_512_all.need_qf |= hm.dn_512_spec.need_qf;
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 && sr >= 3)
            {
                const size_t nt4 = static_cast<size_t>((sr + 3) >> 2);
                if (g_w && codebook_panels_avx2::supportsCodebookPanelAVX2(*g_w) &&
                    sr >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*g_w))
                    hm.gu_avx2_spec.absorb(*g_w, sr);
                if (u_w && codebook_panels_avx2::supportsCodebookPanelAVX2(*u_w) &&
                    sr >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*u_w))
                    hm.gu_avx2_spec.absorb(*u_w, sr);
                if (hm.gu_avx2_spec.eligible)
                {
                    hm.gu_avx2_blk_off = gu_avx2_total_blk;
                    gu_avx2_total_blk += nt4 * static_cast<size_t>(hm.gu_k_blocks);
                    any_gu_pre = true;
                    gu_avx2_all.eligible = true;
                    gu_avx2_all.need_a_q8 |= hm.gu_avx2_spec.need_a_q8;
                    gu_avx2_all.need_a_i16 |= hm.gu_avx2_spec.need_a_i16;
                    if (hm.gu_avx2_spec.ss_center != 0) gu_avx2_all.ss_center = 1;
                    if (hm.gu_avx2_spec.ds_center != 0) gu_avx2_all.ds_center = 1;
                    gu_avx2_all.need_ssa |= hm.gu_avx2_spec.need_ssa;
                    gu_avx2_all.need_sf |= hm.gu_avx2_spec.need_sf;
                    gu_avx2_all.need_f01 |= hm.gu_avx2_spec.need_f01;
                    gu_avx2_all.need_qf |= hm.gu_avx2_spec.need_qf;
                }
                if (d_w && codebook_panels_avx2::supportsCodebookPanelAVX2(*d_w) &&
                    sr >= codebook_panels_avx2::codebookPanelMinRowsAVX2(*d_w))
                {
                    hm.dn_avx2_spec.absorb(*d_w, sr);
                    if (hm.dn_avx2_spec.eligible)
                    {
                        hm.dn_avx2_blk_off = dn_avx2_total_blk;
                        dn_avx2_total_blk += nt4 * static_cast<size_t>(hm.dn_k_blocks);
                        dn_avx2_all.eligible = true;
                        dn_avx2_all.need_a_q8 |= hm.dn_avx2_spec.need_a_q8;
                        dn_avx2_all.need_a_i16 |= hm.dn_avx2_spec.need_a_i16;
                        if (hm.dn_avx2_spec.ss_center != 0) dn_avx2_all.ss_center = 1;
                        if (hm.dn_avx2_spec.ds_center != 0) dn_avx2_all.ds_center = 1;
                        dn_avx2_all.need_ssa |= hm.dn_avx2_spec.need_ssa;
                        dn_avx2_all.need_sf |= hm.dn_avx2_spec.need_sf;
                        dn_avx2_all.need_f01 |= hm.dn_avx2_spec.need_f01;
                        dn_avx2_all.need_qf |= hm.dn_avx2_spec.need_qf;
                    }
                }
            }
#endif
            (void)g_w; (void)u_w; (void)d_w; (void)isa; (void)g_amx; (void)u_amx; (void)d_amx;
            metas.push_back(hm);
        }

        void finalizeAlloc(size_t num_hot_bands)
        {
            if (gu_views.size() < num_hot_bands) gu_views.resize(num_hot_bands);
            if (dn_views.size() < num_hot_bands) dn_views.resize(num_hot_bands);
#if LLAMINAR_COMPILED_WITH_AMX
            if (any_gu_amx) gu_amx_buf.ensure(gu_amx_total_blk, any_gu_amx_sum, any_gu_amx_low, any_gu_amx_qsums);
            if (any_dn_amx) dn_amx_buf.ensure(dn_amx_total_blk, any_dn_amx_sum, any_dn_amx_low, any_dn_amx_qsums);
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (gu_512_all.eligible && !gu_512_buf.ensure(gu_512_total_blk, gu_512_all, gu_512_total_tiles)) gu_512_all.eligible = false;
            if (dn_512_all.eligible && !dn_512_buf.ensure(dn_512_total_blk, dn_512_all, dn_512_total_tiles)) dn_512_all.eligible = false;
#endif
#if defined(__AVX2__)
            if (gu_avx2_all.eligible && !gu_avx2_buf.ensure(gu_avx2_total_blk, gu_avx2_all)) gu_avx2_all.eligible = false;
            if (dn_avx2_all.eligible && !dn_avx2_buf.ensure(dn_avx2_total_blk, dn_avx2_all)) dn_avx2_all.eligible = false;
#endif
        }

        void packGateUpBand(
            size_t hb,
            const Q8_1Block *const *rows_p,
            const int16_t *const *lows_p,
            const float *const *scales_p) noexcept
        {
            const auto &hm = metas[hb];
            auto &dst_v = gu_views[hb];
            dst_v = {};
#if LLAMINAR_COMPILED_WITH_AMX
            if (hm.gu_amx)
            {
                const size_t off = hm.gu_amx_blk_off;
                codebook_panels_amx::packAMXIndexedRows(
                    rows_p, lows_p, scales_p, hm.strip_rows, hm.gu_k_blocks,
                    gu_amx_buf.a_q8.data() + off * 512u,
                    gu_amx_buf.sa.data() + off * 16u,
                    hm.gu_amx_sum ? (gu_amx_buf.sf.data() + off * 16u) : nullptr,
                    hm.gu_amx_sum ? (gu_amx_buf.ssa.data() + off * 16u) : nullptr,
                    hm.gu_amx_low ? (gu_amx_buf.s0.data() + off * 16u) : nullptr,
                    hm.gu_amx_low ? (gu_amx_buf.s1.data() + off * 16u) : nullptr,
                    hm.gu_amx_qsums ? (gu_amx_buf.qsums.data() + off * 16u) : nullptr);
                dst_v.amx = gu_amx_buf.sliceView(
                    off, hm.strip_rows, hm.gu_k_blocks, hm.gu_amx_sum, hm.gu_amx_low, hm.gu_amx_qsums);
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (gu_512_all.eligible && hm.gu_512_spec.eligible)
            {
                gu_512_buf.packIndexedAt(
                    hm.gu_512_blk_off, rows_p, lows_p, scales_p, hm.strip_rows, hm.gu_k_blocks, hm.gu_512_spec, hm.gu_512_tile_off);
                dst_v.avx512 = gu_512_buf.sliceView(hm.gu_512_blk_off, hm.strip_rows, hm.gu_k_blocks, hm.gu_512_spec, 0, hm.gu_512_tile_off);
            }
#endif
#if defined(__AVX2__)
            if (gu_avx2_all.eligible && hm.gu_avx2_spec.eligible)
            {
                gu_avx2_buf.packIndexedAt(
                    hm.gu_avx2_blk_off, rows_p, lows_p, scales_p, hm.strip_rows, hm.gu_k_blocks, hm.gu_avx2_spec);
                dst_v.avx2 = gu_avx2_buf.sliceView(hm.gu_avx2_blk_off, hm.strip_rows, hm.gu_k_blocks, hm.gu_avx2_spec);
            }
#endif
            (void)rows_p; (void)lows_p; (void)scales_p;
        }

        void packDownBand(
            size_t hb,
            const Q8_1Block *swiglu_base,
            const int16_t *low_base,
            const float *scale_base,
            size_t row_stride) noexcept
        {
            const auto &hm = metas[hb];
            auto &dst_v = dn_views[hb];
            dst_v = {};
#if LLAMINAR_COMPILED_WITH_AMX
            if (hm.dn_amx)
            {
                const int nt = (hm.strip_rows + 15) >> 4;
                const size_t base_off = hm.dn_amx_blk_off;
                int8_t *const dst_a = dn_amx_buf.a_q8.data() + base_off * 512u;
                float *const dst_sa = dn_amx_buf.sa.data() + base_off * 16u;
                float *const dst_sf = hm.dn_amx_sum ? (dn_amx_buf.sf.data() + base_off * 16u) : nullptr;
                float *const dst_ssa = hm.dn_amx_sum ? (dn_amx_buf.ssa.data() + base_off * 16u) : nullptr;
                int32_t *const dst_s0 = hm.dn_amx_low ? (dn_amx_buf.s0.data() + base_off * 16u) : nullptr;
                int32_t *const dst_s1 = hm.dn_amx_low ? (dn_amx_buf.s1.data() + base_off * 16u) : nullptr;
                std::array<float, 4> *const dst_qs = hm.dn_amx_qsums ? (dn_amx_buf.qsums.data() + base_off * 16u) : nullptr;
                for (int t = 0; t < nt; ++t)
                {
                    const int r0 = t * 16;
                    const int tr = std::min(16, hm.strip_rows - r0);
                    const size_t src_off = static_cast<size_t>(r0) * row_stride;
                    const size_t db = static_cast<size_t>(t) * static_cast<size_t>(hm.dn_k_blocks);
                    codebook_panels_amx::packAMXContiguousTile(
                        swiglu_base + src_off,
                        low_base ? (low_base + src_off) : nullptr,
                        scale_base ? (scale_base + src_off) : nullptr,
                        tr, hm.dn_k_blocks, row_stride,
                        dst_a + db * 512u, dst_sa + db * 16u,
                        dst_sf ? (dst_sf + db * 16u) : nullptr,
                        dst_ssa ? (dst_ssa + db * 16u) : nullptr,
                        dst_s0 ? (dst_s0 + db * 16u) : nullptr,
                        dst_s1 ? (dst_s1 + db * 16u) : nullptr,
                        dst_qs ? (dst_qs + db * 16u) : nullptr);
                }
                dst_v.amx = dn_amx_buf.sliceView(
                    base_off, hm.strip_rows, hm.dn_k_blocks, hm.dn_amx_sum, hm.dn_amx_low, hm.dn_amx_qsums);
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (dn_512_all.eligible && hm.dn_512_spec.eligible)
            {
                const int nt = (hm.strip_rows + 5) / 6;
                for (int t = 0; t < nt; ++t)
                {
                    const int r0 = t * 6;
                    const int tr = std::min(6, hm.strip_rows - r0);
                    const size_t src_off = static_cast<size_t>(r0) * row_stride;
                    const size_t db = hm.dn_512_blk_off + static_cast<size_t>(t) * static_cast<size_t>(hm.dn_k_blocks);
                    dn_512_buf.packContiguousTileAt(
                        db, swiglu_base + src_off, low_base ? (low_base + src_off) : nullptr,
                        scale_base ? (scale_base + src_off) : nullptr, tr, hm.dn_k_blocks, row_stride, hm.dn_512_spec,
                        hm.dn_512_tile_off + static_cast<size_t>(t));
                }
                dst_v.avx512 = dn_512_buf.sliceView(hm.dn_512_blk_off, hm.strip_rows, hm.dn_k_blocks, hm.dn_512_spec, 0, hm.dn_512_tile_off);
            }
#endif
#if defined(__AVX2__)
            if (dn_avx2_all.eligible && hm.dn_avx2_spec.eligible)
            {
                const int nt = (hm.strip_rows + 3) >> 2;
                for (int t = 0; t < nt; ++t)
                {
                    const int r0 = t * 4;
                    const int tr = std::min(4, hm.strip_rows - r0);
                    const size_t src_off = static_cast<size_t>(r0) * row_stride;
                    const size_t db = hm.dn_avx2_blk_off + static_cast<size_t>(t) * static_cast<size_t>(hm.dn_k_blocks);
                    dn_avx2_buf.packContiguousTileAt(
                        db, swiglu_base + src_off, low_base ? (low_base + src_off) : nullptr,
                        scale_base ? (scale_base + src_off) : nullptr, tr, hm.dn_k_blocks, row_stride, hm.dn_avx2_spec);
                }
                dst_v.avx2 = dn_avx2_buf.sliceView(hm.dn_avx2_blk_off, hm.strip_rows, hm.dn_k_blocks, hm.dn_avx2_spec);
            }
#endif
            (void)swiglu_base; (void)low_base; (void)scale_base; (void)row_stride;
        }

        [[nodiscard]] GroupedPrepackViews gateUpViews(size_t hb) const noexcept
        {
            GroupedPrepackViews v{};
            const auto &hm = metas[hb];
            const auto &st = gu_views[hb];
#if LLAMINAR_COMPILED_WITH_AMX
            if (hm.gu_amx) v.amx = &st.amx;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (gu_512_all.eligible && hm.gu_512_spec.eligible) v.avx512 = &st.avx512;
#endif
#if defined(__AVX2__)
            if (gu_avx2_all.eligible && hm.gu_avx2_spec.eligible) v.avx2 = &st.avx2;
#endif
            (void)hm; (void)st;
            return v;
        }

        [[nodiscard]] GroupedPrepackViews downViews(size_t hb) const noexcept
        {
            GroupedPrepackViews v{};
            const auto &hm = metas[hb];
            const auto &st = dn_views[hb];
#if LLAMINAR_COMPILED_WITH_AMX
            if (hm.dn_amx) v.amx = &st.amx;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (dn_512_all.eligible && hm.dn_512_spec.eligible) v.avx512 = &st.avx512;
#endif
#if defined(__AVX2__)
            if (dn_avx2_all.eligible && hm.dn_avx2_spec.eligible) v.avx2 = &st.avx2;
#endif
            (void)hm; (void)st;
            return v;
        }
    };
} // namespace llaminar2::cpu::native_quantised::grouped_moe_prepack
