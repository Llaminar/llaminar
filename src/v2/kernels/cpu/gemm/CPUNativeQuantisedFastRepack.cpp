/**
 * @file CPUNativeQuantisedFastRepack.cpp
 * @brief Direct raw-GGUF-to-interleaved fast repack for all 23 native quantised codebooks.
 */

#include "CPUNativeQuantisedFastRepack.h"

#include "tensors/BlockStructures.h"
#include "tensors/FP16Utils.h"
#include "tensors/MXFP4Format.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/NativeQuantisedQ6Scale.h"
#include "utils/CPUFeatures.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::native_quantised
{
    namespace
    {
        [[nodiscard]] inline size_t repackL1dBytes() noexcept
        {
            static const size_t l1d = []() noexcept -> size_t {
                const auto &obs = cpu_cache_observation();
                const size_t raw = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                         : static_cast<size_t>(cpu_l1_cache_size());
                return std::max<size_t>(16u * 1024u, raw > 0u ? raw : size_t{32u * 1024u});
            }();
            return l1d;
        }

        [[nodiscard]] inline bool shouldUseRepackNTStore(size_t total_dst_bytes) noexcept
        {
#if defined(__AVX512F__) || defined(__AVX2__)
            // Only bypass cache for large expert/projection matrices (>= 256 KiB) where RFOs
            // would thrash active OpenMP dense weights in L2/L3 during concurrent streaming.
            return total_dst_bytes >= (256u * 1024u);
#else
            (void)total_dst_bytes;
            return false;
#endif
        }

        inline void streamCopyAligned(uint8_t *dst, const uint8_t *src, size_t nbytes, bool use_nt) noexcept
        {
#if defined(__AVX512F__)
            if (use_nt && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u) && ((nbytes & 63u) == 0u))
            {
                for (size_t off = 0; off < nbytes; off += 64u)
                {
                    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void *>(src + off));
                    _mm512_stream_si512(reinterpret_cast<__m512i *>(dst + off), v);
                }
                return;
            }
#endif
#if defined(__AVX2__)
            if (use_nt && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u) && ((nbytes & 31u) == 0u))
            {
                for (size_t off = 0; off < nbytes; off += 32u)
                {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + off));
                    _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + off), v);
                }
                return;
            }
#endif
            (void)use_nt;
            std::memcpy(dst, src, nbytes);
        }

        inline void repackStoreFence(bool use_nt) noexcept
        {
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
            if (use_nt)
                _mm_sfence();
#else
            (void)use_nt;
#endif
        }

        template <typename Fn>
        inline void forEachChunk(int chunks, bool allow_omp, Fn &&fn)
        {
            if (allow_omp && chunks > 1)
            {
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                for (int chunk = 0; chunk < chunks; ++chunk)
                {
                    fn(chunk);
                }
            }
            else
            {
                for (int chunk = 0; chunk < chunks; ++chunk)
                {
                    fn(chunk);
                }
            }
        }

        inline void getScaleMinK4Fast(int j, const uint8_t *q, uint8_t &sc, uint8_t &m) noexcept
        {
            if (j < 4)
            {
                sc = static_cast<uint8_t>(q[j] & 63u);
                m = static_cast<uint8_t>(q[j + 4] & 63u);
            }
            else
            {
                sc = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
                m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
            }
        }

        /** @brief Load IEEE-754 binary16 word verbatim (fp32_to_fp16(fp16_to_fp32(h)) == h for all 65,536 values). */
        inline uint16_t canonicalizeFp16(const uint8_t *src) noexcept
        {
            uint16_t raw = 0;
            std::memcpy(&raw, src, 2u);
            return raw;
        }

        /** @brief Write one column's 4-bit nibble into a 32-byte nibble plane without assuming zeroed input. */
        inline void writeNibbleCol(uint8_t *plane, int col, uint8_t nib) noexcept
        {
            const size_t idx = static_cast<size_t>(col >> 1);
            if ((col & 1) == 0)
                plane[idx] = static_cast<uint8_t>(nib & 0x0Fu);
            else
                plane[idx] = static_cast<uint8_t>(plane[idx] | ((nib & 0x0Fu) << 4));
        }

        /** @brief Write one column's 2-bit crumb into a 16-byte crumb plane without assuming zeroed input. */
        inline void writeCrumbCol(uint8_t *plane, int col, uint8_t crumb) noexcept
        {
            const size_t idx = static_cast<size_t>(col >> 2);
            const int lane = col & 3;
            if (lane == 0)
                plane[idx] = static_cast<uint8_t>(crumb & 3u);
            else
                plane[idx] = static_cast<uint8_t>(plane[idx] | ((crumb & 3u) << (lane * 2)));
        }

        /** @brief Pack 16 2-bit elements from 16 consecutive Q2_K/Q3_K qs bytes into one 32-bit VNNI word. */
        inline uint32_t packSixteenTwoBitWord(const uint8_t *qs16, int shift) noexcept
        {
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            std::memcpy(&q0, qs16, 4u);
            std::memcpy(&q1, qs16 + 4u, 4u);
            std::memcpy(&q2, qs16 + 8u, 4u);
            std::memcpy(&q3, qs16 + 12u, 4u);
            return ((q0 >> shift) & 0x03030303u) |
                   (((q1 >> shift) & 0x03030303u) << 2) |
                   (((q2 >> shift) & 0x03030303u) << 4) |
                   (((q3 >> shift) & 0x03030303u) << 6);
        }

        /** @brief Gather bit `bit_idx` from 4 consecutive bytes stored in little-endian word `w` into low nibble. */
        inline uint32_t gatherBitNibble(uint32_t w, int bit_idx) noexcept
        {
            return ((((w >> bit_idx) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu;
        }

        /** @brief Pack 4 paired fifth-bit bytes for Q5_0 / Q5_1 from 4-byte qh[4] into one uint32_t. */
        inline uint32_t packQ5SingleScaleFifthBits(const uint8_t *qh) noexcept
        {
            const uint32_t f0 = static_cast<uint32_t>((qh[0] & 0x0Fu) | ((qh[2] & 0x0Fu) << 4));
            const uint32_t f1 = static_cast<uint32_t>((qh[0] >> 4) | (qh[2] & 0xF0u));
            const uint32_t f2 = static_cast<uint32_t>((qh[1] & 0x0Fu) | ((qh[3] & 0x0Fu) << 4));
            const uint32_t f3 = static_cast<uint32_t>((qh[1] >> 4) | (qh[3] & 0xF0u));
            return f0 | (f1 << 8) | (f2 << 16) | (f3 << 24);
        }

        /** @brief Repack simple 32-element symmetric nibble blocks (Q4_0, IQ4_NL): 18B = fp16 d + 16B qs. */
        void repackSymmetricNibble18B(
            int n, int k, int chunks, size_t row_chunk_stride,
            const uint8_t *src_bytes, uint8_t *dst_root, bool allow_omp)
        {
            const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
            const size_t src_row_stride = blocks_per_row * 18u;

            forEachChunk(chunks, allow_omp, [&](int chunk) {
                const int row0 = chunk * 64;
                const int chunk_rows = std::min(64, n - row0);
                uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                if (chunk_rows < 64)
                    std::memset(chunk_dst, 0, row_chunk_stride);

                for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += 8u)
                {
                    const size_t kb_end = std::min(blocks_per_row, kb0 + 8u);
                    for (int col = 0; col < chunk_rows; ++col)
                    {
                        const uint8_t *row_ptr =
                            src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * 18u;
                        const size_t col4 = static_cast<size_t>(col) * 4u;
                        const size_t col2 = static_cast<size_t>(col) * 2u;
                        for (size_t kb = kb0; kb < kb_end; ++kb, row_ptr += 18u)
                        {
                            const uint16_t scale = canonicalizeFp16(row_ptr);
                            const uint8_t *qs = row_ptr + 2u;
                            uint8_t *target = chunk_dst + kb * 1152u;
                            std::memcpy(target + col4, qs, 4u);
                            std::memcpy(target + 256u + col4, qs + 4u, 4u);
                            std::memcpy(target + 512u + col4, qs + 8u, 4u);
                            std::memcpy(target + 768u + col4, qs + 12u, 4u);
                            std::memcpy(target + 1024u + col2, &scale, 2u);
                        }
                    }
                }
            });
        }

        /** @brief Repack simple 32-element signed INT8 blocks (Q8_0: 34B qs@2, Q8_1: 36B qs@4). */
        template <size_t BlockBytes, size_t QsOffset>
        void repackPerBlockQ8(
            int n, int k, int chunks, size_t row_chunk_stride,
            const uint8_t *src_bytes, uint8_t *dst_root, bool allow_omp)
        {
            const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
            const size_t src_row_stride = blocks_per_row * BlockBytes;
            const size_t tile_blocks = std::clamp<size_t>(
                (repackL1dBytes() / 4u) / 2176u, size_t{2u}, size_t{4u});
            const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

            forEachChunk(chunks, allow_omp, [&](int chunk) {
                const int row0 = chunk * 64;
                const int chunk_rows = std::min(64, n - row0);
                uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                alignas(64) uint8_t tile_buf[4u * 2176u];

                for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += tile_blocks)
                {
                    const size_t kb_end = std::min(blocks_per_row, kb0 + tile_blocks);
                    const size_t tb_cnt = kb_end - kb0;
                    if (chunk_rows < 64)
                        std::memset(tile_buf, 0, tb_cnt * 2176u);

                    for (int col = 0; col < chunk_rows; ++col)
                    {
                        const uint8_t *row_ptr =
                            src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * BlockBytes;
                        const size_t col4 = static_cast<size_t>(col) * 4u;
                        const size_t col2 = static_cast<size_t>(col) * 2u;
                        for (size_t t = 0; t < tb_cnt; ++t, row_ptr += BlockBytes)
                        {
                            const uint16_t scale = canonicalizeFp16(row_ptr);
                            const uint8_t *qs = row_ptr + QsOffset;
                            uint8_t *target = tile_buf + t * 2176u;
                            for (int g = 0; g < 8; ++g)
                                std::memcpy(target + static_cast<size_t>(g) * 256u + col4,
                                            qs + static_cast<size_t>(g) * 4u, 4u);
                            std::memcpy(target + 2048u + col2, &scale, 2u);
                        }
                    }

                    for (size_t t = 0; t < tb_cnt; ++t)
                    {
                        uint8_t *dst_blk = chunk_dst + (kb0 + t) * 2176u;
                        const uint8_t *src_blk = tile_buf + t * 2176u;
                        streamCopyAligned(dst_blk, src_blk, 2048u, use_nt);
                        std::memcpy(dst_blk + 2048u, src_blk + 2048u, 128u);
                    }
                }
                repackStoreFence(use_nt);
            });
        }
    } // namespace

    bool tryFastRepackInPlaceFromRawNative(
        TensorType original_type,
        int n,
        int k,
        std::span<const std::byte> raw_native_bytes,
        const CPUNativeQuantisedPackedWeights &packed,
        std::span<std::uint8_t> dst_root_span,
        bool allow_omp)
    {
        if constexpr (std::endian::native != std::endian::little)
        {
            (void)original_type; (void)n; (void)k; (void)raw_native_bytes;
            (void)packed; (void)dst_root_span; (void)allow_omp;
            return false;
        }

        if (n <= 0 || k <= 0 || (k % 32) != 0 ||
            packed.N_padded != ((n + 63) / 64) * 64 ||
            packed.blocks_per_row != k / 32 ||
            dst_root_span.size() != packed.preparedBytes())
        {
            return false;
        }

        const auto geom = packed.geometry();
        const size_t row_chunk_stride = geom.rowBytes();
        const size_t block_stride = geom.block_stride;
        const size_t header_bytes = geom.header_bytes;
        const int chunks = packed.N_padded / 64;
        const auto *src_bytes = reinterpret_cast<const uint8_t *>(raw_native_bytes.data());
        uint8_t *dst_root = dst_root_span.data();

        switch (original_type)
        {
        // =====================================================================
        // Group A: Per-block NibbleLUT (Q4_0, IQ4_NL, Q4_1, MXFP4, Q2_0)
        // =====================================================================
        case TensorType::Q4_0:
            if (packed.codebook_id == 0 &&
                packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT &&
                !packed.is_asymmetric && !packed.is_superblock &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16 &&
                block_stride == 1152u && header_bytes == 0u)
            {
                static_assert(sizeof(Q4_0Block) == 18 && offsetof(Q4_0Block, d) == 0 && offsetof(Q4_0Block, qs) == 2);
                repackSymmetricNibble18B(n, k, chunks, row_chunk_stride, src_bytes, dst_root, allow_omp);
                return true;
            }
            return false;

        case TensorType::IQ4_NL:
            if (packed.codebook_id == 4 &&
                packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT &&
                !packed.is_asymmetric && !packed.is_superblock &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16 &&
                block_stride == 1152u && header_bytes == 0u)
            {
                static_assert(sizeof(IQ4_NLBlock) == 18 && offsetof(IQ4_NLBlock, d) == 0 && offsetof(IQ4_NLBlock, qs) == 2);
                repackSymmetricNibble18B(n, k, chunks, row_chunk_stride, src_bytes, dst_root, allow_omp);
                return true;
            }
            return false;

        case TensorType::Q4_1:
            if (packed.codebook_id == 5 &&
                packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT &&
                packed.is_asymmetric && !packed.is_superblock &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16 &&
                block_stride == 1280u && header_bytes == 0u)
            {
                static_assert(sizeof(Q4_1Block) == 20 && offsetof(Q4_1Block, d) == 0 &&
                              offsetof(Q4_1Block, m) == 2 && offsetof(Q4_1Block, qs) == 4);
                const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
                const size_t src_row_stride = blocks_per_row * sizeof(Q4_1Block);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += 8u)
                    {
                        const size_t kb_end = std::min(blocks_per_row, kb0 + 8u);
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *row_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * sizeof(Q4_1Block);
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            for (size_t kb = kb0; kb < kb_end; ++kb, row_ptr += sizeof(Q4_1Block))
                            {
                                const uint16_t scale = canonicalizeFp16(row_ptr);
                                const uint16_t minimum = canonicalizeFp16(row_ptr + 2u);
                                const uint8_t *qs = row_ptr + 4u;
                                uint8_t *target = chunk_dst + kb * 1280u;
                                std::memcpy(target + col4, qs, 4u);
                                std::memcpy(target + 256u + col4, qs + 4u, 4u);
                                std::memcpy(target + 512u + col4, qs + 8u, 4u);
                                std::memcpy(target + 768u + col4, qs + 12u, 4u);
                                std::memcpy(target + 1024u + col2, &scale, 2u);
                                std::memcpy(target + 1152u + col2, &minimum, 2u);
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        case TensorType::MXFP4:
            if (packed.codebook_id == kNativeQuantisedMXFP4Codebook &&
                packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT &&
                !packed.is_asymmetric && !packed.is_superblock &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
                block_stride == 1088u && header_bytes == 0u)
            {
                static_assert(sizeof(MXFP4Block) == 17 && offsetof(MXFP4Block, e) == 0 && offsetof(MXFP4Block, qs) == 1);
                const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
                const size_t src_row_stride = blocks_per_row * sizeof(MXFP4Block);
                const size_t tile_blocks = std::clamp<size_t>(
                    (repackL1dBytes() / 4u) / 1088u, size_t{4u}, size_t{8u});
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);
                std::atomic<int> bad_exponent{-1};

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    if (bad_exponent.load(std::memory_order_relaxed) >= 0)
                        return;
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t tile_buf[8u * 1088u];

                    auto recordBad = [&](uint8_t e) {
                        int expected = -1;
                        bad_exponent.compare_exchange_strong(expected, static_cast<int>(e),
                                                             std::memory_order_relaxed);
                    };

                    for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += tile_blocks)
                    {
                        if (bad_exponent.load(std::memory_order_relaxed) >= 0)
                            return;
                        const size_t kb_end = std::min(blocks_per_row, kb0 + tile_blocks);
                        const size_t tb_cnt = kb_end - kb0;
                        if (chunk_rows < 64)
                            std::memset(tile_buf, 0, tb_cnt * 1088u);

                        int col = 0;
#if defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)
                        for (; col + 4 <= chunk_rows; col += 4)
                        {
                            const uint8_t *p0 = src_bytes + static_cast<size_t>(row0 + col + 0) * src_row_stride + kb0 * 17u;
                            const uint8_t *p1 = src_bytes + static_cast<size_t>(row0 + col + 1) * src_row_stride + kb0 * 17u;
                            const uint8_t *p2 = src_bytes + static_cast<size_t>(row0 + col + 2) * src_row_stride + kb0 * 17u;
                            const uint8_t *p3 = src_bytes + static_cast<size_t>(row0 + col + 3) * src_row_stride + kb0 * 17u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            for (size_t t = 0; t < tb_cnt; ++t, p0 += 17u, p1 += 17u, p2 += 17u, p3 += 17u)
                            {
                                uint8_t e0 = p0[0], e1 = p1[0], e2 = p2[0], e3 = p3[0];
                                if (__builtin_expect(
                                        static_cast<unsigned>(static_cast<uint8_t>(e0 - 2u)) > 250u ||
                                        static_cast<unsigned>(static_cast<uint8_t>(e1 - 2u)) > 250u ||
                                        static_cast<unsigned>(static_cast<uint8_t>(e2 - 2u)) > 250u ||
                                        static_cast<unsigned>(static_cast<uint8_t>(e3 - 2u)) > 250u,
                                        0))
                                {
                                    if (!mxfp4::blockFitsNativeE8M0(e0, p0 + 1u)) { recordBad(e0); return; }
                                    if (!mxfp4::blockFitsNativeE8M0(e1, p1 + 1u)) { recordBad(e1); return; }
                                    if (!mxfp4::blockFitsNativeE8M0(e2, p2 + 1u)) { recordBad(e2); return; }
                                    if (!mxfp4::blockFitsNativeE8M0(e3, p3 + 1u)) { recordBad(e3); return; }
                                    e0 = mxfp4::preparedNativeE8M0Byte(e0);
                                    e1 = mxfp4::preparedNativeE8M0Byte(e1);
                                    e2 = mxfp4::preparedNativeE8M0Byte(e2);
                                    e3 = mxfp4::preparedNativeE8M0Byte(e3);
                                }
                                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 1u));
                                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 1u));
                                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + 1u));
                                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + 1u));
                                const __m128i t0 = _mm_unpacklo_epi32(v0, v1);
                                const __m128i t1 = _mm_unpacklo_epi32(v2, v3);
                                const __m128i t2 = _mm_unpackhi_epi32(v0, v1);
                                const __m128i t3 = _mm_unpackhi_epi32(v2, v3);
                                uint8_t *target = tile_buf + t * 1088u;
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(target + 0u + col4), _mm_unpacklo_epi64(t0, t1));
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(target + 256u + col4), _mm_unpackhi_epi64(t0, t1));
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(target + 512u + col4), _mm_unpacklo_epi64(t2, t3));
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(target + 768u + col4), _mm_unpackhi_epi64(t2, t3));
                                const uint32_t e_pack =
                                    static_cast<uint32_t>(e0) |
                                    (static_cast<uint32_t>(e1) << 8) |
                                    (static_cast<uint32_t>(e2) << 16) |
                                    (static_cast<uint32_t>(e3) << 24);
                                std::memcpy(target + 1024u + static_cast<size_t>(col), &e_pack, 4u);
                            }
                        }
#endif
                        for (; col < chunk_rows; ++col)
                        {
                            const uint8_t *row_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * 17u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            for (size_t t = 0; t < tb_cnt; ++t, row_ptr += 17u)
                            {
                                const uint8_t e = row_ptr[0];
                                const uint8_t *qs = row_ptr + 1u;
                                if (!mxfp4::blockFitsNativeE8M0(e, qs))
                                {
                                    recordBad(e);
                                    return;
                                }
                                uint8_t *target = tile_buf + t * 1088u;
                                std::memcpy(target + col4, qs, 4u);
                                std::memcpy(target + 256u + col4, qs + 4u, 4u);
                                std::memcpy(target + 512u + col4, qs + 8u, 4u);
                                std::memcpy(target + 768u + col4, qs + 12u, 4u);
                                target[1024u + static_cast<size_t>(col)] = mxfp4::preparedNativeE8M0Byte(e);
                            }
                        }

                        // 1088 = 17 * 64: exact 64B-aligned streaming flush (zero RFO write-allocate!)
                        for (size_t t = 0; t < tb_cnt; ++t)
                        {
                            uint8_t *dst_blk = chunk_dst + (kb0 + t) * 1088u;
                            const uint8_t *src_blk = tile_buf + t * 1088u;
                            streamCopyAligned(dst_blk, src_blk, 1088u, use_nt);
                        }
                    }
                    repackStoreFence(use_nt);
                });
                const int failed_e = bad_exponent.load(std::memory_order_relaxed);
                if (failed_e >= 0)
                {
                    throw std::runtime_error("MXFP4Tensor::packVnniBlock: block exponent " +
                                             std::to_string(failed_e) +
                                             " is outside the native E8M0 range [2, 252]");
                }
                return true;
            }
            return false;

        case TensorType::Q2_0:
            if (packed.codebook_id == kNativeQuantisedQ2_0Codebook &&
                packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT &&
                !packed.is_asymmetric && !packed.is_superblock &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16 &&
                block_stride == 640u && header_bytes == 0u && (k % 64) == 0)
            {
                static_assert(sizeof(Q2_0Block) == 18 && offsetof(Q2_0Block, d) == 0 && offsetof(Q2_0Block, qs) == 2);
                const size_t raw_blocks_per_row = static_cast<size_t>(k) / 64u;
                const size_t src_row_stride = raw_blocks_per_row * sizeof(Q2_0Block);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t rb0 = 0; rb0 < raw_blocks_per_row; rb0 += 4u)
                    {
                        const size_t rb_end = std::min(raw_blocks_per_row, rb0 + 4u);
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *row_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + rb0 * sizeof(Q2_0Block);
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            for (size_t rb = rb0; rb < rb_end; ++rb, row_ptr += sizeof(Q2_0Block))
                            {
                                const uint16_t scale = canonicalizeFp16(row_ptr);
                                const uint8_t *qs = row_ptr + 2u;
                                uint8_t *target0 = chunk_dst + (rb * 2u) * 640u;
                                uint8_t *target1 = target0 + 640u;
                                std::memcpy(target0 + col4, qs, 4u);
                                std::memcpy(target0 + 256u + col4, qs + 4u, 4u);
                                std::memcpy(target0 + 512u + col2, &scale, 2u);
                                std::memcpy(target1 + col4, qs + 8u, 4u);
                                std::memcpy(target1 + 256u + col4, qs + 12u, 4u);
                                std::memcpy(target1 + 512u + col2, &scale, 2u);
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        // =====================================================================
        // Group B: Per-block Q5NativeSingleScale (Q5_0, Q5_1)
        // =====================================================================
        case TensorType::Q5_0:
            if (packed.codebook_id == 6 &&
                packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale &&
                !packed.is_asymmetric && !packed.is_superblock &&
                block_stride == 1408u && header_bytes == 0u)
            {
                static_assert(sizeof(Q5_0Block) == 22 && offsetof(Q5_0Block, d) == 0 &&
                              offsetof(Q5_0Block, qh) == 2 && offsetof(Q5_0Block, qs) == 6);
                const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
                const size_t src_row_stride = blocks_per_row * sizeof(Q5_0Block);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += 8u)
                    {
                        const size_t kb_end = std::min(blocks_per_row, kb0 + 8u);
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *row_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * sizeof(Q5_0Block);
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            for (size_t kb = kb0; kb < kb_end; ++kb, row_ptr += sizeof(Q5_0Block))
                            {
                                const uint16_t scale = canonicalizeFp16(row_ptr);
                                const uint32_t fifth = packQ5SingleScaleFifthBits(row_ptr + 2u);
                                const uint8_t *qs = row_ptr + 6u;
                                uint8_t *target = chunk_dst + kb * 1408u;
                                std::memcpy(target + col4, qs, 4u);
                                std::memcpy(target + 256u + col4, qs + 4u, 4u);
                                std::memcpy(target + 512u + col4, qs + 8u, 4u);
                                std::memcpy(target + 768u + col4, qs + 12u, 4u);
                                std::memcpy(target + 1024u + col4, &fifth, 4u);
                                std::memcpy(target + 1280u + col2, &scale, 2u);
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        case TensorType::Q5_1:
            if (packed.codebook_id == 7 &&
                packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale &&
                packed.is_asymmetric && !packed.is_superblock &&
                block_stride == 1536u && header_bytes == 0u)
            {
                static_assert(sizeof(Q5_1Block) == 24 && offsetof(Q5_1Block, d) == 0 &&
                              offsetof(Q5_1Block, m) == 2 && offsetof(Q5_1Block, qh) == 4 &&
                              offsetof(Q5_1Block, qs) == 8);
                const size_t blocks_per_row = static_cast<size_t>(k) / 32u;
                const size_t src_row_stride = blocks_per_row * sizeof(Q5_1Block);
                const size_t tile_blocks = std::clamp<size_t>(
                    (repackL1dBytes() / 4u) / 1536u, size_t{2u}, size_t{8u});
                const bool use_nt = shouldUseRepackNTStore(dst_root_span.size());

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t tile_buf[8u * 1536u];

                    for (size_t kb0 = 0; kb0 < blocks_per_row; kb0 += tile_blocks)
                    {
                        const size_t kb_end = std::min(blocks_per_row, kb0 + tile_blocks);
                        const size_t tb_cnt = kb_end - kb0;
                        if (chunk_rows < 64)
                            std::memset(tile_buf, 0, tb_cnt * 1536u);

                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *row_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + kb0 * sizeof(Q5_1Block);
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
                            if (col + 2 < chunk_rows)
                            {
                                _mm_prefetch(
                                    reinterpret_cast<const char *>(
                                        src_bytes + static_cast<size_t>(row0 + col + 2) * src_row_stride +
                                        kb0 * sizeof(Q5_1Block)),
                                    _MM_HINT_T0);
                            }
#endif
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            for (size_t t = 0; t < tb_cnt; ++t, row_ptr += sizeof(Q5_1Block))
                            {
                                const uint16_t scale = canonicalizeFp16(row_ptr);
                                const uint16_t minimum = canonicalizeFp16(row_ptr + 2u);
                                const uint32_t fifth = packQ5SingleScaleFifthBits(row_ptr + 4u);
                                const uint8_t *qs = row_ptr + 8u;
                                uint8_t *target = tile_buf + t * 1536u;
                                std::memcpy(target + col4, qs, 4u);
                                std::memcpy(target + 256u + col4, qs + 4u, 4u);
                                std::memcpy(target + 512u + col4, qs + 8u, 4u);
                                std::memcpy(target + 768u + col4, qs + 12u, 4u);
                                std::memcpy(target + 1024u + col4, &fifth, 4u);
                                std::memcpy(target + 1280u + col2, &scale, 2u);
                                std::memcpy(target + 1408u + col2, &minimum, 2u);
                            }
                        }

                        for (size_t t = 0; t < tb_cnt; ++t)
                        {
                            uint8_t *dst_blk = chunk_dst + (kb0 + t) * 1536u;
                            const uint8_t *src_blk = tile_buf + t * 1536u;
                            streamCopyAligned(dst_blk, src_blk, 1280u, use_nt);
                            std::memcpy(dst_blk + 1280u, src_blk + 1280u, 256u);
                        }
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        // =====================================================================
        // Group C: SignedInt8SingleScale (Q8_0, Q8_1, Q8_K)
        // =====================================================================
        case TensorType::Q8_0:
            if (packed.codebook_id == kNativeQuantisedQ8ExecutionCodebook &&
                packed.usesSignedInt8SingleScale() &&
                !packed.is_asymmetric && !packed.is_superblock &&
                block_stride == 2176u && header_bytes == 0u)
            {
                static_assert(sizeof(Q8_0Block) == 34 && offsetof(Q8_0Block, d) == 0 && offsetof(Q8_0Block, qs) == 2);
                repackPerBlockQ8<sizeof(Q8_0Block), offsetof(Q8_0Block, qs)>(
                    n, k, chunks, row_chunk_stride, src_bytes, dst_root, allow_omp);
                return true;
            }
            return false;

        case TensorType::Q8_1:
            if (packed.codebook_id == kNativeQuantisedQ8_1SourceCodebook &&
                packed.usesSignedInt8SingleScale() &&
                !packed.is_asymmetric && !packed.is_superblock &&
                block_stride == 2176u && header_bytes == 0u)
            {
                static_assert(sizeof(Q8_1Block) == 36 && offsetof(Q8_1Block, d) == 0 && offsetof(Q8_1Block, qs) == 4);
                repackPerBlockQ8<sizeof(Q8_1Block), offsetof(Q8_1Block, qs)>(
                    n, k, chunks, row_chunk_stride, src_bytes, dst_root, allow_omp);
                return true;
            }
            return false;

        case TensorType::Q8_K:
            if (packed.codebook_id == kNativeQuantisedQ8_KSourceCodebook &&
                packed.usesSignedInt8SingleScale() &&
                !packed.is_asymmetric && packed.is_superblock &&
                block_stride == 2176u && header_bytes == 0u && (k % 256) == 0)
            {
                static_assert(sizeof(Q8_KBlock) == 292 && offsetof(Q8_KBlock, d) == 0 && offsetof(Q8_KBlock, qs) == 4);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q8_KBlock);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        uint8_t *sb_dst = chunk_dst + sb * (8u * 2176u);
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q8_KBlock);
                            float d_f32 = 0.0f;
                            std::memcpy(&d_f32, blk_ptr, 4u);
                            const uint16_t scale = fp32_to_fp16(d_f32);
                            const uint8_t *qs_ptr = blk_ptr + 4u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *qs_b = qs_ptr + static_cast<size_t>(b) * 32u;
                                uint8_t *target = sb_dst + static_cast<size_t>(b) * 2176u;
                                for (int g = 0; g < 8; ++g)
                                    std::memcpy(target + static_cast<size_t>(g) * 256u + col4, qs_b + static_cast<size_t>(g) * 4u, 4u);
                                std::memcpy(target + 2048u + col2, &scale, 2u);
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        // =====================================================================
        // Group D: Superblock-coded Q4_K, Q6_K, IQ4_XS
        // =====================================================================
        case TensorType::Q4_K:
            if (packed.codebook_id == 5 &&
                packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.superblock_phase == 0 &&
                block_stride == 1120u && header_bytes == 256u && (k % 256) == 0)
            {
                static_assert(sizeof(Q4_KBlock) == 144 && offsetof(Q4_KBlock, d) == 0 &&
                              offsetof(Q4_KBlock, dmin) == 2 && offsetof(Q4_KBlock, scales) == 4 &&
                              offsetof(Q4_KBlock, qs) == 16);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q4_KBlock);
                constexpr size_t sb_dst_stride = 8u * 1120u + 256u;
                const bool use_nt = shouldUseRepackNTStore(dst_root_span.size());

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        uint8_t *sb_dst = chunk_dst + sb * sb_dst_stride;
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_buf = sb_buf + 8u * 1120u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q4_KBlock);
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
                            if (col + 2 < chunk_rows)
                            {
                                const char *pf = reinterpret_cast<const char *>(
                                    src_bytes + static_cast<size_t>(row0 + col + 2) * src_row_stride +
                                    sb * sizeof(Q4_KBlock));
                                _mm_prefetch(pf, _MM_HINT_T0);
                                _mm_prefetch(pf + 64, _MM_HINT_T0);
                                _mm_prefetch(pf + 128, _MM_HINT_T0);
                            }
#endif
                            std::memcpy(hdr_buf + static_cast<size_t>(col) * 4u, blk_ptr, 4u);
                            const uint8_t *scales_ptr = blk_ptr + 4u;
                            const uint8_t *qs_ptr = blk_ptr + 16u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

#if defined(__SSE2__)
                            const __m128i mask0f = _mm_set1_epi8(0x0F);
                            const __m128i maskf0 = _mm_set1_epi8(static_cast<char>(0xF0));
                            for (int pair = 0; pair < 4; ++pair)
                            {
                                const uint8_t *src32 = qs_ptr + static_cast<size_t>(pair) * 32u;
                                const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src32));
                                const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src32 + 16u));
                                const __m128i rep0 = _mm_or_si128(
                                    _mm_and_si128(lo16, mask0f),
                                    _mm_slli_epi16(_mm_and_si128(hi16, mask0f), 4));
                                const __m128i rep1 = _mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16(lo16, 4), mask0f),
                                    _mm_and_si128(hi16, maskf0));
                                alignas(16) uint32_t w0[4], w1[4];
                                _mm_store_si128(reinterpret_cast<__m128i *>(w0), rep0);
                                _mm_store_si128(reinterpret_cast<__m128i *>(w1), rep1);
                                uint8_t *t0 = sb_buf + static_cast<size_t>(pair * 2) * 1120u;
                                uint8_t *t1 = t0 + 1120u;
                                std::memcpy(t0 + col4, &w0[0], 4u);
                                std::memcpy(t0 + 256u + col4, &w0[1], 4u);
                                std::memcpy(t0 + 512u + col4, &w0[2], 4u);
                                std::memcpy(t0 + 768u + col4, &w0[3], 4u);
                                std::memcpy(t1 + col4, &w1[0], 4u);
                                std::memcpy(t1 + 256u + col4, &w1[1], 4u);
                                std::memcpy(t1 + 512u + col4, &w1[2], 4u);
                                std::memcpy(t1 + 768u + col4, &w1[3], 4u);
                            }
#else
                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *src32 = qs_ptr + static_cast<size_t>(b >> 1) * 32u;
                                uint8_t repacked[16];
                                if ((b & 1) != 0)
                                {
                                    for (int i = 0; i < 16; ++i)
                                        repacked[i] = static_cast<uint8_t>((src32[i] >> 4) | (src32[i + 16] & 0xF0u));
                                }
                                else
                                {
                                    for (int i = 0; i < 16; ++i)
                                        repacked[i] = static_cast<uint8_t>((src32[i] & 0x0Fu) | ((src32[i + 16] & 0x0Fu) << 4));
                                }
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 1120u;
                                std::memcpy(target + col4, repacked, 4u);
                                std::memcpy(target + 256u + col4, repacked + 4u, 4u);
                                std::memcpy(target + 512u + col4, repacked + 8u, 4u);
                                std::memcpy(target + 768u + col4, repacked + 12u, 4u);
                            }
#endif
                            for (int b = 0; b < 8; ++b)
                            {
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 1120u;
                                uint8_t sc = 0, m_val = 0;
                                getScaleMinK4Fast(b, scales_ptr, sc, m_val);
                                const uint32_t code = static_cast<uint32_t>(sc) | (static_cast<uint32_t>(m_val) << 6);
                                target[1024u + static_cast<size_t>(col)] = static_cast<uint8_t>(code & 0xFFu);
                                writeNibbleCol(target + 1088u, col, static_cast<uint8_t>(code >> 8));
                            }
                        }

                        for (int b = 0; b < 8; ++b)
                        {
                            uint8_t *dst_blk = sb_dst + static_cast<size_t>(b) * 1120u;
                            const uint8_t *src_blk = sb_buf + static_cast<size_t>(b) * 1120u;
                            streamCopyAligned(dst_blk, src_blk, 1024u, use_nt);
                            std::memcpy(dst_blk + 1024u, src_blk + 1024u, 96u);
                        }
                        std::memcpy(sb_dst + 8u * 1120u, hdr_buf, 256u);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::Q6_K:
            if (packed.codebook_id == 8 &&
                packed.usesQ6KNativeDualScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 1664u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(Q6_KBlock) == 210 && offsetof(Q6_KBlock, ql) == 0 &&
                              offsetof(Q6_KBlock, qh) == 128 && offsetof(Q6_KBlock, scales) == 192 &&
                              offsetof(Q6_KBlock, d) == 208);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q6_KBlock);
                constexpr size_t sb_dst_stride = 8u * 1664u + 128u;

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        uint8_t *sb_dst = chunk_dst + sb * sb_dst_stride;
                        uint8_t *hdr_dst = sb_dst + 8u * 1664u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q6_KBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr + 208u, 2u);
                            const uint8_t *ql_base = blk_ptr;
                            const uint8_t *qh_base = blk_ptr + 128u;
                            const int8_t *sc_ptr = reinterpret_cast<const int8_t *>(blk_ptr + 192u);
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;
                            const size_t col_grp_off = static_cast<size_t>(col >> 4) * 16u;
                            const size_t byte_in_plane = static_cast<size_t>((col & 15) >> 1);
                            const bool odd_col = (col & 1) != 0;

                            for (int half = 0; half < 2; ++half)
                            {
                                const uint8_t *ql_half = ql_base + static_cast<size_t>(half) * 64u;
                                uint32_t qh_words[8];
                                std::memcpy(qh_words, qh_base + static_cast<size_t>(half) * 32u, 32u);

                                for (int sub = 0; sub < 4; ++sub)
                                {
                                    const int b = half * 4 + sub;
                                    const uint8_t *ql_src = ql_half + ((sub & 1) ? 32u : 0u);
                                    uint8_t repacked[16];
                                    if (sub >= 2)
                                    {
                                        for (int i = 0; i < 16; ++i)
                                            repacked[i] = static_cast<uint8_t>((ql_src[i] >> 4) | (ql_src[i + 16] & 0xF0u));
                                    }
                                    else
                                    {
                                        for (int i = 0; i < 16; ++i)
                                            repacked[i] = static_cast<uint8_t>((ql_src[i] & 0x0Fu) | ((ql_src[i + 16] & 0x0Fu) << 4));
                                    }
                                    uint8_t *target = sb_dst + static_cast<size_t>(b) * 1664u;
                                    std::memcpy(target + col4, repacked, 4u);
                                    std::memcpy(target + 256u + col4, repacked + 4u, 4u);
                                    std::memcpy(target + 512u + col4, repacked + 8u, 4u);
                                    std::memcpy(target + 768u + col4, repacked + 12u, 4u);

                                    const int qh_shift = sub * 2;
                                    for (int g = 0; g < 8; ++g)
                                    {
                                        const uint8_t lo4 = static_cast<uint8_t>(gatherBitNibble(qh_words[g], qh_shift));
                                        const uint8_t hi4 = static_cast<uint8_t>(gatherBitNibble(qh_words[g], qh_shift + 1));
                                        uint8_t *planes = target + 1024u + static_cast<size_t>(g) * 64u + col_grp_off;
                                        if (!odd_col)
                                        {
                                            planes[byte_in_plane] = lo4;
                                            planes[8u + byte_in_plane] = hi4;
                                        }
                                        else
                                        {
                                            planes[byte_in_plane] = static_cast<uint8_t>(planes[byte_in_plane] | (lo4 << 4));
                                            planes[8u + byte_in_plane] = static_cast<uint8_t>(planes[8u + byte_in_plane] | (hi4 << 4));
                                        }
                                    }

                                    const int sc_lo_idx = half * 8 + sub * 2;
                                    const uint16_t code16 = native_quantised_q6_scale::pack(sc_ptr[sc_lo_idx], sc_ptr[sc_lo_idx + 1]);
                                    std::memcpy(target + 1536u + col2, &code16, 2u);
                                }
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        case TensorType::IQ4_XS:
            if (packed.codebook_id == 4 &&
                packed.usesNibbleLUTSourceScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 1072u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ4_XSBlock) == 136 && offsetof(IQ4_XSBlock, d) == 0 &&
                              offsetof(IQ4_XSBlock, scales_h) == 2 && offsetof(IQ4_XSBlock, scales_l) == 4 &&
                              offsetof(IQ4_XSBlock, qs) == 8);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ4_XSBlock);
                constexpr size_t sb_dst_stride = 8u * 1072u + 128u;

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        uint8_t *sb_dst = chunk_dst + sb * sb_dst_stride;
                        uint8_t *hdr_dst = sb_dst + 8u * 1072u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ4_XSBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            uint16_t scales_h = 0;
                            std::memcpy(&scales_h, blk_ptr + 2u, 2u);
                            const uint8_t *scales_l = blk_ptr + 4u;
                            const uint8_t *qs_ptr = blk_ptr + 8u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *qs_b = qs_ptr + static_cast<size_t>(b) * 16u;
                                uint8_t *target = sb_dst + static_cast<size_t>(b) * 1072u;
                                std::memcpy(target + col4, qs_b, 4u);
                                std::memcpy(target + 256u + col4, qs_b + 4u, 4u);
                                std::memcpy(target + 512u + col4, qs_b + 8u, 4u);
                                std::memcpy(target + 768u + col4, qs_b + 12u, 4u);

                                const uint8_t lo_nib = static_cast<uint8_t>((scales_l[b >> 1] >> (4 * (b & 1))) & 0x0Fu);
                                const uint8_t hi_crumb = static_cast<uint8_t>((scales_h >> (2 * b)) & 3u);
                                writeNibbleCol(target + 1024u, col, lo_nib);
                                writeCrumbCol(target + 1056u, col, hi_crumb);
                            }
                        }
                    }
                });
                return true;
            }
            return false;

        // =====================================================================
        // Group E: Superblock-coded CompactMultiScale
        // (Q5_K, Q2_K, Q3_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M)
        // =====================================================================
        case TensorType::Q5_K:
            if (packed.codebook_id == 7 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 1376u && header_bytes == 256u && (k % 256) == 0)
            {
                static_assert(sizeof(Q5_KBlock) == 176 && offsetof(Q5_KBlock, d) == 0 &&
                              offsetof(Q5_KBlock, dmin) == 2 && offsetof(Q5_KBlock, scales) == 4 &&
                              offsetof(Q5_KBlock, qh) == 16 && offsetof(Q5_KBlock, qs) == 48);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q5_KBlock);
                constexpr size_t sb_dst_stride = 8u * 1376u + 256u;
                const bool use_nt = shouldUseRepackNTStore(dst_root_span.size());

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        uint8_t *sb_dst = chunk_dst + sb * sb_dst_stride;
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_buf = sb_buf + 8u * 1376u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q5_KBlock);
                            std::memcpy(hdr_buf + static_cast<size_t>(col) * 4u, blk_ptr, 4u);
                            const uint8_t *scales_ptr = blk_ptr + 4u;
                            const uint8_t *qh_ptr = blk_ptr + 16u;
                            const uint8_t *qs_ptr = blk_ptr + 48u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            uint32_t qh_words[8];
                            std::memcpy(qh_words, qh_ptr, 32u);

#if defined(__SSE2__)
                            const __m128i mask0f = _mm_set1_epi8(0x0F);
                            const __m128i maskf0 = _mm_set1_epi8(static_cast<char>(0xF0));
                            for (int pair = 0; pair < 4; ++pair)
                            {
                                const uint8_t *src32 = qs_ptr + static_cast<size_t>(pair) * 32u;
                                const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src32));
                                const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src32 + 16u));
                                const __m128i rep0 = _mm_or_si128(
                                    _mm_and_si128(lo16, mask0f),
                                    _mm_slli_epi16(_mm_and_si128(hi16, mask0f), 4));
                                const __m128i rep1 = _mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16(lo16, 4), mask0f),
                                    _mm_and_si128(hi16, maskf0));
                                alignas(16) uint32_t w0[4], w1[4];
                                _mm_store_si128(reinterpret_cast<__m128i *>(w0), rep0);
                                _mm_store_si128(reinterpret_cast<__m128i *>(w1), rep1);
                                uint8_t *t0 = sb_buf + static_cast<size_t>(pair * 2) * 1376u;
                                uint8_t *t1 = t0 + 1376u;
                                std::memcpy(t0 + col4, &w0[0], 4u);
                                std::memcpy(t0 + 256u + col4, &w0[1], 4u);
                                std::memcpy(t0 + 512u + col4, &w0[2], 4u);
                                std::memcpy(t0 + 768u + col4, &w0[3], 4u);
                                std::memcpy(t1 + col4, &w1[0], 4u);
                                std::memcpy(t1 + 256u + col4, &w1[1], 4u);
                                std::memcpy(t1 + 512u + col4, &w1[2], 4u);
                                std::memcpy(t1 + 768u + col4, &w1[3], 4u);
                            }
#else
                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *src32 = qs_ptr + static_cast<size_t>(b >> 1) * 32u;
                                uint8_t repacked[16];
                                if ((b & 1) != 0)
                                {
                                    for (int i = 0; i < 16; ++i)
                                        repacked[i] = static_cast<uint8_t>((src32[i] >> 4) | (src32[i + 16] & 0xF0u));
                                }
                                else
                                {
                                    for (int i = 0; i < 16; ++i)
                                        repacked[i] = static_cast<uint8_t>((src32[i] & 0x0Fu) | ((src32[i + 16] & 0x0Fu) << 4));
                                }
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 1376u;
                                std::memcpy(target + col4, repacked, 4u);
                                std::memcpy(target + 256u + col4, repacked + 4u, 4u);
                                std::memcpy(target + 512u + col4, repacked + 8u, 4u);
                                std::memcpy(target + 768u + col4, repacked + 12u, 4u);
                            }
#endif
                            for (int b = 0; b < 8; ++b)
                            {
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 1376u;
                                for (int g = 0; g < 8; ++g)
                                {
                                    const uint8_t bits = static_cast<uint8_t>(gatherBitNibble(qh_words[g], b));
                                    writeNibbleCol(target + 1024u + static_cast<size_t>(g) * 32u, col, bits);
                                }

                                uint8_t sc = 0, m_val = 0;
                                getScaleMinK4Fast(b, scales_ptr, sc, m_val);
                                const uint32_t code = static_cast<uint32_t>(sc) | (static_cast<uint32_t>(m_val) << 6);
                                target[1280u + static_cast<size_t>(col)] = static_cast<uint8_t>(code & 0xFFu);
                                writeNibbleCol(target + 1344u, col, static_cast<uint8_t>(code >> 8));
                            }
                        }

                        for (int b = 0; b < 8; ++b)
                        {
                            uint8_t *dst_blk = sb_dst + static_cast<size_t>(b) * 1376u;
                            const uint8_t *src_blk = sb_buf + static_cast<size_t>(b) * 1376u;
                            streamCopyAligned(dst_blk, src_blk, 1280u, use_nt);
                            std::memcpy(dst_blk + 1280u, src_blk + 1280u, 96u);
                        }
                        std::memcpy(sb_dst + 8u * 1376u, hdr_buf, 256u);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::Q2_K:
            if (packed.codebook_id == 10 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 640u && header_bytes == 256u && (k % 256) == 0)
            {
                static_assert(sizeof(Q2_KBlock) == 84 && offsetof(Q2_KBlock, scales) == 0 &&
                              offsetof(Q2_KBlock, qs) == 16 && offsetof(Q2_KBlock, d) == 80 &&
                              offsetof(Q2_KBlock, dmin) == 82);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q2_KBlock);
                constexpr size_t sb_dst_stride = 8u * 640u + 256u;

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    if (chunk_rows < 64)
                        std::memset(chunk_dst, 0, row_chunk_stride);

                    const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);
                    alignas(64) uint8_t sb_buf[sb_dst_stride];
                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 640u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q2_KBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 4u, blk_ptr + 80u, 4u);
                            const uint8_t *scales_ptr = blk_ptr;
                            const uint8_t *qs_base = blk_ptr + 16u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;

                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *qs_half = qs_base + static_cast<size_t>(b >> 2) * 32u;
                                const int shift = (b & 3) * 2;
                                const uint32_t w0 = packSixteenTwoBitWord(qs_half, shift);
                                const uint32_t w1 = packSixteenTwoBitWord(qs_half + 16u, shift);
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 640u;
                                std::memcpy(target + col4, &w0, 4u);
                                std::memcpy(target + 256u + col4, &w1, 4u);
                                std::memcpy(target + 512u + col2, scales_ptr + static_cast<size_t>(b) * 2u, 2u);
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::Q3_K:
            if (packed.codebook_id == 9 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 864u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(Q3_KBlock) == 110 && offsetof(Q3_KBlock, hmask) == 0 &&
                              offsetof(Q3_KBlock, qs) == 32 && offsetof(Q3_KBlock, scales) == 96 &&
                              offsetof(Q3_KBlock, d) == 108);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(Q3_KBlock);
                constexpr size_t sb_dst_stride = 8u * 864u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 864u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(Q3_KBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr + 108u, 2u);

                            uint32_t hm[8];
                            std::memcpy(hm, blk_ptr, 32u);
                            const uint8_t *qs_base = blk_ptr + 32u;

                            uint32_t aux[4];
                            std::memcpy(aux, blk_ptr + 96u, 12u);
                            const uint32_t tmp = aux[2];
                            aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
                            aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
                            aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
                            aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
                            uint8_t unpacked_scales[16];
                            std::memcpy(unpacked_scales, aux, 16u);

                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *qs_half = qs_base + static_cast<size_t>(b >> 2) * 32u;
                                const int shift = (b & 3) * 2;
                                const uint32_t w0 = packSixteenTwoBitWord(qs_half, shift);
                                const uint32_t w1 = packSixteenTwoBitWord(qs_half + 16u, shift);
                                uint32_t w2 = 0u;
                                for (int g = 0; g < 8; ++g)
                                    w2 |= gatherBitNibble(hm[g], b) << (g * 4);

                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 864u;
                                std::memcpy(target + col4, &w0, 4u);
                                std::memcpy(target + 256u + col4, &w1, 4u);
                                std::memcpy(target + 512u + col4, &w2, 4u);

                                const uint32_t code =
                                    (static_cast<uint32_t>(unpacked_scales[b * 2]) & 63u) |
                                    ((static_cast<uint32_t>(unpacked_scales[b * 2 + 1]) & 63u) << 6);
                                target[768u + static_cast<size_t>(col)] = static_cast<uint8_t>(code & 0xFFu);
                                writeNibbleCol(target + 832u, col, static_cast<uint8_t>(code >> 8));
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ3_S:
            if (packed.codebook_id == 11 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 864u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ3_SBlock) == 110 && offsetof(IQ3_SBlock, d) == 0 &&
                              offsetof(IQ3_SBlock, qs) == 2 && offsetof(IQ3_SBlock, qh) == 66 &&
                              offsetof(IQ3_SBlock, signs) == 74 && offsetof(IQ3_SBlock, scales) == 106);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ3_SBlock);
                constexpr size_t sb_dst_stride = 8u * 864u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 864u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ3_SBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const uint8_t *qh_ptr = blk_ptr + 66u;
                            const uint8_t *signs_ptr = blk_ptr + 74u;
                            const uint8_t *scales_ptr = blk_ptr + 106u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *s_b = signs_ptr + static_cast<size_t>(b) * 4u;
                                const uint32_t w2 =
                                    static_cast<uint32_t>(qh_ptr[b]) |
                                    (static_cast<uint32_t>(s_b[0]) << 8) |
                                    (static_cast<uint32_t>(s_b[1]) << 16) |
                                    (static_cast<uint32_t>(s_b[2]) << 24);
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 864u;
                                std::memcpy(target + col4, qs_ptr + static_cast<size_t>(b) * 8u, 4u);
                                std::memcpy(target + 256u + col4, qs_ptr + static_cast<size_t>(b) * 8u + 4u, 4u);
                                std::memcpy(target + 512u + col4, &w2, 4u);
                                target[768u + static_cast<size_t>(col)] = s_b[3];

                                const uint8_t sc_byte = scales_ptr[b >> 1];
                                const uint8_t nib = static_cast<uint8_t>((b & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu));
                                writeNibbleCol(target + 832u, col, nib);
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ3_XXS:
            if (packed.codebook_id == 12 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 768u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ3_XXSBlock) == 98 && offsetof(IQ3_XXSBlock, d) == 0 &&
                              offsetof(IQ3_XXSBlock, qs) == 2);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ3_XXSBlock);
                constexpr size_t sb_dst_stride = 8u * 768u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 768u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ3_XXSBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const uint8_t *aux_ptr = blk_ptr + 66u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 768u;
                                std::memcpy(target + col4, qs_ptr + static_cast<size_t>(b) * 8u, 4u);
                                std::memcpy(target + 256u + col4, qs_ptr + static_cast<size_t>(b) * 8u + 4u, 4u);
                                uint32_t aux32 = 0;
                                std::memcpy(&aux32, aux_ptr + static_cast<size_t>(b) * 4u, 4u);
                                const uint32_t nibble = aux32 >> 28;
                                // embedCodeInPayload<12>: ksigns_iq2xs[x] & 0x7F == x for all 7-bit x.
                                const uint32_t p8 = (aux32 & 0x7Fu) | ((nibble & 1u) << 7);
                                const uint32_t p9 = ((aux32 >> 7) & 0x7Fu) | (((nibble >> 1) & 1u) << 7);
                                const uint32_t p10 = ((aux32 >> 14) & 0x7Fu) | (((nibble >> 2) & 1u) << 7);
                                const uint32_t p11 = ((aux32 >> 21) & 0x7Fu) | (((nibble >> 3) & 1u) << 7);
                                const uint32_t w2 = p8 | (p9 << 8) | (p10 << 16) | (p11 << 24);
                                std::memcpy(target + 512u + col4, &w2, 4u);
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ2_S:
            if (packed.codebook_id == 13 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 640u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ2_SBlock) == 82 && offsetof(IQ2_SBlock, d) == 0 &&
                              offsetof(IQ2_SBlock, qs) == 2 && offsetof(IQ2_SBlock, qh) == 66 &&
                              offsetof(IQ2_SBlock, scales) == 74);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ2_SBlock);
                constexpr size_t sb_dst_stride = 8u * 640u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 640u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ2_SBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const uint8_t *qh_ptr = blk_ptr + 66u;
                            const uint8_t *scales_ptr = blk_ptr + 74u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                const uint8_t *signs_b = qs_ptr + 32u + static_cast<size_t>(b) * 4u;
                                const uint32_t w1 =
                                    static_cast<uint32_t>(qh_ptr[b]) |
                                    (static_cast<uint32_t>(signs_b[0]) << 8) |
                                    (static_cast<uint32_t>(signs_b[1]) << 16) |
                                    (static_cast<uint32_t>(signs_b[2]) << 24);
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 640u;
                                std::memcpy(target + col4, qs_ptr + static_cast<size_t>(b) * 4u, 4u);
                                std::memcpy(target + 256u + col4, &w1, 4u);
                                target[512u + static_cast<size_t>(col)] = signs_b[3];
                                target[576u + static_cast<size_t>(col)] = scales_ptr[b];
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ2_XS:
            if (packed.codebook_id == 14 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 576u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ2_XSBlock) == 74 && offsetof(IQ2_XSBlock, d) == 0 &&
                              offsetof(IQ2_XSBlock, qs) == 2 && offsetof(IQ2_XSBlock, scales) == 66);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ2_XSBlock);
                constexpr size_t sb_dst_stride = 8u * 576u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 576u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ2_XSBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const uint8_t *sc_ptr = blk_ptr + 66u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                uint16_t e[4];
                                std::memcpy(e, qs_ptr + static_cast<size_t>(b) * 8u, 8u);
                                const uint8_t sc = sc_ptr[b];
                                const uint32_t w0 =
                                    static_cast<uint32_t>(e[0] & 0xFFu) |
                                    (static_cast<uint32_t>(e[1] & 0xFFu) << 8) |
                                    (static_cast<uint32_t>(e[2] & 0xFFu) << 16) |
                                    (static_cast<uint32_t>(e[3] & 0xFFu) << 24);
                                // embedCodeInPayload<14>: ksigns_iq2xs[x] & 0x7F == x for all 7-bit x.
                                const uint32_t p4 =
                                    static_cast<uint32_t>(((e[0] >> 8) & 1u) |
                                                          (((e[1] >> 8) & 1u) << 1) |
                                                          (((e[2] >> 8) & 1u) << 2) |
                                                          (((e[3] >> 8) & 1u) << 3) |
                                                          (sc & 0xF0u));
                                const uint32_t p5 = static_cast<uint32_t>((e[0] >> 9) | ((sc & 1u) << 7));
                                const uint32_t p6 = static_cast<uint32_t>((e[1] >> 9) | (((sc >> 1) & 1u) << 7));
                                const uint32_t p7 = static_cast<uint32_t>((e[2] >> 9) | (((sc >> 2) & 1u) << 7));
                                const uint8_t p8 = static_cast<uint8_t>((e[3] >> 9) | (((sc >> 3) & 1u) << 7));
                                const uint32_t w1 = p4 | (p5 << 8) | (p6 << 16) | (p7 << 24);

                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 576u;
                                std::memcpy(target + col4, &w0, 4u);
                                std::memcpy(target + 256u + col4, &w1, 4u);
                                target[512u + static_cast<size_t>(col)] = p8;
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ2_XXS:
            if (packed.codebook_id == 15 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 512u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ2_XXSBlock) == 66 && offsetof(IQ2_XXSBlock, d) == 0 &&
                              offsetof(IQ2_XXSBlock, qs) == 2);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ2_XXSBlock);
                constexpr size_t sb_dst_stride = 8u * 512u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 512u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ2_XXSBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;

                            for (int b = 0; b < 8; ++b)
                            {
                                uint32_t aux32[2];
                                std::memcpy(aux32, qs_ptr + static_cast<size_t>(b) * 8u, 8u);
                                const uint32_t nibble = aux32[1] >> 28;
                                // embedCodeInPayload<15>: ksigns_iq2xs[x] & 0x7F == x for all 7-bit x.
                                const uint32_t p4 = (aux32[1] & 0x7Fu) | ((nibble & 1u) << 7);
                                const uint32_t p5 = ((aux32[1] >> 7) & 0x7Fu) | (((nibble >> 1) & 1u) << 7);
                                const uint32_t p6 = ((aux32[1] >> 14) & 0x7Fu) | (((nibble >> 2) & 1u) << 7);
                                const uint32_t p7 = ((aux32[1] >> 21) & 0x7Fu) | (((nibble >> 3) & 1u) << 7);
                                const uint32_t w1 = p4 | (p5 << 8) | (p6 << 16) | (p7 << 24);

                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 512u;
                                std::memcpy(target + col4, &aux32[0], 4u);
                                std::memcpy(target + 256u + col4, &w1, 4u);
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ1_S:
            if (packed.codebook_id == 16 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 384u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ1_SBlock) == 50 && offsetof(IQ1_SBlock, d) == 0 &&
                              offsetof(IQ1_SBlock, qs) == 2 && offsetof(IQ1_SBlock, qh) == 34);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ1_SBlock);
                constexpr size_t sb_dst_stride = 8u * 384u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 384u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ1_SBlock);
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, blk_ptr, 2u);
                            const uint8_t *qs_ptr = blk_ptr + 2u;
                            const uint8_t *qh_ptr = blk_ptr + 34u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;

                            for (int b = 0; b < 8; ++b)
                            {
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 384u;
                                std::memcpy(target + col4, qs_ptr + static_cast<size_t>(b) * 4u, 4u);
                                std::memcpy(target + 256u + col2, qh_ptr + static_cast<size_t>(b) * 2u, 2u);
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        case TensorType::IQ1_M:
            if (packed.codebook_id == 17 &&
                packed.usesCompactMultiScale() &&
                packed.superblock_phase == 0 &&
                block_stride == 432u && header_bytes == 128u && (k % 256) == 0)
            {
                static_assert(sizeof(IQ1_MBlock) == 56 && offsetof(IQ1_MBlock, qs) == 0 &&
                              offsetof(IQ1_MBlock, qh) == 32 && offsetof(IQ1_MBlock, scales) == 48);
                const size_t sb_per_row = static_cast<size_t>(k) / 256u;
                const size_t src_row_stride = sb_per_row * sizeof(IQ1_MBlock);
                constexpr size_t sb_dst_stride = 8u * 432u + 128u;
                const bool use_nt = shouldUseRepackNTStore(static_cast<size_t>(chunks) * row_chunk_stride);

                forEachChunk(chunks, allow_omp, [&](int chunk) {
                    const int row0 = chunk * 64;
                    const int chunk_rows = std::min(64, n - row0);
                    uint8_t *chunk_dst = dst_root + static_cast<size_t>(chunk) * row_chunk_stride;
                    alignas(64) uint8_t sb_buf[sb_dst_stride];

                    for (size_t sb = 0; sb < sb_per_row; ++sb)
                    {
                        if (chunk_rows < 64)
                            std::memset(sb_buf, 0, sb_dst_stride);
                        uint8_t *hdr_dst = sb_buf + 8u * 432u;
                        for (int col = 0; col < chunk_rows; ++col)
                        {
                            const uint8_t *blk_ptr =
                                src_bytes + static_cast<size_t>(row0 + col) * src_row_stride + sb * sizeof(IQ1_MBlock);
                            uint16_t sc[4];
                            std::memcpy(sc, blk_ptr + 48u, 8u);
                            const uint16_t scale_u16 = static_cast<uint16_t>(
                                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                            std::memcpy(hdr_dst + static_cast<size_t>(col) * 2u, &scale_u16, 2u);

                            const uint8_t *qs_ptr = blk_ptr;
                            const uint8_t *qh_ptr = blk_ptr + 32u;
                            const size_t col4 = static_cast<size_t>(col) * 4u;
                            const size_t col2 = static_cast<size_t>(col) * 2u;

                            for (int b = 0; b < 8; ++b)
                            {
                                uint8_t *target = sb_buf + static_cast<size_t>(b) * 432u;
                                std::memcpy(target + col4, qs_ptr + static_cast<size_t>(b) * 4u, 4u);
                                std::memcpy(target + 256u + col2, qh_ptr + static_cast<size_t>(b) * 2u, 2u);

                                const uint32_t code = (static_cast<uint32_t>(sc[b >> 1]) >> (6 * (b & 1))) & 0x3Fu;
                                writeNibbleCol(target + 384u, col, static_cast<uint8_t>(code & 0x0Fu));
                                writeCrumbCol(target + 416u, col, static_cast<uint8_t>((code >> 4) & 3u));
                            }
                        }
                        streamCopyAligned(chunk_dst + sb * sb_dst_stride, sb_buf, sb_dst_stride, use_nt);
                    }
                    repackStoreFence(use_nt);
                });
                return true;
            }
            return false;

        default:
            return false;
        }
    }
} // namespace llaminar2::cpu::native_quantised
