/**
 * @file CpuRoutedExpertStorageCache.cpp
 * @brief Implementation of PMA-admitted bounded RAM cache, O_DIRECT GGUF streaming,
 *        TinyLFU+SLRU replacement, and 3-tier predictive prefetch for routed MoE experts.
 */
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/moe/CpuDirectIORing.h"

#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "memory/CPUWeightStoragePlacement.h"
#include "tensors/FP16Utils.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/NativeWeightSourceRange.h"
#include "tensors/SIMDHelpers.h"
#include "tensors/TensorClasses.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace llaminar2
{
namespace
{
    constexpr std::size_t kDirectIOAlignment = 4096u;
    constexpr std::size_t kCacheLineAlignment = 64u;

    [[nodiscard]] constexpr std::size_t roundUp(std::size_t value, std::size_t align) noexcept
    {
        return align ? ((value + align - 1u) / align) * align : value;
    }

    [[nodiscard]] bool isFloatingExpertType(TensorType type) noexcept
    {
        return type == TensorType::FP32 || type == TensorType::FP16 || type == TensorType::BF16;
    }

    [[nodiscard]] std::size_t floatingElementBytes(TensorType type)
    {
        switch (type)
        {
        case TensorType::FP32: return sizeof(float);
        case TensorType::FP16:
        case TensorType::BF16: return sizeof(std::uint16_t);
        default: throw std::invalid_argument("Unsupported floating routed-expert type");
        }
    }

    /** @brief Exact raw byte extent of one [N, K] expert matrix in its original GGUF encoding. */
    [[nodiscard]] std::size_t rawExpertMatrixBytes(TensorType type, int n, int k)
    {
        if (n <= 0 || k <= 0)
            throw std::invalid_argument("Routed expert matrix requires positive dimensions");
        if (isFloatingExpertType(type))
        {
            return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * floatingElementBytes(type);
        }
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        if (!fmt)
            throw std::invalid_argument("Unsupported quantized routed-expert type: " +
                                        std::string(tensorTypeName(type)));
        const std::size_t group_elems = nativeQuantisedSourceBlockElements(*fmt);
        const std::size_t group_bytes =
            cpu::native_quantised::native_block_bytes_for_format(fmt->codebook_id, fmt->is_superblock);
        if (group_elems == 0 || group_bytes == 0 || (static_cast<std::size_t>(k) % group_elems) != 0)
            throw std::invalid_argument("Routed expert K is not aligned to source quant block size");
        return static_cast<std::size_t>(n) * (static_cast<std::size_t>(k) / group_elems) * group_bytes;
    }

    /** @brief Exact prepared CPU byte extent of one [N, K] expert matrix. */
    [[nodiscard]] std::size_t preparedExpertMatrixBytes(TensorType type, int n, int k)
    {
        if (n <= 0 || k <= 0)
            throw std::invalid_argument("Routed expert matrix requires positive dimensions");
        if (isFloatingExpertType(type))
        {
            return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * floatingElementBytes(type);
        }
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        if (!fmt)
            throw std::invalid_argument("Unsupported quantized routed-expert type: " +
                                        std::string(tensorTypeName(type)));
        cpu::native_quantised::CPUNativeQuantisedPackedWeights probe;
        probe.N = n;
        probe.K = k;
        probe.N_padded = ((n + 63) / 64) * 64;
        probe.blocks_per_row = (k + 31) / 32;
        probe.payload_bytes = fmt->payload_bytes;
        probe.codebook_id = fmt->codebook_id;
        probe.is_asymmetric = fmt->is_asymmetric;
        probe.is_superblock = fmt->is_superblock;
        probe.encoding = cpu::native_quantised::preparedEncodingForSource(*fmt);
        probe.data_stride = cpu::native_quantised::preparedDataStride(probe.encoding, probe.codebook_id);
        probe.interleaved_block_stride = cpu::native_quantised::preparedInterleavedBlockStride(
            probe.encoding, probe.is_asymmetric, probe.codebook_id);
        return probe.preparedBytes();
    }

    /** @brief Exact repack scratch bytes for a 64-row chunk of one [N, K] expert matrix. */
    [[nodiscard]] std::size_t repackScratchBytesForMatrix(TensorType type, int n, int k)
    {
        if (isFloatingExpertType(type))
            return 0;
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        if (!fmt)
            throw std::invalid_argument("Unsupported quantized routed-expert type");
        const std::size_t group_elems = nativeQuantisedSourceBlockElements(*fmt);
        const std::size_t groups_per_row = static_cast<std::size_t>(k) / group_elems;
        const auto layout = cpu::native_quantised::NativePackGroupScratch::checked(*fmt);
        const std::size_t chunk_rows = std::min<std::size_t>(64u, static_cast<std::size_t>(n));
        return roundUp(chunk_rows * groups_per_row * layout.bytes, kCacheLineAlignment);
    }

    /** @brief Key identifying one exact layer-expert pair. */
    struct ExpertKey
    {
        int layer_idx = -1;
        int expert_id = -1;
        bool operator==(const ExpertKey &) const noexcept = default;
    };

    struct ExpertKeyHash
    {
        std::size_t operator()(const ExpertKey &k) const noexcept
        {
            const std::uint64_t a = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.layer_idx));
            const std::uint64_t b = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.expert_id));
            std::uint64_t x = (a << 32) ^ b;
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ULL;
            x ^= x >> 33;
            return static_cast<std::size_t>(x);
        }
    };

    /** @brief Compact 4-row 4-bit Count-Min Frequency Sketch for TinyLFU admission filtering. */
    class TinyLFUSketch final
    {
    public:
        void init(std::size_t total_slots, std::size_t aging_factor)
        {
            std::size_t width = 64u;
            const std::size_t target = std::max<std::size_t>(64u, total_slots * 4u);
            while (width < target && width < (1u << 20))
                width <<= 1;
            mask_ = width - 1u;
            // 4 rows, 4-bit counters (2 counters per byte).
            counters_.assign(4u * (width / 2u), 0u);
            aging_threshold_ = std::max<std::size_t>(64u, total_slots * std::max<std::size_t>(1u, aging_factor));
            accesses_ = 0u;
        }

        void clear() noexcept
        {
            std::fill(counters_.begin(), counters_.end(), std::uint8_t{0});
            accesses_ = 0u;
        }

        [[nodiscard]] std::size_t byteFootprint() const noexcept { return counters_.size(); }

        void increment(std::uint64_t key) noexcept
        {
            if (counters_.empty())
                return;
            const std::size_t row_bytes = (mask_ + 1u) / 2u;
            for (std::size_t row = 0; row < 4u; ++row)
            {
                const std::size_t idx = hashRow(key, row) & mask_;
                std::uint8_t &byte = counters_[row * row_bytes + (idx >> 1)];
                if ((idx & 1u) == 0u)
                {
                    const std::uint8_t lo = byte & 0x0Fu;
                    if (lo < 15u)
                        byte = static_cast<std::uint8_t>((byte & 0xF0u) | (lo + 1u));
                }
                else
                {
                    const std::uint8_t hi = (byte >> 4) & 0x0Fu;
                    if (hi < 15u)
                        byte = static_cast<std::uint8_t>((byte & 0x0Fu) | ((hi + 1u) << 4));
                }
            }
            if (++accesses_ >= aging_threshold_)
            {
                for (auto &byte : counters_)
                {
                    const std::uint8_t lo = (byte & 0x0Fu) >> 1;
                    const std::uint8_t hi = ((byte >> 4) & 0x0Fu) >> 1;
                    byte = static_cast<std::uint8_t>((hi << 4) | lo);
                }
                accesses_ >>= 1;
            }
        }

        [[nodiscard]] std::uint8_t estimate(std::uint64_t key) const noexcept
        {
            if (counters_.empty())
                return 0u;
            const std::size_t row_bytes = (mask_ + 1u) / 2u;
            std::uint8_t best = 15u;
            for (std::size_t row = 0; row < 4u; ++row)
            {
                const std::size_t idx = hashRow(key, row) & mask_;
                const std::uint8_t byte = counters_[row * row_bytes + (idx >> 1)];
                const std::uint8_t v = (idx & 1u) == 0u ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
                if (v < best)
                    best = v;
            }
            return best;
        }

    private:
        [[nodiscard]] static std::size_t hashRow(std::uint64_t key, std::size_t row) noexcept
        {
            static constexpr std::uint64_t kSeeds[4] = {
                0x9e3779b97f4a7c15ULL,
                0xbf58476d1ce4e5b9ULL,
                0x94d049bb133111ebULL,
                0xd6e8feb86659fd93ULL,
            };
            std::uint64_t x = key ^ kSeeds[row];
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return static_cast<std::size_t>(x);
        }

        std::vector<std::uint8_t> counters_;
        std::size_t mask_ = 0u;
        std::size_t aging_threshold_ = 64u;
        std::size_t accesses_ = 0u;
    };

    [[nodiscard]] std::uint64_t packExpertSketchKey(int layer_idx, int expert_id) noexcept
    {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_idx)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(expert_id));
    }

    /** @brief Allocate one preallocated CPU weight matrix (quantized or floating) under PMA. */
    struct PreallocatedMatrixSlot
    {
        TensorType type = TensorType::FP32;
        int n = 0;
        int k = 0;
        std::shared_ptr<TensorBase> floating_tensor;
        std::unique_ptr<ITensorGemm> kernel;
        cpu::native_quantised::CPUNativeQuantisedGemmKernel *native_kernel = nullptr;
    };

    PreallocatedMatrixSlot allocateMatrixSlot(
        TensorType type,
        int n,
        int k,
        CPUProjectionNumericalPolicy numerical_policy,
        const CPUWeightStoragePlacement &placement)
    {
        PreallocatedMatrixSlot out;
        out.type = type;
        out.n = n;
        out.k = k;
        if (isFloatingExpertType(type))
        {
            const std::size_t elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
            const std::vector<std::size_t> shape{static_cast<std::size_t>(n), static_cast<std::size_t>(k)};
            if (type == TensorType::FP32)
            {
                auto vec = placement.allocate<float>(elems);
                std::memset(vec.data(), 0, elems * sizeof(float));
                out.floating_tensor = std::make_shared<FP32Tensor>(
                    shape, std::move(vec), placement.allocatorDevice());
            }
            else if (type == TensorType::FP16)
            {
                auto vec = placement.allocate<std::uint16_t>(elems);
                std::memset(vec.data(), 0, elems * sizeof(std::uint16_t));
                out.floating_tensor = std::make_shared<FP16Tensor>(
                    shape, std::move(vec), placement.allocatorDevice());
            }
            else
            {
                auto vec = placement.allocate<std::uint16_t>(elems);
                std::memset(vec.data(), 0, elems * sizeof(std::uint16_t));
                out.floating_tensor = std::make_shared<BF16Tensor>(
                    shape, std::move(vec), placement.allocatorDevice());
            }
            out.kernel = std::make_unique<gemm::FloatingPointGemmKernel>(
                out.floating_tensor.get(), numerical_policy, FloatingActivationOperandPrecision::Native);
            return out;
        }

        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        if (!fmt)
            throw std::invalid_argument("allocateMatrixSlot: unsupported quant type");
        auto native = cpu::native_quantised::CPUNativeQuantisedGemmKernel::createPreallocatedSlot(
            *fmt, n, k, placement, numerical_policy);
        out.native_kernel = native.get();
        out.kernel = std::move(native);
        return out;
    }

    /** @brief Exact POSIX pread loop handling partial reads and EINTR; throws on any I/O error or EOF. */
    void preadAllExact(int fd, void *dst, std::size_t bytes, std::uint64_t offset, const std::string &path)
    {
#if !defined(_WIN32)
        auto *ptr = static_cast<std::uint8_t *>(dst);
        std::size_t remaining = bytes;
        std::uint64_t cur_off = offset;
        while (remaining > 0)
        {
            const ssize_t n = ::pread(fd, ptr, remaining, static_cast<off_t>(cur_off));
            if (n < 0)
            {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error(
                    "MoE storage cache fatal pread() failure on '" + path +
                    "' at offset " + std::to_string(cur_off) +
                    " (errno=" + std::to_string(errno) + ": " + std::strerror(errno) + ")");
            }
            if (n == 0)
            {
                throw std::runtime_error(
                    "MoE storage cache fatal unexpected EOF on '" + path +
                    "' at offset " + std::to_string(cur_off) +
                    " with " + std::to_string(remaining) + " bytes remaining");
            }
            ptr += static_cast<std::size_t>(n);
            cur_off += static_cast<std::uint64_t>(n);
            remaining -= static_cast<std::size_t>(n);
        }
#else
        (void)fd; (void)dst; (void)bytes; (void)offset; (void)path;
        throw std::runtime_error("POSIX pread unavailable on this platform");
#endif
    }

#if defined(__AVX2__) && defined(__FMA__)
    [[nodiscard]] inline float hsum256Ps(__m256 v) noexcept
    {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 sum4 = _mm_add_ps(lo, hi);
        const __m128 shuf = _mm_movehdup_ps(sum4);
        const __m128 sums = _mm_add_ps(sum4, shuf);
        return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
    }
#endif

    /**
     * @brief Compute up to 8 row dot products against one BF16/FP16/FP32 router weight row in a single pass.
     *
     * Reading the router weight row once across all `rows <= 8` verifier hidden vectors cuts
     * speculative-prefetch DRAM traffic by up to 6-8x, with first-class 2x-unrolled AVX2+FMA+F16C
     * and AVX-512 kernels across BF16, FP16, and FP32 router weights.
     */
    void routerRowDotBatch(
        const float *hidden_rows,
        int rows,
        int d_model,
        const TensorBase &gate_weights,
        int expert_idx,
        float *out_scores) noexcept
    {
        for (int r = 0; r < rows; ++r)
            out_scores[r] = 0.0f;
        const std::size_t row_off = static_cast<std::size_t>(expert_idx) * static_cast<std::size_t>(d_model);
        const std::size_t stride = static_cast<std::size_t>(d_model);
        const TensorType type = gate_weights.native_type();
        int i = 0;

        if (type == TensorType::BF16)
        {
            const auto *w = static_cast<const std::uint16_t *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
            if (rows == 1)
            {
                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                for (; i + 32 <= d_model; i += 32)
                {
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i + 16));
                    const __m512 wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
                    const __m512 wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i), wf0, s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i + 16), wf1, s1);
                }
                out_scores[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            }
            else
            {
                __m512 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm512_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                    const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = _mm512_reduce_add_ps(acc[r]);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            if (rows == 1)
            {
                __m256 s0 = _mm256_setzero_ps();
                __m256 s1 = _mm256_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i + 8));
                    const __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                    const __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i), wf0, s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i + 8), wf1, s1);
                }
                out_scores[0] = hsum256Ps(_mm256_add_ps(s0, s1));
            }
            else
            {
                __m256 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm256_setzero_ps();
                for (; i + 8 <= d_model; i += 8)
                {
                    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                    const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = hsum256Ps(acc[r]);
            }
#endif
            for (; i < d_model; ++i)
            {
                const float wf = simd::bf16_to_fp32(w[i]);
                for (int r = 0; r < rows; ++r)
                    out_scores[r] += hidden_rows[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
            }
        }
        else if (type == TensorType::FP16)
        {
            const auto *w = static_cast<const std::uint16_t *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
            if (rows == 1)
            {
                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                for (; i + 32 <= d_model; i += 32)
                {
                    const __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                    const __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i + 16));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i), _mm512_cvtph_ps(h0), s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i + 16), _mm512_cvtph_ps(h1), s1);
                }
                out_scores[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            }
            else
            {
                __m512 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm512_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                    const __m512 wf = _mm512_cvtph_ps(h);
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = _mm512_reduce_add_ps(acc[r]);
            }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            if (rows == 1)
            {
                __m256 s0 = _mm256_setzero_ps();
                __m256 s1 = _mm256_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                    const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i + 8));
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i), _mm256_cvtph_ps(h0), s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i + 8), _mm256_cvtph_ps(h1), s1);
                }
                out_scores[0] = hsum256Ps(_mm256_add_ps(s0, s1));
            }
            else
            {
                __m256 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm256_setzero_ps();
                for (; i + 8 <= d_model; i += 8)
                {
                    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                    const __m256 wf = _mm256_cvtph_ps(h);
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = hsum256Ps(acc[r]);
            }
#endif
            for (; i < d_model; ++i)
            {
                const float wf = fp16_to_fp32(w[i]);
                for (int r = 0; r < rows; ++r)
                    out_scores[r] += hidden_rows[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
            }
        }
        else if (type == TensorType::FP32)
        {
            const auto *w = static_cast<const float *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
            if (rows == 1)
            {
                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                for (; i + 32 <= d_model; i += 32)
                {
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i), _mm512_loadu_ps(w + i), s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + i + 16), _mm512_loadu_ps(w + i + 16), s1);
                }
                out_scores[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            }
            else
            {
                __m512 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm512_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    const __m512 wf = _mm512_loadu_ps(w + i);
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = _mm512_reduce_add_ps(acc[r]);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            if (rows == 1)
            {
                __m256 s0 = _mm256_setzero_ps();
                __m256 s1 = _mm256_setzero_ps();
                for (; i + 16 <= d_model; i += 16)
                {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i), _mm256_loadu_ps(w + i), s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + i + 8), _mm256_loadu_ps(w + i + 8), s1);
                }
                out_scores[0] = hsum256Ps(_mm256_add_ps(s0, s1));
            }
            else
            {
                __m256 acc[8];
                for (int r = 0; r < rows; ++r)
                    acc[r] = _mm256_setzero_ps();
                for (; i + 8 <= d_model; i += 8)
                {
                    const __m256 wf = _mm256_loadu_ps(w + i);
                    for (int r = 0; r < rows; ++r)
                        acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(hidden_rows + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                }
                for (int r = 0; r < rows; ++r)
                    out_scores[r] = hsum256Ps(acc[r]);
            }
#endif
            for (; i < d_model; ++i)
            {
                const float wf = w[i];
                for (int r = 0; r < rows; ++r)
                    out_scores[r] += hidden_rows[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
            }
        }
    }

    [[nodiscard]] float readBiasElement(const TensorBase *bias, int expert_idx) noexcept
    {
        if (!bias || !bias->raw_data())
            return 0.0f;
        const TensorType type = bias->native_type();
        if (type == TensorType::FP32)
            return static_cast<const float *>(bias->raw_data())[expert_idx];
        if (type == TensorType::BF16)
            return simd::bf16_to_fp32(static_cast<const std::uint16_t *>(bias->raw_data())[expert_idx]);
        if (type == TensorType::FP16)
            return fp16_to_fp32(static_cast<const std::uint16_t *>(bias->raw_data())[expert_idx]);
        return 0.0f;
    }
} // namespace

// =============================================================================
// CpuRoutedExpertStorageCacheGeometry
// =============================================================================

MoERoutedExpertStorageLayerSpec CpuRoutedExpertStorageCacheGeometry::makeLayerSpec(
    int layer_idx,
    int num_experts,
    int d_model,
    int expert_intermediate,
    int top_k,
    TensorType gate_type,
    TensorType up_type,
    TensorType down_type,
    CPUProjectionNumericalPolicy numerical_policy)
{
    if (layer_idx < 0 || num_experts <= 0 || d_model <= 0 || expert_intermediate <= 0 || top_k <= 0)
        throw std::invalid_argument("makeLayerSpec requires valid positive MoE layer geometry");
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    MoERoutedExpertStorageLayerSpec spec;
    spec.layer_idx = layer_idx;
    spec.num_experts = num_experts;
    spec.d_model = d_model;
    spec.expert_intermediate = expert_intermediate;
    spec.top_k = top_k;
    spec.numerical_policy = numerical_policy;

    spec.gate_name = prefix + "ffn_gate_exps.weight";
    spec.up_name = prefix + "ffn_up_exps.weight";
    spec.down_name = prefix + "ffn_down_exps.weight";

    spec.gate_type = gate_type;
    spec.up_type = up_type;
    spec.down_type = down_type;

    spec.gate_raw_bytes_per_expert = rawExpertMatrixBytes(spec.gate_type, expert_intermediate, d_model);
    spec.up_raw_bytes_per_expert = rawExpertMatrixBytes(spec.up_type, expert_intermediate, d_model);
    spec.down_raw_bytes_per_expert = rawExpertMatrixBytes(spec.down_type, d_model, expert_intermediate);

    spec.gate_prepared_bytes_per_expert = preparedExpertMatrixBytes(spec.gate_type, expert_intermediate, d_model);
    spec.up_prepared_bytes_per_expert = preparedExpertMatrixBytes(spec.up_type, expert_intermediate, d_model);
    spec.down_prepared_bytes_per_expert = preparedExpertMatrixBytes(spec.down_type, d_model, expert_intermediate);
    return spec;
}

std::vector<MoERoutedExpertStorageLayerSpec> CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
    IModelLoader &loader,
    int first_layer,
    int num_layers,
    int num_experts,
    int d_model,
    int expert_intermediate,
    int top_k,
    CPUProjectionNumericalPolicy numerical_policy)
{
    if (num_layers <= 0 || num_experts <= 0 || d_model <= 0 || expert_intermediate <= 0 || top_k <= 0)
        throw std::invalid_argument("discoverLayerSpecs requires positive MoE geometry");

    std::vector<MoERoutedExpertStorageLayerSpec> specs;
    specs.reserve(static_cast<std::size_t>(num_layers));
    for (int offset = 0; offset < num_layers; ++offset)
    {
        const int layer_idx = first_layer + offset;
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        const std::string gate_name = prefix + "ffn_gate_exps.weight";
        const std::string up_name = prefix + "ffn_up_exps.weight";
        const std::string down_name = prefix + "ffn_down_exps.weight";
        if (!loader.hasTensor(gate_name) || !loader.hasTensor(up_name) || !loader.hasTensor(down_name))
            continue;

        const auto gate_geom = loader.nativeWeightSourceGeometry(gate_name);
        const auto up_geom = loader.nativeWeightSourceGeometry(up_name);
        const auto down_geom = loader.nativeWeightSourceGeometry(down_name);

        auto spec = makeLayerSpec(
            layer_idx,
            num_experts,
            d_model,
            expert_intermediate,
            top_k,
            gate_geom.original_type,
            up_geom.original_type,
            down_geom.original_type,
            numerical_policy);

        spec.gate_file = loader.nativeWeightSourceFileLocation(gate_name);
        spec.up_file = loader.nativeWeightSourceFileLocation(up_name);
        spec.down_file = loader.nativeWeightSourceFileLocation(down_name);

        specs.push_back(std::move(spec));
    }
    return specs;
}

CpuRoutedExpertStorageCacheGeometry CpuRoutedExpertStorageCacheGeometry::resolve(
    std::vector<MoERoutedExpertStorageLayerSpec> layers,
    const MoERoutedExpertStoragePolicy &policy,
    std::size_t available_ram_bytes,
    CPUStoragePlacement placement)
{
    policy.validate();
    if (!policy.enabled())
        throw std::invalid_argument("CpuRoutedExpertStorageCacheGeometry requires explicit SSD storage mode");
    if (layers.empty())
        throw std::invalid_argument("CpuRoutedExpertStorageCacheGeometry requires at least one routed MoE layer");

    CpuRoutedExpertStorageCacheGeometry geom;
    geom.policy_ = policy;
    geom.placement_ = placement;
    geom.layers_ = std::move(layers);
    geom.layer_class_idx_.resize(geom.layers_.size(), 0u);

    std::size_t max_raw_matrix_bytes = 0u;
    std::size_t max_repack_scratch_bytes = 0u;
    std::size_t total_logical_experts = 0u;

    for (std::size_t i = 0; i < geom.layers_.size(); ++i)
    {
        auto &layer = geom.layers_[i];
        if (layer.layer_idx < 0 || layer.num_experts <= 0 || layer.d_model <= 0 ||
            layer.expert_intermediate <= 0 || layer.top_k <= 0)
        {
            throw std::invalid_argument("Invalid routed-expert layer spec in storage cache geometry");
        }
        if (layer.gate_raw_bytes_per_expert == 0)
            layer.gate_raw_bytes_per_expert = rawExpertMatrixBytes(layer.gate_type, layer.expert_intermediate, layer.d_model);
        if (layer.up_raw_bytes_per_expert == 0)
            layer.up_raw_bytes_per_expert = rawExpertMatrixBytes(layer.up_type, layer.expert_intermediate, layer.d_model);
        if (layer.down_raw_bytes_per_expert == 0)
            layer.down_raw_bytes_per_expert = rawExpertMatrixBytes(layer.down_type, layer.d_model, layer.expert_intermediate);
        if (layer.gate_prepared_bytes_per_expert == 0)
            layer.gate_prepared_bytes_per_expert = preparedExpertMatrixBytes(layer.gate_type, layer.expert_intermediate, layer.d_model);
        if (layer.up_prepared_bytes_per_expert == 0)
            layer.up_prepared_bytes_per_expert = preparedExpertMatrixBytes(layer.up_type, layer.expert_intermediate, layer.d_model);
        if (layer.down_prepared_bytes_per_expert == 0)
            layer.down_prepared_bytes_per_expert = preparedExpertMatrixBytes(layer.down_type, layer.d_model, layer.expert_intermediate);

        max_raw_matrix_bytes = std::max(
            max_raw_matrix_bytes,
            std::max({layer.gate_raw_bytes_per_expert, layer.up_raw_bytes_per_expert, layer.down_raw_bytes_per_expert}));
        max_repack_scratch_bytes = std::max(
            max_repack_scratch_bytes,
            std::max({
                repackScratchBytesForMatrix(layer.gate_type, layer.expert_intermediate, layer.d_model),
                repackScratchBytesForMatrix(layer.up_type, layer.expert_intermediate, layer.d_model),
                repackScratchBytesForMatrix(layer.down_type, layer.d_model, layer.expert_intermediate),
            }));
        total_logical_experts += static_cast<std::size_t>(layer.num_experts);

        // Find or create exact size class for this layer's (gate, up, down, d_model, F, policy).
        std::size_t cls_idx = geom.classes_.size();
        for (std::size_t c = 0; c < geom.classes_.size(); ++c)
        {
            const auto &cls = geom.classes_[c];
            if (cls.gate_type == layer.gate_type &&
                cls.up_type == layer.up_type &&
                cls.down_type == layer.down_type &&
                cls.d_model == layer.d_model &&
                cls.expert_intermediate == layer.expert_intermediate &&
                cls.numerical_policy == layer.numerical_policy)
            {
                cls_idx = c;
                break;
            }
        }
        if (cls_idx == geom.classes_.size())
        {
            SizeClass cls;
            cls.gate_type = layer.gate_type;
            cls.up_type = layer.up_type;
            cls.down_type = layer.down_type;
            cls.d_model = layer.d_model;
            cls.expert_intermediate = layer.expert_intermediate;
            cls.numerical_policy = layer.numerical_policy;
            cls.gate_alloc_bytes = placement.physicalBytes<std::uint8_t>(layer.gate_prepared_bytes_per_expert);
            cls.up_alloc_bytes = placement.physicalBytes<std::uint8_t>(layer.up_prepared_bytes_per_expert);
            cls.down_alloc_bytes = placement.physicalBytes<std::uint8_t>(layer.down_prepared_bytes_per_expert);
            cls.slot_alloc_bytes = cls.gate_alloc_bytes + cls.up_alloc_bytes + cls.down_alloc_bytes;
            geom.classes_.push_back(cls);
        }
        auto &cls = geom.classes_[cls_idx];
        cls.layer_count += 1u;
        cls.total_logical_experts += static_cast<std::size_t>(layer.num_experts);
        cls.working_floor_slots = std::max(
            cls.working_floor_slots,
            static_cast<std::size_t>(std::min(layer.top_k, layer.num_experts)));
        geom.layer_class_idx_[i] = cls_idx;
    }

    // Staging: one 4 KiB-aligned O_DIRECT buffer (+ 2 extra pages for arbitrary unaligned head/tail)
    // plus one 64B-aligned repack scratch buffer per I/O worker thread.
    geom.per_worker_read_buf_bytes_ = placement.physicalBytes<std::uint8_t>(
        roundUp(max_raw_matrix_bytes, kDirectIOAlignment) + 2u * kDirectIOAlignment);
    geom.per_worker_repack_scratch_bytes_ = max_repack_scratch_bytes > 0
        ? placement.physicalBytes<std::uint8_t>(roundUp(max_repack_scratch_bytes, kDirectIOAlignment))
        : placement.physicalBytes<std::uint8_t>(kDirectIOAlignment);
    const std::size_t workers = static_cast<std::size_t>(policy.io_threads);
    geom.io_ring_read_slots_ = workers;
    geom.staging_bytes_ = workers * (geom.per_worker_read_buf_bytes_ + geom.per_worker_repack_scratch_bytes_);

    // Working floor across all size classes.
    geom.working_floor_slots_ = 0u;
    geom.working_floor_bytes_ = 0u;
    for (auto &cls : geom.classes_)
    {
        cls.working_floor_slots = std::max<std::size_t>(1u, cls.working_floor_slots);
        cls.admitted_slots = cls.working_floor_slots;
        geom.working_floor_slots_ += cls.working_floor_slots;
        geom.working_floor_bytes_ += cls.working_floor_slots * cls.slot_alloc_bytes;
    }

    // Bounded metadata footprint (lookup table + slot descriptors + TinyLFU sketch + queues).
    const std::size_t lookup_bytes = total_logical_experts * sizeof(std::int32_t);
    const std::size_t sketch_bytes = std::max<std::size_t>(4096u, total_logical_experts * 2u);
    const std::size_t descriptor_bytes = total_logical_experts * 64u;
    geom.metadata_bytes_ = roundUp(lookup_bytes + sketch_bytes + descriptor_bytes, kDirectIOAlignment);

    const std::size_t effective_budget =
        policy.cache_budget_bytes > 0
            ? std::min(policy.cache_budget_bytes, available_ram_bytes)
            : available_ram_bytes;
    const std::size_t required_floor_total =
        geom.working_floor_bytes_ + geom.staging_bytes_ + geom.metadata_bytes_;

    if (effective_budget < required_floor_total)
    {
        throw std::runtime_error(
            "MoE storage tier admission rejected: working floor (" +
            std::to_string(geom.working_floor_bytes_) + " bytes across " +
            std::to_string(geom.working_floor_slots_) + " slots) + staging (" +
            std::to_string(geom.staging_bytes_) + " bytes) + metadata (" +
            std::to_string(geom.metadata_bytes_) + " bytes) = " +
            std::to_string(required_floor_total) + " bytes exceeds admitted CPU budget (" +
            std::to_string(effective_budget) + " bytes)");
    }

    if (policy.max_cached_experts > 0 && policy.max_cached_experts < geom.working_floor_slots_)
    {
        throw std::runtime_error(
            "MoE storage tier admission rejected: explicit max_cached_experts (" +
            std::to_string(policy.max_cached_experts) +
            ") is smaller than required working floor (" +
            std::to_string(geom.working_floor_slots_) + " slots across " +
            std::to_string(geom.classes_.size()) + " size classes)");
    }

    // Distribute remaining RAM budget: first reserve up to 24 total O_DIRECT io_uring read staging
    // buffers (capped at 1.5% of effective budget so tight-budget tests and slot capacity are preserved).
    std::size_t remaining_bytes = effective_budget - required_floor_total;
    constexpr std::size_t kTargetIoRingReadSlots = 24u;
    if (geom.io_ring_read_slots_ < kTargetIoRingReadSlots && geom.per_worker_read_buf_bytes_ > 0u)
    {
        const std::size_t max_ring_extra_bytes =
            std::min(remaining_bytes, (effective_budget * 3u) / 200u);
        const std::size_t desired_extra = kTargetIoRingReadSlots - geom.io_ring_read_slots_;
        const std::size_t affordable_extra = max_ring_extra_bytes / geom.per_worker_read_buf_bytes_;
        const std::size_t granted_extra = std::min(desired_extra, affordable_extra);
        if (granted_extra > 0u)
        {
            const std::size_t extra_bytes = granted_extra * geom.per_worker_read_buf_bytes_;
            geom.io_ring_read_slots_ += granted_extra;
            geom.staging_bytes_ += extra_bytes;
            remaining_bytes -= extra_bytes;
        }
    }
    std::size_t remaining_slot_cap =
        policy.max_cached_experts > 0
            ? (policy.max_cached_experts - geom.working_floor_slots_)
            : std::numeric_limits<std::size_t>::max();

    double total_weight = 0.0;
    for (const auto &cls : geom.classes_)
    {
        const std::size_t headroom_experts =
            cls.total_logical_experts > cls.admitted_slots
                ? (cls.total_logical_experts - cls.admitted_slots)
                : 0u;
        total_weight += static_cast<double>(headroom_experts) * static_cast<double>(cls.slot_alloc_bytes);
    }

    if (total_weight > 0.0 && remaining_bytes > 0 && remaining_slot_cap > 0)
    {
        const std::size_t initial_remaining_bytes = remaining_bytes;
        const std::size_t initial_remaining_slots = remaining_slot_cap;
        for (auto &cls : geom.classes_)
        {
            const std::size_t headroom_experts =
                cls.total_logical_experts > cls.admitted_slots
                    ? (cls.total_logical_experts - cls.admitted_slots)
                    : 0u;
            if (headroom_experts == 0 || cls.slot_alloc_bytes == 0)
                continue;
            const double share =
                (static_cast<double>(headroom_experts) * static_cast<double>(cls.slot_alloc_bytes)) / total_weight;
            const std::size_t target_bytes = static_cast<std::size_t>(share * static_cast<double>(initial_remaining_bytes));
            std::size_t extra = std::min({
                target_bytes / cls.slot_alloc_bytes,
                headroom_experts,
                remaining_bytes / cls.slot_alloc_bytes,
                remaining_slot_cap,
            });
            if (policy.max_cached_experts > 0)
            {
                const std::size_t proportional_slots =
                    static_cast<std::size_t>(share * static_cast<double>(initial_remaining_slots));
                extra = std::min(extra, proportional_slots);
            }
            cls.admitted_slots += extra;
            remaining_bytes -= extra * cls.slot_alloc_bytes;
            remaining_slot_cap -= extra;
        }

        // Greedy top-up pass for leftover budget/slots so no usable RAM is wasted by integer rounding.
        bool progress = true;
        while (progress && remaining_slot_cap > 0)
        {
            progress = false;
            for (auto &cls : geom.classes_)
            {
                if (remaining_slot_cap == 0)
                    break;
                if (cls.admitted_slots < cls.total_logical_experts &&
                    remaining_bytes >= cls.slot_alloc_bytes)
                {
                    cls.admitted_slots += 1u;
                    remaining_bytes -= cls.slot_alloc_bytes;
                    remaining_slot_cap -= 1u;
                    progress = true;
                }
            }
        }
    }

    geom.total_slots_ = 0u;
    geom.slot_pool_bytes_ = 0u;
    for (const auto &cls : geom.classes_)
    {
        geom.total_slots_ += cls.admitted_slots;
        geom.slot_pool_bytes_ += cls.admitted_slots * cls.slot_alloc_bytes;
    }

    return geom;
}

PhysicalMemoryPlan CpuRoutedExpertStorageCacheGeometry::bom(const PhysicalMemoryResource &resource) const
{
    if (!resource.valid() || !resource.device.is_cpu())
        throw std::invalid_argument("CpuRoutedExpertStorageCacheGeometry::bom requires a valid CPU resource");
    PhysicalMemoryPlanBuilder builder;
    builder.add(resource, PhysicalMemoryOwner::RoutedExpertWeights, slot_pool_bytes_)
        .add(resource, PhysicalMemoryOwner::ExpertMigrationStaging, staging_bytes_)
        .add(resource, PhysicalMemoryOwner::RetainedHostServiceStorage, metadata_bytes_);
    return builder.build();
}

// =============================================================================
// CpuRoutedExpertStorageCache::Impl
// =============================================================================

struct CpuRoutedExpertStorageCache::Impl final
{
    struct IntrusiveLRU
    {
        std::int32_t head = -1; // Most recently used
        std::int32_t tail = -1; // Least recently used (victim end)
        std::size_t count = 0u;
    };

    struct ExpertSlot
    {
        std::uint32_t slot_index = 0u;
        std::uint32_t class_idx = 0u;
        int layer_idx = -1;
        int expert_id = -1;
        std::size_t compact_layer = 0u;
        std::size_t flat_idx = 0u;
        std::uint64_t last_touch = 0u;
        std::uint32_t pin_count = 0u;
        bool in_protected = false;
        bool in_lru = false;
        bool loaded_by_speculative = false;
        bool ever_demanded = false;
        std::int32_t prev = -1;
        std::int32_t next = -1;

        PreallocatedMatrixSlot gate;
        PreallocatedMatrixSlot up;
        PreallocatedMatrixSlot down;
    };

    struct ClassPool
    {
        std::uint32_t first_slot = 0u;
        std::uint32_t slot_count = 0u;
        std::size_t protected_limit = 0u;
        std::vector<std::uint32_t> free_slots;
        IntrusiveLRU probation;
        IntrusiveLRU protected_lru;
    };

    struct InflightJob
    {
        int layer_idx = -1;
        int expert_id = -1;
        std::uint32_t slot_index = 0u;
        bool is_speculative = false;
        bool is_exact_prefetch = false;
        bool promoted_to_demand = false;
        bool started = false;
        bool done = false;
        bool failed = false;
        std::string error_msg;
    };

    struct WorkerScratch
    {
        AlignedVector<std::uint8_t> read_buf;
        AlignedVector<std::uint8_t> repack_buf;
    };

    struct OpenShardFile
    {
        int fd = -1;
        bool direct_io = false;
    };

    struct HashRoutedLayerBinding
    {
        int layer_idx = -1;
        const std::int32_t *table = nullptr;
        int vocab_size = 0;
        int top_k = 0;
    };

    struct ScoreRoutedLayerBinding
    {
        const TensorBase *gate_weights = nullptr;
        const TensorBase *score_bias = nullptr;
        int num_experts = 0;
        int d_model = 0;
        int top_k = 0;
        bool use_sigmoid = false;
    };

    IModelLoader &loader;
    CpuRoutedExpertStorageCacheGeometry geometry;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    DeviceId device = DeviceId::cpu();

    // Fast layer lookup: model layer_idx -> compact index in geometry.layers().
    std::unordered_map<int, std::size_t> layer_to_compact;
    std::vector<std::size_t> layer_lookup_base; // offset into flat expert_to_slot table
    std::vector<std::int32_t> expert_to_slot;   // -1 when absent from RAM cache

    std::vector<ExpertSlot> slots;
    std::vector<ClassPool> class_pools;
    TinyLFUSketch sketch;

    // Exact Phase-Aware LRFU (exponentially-decayed per-expert frequency + cyclic layer phase):
    // expert_scaled_score[fidx] = true_score(fidx, t) * lrfu_scale, where lrfu_scale = 2^(t / H).
    // Victim selection minimizes (true_score - beta * d_ahead(L_slot, L_cur) / N_layers),
    // preventing cyclic thrashing when cache capacity < one forward-pass expert working set.
    std::vector<double> expert_scaled_score;
    double lrfu_scale = 1.0;
    double lrfu_step_mul = 1.0;
    double lrfu_phase_beta = 0.0;
    std::uint64_t lrfu_clock = 0u;

    // Open file descriptors keyed by GGUF shard path (read-only O_DIRECT or pread fallback).
    std::unordered_map<std::string, OpenShardFile> open_files;
    bool direct_io_active = false;

    // Preallocated PMA-leased staging buffers: one per worker thread + extra io_uring read staging slots.
    std::vector<WorkerScratch> worker_scratches;
    std::vector<AlignedVector<std::uint8_t>> extra_ring_read_bufs;
    CpuDirectIORing io_ring;
    PhysicalMemoryAllocationLease metadata_lease;
    std::mutex caller_scratch_mutex;
    WorkerScratch caller_scratch;

    // Optional routing trace file (enabled only when LLAMINAR_MOE_STORAGE_TRACE is set).
    std::ofstream trace_file;
    std::uint64_t trace_step = 0u;

    // Async I/O worker pool & queues (protected by mutex).
    mutable std::mutex mutex;
    std::condition_variable worker_cv;
    std::condition_variable completion_cv;
    std::deque<std::shared_ptr<InflightJob>> exact_queue;
    std::deque<std::shared_ptr<InflightJob>> speculative_queue;
    std::unordered_map<ExpertKey, std::shared_ptr<InflightJob>, ExpertKeyHash> inflight;
    std::vector<std::thread> workers;
    bool stop_requested = false;

    // Fatal poisoning state (Issue #76: storage read failure is fatal, never a silent fallback).
    bool poisoned = false;
    std::string poison_error;

    // Predictive prefetch bindings (immutable after startup registration).
    std::mutex prefetch_reg_mutex;
    std::vector<HashRoutedLayerBinding> hash_layers;
    std::unordered_map<int, ScoreRoutedLayerBinding> score_layers;

    // Optional test-only fault injector.
    FaultInjector fault_injector;

    // Lifetime telemetry counters (protected by mutex or atomic).
    CpuRoutedExpertStorageStats counters;
    mutable bool perf_published = false;

    Impl(IModelLoader &ldr,
         CpuRoutedExpertStorageCacheGeometry geom,
         std::shared_ptr<PhysicalMemoryAuthority> auth,
         DeviceId dev)
        : loader(ldr), geometry(std::move(geom)), authority(std::move(auth)), device(dev)
    {
        const auto &layers = geometry.layers();
        layer_lookup_base.resize(layers.size(), 0u);
        std::size_t total_logical = 0u;
        for (std::size_t i = 0; i < layers.size(); ++i)
        {
            layer_to_compact[layers[i].layer_idx] = i;
            layer_lookup_base[i] = total_logical;
            total_logical += static_cast<std::size_t>(layers[i].num_experts);
        }
        expert_to_slot.assign(total_logical, -1);

        // Open GGUF shard descriptors with O_DIRECT when available.
        openShardDescriptors();

        // Prepare PMA-accounted placement contracts for slots, staging, and cache metadata.
        const auto makePlacement = [&](PhysicalMemoryOwner owner)
        {
            auto base = geometry.placement().node() < 0
                            ? CPUWeightStoragePlacement::local()
                            : CPUWeightStoragePlacement::onNode(geometry.placement().node());
            if (authority)
                return CPUWeightStoragePlacement::accounted(authority, device, owner, base);
            return base;
        };
        const auto slot_placement = makePlacement(PhysicalMemoryOwner::RoutedExpertWeights);
        const auto staging_placement = makePlacement(PhysicalMemoryOwner::ExpertMigrationStaging);
        if (authority && geometry.metadataBytes() > 0u)
        {
            metadata_lease = authority->claimNewAllocation(
                device, PhysicalMemoryOwner::RetainedHostServiceStorage, geometry.metadataBytes());
        }

        // Preallocate all expert slots grouped by size class (zero runtime heap allocation!).
        slots.resize(geometry.totalSlots());
        class_pools.resize(geometry.classes().size());
        std::uint32_t next_slot = 0u;
        for (std::size_t c = 0; c < geometry.classes().size(); ++c)
        {
            const auto &cls = geometry.classes()[c];
            auto &pool = class_pools[c];
            pool.first_slot = next_slot;
            pool.slot_count = static_cast<std::uint32_t>(cls.admitted_slots);
            pool.protected_limit =
                (cls.admitted_slots * geometry.policy().protected_numerator) /
                geometry.policy().protected_denominator;
            if (cls.admitted_slots > 1u && pool.protected_limit >= cls.admitted_slots)
                pool.protected_limit = cls.admitted_slots - 1u;
            pool.free_slots.reserve(cls.admitted_slots);

            for (std::size_t s = 0; s < cls.admitted_slots; ++s)
            {
                auto &slot = slots[next_slot];
                slot.slot_index = next_slot;
                slot.class_idx = static_cast<std::uint32_t>(c);
                slot.gate = allocateMatrixSlot(
                    cls.gate_type, cls.expert_intermediate, cls.d_model, cls.numerical_policy, slot_placement);
                slot.up = allocateMatrixSlot(
                    cls.up_type, cls.expert_intermediate, cls.d_model, cls.numerical_policy, slot_placement);
                slot.down = allocateMatrixSlot(
                    cls.down_type, cls.d_model, cls.expert_intermediate, cls.numerical_policy, slot_placement);
                pool.free_slots.push_back(next_slot);
                ++next_slot;
            }
        }

        // Preallocate per-worker O_DIRECT read buffers, repack scratch buffers, and extra io_uring read buffers under PMA.
        const std::size_t n_workers = static_cast<std::size_t>(geometry.policy().io_threads);
        worker_scratches.resize(n_workers);
        for (std::size_t w = 0; w < n_workers; ++w)
        {
            worker_scratches[w].read_buf =
                staging_placement.allocate<std::uint8_t>(geometry.perWorkerReadBufferBytes());
            worker_scratches[w].repack_buf =
                staging_placement.allocate<std::uint8_t>(geometry.perWorkerRepackScratchBytes());
        }
        const std::size_t total_ring_slots = std::max(n_workers, geometry.ioRingReadSlots());
        const std::size_t extra_ring_slots = total_ring_slots - n_workers;
        extra_ring_read_bufs.resize(extra_ring_slots);
        for (std::size_t i = 0; i < extra_ring_slots; ++i)
        {
            extra_ring_read_bufs[i] =
                staging_placement.allocate<std::uint8_t>(geometry.perWorkerReadBufferBytes());
        }

        // Initialize zero-dependency Linux io_uring if file descriptors are open and not disabled by env.
        const char *disable_uring_env = std::getenv("LLAMINAR_MOE_STORAGE_DISABLE_IO_URING");
        const bool disable_uring =
            disable_uring_env && disable_uring_env[0] != '\0' && std::strcmp(disable_uring_env, "0") != 0;
        if (!disable_uring && !open_files.empty())
        {
            const std::uint32_t ring_entries = static_cast<std::uint32_t>(
                std::max<std::size_t>(64u, total_ring_slots * 2u));
            (void)io_ring.init(ring_entries);
        }

        // Opt-in routing trace recorder for offline Belady MIN cache simulation.
        if (const char *trace_path = std::getenv("LLAMINAR_MOE_STORAGE_TRACE");
            trace_path && trace_path[0] != '\0')
        {
            trace_file.open(trace_path, std::ios::out | std::ios::trunc);
            if (trace_file.is_open())
                trace_file << "step,phase,layer,class_idx,expert_id\n";
        }

        sketch.init(geometry.totalSlots(), geometry.policy().aging_factor);
        expert_scaled_score.assign(expert_to_slot.size(), 0.0);
        std::size_t pass_active_experts = 0u;
        for (const auto &layer : geometry.layers())
            pass_active_experts += static_cast<std::size_t>(std::max(1, layer.top_k));
        const double halflife_events = std::clamp(
            12.0 * static_cast<double>(std::max<std::size_t>(1u, pass_active_experts)),
            512.0,
            16384.0);
        lrfu_step_mul = std::exp2(1.0 / halflife_events);
        lrfu_phase_beta = (geometry.layers().size() > 1u) ? 0.75 : 0.0;
        lrfu_scale = 1.0;
        lrfu_clock = 0u;

        counters.total_slots = geometry.totalSlots();
        counters.working_floor_slots = geometry.workingFloorSlots();
        counters.slot_pool_bytes = geometry.slotPoolBytes();
        counters.staging_bytes = geometry.stagingBytes();
        counters.direct_io_active = direct_io_active;
        counters.io_ring_active = io_ring.active();
        counters.io_ring_queue_depth = io_ring.active() ? total_ring_slots : n_workers;

        // Launch either 1 high-QD io_uring dispatcher thread or classic pread worker pool.
        if (io_ring.active())
        {
            workers.reserve(1u);
            workers.emplace_back([this]() { ioRingWorkerLoop(); });
        }
        else
        {
            workers.reserve(n_workers);
            for (std::size_t w = 0; w < n_workers; ++w)
            {
                workers.emplace_back([this, w]() { workerLoop(w); });
            }
        }

        LOG_INFO("[MoEStorageCache] Initialized SSD-backed CPU routed-expert tier: "
                 << "layers=" << geometry.layers().size()
                 << " classes=" << geometry.classes().size()
                 << " slots=" << geometry.totalSlots()
                 << " (working_floor=" << geometry.workingFloorSlots() << ")"
                 << " ram_cache=" << (geometry.slotPoolBytes() / (1024.0 * 1024.0)) << " MiB"
                 << " staging=" << (geometry.stagingBytes() / (1024.0 * 1024.0)) << " MiB"
                 << " io_backend=" << (io_ring.active() ? "io_uring" : "pread")
                 << "(qd=" << counters.io_ring_queue_depth << ",threads=" << workers.size() << ")"
                 << " direct_io=" << (direct_io_active ? "on" : "pread+fadvise")
                 << " prefetch=" << toString(geometry.policy().prefetch_mode));
    }

    ~Impl()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop_requested = true;
        }
        worker_cv.notify_all();
        completion_cv.notify_all();
        for (auto &t : workers)
        {
            if (t.joinable())
                t.join();
        }
#if !defined(_WIN32)
        for (auto &[path, file] : open_files)
        {
            if (file.fd >= 0)
            {
                ::close(file.fd);
                file.fd = -1;
            }
        }
#endif
    }

    void openShardDescriptors()
    {
#if !defined(_WIN32)
        std::unordered_set<std::string> unique_paths;
        for (const auto &layer : geometry.layers())
        {
            if (layer.gate_file && !layer.gate_file->file_path.empty())
                unique_paths.insert(layer.gate_file->file_path);
            if (layer.up_file && !layer.up_file->file_path.empty())
                unique_paths.insert(layer.up_file->file_path);
            if (layer.down_file && !layer.down_file->file_path.empty())
                unique_paths.insert(layer.down_file->file_path);
        }
        bool any_direct = false;
        for (const auto &path : unique_paths)
        {
            int fd = -1;
            bool used_direct = false;
#ifdef O_DIRECT
            if (geometry.policy().use_direct_io)
            {
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
                if (fd >= 0)
                {
                    used_direct = true;
                }
                else if (errno != EINVAL && errno != EPERM && errno != EOPNOTSUPP)
                {
                    throw std::runtime_error(
                        "MoE storage cache failed to open GGUF shard '" + path +
                        "' with O_DIRECT (errno=" + std::to_string(errno) + ")");
                }
            }
#endif
            if (fd < 0)
            {
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0)
                {
                    throw std::runtime_error(
                        "MoE storage cache failed to open GGUF shard '" + path +
                        "' (errno=" + std::to_string(errno) + ")");
                }
            }
            if (used_direct)
                any_direct = true;
            open_files[path] = OpenShardFile{.fd = fd, .direct_io = used_direct};
        }
        direct_io_active = any_direct;
#endif
    }

    // ---- Intrusive LRU helpers (caller holds mutex) -------------------------

    void lruRemove(ClassPool &pool, ExpertSlot &slot) noexcept
    {
        if (!slot.in_lru)
            return;
        auto &list = slot.in_protected ? pool.protected_lru : pool.probation;
        if (slot.prev >= 0)
            slots[static_cast<std::size_t>(slot.prev)].next = slot.next;
        else
            list.head = slot.next;
        if (slot.next >= 0)
            slots[static_cast<std::size_t>(slot.next)].prev = slot.prev;
        else
            list.tail = slot.prev;
        slot.prev = -1;
        slot.next = -1;
        slot.in_lru = false;
        if (list.count > 0)
            --list.count;
    }

    void lruPushHead(ClassPool &pool, ExpertSlot &slot, bool to_protected) noexcept
    {
        if (slot.in_lru)
            lruRemove(pool, slot);
        slot.in_protected = to_protected;
        auto &list = to_protected ? pool.protected_lru : pool.probation;
        slot.prev = -1;
        slot.next = list.head;
        if (list.head >= 0)
            slots[static_cast<std::size_t>(list.head)].prev = static_cast<std::int32_t>(slot.slot_index);
        else
            list.tail = static_cast<std::int32_t>(slot.slot_index);
        list.head = static_cast<std::int32_t>(slot.slot_index);
        slot.in_lru = true;
        ++list.count;
    }

    void demoteProtectedTailIfOverLimit(ClassPool &pool) noexcept
    {
        while (pool.protected_lru.count > pool.protected_limit && pool.protected_lru.tail >= 0)
        {
            auto &tail_slot = slots[static_cast<std::size_t>(pool.protected_lru.tail)];
            lruRemove(pool, tail_slot);
            lruPushHead(pool, tail_slot, /*to_protected=*/false);
        }
    }

    void recordExpertAccessLocked(std::size_t fidx, double weight = 1.0) noexcept
    {
        ++lrfu_clock;
        lrfu_scale *= lrfu_step_mul;
        if (lrfu_scale > 1e100)
        {
            constexpr double kRenorm = 1e-100;
            lrfu_scale *= kRenorm;
            for (double &s : expert_scaled_score)
                s *= kRenorm;
        }
        if (fidx < expert_scaled_score.size())
            expert_scaled_score[fidx] += weight * lrfu_scale;
    }

    void touchResidentSlot(ExpertSlot &slot, bool allow_promote_to_protected) noexcept
    {
        slot.last_touch = lrfu_clock;
        auto &pool = class_pools[slot.class_idx];
        if (slot.in_protected)
        {
            lruPushHead(pool, slot, /*to_protected=*/true);
        }
        else if (allow_promote_to_protected && pool.protected_limit > 0)
        {
            lruPushHead(pool, slot, /*to_protected=*/true);
            demoteProtectedTailIfOverLimit(pool);
        }
        else
        {
            lruPushHead(pool, slot, /*to_protected=*/false);
        }
    }

    [[nodiscard]] std::size_t flatIndex(int layer_idx, int expert_id) const
    {
        const auto it = layer_to_compact.find(layer_idx);
        if (it == layer_to_compact.end())
            throw std::invalid_argument("Layer " + std::to_string(layer_idx) + " is not managed by MoE storage cache");
        const auto compact = it->second;
        const auto &spec = geometry.layers()[compact];
        if (expert_id < 0 || expert_id >= spec.num_experts)
            throw std::invalid_argument("Expert ID out of bounds in MoE storage cache");
        return layer_lookup_base[compact] + static_cast<std::size_t>(expert_id);
    }

    /**
     * @brief Select and detach a victim slot from @p pool using exact Phase-Aware LRFU (caller holds mutex).
     *
     * Minimizes `decayed_frequency(slot) - beta * d_ahead(L_slot, L_cur) / N_layers`, where
     * `d_ahead` is the cyclic forward-pass distance in `[1, N_layers]` (`L_cur + 1 -> 1` protected,
     * `L_cur - 1 -> N_layers - 1` evicted first). This prevents Belady cyclic thrashing when cache
     * capacity is smaller than one forward-pass expert working set (e.g., DSpark verifier sweeps).
     */
    std::optional<std::uint32_t> tryAcquireVictimSlotLocked(
        std::uint32_t class_idx,
        int request_layer_idx,
        int request_expert_id,
        bool for_speculative,
        const std::unordered_set<ExpertKey, ExpertKeyHash> *protected_batch_keys) noexcept
    {
        auto &pool = class_pools[class_idx];
        if (!pool.free_slots.empty())
        {
            const std::uint32_t idx = pool.free_slots.back();
            pool.free_slots.pop_back();
            return idx;
        }

        const auto isProtectedByBatch = [&](const ExpertSlot &s) -> bool
        {
            if (!protected_batch_keys || s.layer_idx < 0)
                return false;
            return protected_batch_keys->count(ExpertKey{s.layer_idx, s.expert_id}) > 0u;
        };

        const std::size_t num_layers = std::max<std::size_t>(1u, geometry.layers().size());
        const auto cur_it = layer_to_compact.find(request_layer_idx);
        const std::size_t cur_compact = (cur_it != layer_to_compact.end()) ? cur_it->second : 0u;
        const double inv_scale = 1.0 / lrfu_scale;
        const double phase_pen_scale = lrfu_phase_beta / static_cast<double>(num_layers);

        std::int32_t best_victim = -1;
        double best_rank = std::numeric_limits<double>::infinity();
        std::size_t best_d_ahead = 0u;
        std::uint64_t best_touch = 0u;
        bool best_is_unverified_spec = false;

        for (std::uint32_t offset = 0u; offset < pool.slot_count; ++offset)
        {
            const std::uint32_t sidx = pool.first_slot + offset;
            const auto &s = slots[sidx];
            if (s.pin_count > 0 || s.layer_idx < 0 || isProtectedByBatch(s))
                continue;

            const std::size_t d_ahead =
                (num_layers <= 1u)
                    ? 1u
                    : (((s.compact_layer + num_layers - cur_compact - 1u) % num_layers) + 1u);
            const double true_s =
                (s.flat_idx < expert_scaled_score.size())
                    ? (expert_scaled_score[s.flat_idx] * inv_scale)
                    : 0.0;
            const bool is_unverified_spec =
                for_speculative && s.loaded_by_speculative && !s.ever_demanded && s.layer_idx != request_layer_idx;
            const double rank = is_unverified_spec
                                    ? (-1e9 - static_cast<double>(d_ahead))
                                    : (true_s - phase_pen_scale * static_cast<double>(d_ahead));

            bool better = false;
            if (best_victim < 0)
            {
                better = true;
            }
            else if (rank < best_rank - 1e-12)
            {
                better = true;
            }
            else if (std::abs(rank - best_rank) <= 1e-12)
            {
                // Tie-break: evict layer furthest ahead in the cyclic pass (L_cur - 1 first),
                // then MRU-behind so upcoming layers stay protected.
                if (d_ahead > best_d_ahead || (d_ahead == best_d_ahead && s.last_touch > best_touch))
                    better = true;
            }

            if (better)
            {
                best_victim = static_cast<std::int32_t>(sidx);
                best_rank = rank;
                best_d_ahead = d_ahead;
                best_touch = s.last_touch;
                best_is_unverified_spec = is_unverified_spec;
            }
        }

        if (best_victim < 0)
        {
            if (for_speculative)
                ++counters.admission_rejections;
            return std::nullopt;
        }

        if (for_speculative && !best_is_unverified_spec)
        {
            // Non-polluting speculative admission: allow recycling cold/just-finished experts
            // for layer L+1 without ever evicting hot multi-hit core experts.
            double cand_true_s = 0.0;
            if (cur_it != layer_to_compact.end() && request_expert_id >= 0)
            {
                const std::size_t cand_fidx =
                    layer_lookup_base[cur_compact] + static_cast<std::size_t>(request_expert_id);
                if (cand_fidx < expert_scaled_score.size())
                    cand_true_s = expert_scaled_score[cand_fidx] * inv_scale;
            }
            if ((cand_true_s + 0.85) < best_rank)
            {
                ++counters.admission_rejections;
                return std::nullopt;
            }
        }

        detachVictimLocked(pool, slots[static_cast<std::size_t>(best_victim)]);
        return static_cast<std::uint32_t>(best_victim);
    }

    void detachVictimLocked(ClassPool &pool, ExpertSlot &victim) noexcept
    {
        lruRemove(pool, victim);
        if (victim.layer_idx >= 0 && victim.expert_id >= 0)
        {
            if (victim.loaded_by_speculative && !victim.ever_demanded)
                ++counters.prefetch_speculative_wasted;
            const auto it = layer_to_compact.find(victim.layer_idx);
            if (it != layer_to_compact.end())
            {
                const std::size_t idx =
                    layer_lookup_base[it->second] + static_cast<std::size_t>(victim.expert_id);
                if (idx < expert_to_slot.size() &&
                    expert_to_slot[idx] == static_cast<std::int32_t>(victim.slot_index))
                {
                    expert_to_slot[idx] = -1;
                }
            }
            ++counters.evictions;
            if (counters.resident_slots > 0)
                --counters.resident_slots;
        }
        victim.layer_idx = -1;
        victim.expert_id = -1;
        victim.compact_layer = 0u;
        victim.flat_idx = 0u;
        victim.last_touch = 0u;
        victim.loaded_by_speculative = false;
        victim.ever_demanded = false;
    }

    // ---- Disk Read + In-Place Repack (runs WITHOUT holding mutex) -----------

    void readRawMatrix(
        const std::string &tensor_name,
        const std::optional<IModelLoader::NativeWeightSourceFileLocation> &file_loc,
        int layer_idx,
        int expert_id,
        const char *role,
        int n,
        int k,
        std::size_t raw_bytes,
        WorkerScratch &scratch,
        std::span<const std::byte> &out_raw_slice,
        std::uint64_t &io_ns_accum,
        std::uint64_t &bytes_read_accum)
    {
        if (fault_injector)
            fault_injector(layer_idx, expert_id, role);

        const auto t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32)
        if (file_loc && !file_loc->file_path.empty())
        {
            const auto it = open_files.find(file_loc->file_path);
            if (it != open_files.end() && it->second.fd >= 0)
            {
                const std::uint64_t exact_offset =
                    file_loc->data_offset + static_cast<std::uint64_t>(expert_id) * static_cast<std::uint64_t>(raw_bytes);
                const std::uint64_t aligned_off =
                    it->second.direct_io ? (exact_offset & ~static_cast<std::uint64_t>(kDirectIOAlignment - 1u))
                                         : exact_offset;
                const std::size_t head_pad = static_cast<std::size_t>(exact_offset - aligned_off);
                const std::size_t read_len =
                    it->second.direct_io ? roundUp(head_pad + raw_bytes, kDirectIOAlignment)
                                         : raw_bytes;
                if (read_len > scratch.read_buf.size())
                    throw std::runtime_error("MoE storage cache staging buffer too small for aligned read");
                preadAllExact(it->second.fd, scratch.read_buf.data(), read_len, aligned_off, file_loc->file_path);
                if (!it->second.direct_io)
                {
#if defined(POSIX_FADV_DONTNEED)
                    (void)::posix_fadvise(
                        it->second.fd,
                        static_cast<off_t>(aligned_off),
                        static_cast<off_t>(read_len),
                        POSIX_FADV_DONTNEED);
#endif
                }
                const auto t1 = std::chrono::steady_clock::now();
                io_ns_accum += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                bytes_read_accum += read_len;
                out_raw_slice = {
                    reinterpret_cast<const std::byte *>(scratch.read_buf.data() + head_pad),
                    raw_bytes};
                return;
            }
        }
#else
        (void)file_loc;
#endif
        // Fallback for non-file-backed / mock IModelLoader implementations.
        if (raw_bytes > scratch.read_buf.size())
            throw std::runtime_error("MoE storage cache staging buffer too small for loader read");
        NativeWeightSourceWindow window;
        window.original_expert = static_cast<std::size_t>(expert_id);
        window.selected_expert_ordinal = static_cast<std::size_t>(expert_id);
        window.first_row = 0u;
        window.rows = static_cast<std::size_t>(n);
        window.first_column = 0u;
        window.columns = static_cast<std::size_t>(k);
        window.native_row_bytes = raw_bytes / static_cast<std::size_t>(n);
        std::span<std::byte> dst{
            reinterpret_cast<std::byte *>(scratch.read_buf.data()), raw_bytes};
        loader.readNativeWeightSourceWindow(tensor_name, window, dst);
        const auto t1 = std::chrono::steady_clock::now();
        io_ns_accum += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        bytes_read_accum += raw_bytes;
        out_raw_slice = dst;
    }

    void materializeMatrixIntoSlot(
        PreallocatedMatrixSlot &mat_slot,
        const std::string &tensor_name,
        const std::optional<IModelLoader::NativeWeightSourceFileLocation> &file_loc,
        int layer_idx,
        int expert_id,
        const char *role,
        std::size_t raw_bytes,
        WorkerScratch &scratch,
        std::uint64_t &io_ns_accum,
        std::uint64_t &repack_ns_accum,
        std::uint64_t &bytes_read_accum)
    {
        std::span<const std::byte> raw_slice;
        readRawMatrix(
            tensor_name, file_loc, layer_idx, expert_id, role,
            mat_slot.n, mat_slot.k, raw_bytes, scratch, raw_slice, io_ns_accum, bytes_read_accum);

        repackRawIntoSlot(mat_slot, raw_slice, scratch.repack_buf, repack_ns_accum);
    }

    static void repackRawIntoSlot(
        PreallocatedMatrixSlot &mat_slot,
        std::span<const std::byte> raw_slice,
        AlignedVector<std::uint8_t> &repack_buf,
        std::uint64_t &repack_ns_accum)
    {
        const auto r0 = std::chrono::steady_clock::now();
        if (mat_slot.native_kernel)
        {
            std::span<std::byte> repack_span{
                reinterpret_cast<std::byte *>(repack_buf.data()),
                repack_buf.size()};
            mat_slot.native_kernel->repackInPlaceFromRawNative(
                mat_slot.type, mat_slot.n, mat_slot.k, raw_slice, repack_span, /*allow_omp=*/false);
        }
        else if (mat_slot.floating_tensor && mat_slot.floating_tensor->raw_mutable_data())
        {
            std::memcpy(mat_slot.floating_tensor->raw_mutable_data(), raw_slice.data(), raw_slice.size());
        }
        else
        {
            throw std::logic_error("MoE storage slot missing preallocated destination kernel/tensor");
        }
        const auto r1 = std::chrono::steady_clock::now();
        repack_ns_accum += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(r1 - r0).count());
    }

    AlignedVector<std::uint8_t> &ringReadBufferAt(std::size_t idx) noexcept
    {
        if (idx < worker_scratches.size())
            return worker_scratches[idx].read_buf;
        return extra_ring_read_bufs[idx - worker_scratches.size()];
    }

    std::size_t totalRingReadBuffers() const noexcept
    {
        return worker_scratches.size() + extra_ring_read_bufs.size();
    }

    void finalizeJobLocked(
        const std::shared_ptr<InflightJob> &job,
        bool ok,
        const std::string &err,
        std::uint64_t io_ns,
        std::uint64_t repack_ns,
        std::uint64_t bytes_read)
    {
        auto &slot = slots[job->slot_index];
        auto &pool = class_pools[slot.class_idx];
        counters.storage_io_wait_ns += io_ns;
        counters.storage_repack_ns += repack_ns;
        counters.storage_bytes_read += bytes_read;

        if (ok)
        {
            counters.storage_reads += 1u;
            counters.promotions += 1u;
            const std::size_t compact = layer_to_compact.at(job->layer_idx);
            const std::size_t fidx = layer_lookup_base[compact] + static_cast<std::size_t>(job->expert_id);
            slot.layer_idx = job->layer_idx;
            slot.expert_id = job->expert_id;
            slot.compact_layer = compact;
            slot.flat_idx = fidx;
            slot.last_touch = lrfu_clock;
            slot.loaded_by_speculative = job->is_speculative && !job->promoted_to_demand;
            slot.ever_demanded = (!job->is_speculative && !job->is_exact_prefetch) || job->promoted_to_demand;

            expert_to_slot[fidx] = static_cast<std::int32_t>(slot.slot_index);
            ++counters.resident_slots;

            // Insert into Probation (or promote if hot on demand).
            lruPushHead(pool, slot, /*to_protected=*/false);

            // Release the job's own inflight load pin. If a demand caller pinned
            // this job, caller keeps its own pin until compute finishes.
            if (slot.pin_count > 0)
            {
                --slot.pin_count;
                if (slot.pin_count == 0 && counters.pinned_slots > 0)
                    --counters.pinned_slots;
            }
            job->done = true;
        }
        else
        {
            // Fatal storage error: poison cache permanently (Issue #76 invariant).
            ++counters.storage_io_errors;
            poisoned = true;
            counters.poisoned = true;
            if (poison_error.empty())
                poison_error = err;
            job->failed = true;
            job->error_msg = err;
            job->done = true;

            // Return unusable slot to free list and release its load pin.
            slot.layer_idx = -1;
            slot.expert_id = -1;
            if (slot.pin_count > 0)
            {
                --slot.pin_count;
                if (slot.pin_count == 0 && counters.pinned_slots > 0)
                    --counters.pinned_slots;
            }
            pool.free_slots.push_back(slot.slot_index);
        }

        inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
    }

    void executeJob(const std::shared_ptr<InflightJob> &job, WorkerScratch &scratch)
    {
        std::uint64_t io_ns = 0u;
        std::uint64_t repack_ns = 0u;
        std::uint64_t bytes_read = 0u;
        bool ok = true;
        std::string err;

        try
        {
            const std::size_t compact = layer_to_compact.at(job->layer_idx);
            const auto &spec = geometry.layers()[compact];
            auto &slot = slots[job->slot_index];

            materializeMatrixIntoSlot(
                slot.gate, spec.gate_name, spec.gate_file, job->layer_idx, job->expert_id,
                "gate", spec.gate_raw_bytes_per_expert, scratch, io_ns, repack_ns, bytes_read);
            materializeMatrixIntoSlot(
                slot.up, spec.up_name, spec.up_file, job->layer_idx, job->expert_id,
                "up", spec.up_raw_bytes_per_expert, scratch, io_ns, repack_ns, bytes_read);
            materializeMatrixIntoSlot(
                slot.down, spec.down_name, spec.down_file, job->layer_idx, job->expert_id,
                "down", spec.down_raw_bytes_per_expert, scratch, io_ns, repack_ns, bytes_read);
        }
        catch (const std::exception &ex)
        {
            ok = false;
            err = ex.what();
        }
        catch (...)
        {
            ok = false;
            err = "Unknown fatal error reading routed expert from storage";
        }

        {
            std::lock_guard<std::mutex> lock(mutex);
            finalizeJobLocked(job, ok, err, io_ns, repack_ns, bytes_read);
        }
        completion_cv.notify_all();
    }

    void ioRingWorkerLoop()
    {
        const std::size_t ring_buf_count = totalRingReadBuffers();
        // Batch up to 32 experts (96 offset-sorted matrices) in one unbroken sliding-window
        // NVMe sweep while keeping speculative batches small so demand misses preempt quickly.
        const std::size_t max_exact_jobs = std::max<std::size_t>(32u, ring_buf_count);
        const std::size_t max_spec_jobs = std::min<std::size_t>(4u, std::max<std::size_t>(1u, ring_buf_count / 3u));
        auto &repack_buf = worker_scratches[0].repack_buf;

        std::vector<std::uint8_t *> ring_buf_pool;
        ring_buf_pool.reserve(ring_buf_count);
        for (std::size_t i = 0u; i < ring_buf_count; ++i)
            ring_buf_pool.push_back(ringReadBufferAt(i).data());

        struct MatrixReadTask
        {
            std::size_t job_idx = 0u;
            PreallocatedMatrixSlot *mat_slot = nullptr;
            int fd = -1;
            bool direct_io = false;
            std::uint64_t aligned_off = 0u;
            std::size_t head_pad = 0u;
            std::size_t read_len = 0u;
            std::size_t raw_bytes = 0u;
            std::string file_path;
        };

        std::vector<std::shared_ptr<InflightJob>> batch_jobs;
        std::vector<MatrixReadTask> ring_tasks;
        std::vector<DirectIOReadOp> ring_ops;
        batch_jobs.reserve(max_exact_jobs);
        ring_tasks.reserve(max_exact_jobs * 3u);
        ring_ops.reserve(max_exact_jobs * 3u);

        for (;;)
        {
            batch_jobs.clear();
            {
                std::unique_lock<std::mutex> lock(mutex);
                worker_cv.wait(lock, [&]()
                {
                    return stop_requested || !exact_queue.empty() || !speculative_queue.empty();
                });
                if (stop_requested && exact_queue.empty() && speculative_queue.empty())
                    return;

                // Strict priority: batch exact/demand jobs together up to full ring sweep;
                // only take small speculative batches when exact_queue is empty.
                if (!exact_queue.empty())
                {
                    while (!exact_queue.empty() && batch_jobs.size() < max_exact_jobs)
                    {
                        batch_jobs.push_back(std::move(exact_queue.front()));
                        exact_queue.pop_front();
                    }
                }
                else
                {
                    while (!speculative_queue.empty() && batch_jobs.size() < max_spec_jobs)
                    {
                        batch_jobs.push_back(std::move(speculative_queue.front()));
                        speculative_queue.pop_front();
                    }
                }

                if (poisoned)
                {
                    for (auto &job : batch_jobs)
                    {
                        if (!job)
                            continue;
                        auto &slot = slots[job->slot_index];
                        auto &pool = class_pools[slot.class_idx];
                        if (slot.pin_count > 0)
                        {
                            --slot.pin_count;
                            if (slot.pin_count == 0 && counters.pinned_slots > 0)
                                --counters.pinned_slots;
                        }
                        pool.free_slots.push_back(slot.slot_index);
                        job->failed = true;
                        job->error_msg = poison_error;
                        job->done = true;
                        inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
                    }
                    completion_cv.notify_all();
                    continue;
                }

                for (auto &job : batch_jobs)
                {
                    if (job)
                        job->started = true;
                }
            }

            if (batch_jobs.empty())
                continue;

            const std::size_t nj = batch_jobs.size();
            std::vector<int> remaining_mats(nj, 3);
            std::vector<bool> job_failed(nj, false);
            std::vector<bool> job_published(nj, false);
            std::vector<std::string> job_err(nj);
            std::vector<std::uint64_t> job_repack_ns(nj, 0u);
            std::vector<std::uint64_t> job_bytes(nj, 0u);
            std::vector<std::uint64_t> job_fallback_io_ns(nj, 0u);

            ring_tasks.clear();

            for (std::size_t ji = 0; ji < nj; ++ji)
            {
                const auto &job = batch_jobs[ji];
                try
                {
                    const std::size_t compact = layer_to_compact.at(job->layer_idx);
                    const auto &spec = geometry.layers()[compact];
                    auto &slot = slots[job->slot_index];

                    const auto queueOrFallback = [&](PreallocatedMatrixSlot &mat_slot,
                                                     const std::string &tensor_name,
                                                     const std::optional<IModelLoader::NativeWeightSourceFileLocation> &file_loc,
                                                     const char *role,
                                                     std::size_t raw_bytes)
                    {
                        if (fault_injector)
                            fault_injector(job->layer_idx, job->expert_id, role);
                        if (file_loc && !file_loc->file_path.empty())
                        {
                            const auto it = open_files.find(file_loc->file_path);
                            if (it != open_files.end() && it->second.fd >= 0)
                            {
                                const std::uint64_t exact_off =
                                    file_loc->data_offset +
                                    static_cast<std::uint64_t>(job->expert_id) * static_cast<std::uint64_t>(raw_bytes);
                                const std::uint64_t aligned_off =
                                    it->second.direct_io
                                        ? (exact_off & ~static_cast<std::uint64_t>(kDirectIOAlignment - 1u))
                                        : exact_off;
                                const std::size_t head_pad = static_cast<std::size_t>(exact_off - aligned_off);
                                const std::size_t read_len =
                                    it->second.direct_io
                                        ? roundUp(head_pad + raw_bytes, kDirectIOAlignment)
                                        : raw_bytes;
                                if (read_len > geometry.perWorkerReadBufferBytes())
                                    throw std::runtime_error("MoE storage cache io_uring staging buffer too small");
                                ring_tasks.push_back(MatrixReadTask{
                                    .job_idx = ji,
                                    .mat_slot = &mat_slot,
                                    .fd = it->second.fd,
                                    .direct_io = it->second.direct_io,
                                    .aligned_off = aligned_off,
                                    .head_pad = head_pad,
                                    .read_len = read_len,
                                    .raw_bytes = raw_bytes,
                                    .file_path = file_loc->file_path,
                                });
                                return;
                            }
                        }
                        // Non-file fallback (mock loader): materialize synchronously.
                        materializeMatrixIntoSlot(
                            mat_slot, tensor_name, file_loc, job->layer_idx, job->expert_id, role,
                            raw_bytes, worker_scratches[0], job_fallback_io_ns[ji], job_repack_ns[ji], job_bytes[ji]);
                        --remaining_mats[ji];
                    };

                    queueOrFallback(slot.gate, spec.gate_name, spec.gate_file, "gate", spec.gate_raw_bytes_per_expert);
                    queueOrFallback(slot.up, spec.up_name, spec.up_file, "up", spec.up_raw_bytes_per_expert);
                    queueOrFallback(slot.down, spec.down_name, spec.down_file, "down", spec.down_raw_bytes_per_expert);
                }
                catch (const std::exception &ex)
                {
                    job_failed[ji] = true;
                    job_err[ji] = ex.what();
                }
                catch (...)
                {
                    job_failed[ji] = true;
                    job_err[ji] = "Unknown fatal error preparing routed expert read";
                }
            }

            // Drop any ring tasks belonging to jobs that failed preparation.
            if (!ring_tasks.empty())
            {
                ring_tasks.erase(
                    std::remove_if(ring_tasks.begin(), ring_tasks.end(),
                                   [&](const MatrixReadTask &t) { return job_failed[t.job_idx]; }),
                    ring_tasks.end());

                // Offset-sort all reads by (fd, aligned_off) ascending for optimal NVMe sweep locality!
                std::sort(ring_tasks.begin(), ring_tasks.end(), [](const MatrixReadTask &a, const MatrixReadTask &b) {
                    if (a.fd != b.fd)
                        return a.fd < b.fd;
                    return a.aligned_off < b.aligned_off;
                });
            }

            // Execute all sorted ring tasks in one unbroken sliding-window sweep using the pooled staging buffers.
            std::uint64_t batch_ring_io_ns = 0u;
            if (!ring_tasks.empty())
            {
                const std::size_t total_ops = ring_tasks.size();
                ring_ops.resize(total_ops);
                for (std::size_t i = 0u; i < total_ops; ++i)
                {
                    const auto &t = ring_tasks[i];
                    ring_ops[i] = DirectIOReadOp{
                        .fd = t.fd,
                        .dst = nullptr,
                        .offset = t.aligned_off,
                        .length = t.read_len,
                        .user_data = i,
                    };
                }

                std::uint64_t batch_repack_ns = 0u;
                const auto t0 = std::chrono::steady_clock::now();
                io_ring.executeBatchPooled(ring_ops, ring_buf_pool, [&](std::size_t op_idx, std::uint8_t *buf_ptr, int err_errno) {
                    if (op_idx >= total_ops)
                    {
                        // Fatal io_uring_enter error affects all remaining unpublished jobs.
                        const std::string msg =
                            "MoE storage cache io_uring_enter failed (errno=" + std::to_string(err_errno) + ")";
                        for (std::size_t ji = 0; ji < nj; ++ji)
                        {
                            if (!job_published[ji])
                            {
                                job_failed[ji] = true;
                                if (job_err[ji].empty())
                                    job_err[ji] = msg;
                            }
                        }
                        return;
                    }

                    const auto &t = ring_tasks[op_idx];
                    const std::size_t ji = t.job_idx;
                    if (err_errno != 0)
                    {
                        job_failed[ji] = true;
                        if (job_err[ji].empty())
                        {
                            job_err[ji] = "MoE storage cache io_uring read failed on '" + t.file_path +
                                          "' at offset " + std::to_string(t.aligned_off) +
                                          " (errno=" + std::to_string(err_errno) + ")";
                        }
                        return;
                    }

                    if (!t.direct_io)
                    {
#if defined(POSIX_FADV_DONTNEED)
                        (void)::posix_fadvise(
                            t.fd, static_cast<off_t>(t.aligned_off),
                            static_cast<off_t>(t.read_len), POSIX_FADV_DONTNEED);
#endif
                    }
                    job_bytes[ji] += t.read_len;

                    if (job_failed[ji])
                        return;

                    try
                    {
                        const std::span<const std::byte> raw_slice{
                            reinterpret_cast<const std::byte *>(buf_ptr + t.head_pad),
                            t.raw_bytes};
                        std::uint64_t mat_repack_ns = 0u;
                        repackRawIntoSlot(*t.mat_slot, raw_slice, repack_buf, mat_repack_ns);
                        job_repack_ns[ji] += mat_repack_ns;
                        batch_repack_ns += mat_repack_ns;
                    }
                    catch (const std::exception &ex)
                    {
                        job_failed[ji] = true;
                        job_err[ji] = ex.what();
                        return;
                    }
                    catch (...)
                    {
                        job_failed[ji] = true;
                        job_err[ji] = "Unknown fatal error repacking routed expert";
                        return;
                    }

                    if (--remaining_mats[ji] == 0 && !job_published[ji])
                    {
                        // Stream-publish this completed expert immediately while other CQEs keep arriving!
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            finalizeJobLocked(
                                batch_jobs[ji], /*ok=*/true, {},
                                job_fallback_io_ns[ji], job_repack_ns[ji], job_bytes[ji]);
                            job_published[ji] = true;
                        }
                        completion_cv.notify_all();
                    }
                });
                const auto t1 = std::chrono::steady_clock::now();
                const std::uint64_t batch_wall_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                batch_ring_io_ns += (batch_wall_ns > batch_repack_ns) ? (batch_wall_ns - batch_repack_ns) : 0u;
            }

            // Record net unhidden wall-clock io_uring wait time & publish any remaining jobs (failures or mock-only).
            bool notify_any = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                counters.storage_io_wait_ns += batch_ring_io_ns;
                for (std::size_t ji = 0; ji < nj; ++ji)
                {
                    if (job_published[ji])
                        continue;
                    const bool ok = !job_failed[ji] && remaining_mats[ji] == 0;
                    std::string err = job_err[ji];
                    if (!ok && err.empty())
                        err = "MoE storage cache io_uring batch aborted after fatal I/O error";
                    finalizeJobLocked(
                        batch_jobs[ji], ok, err,
                        job_fallback_io_ns[ji], job_repack_ns[ji], job_bytes[ji]);
                    job_published[ji] = true;
                    notify_any = true;
                }
            }
            if (notify_any)
                completion_cv.notify_all();
        }
    }

    void workerLoop(std::size_t worker_idx)
    {
        auto &scratch = worker_scratches[worker_idx];
        for (;;)
        {
            std::shared_ptr<InflightJob> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                worker_cv.wait(lock, [&]()
                {
                    return stop_requested || !exact_queue.empty() || !speculative_queue.empty();
                });
                if (stop_requested && exact_queue.empty() && speculative_queue.empty())
                    return;

                // Strict priority: always drain exact/demand work before speculative prefetch!
                if (!exact_queue.empty())
                {
                    job = std::move(exact_queue.front());
                    exact_queue.pop_front();
                }
                else if (!speculative_queue.empty())
                {
                    job = std::move(speculative_queue.front());
                    speculative_queue.pop_front();
                }
                if (!job)
                    continue;
                if (poisoned)
                {
                    // Immediately abort queued job if cache was poisoned by a prior fatal error.
                    auto &slot = slots[job->slot_index];
                    auto &pool = class_pools[slot.class_idx];
                    if (slot.pin_count > 0)
                    {
                        --slot.pin_count;
                        if (slot.pin_count == 0 && counters.pinned_slots > 0)
                            --counters.pinned_slots;
                    }
                    pool.free_slots.push_back(slot.slot_index);
                    job->failed = true;
                    job->error_msg = poison_error;
                    job->done = true;
                    inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
                    completion_cv.notify_all();
                    continue;
                }
                job->started = true;
            }
            executeJob(job, scratch);
        }
    }

    void enqueuePrefetchInternal(int layer_idx, std::span<const int> expert_ids, bool is_speculative)
    {
        if (expert_ids.empty())
            return;
        const auto layer_it = layer_to_compact.find(layer_idx);
        if (layer_it == layer_to_compact.end())
            return;
        const std::size_t compact = layer_it->second;
        const std::uint32_t class_idx = static_cast<std::uint32_t>(geometry.layerClassIndices()[compact]);
        const int num_experts = geometry.layers()[compact].num_experts;

        bool queued_any = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (poisoned || stop_requested)
                return;
            // Bound speculative backlog so stale cross-layer guesses never starve upcoming layers.
            const std::size_t max_spec_queue = static_cast<std::size_t>(geometry.policy().io_threads) * 8u;
            for (const int expert_id : expert_ids)
            {
                if (expert_id < 0 || expert_id >= num_experts)
                    continue;
                if (is_speculative && speculative_queue.size() >= max_spec_queue)
                    break;
                const std::size_t fidx = layer_lookup_base[compact] + static_cast<std::size_t>(expert_id);
                if (expert_to_slot[fidx] >= 0)
                    continue; // Already resident in RAM.
                const ExpertKey key{layer_idx, expert_id};
                if (inflight.count(key) > 0u)
                    continue; // Already in-flight.

                const auto victim = tryAcquireVictimSlotLocked(
                    class_idx, layer_idx, expert_id, is_speculative, nullptr);
                if (!victim.has_value())
                    continue; // No free/eligible slot available right now; skip speculative prefetch cleanly.

                auto &slot = slots[*victim];
                if (slot.pin_count == 0)
                    ++counters.pinned_slots;
                ++slot.pin_count; // Held by inflight load until executeJob completes.

                auto job = std::make_shared<InflightJob>();
                job->layer_idx = layer_idx;
                job->expert_id = expert_id;
                job->slot_index = *victim;
                job->is_speculative = is_speculative;
                job->is_exact_prefetch = !is_speculative;

                inflight.emplace(key, job);
                if (is_speculative)
                {
                    speculative_queue.push_back(std::move(job));
                    ++counters.prefetch_speculative_issued;
                }
                else
                {
                    exact_queue.push_back(std::move(job));
                    ++counters.prefetch_exact_issued;
                }
                queued_any = true;
            }
        }
        if (queued_any)
            worker_cv.notify_all();
    }

    void unpinSlots(const std::vector<std::uint32_t> &slot_indices) noexcept
    {
        if (slot_indices.empty())
            return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const std::uint32_t idx : slot_indices)
            {
                auto &slot = slots[idx];
                if (slot.pin_count > 0)
                {
                    --slot.pin_count;
                    if (slot.pin_count == 0 && counters.pinned_slots > 0)
                        --counters.pinned_slots;
                }
            }
        }
        completion_cv.notify_all();
    }
};

// =============================================================================
// PinnedExpertBatch RAII
// =============================================================================

CpuRoutedExpertStorageCache::PinnedExpertBatch::PinnedExpertBatch(
    std::shared_ptr<Impl> owner,
    std::vector<std::uint32_t> slot_indices,
    std::vector<PinnedRoutedExpertTriple> triples) noexcept
    : owner_(std::move(owner)),
      slot_indices_(std::move(slot_indices)),
      triples_(std::move(triples))
{}

CpuRoutedExpertStorageCache::PinnedExpertBatch::~PinnedExpertBatch()
{
    release();
}

CpuRoutedExpertStorageCache::PinnedExpertBatch::PinnedExpertBatch(PinnedExpertBatch &&other) noexcept
    : owner_(std::move(other.owner_)),
      slot_indices_(std::move(other.slot_indices_)),
      triples_(std::move(other.triples_))
{
    other.slot_indices_.clear();
    other.triples_.clear();
}

CpuRoutedExpertStorageCache::PinnedExpertBatch &
CpuRoutedExpertStorageCache::PinnedExpertBatch::operator=(PinnedExpertBatch &&other) noexcept
{
    if (this != &other)
    {
        release();
        owner_ = std::move(other.owner_);
        slot_indices_ = std::move(other.slot_indices_);
        triples_ = std::move(other.triples_);
        other.slot_indices_.clear();
        other.triples_.clear();
    }
    return *this;
}

void CpuRoutedExpertStorageCache::PinnedExpertBatch::release() noexcept
{
    if (owner_ && !slot_indices_.empty())
        owner_->unpinSlots(slot_indices_);
    slot_indices_.clear();
    triples_.clear();
    owner_.reset();
}

// =============================================================================
// PendingExpertBatch RAII
// =============================================================================

struct CpuRoutedExpertStorageCache::PendingExpertBatch::State
{
    std::shared_ptr<Impl> owner;
    std::vector<int> expert_ids;
    std::vector<std::uint32_t> slot_indices;
    std::vector<std::shared_ptr<Impl::InflightJob>> jobs;
};

CpuRoutedExpertStorageCache::PendingExpertBatch::PendingExpertBatch() noexcept = default;

CpuRoutedExpertStorageCache::PendingExpertBatch::PendingExpertBatch(std::unique_ptr<State> state) noexcept
    : state_(std::move(state))
{}

CpuRoutedExpertStorageCache::PendingExpertBatch::~PendingExpertBatch()
{
    release();
}

CpuRoutedExpertStorageCache::PendingExpertBatch::PendingExpertBatch(PendingExpertBatch &&other) noexcept = default;

CpuRoutedExpertStorageCache::PendingExpertBatch &
CpuRoutedExpertStorageCache::PendingExpertBatch::operator=(PendingExpertBatch &&other) noexcept
{
    if (this != &other)
    {
        release();
        state_ = std::move(other.state_);
    }
    return *this;
}

bool CpuRoutedExpertStorageCache::PendingExpertBatch::empty() const noexcept
{
    return !state_ || state_->jobs.empty();
}

void CpuRoutedExpertStorageCache::PendingExpertBatch::release() noexcept
{
    if (state_ && state_->owner && !state_->slot_indices.empty())
        state_->owner->unpinSlots(state_->slot_indices);
    state_.reset();
}

CpuRoutedExpertStorageCache::PinnedExpertBatch CpuRoutedExpertStorageCache::PendingExpertBatch::wait()
{
    if (!state_ || state_->jobs.empty())
    {
        release();
        return PinnedExpertBatch{};
    }
    auto st = std::move(state_);
    auto owner = st->owner;
    try
    {
        std::unique_lock<std::mutex> lock(owner->mutex);
        for (const auto &job : st->jobs)
        {
            owner->completion_cv.wait(lock, [&]() { return job->done || owner->poisoned; });
            if (job->failed)
                throw std::runtime_error("MoE storage cache fatal read error: " + job->error_msg);
            if (owner->poisoned && !job->done)
                throw std::runtime_error("MoE storage cache poisoned: " + owner->poison_error);
        }
    }
    catch (...)
    {
        owner->unpinSlots(st->slot_indices);
        throw;
    }

    std::vector<PinnedRoutedExpertTriple> triples;
    triples.reserve(st->expert_ids.size());
    for (std::size_t i = 0; i < st->expert_ids.size(); ++i)
    {
        const auto &slot = owner->slots[st->slot_indices[i]];
        triples.push_back(PinnedRoutedExpertTriple{
            .expert_id = st->expert_ids[i],
            .gate = slot.gate.kernel.get(),
            .up = slot.up.kernel.get(),
            .down = slot.down.kernel.get(),
        });
    }
    return PinnedExpertBatch(std::move(owner), std::move(st->slot_indices), std::move(triples));
}

// =============================================================================
// CpuRoutedExpertStorageCache public methods
// =============================================================================

CpuRoutedExpertStorageCache::CpuRoutedExpertStorageCache(std::shared_ptr<Impl> impl) noexcept
    : impl_(std::move(impl))
{}

CpuRoutedExpertStorageCache::~CpuRoutedExpertStorageCache()
{
    if (impl_)
    {
        if (!impl_->perf_published)
            publishPerfStats();
        const auto s = stats();
        if (s.totalHits() > 0u || s.totalMisses() > 0u || s.storage_reads > 0u)
        {
            const double read_gib = static_cast<double>(s.storage_bytes_read) / (1024.0 * 1024.0 * 1024.0);
            const double io_wait_ms = static_cast<double>(s.storage_io_wait_ns) / 1e6;
            const double repack_ms = static_cast<double>(s.storage_repack_ns) / 1e6;
            const double eff_gbps = (io_wait_ms > 0.0)
                ? (static_cast<double>(s.storage_bytes_read) / (io_wait_ms * 1e6))
                : 0.0;
            LOG_INFO("[MoEStorageCache] Summary: backend=" << (s.io_ring_active ? "io_uring" : "pread")
                     << "(qd=" << s.io_ring_queue_depth << ")"
                     << " hits=" << s.totalHits()
                     << " misses=" << s.totalMisses()
                     << " (prefill=" << s.cache_hits_prefill << "/" << (s.cache_hits_prefill + s.cache_misses_prefill)
                     << " decode=" << s.cache_hits_decode << "/" << (s.cache_hits_decode + s.cache_misses_decode)
                     << " verifier=" << s.cache_hits_verifier << "/" << (s.cache_hits_verifier + s.cache_misses_verifier) << ")"
                     << " reads=" << s.storage_reads
                     << " bytes_read_gib=" << read_gib
                     << " eff_io_gbps=" << eff_gbps
                     << " evictions=" << s.evictions
                     << " wave_splits=" << s.working_floor_wave_splits
                     << " prefetch_exact=" << s.prefetch_exact_issued
                     << "/" << s.prefetch_exact_hits
                     << " prefetch_spec=" << s.prefetch_speculative_issued
                     << "/" << s.prefetch_speculative_hits
                     << " wasted=" << s.prefetch_speculative_wasted
                     << " io_wait_ms=" << io_wait_ms
                     << " repack_ms=" << repack_ms);
        }
    }
}

std::shared_ptr<CpuRoutedExpertStorageCache> CpuRoutedExpertStorageCache::create(
    IModelLoader &loader,
    CpuRoutedExpertStorageCacheGeometry geometry,
    std::shared_ptr<PhysicalMemoryAuthority> authority,
    DeviceId device)
{
    auto impl = std::make_shared<Impl>(loader, std::move(geometry), std::move(authority), device);
    return std::shared_ptr<CpuRoutedExpertStorageCache>(new CpuRoutedExpertStorageCache(std::move(impl)));
}

bool CpuRoutedExpertStorageCache::managesLayer(int layer_idx) const noexcept
{
    return impl_ && impl_->layer_to_compact.count(layer_idx) > 0u;
}

std::size_t CpuRoutedExpertStorageCache::maxBatchPinSlots(int layer_idx) const noexcept
{
    if (!impl_)
        return 0u;
    const auto it = impl_->layer_to_compact.find(layer_idx);
    if (it == impl_->layer_to_compact.end())
        return 0u;
    const std::size_t cls_idx = impl_->geometry.layerClassIndices()[it->second];
    return impl_->geometry.classes()[cls_idx].admitted_slots;
}

CpuRoutedExpertStorageCache::SplitExpertAcquisition CpuRoutedExpertStorageCache::acquireLayerExpertsSplit(
    int layer_idx,
    std::span<const int> active_experts,
    CpuRoutedExpertAccessPhase phase)
{
    if (!impl_)
        throw std::logic_error("CpuRoutedExpertStorageCache is null");
    if (active_experts.empty())
        return SplitExpertAcquisition{};

    const auto layer_it = impl_->layer_to_compact.find(layer_idx);
    if (layer_it == impl_->layer_to_compact.end())
        throw std::invalid_argument("Layer " + std::to_string(layer_idx) + " is not managed by storage cache");
    const std::size_t compact = layer_it->second;
    const std::uint32_t class_idx = static_cast<std::uint32_t>(impl_->geometry.layerClassIndices()[compact]);
    const std::size_t class_capacity = impl_->geometry.classes()[class_idx].admitted_slots;

    std::vector<int> unique_experts;
    unique_experts.reserve(active_experts.size());
    std::unordered_set<ExpertKey, ExpertKeyHash> batch_keys;
    batch_keys.reserve(active_experts.size() * 2u);
    for (const int eid : active_experts)
    {
        if (batch_keys.emplace(ExpertKey{layer_idx, eid}).second)
            unique_experts.push_back(eid);
    }
    if (unique_experts.size() > class_capacity)
    {
        throw std::invalid_argument(
            "acquireLayerExpertsSplit batch size (" + std::to_string(unique_experts.size()) +
            ") exceeds class slot capacity (" + std::to_string(class_capacity) +
            "); caller must chunk prefill waves to maxBatchPinSlots()");
    }

    std::vector<std::uint32_t> hit_slots;
    std::vector<int> hit_eids;
    hit_slots.reserve(unique_experts.size());
    hit_eids.reserve(unique_experts.size());

    auto pending_state = std::make_unique<PendingExpertBatch::State>();
    pending_state->owner = impl_;

    const auto recordHit = [&]() noexcept
    {
        switch (phase)
        {
        case CpuRoutedExpertAccessPhase::Prefill: ++impl_->counters.cache_hits_prefill; break;
        case CpuRoutedExpertAccessPhase::Decode: ++impl_->counters.cache_hits_decode; break;
        case CpuRoutedExpertAccessPhase::Verifier: ++impl_->counters.cache_hits_verifier; break;
        }
    };
    const auto recordMiss = [&]() noexcept
    {
        switch (phase)
        {
        case CpuRoutedExpertAccessPhase::Prefill: ++impl_->counters.cache_misses_prefill; break;
        case CpuRoutedExpertAccessPhase::Decode: ++impl_->counters.cache_misses_decode; break;
        case CpuRoutedExpertAccessPhase::Verifier: ++impl_->counters.cache_misses_verifier; break;
        }
    };

    auto cleanupAllPins = [&]() noexcept
    {
        std::vector<std::uint32_t> held = hit_slots;
        if (pending_state)
        {
            held.insert(held.end(), pending_state->slot_indices.begin(), pending_state->slot_indices.end());
        }
        impl_->unpinSlots(held);
    };

    try
    {
        std::unique_lock<std::mutex> lock(impl_->mutex);
        if (impl_->poisoned)
            throw std::runtime_error("MoE storage cache is poisoned after fatal I/O failure: " + impl_->poison_error);

        if (impl_->trace_file.is_open())
        {
            const std::uint64_t step = ++impl_->trace_step;
            const char *phase_str = toString(phase);
            for (const int eid : unique_experts)
                impl_->trace_file << step << ',' << phase_str << ',' << layer_idx << ',' << class_idx << ',' << eid << '\n';
        }

        const bool allow_protected_promotion = (phase != CpuRoutedExpertAccessPhase::Prefill);
        std::vector<int> miss_eids;
        for (const int eid : unique_experts)
        {
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);
            impl_->recordExpertAccessLocked(fidx);

            const std::int32_t sidx = impl_->expert_to_slot[fidx];
            if (sidx >= 0)
            {
                auto &slot = impl_->slots[static_cast<std::size_t>(sidx)];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count;
                if (slot.loaded_by_speculative && !slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_speculative_hits;
                    slot.ever_demanded = true;
                }
                else if (!slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_exact_hits;
                    slot.ever_demanded = true;
                }
                impl_->touchResidentSlot(slot, allow_protected_promotion);
                hit_slots.push_back(static_cast<std::uint32_t>(sidx));
                hit_eids.push_back(eid);
                recordHit();
            }
            else
            {
                miss_eids.push_back(eid);
            }
        }

        bool woke_workers = false;
        for (const int eid : miss_eids)
        {
            const ExpertKey key{layer_idx, eid};
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);
            if (impl_->expert_to_slot[fidx] >= 0)
            {
                const std::uint32_t sidx = static_cast<std::uint32_t>(impl_->expert_to_slot[fidx]);
                auto &slot = impl_->slots[sidx];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count;
                if (slot.loaded_by_speculative && !slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_speculative_hits;
                    slot.ever_demanded = true;
                }
                else if (!slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_exact_hits;
                    slot.ever_demanded = true;
                }
                impl_->touchResidentSlot(slot, allow_protected_promotion);
                hit_slots.push_back(sidx);
                hit_eids.push_back(eid);
                recordHit();
                continue;
            }

            if (auto inf_it = impl_->inflight.find(key); inf_it != impl_->inflight.end())
            {
                auto job = inf_it->second;
                job->promoted_to_demand = true;
                ++impl_->counters.prefetch_inflight_joins;
                if (job->is_speculative)
                    ++impl_->counters.prefetch_speculative_hits;
                else if (job->is_exact_prefetch)
                    ++impl_->counters.prefetch_exact_hits;
                auto &slot = impl_->slots[job->slot_index];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count;
                pending_state->expert_ids.push_back(eid);
                pending_state->slot_indices.push_back(job->slot_index);
                pending_state->jobs.push_back(job);
                recordMiss();
                if (!job->started && job->is_speculative)
                {
                    auto qit = std::find(impl_->speculative_queue.begin(), impl_->speculative_queue.end(), job);
                    if (qit != impl_->speculative_queue.end())
                    {
                        impl_->speculative_queue.erase(qit);
                        impl_->exact_queue.push_front(job);
                        woke_workers = true;
                    }
                }
                continue;
            }

            std::optional<std::uint32_t> victim;
            for (;;)
            {
                if (impl_->poisoned)
                    throw std::runtime_error("MoE storage cache poisoned while waiting for slot: " + impl_->poison_error);
                victim = impl_->tryAcquireVictimSlotLocked(
                    class_idx, layer_idx, eid, /*for_speculative=*/false, &batch_keys);
                if (victim.has_value())
                    break;
                bool reclaimed_spec = false;
                for (auto qit = impl_->speculative_queue.begin(); qit != impl_->speculative_queue.end(); ++qit)
                {
                    auto &spec_job = *qit;
                    if (!spec_job->started &&
                        impl_->slots[spec_job->slot_index].class_idx == class_idx &&
                        !spec_job->promoted_to_demand)
                    {
                        auto stolen = spec_job;
                        impl_->speculative_queue.erase(qit);
                        impl_->inflight.erase(ExpertKey{stolen->layer_idx, stolen->expert_id});
                        auto &s = impl_->slots[stolen->slot_index];
                        if (s.pin_count > 0)
                        {
                            --s.pin_count;
                            if (s.pin_count == 0 && impl_->counters.pinned_slots > 0)
                                --impl_->counters.pinned_slots;
                        }
                        stolen->done = true;
                        if (s.pin_count == 0)
                        {
                            victim = stolen->slot_index;
                            reclaimed_spec = true;
                            break;
                        }
                    }
                }
                if (reclaimed_spec)
                    break;
                if (woke_workers)
                {
                    impl_->worker_cv.notify_all();
                    woke_workers = false;
                }
                impl_->completion_cv.wait(lock);
            }

            auto &slot = impl_->slots[*victim];
            if (slot.pin_count == 0)
                ++impl_->counters.pinned_slots;
            slot.pin_count += 2u;
            recordMiss();

            auto job = std::make_shared<Impl::InflightJob>();
            job->layer_idx = layer_idx;
            job->expert_id = eid;
            job->slot_index = *victim;
            job->is_speculative = false;
            job->is_exact_prefetch = false;
            job->promoted_to_demand = true;

            impl_->inflight.emplace(key, job);
            impl_->exact_queue.push_front(job);
            pending_state->expert_ids.push_back(eid);
            pending_state->slot_indices.push_back(*victim);
            pending_state->jobs.push_back(std::move(job));
            woke_workers = true;
        }

        if (woke_workers)
            impl_->worker_cv.notify_all();
    }
    catch (...)
    {
        cleanupAllPins();
        throw;
    }

    std::vector<PinnedRoutedExpertTriple> hit_triples;
    hit_triples.reserve(hit_eids.size());
    for (std::size_t i = 0; i < hit_eids.size(); ++i)
    {
        const auto &slot = impl_->slots[hit_slots[i]];
        hit_triples.push_back(PinnedRoutedExpertTriple{
            .expert_id = hit_eids[i],
            .gate = slot.gate.kernel.get(),
            .up = slot.up.kernel.get(),
            .down = slot.down.kernel.get(),
        });
    }

    SplitExpertAcquisition out;
    if (!hit_slots.empty())
        out.ready_hits = PinnedExpertBatch(impl_, std::move(hit_slots), std::move(hit_triples));
    if (!pending_state->jobs.empty())
        out.pending_misses = PendingExpertBatch(std::move(pending_state));
    return out;
}

CpuRoutedExpertStorageCache::PinnedExpertBatch CpuRoutedExpertStorageCache::acquireLayerExperts(
    int layer_idx,
    std::span<const int> active_experts,
    CpuRoutedExpertAccessPhase phase)
{
    if (!impl_)
        throw std::logic_error("CpuRoutedExpertStorageCache is null");
    if (active_experts.empty())
        return PinnedExpertBatch{};

    const auto layer_it = impl_->layer_to_compact.find(layer_idx);
    if (layer_it == impl_->layer_to_compact.end())
        throw std::invalid_argument("Layer " + std::to_string(layer_idx) + " is not managed by storage cache");
    const std::size_t compact = layer_it->second;
    const std::uint32_t class_idx = static_cast<std::uint32_t>(impl_->geometry.layerClassIndices()[compact]);
    const std::size_t class_capacity = impl_->geometry.classes()[class_idx].admitted_slots;

    // Deduplicate while preserving caller order.
    std::vector<int> unique_experts;
    unique_experts.reserve(active_experts.size());
    std::unordered_set<ExpertKey, ExpertKeyHash> batch_keys;
    batch_keys.reserve(active_experts.size() * 2u);
    for (const int eid : active_experts)
    {
        if (batch_keys.emplace(ExpertKey{layer_idx, eid}).second)
            unique_experts.push_back(eid);
    }
    if (unique_experts.size() > class_capacity)
    {
        throw std::invalid_argument(
            "acquireLayerExperts batch size (" + std::to_string(unique_experts.size()) +
            ") exceeds class slot capacity (" + std::to_string(class_capacity) +
            "); caller must chunk prefill waves to maxBatchPinSlots()");
    }

    std::vector<std::uint32_t> pinned_slots(unique_experts.size(), std::numeric_limits<std::uint32_t>::max());
    std::vector<std::shared_ptr<Impl::InflightJob>> pending_jobs;
    std::vector<std::size_t> pending_positions;

    const auto recordHit = [&]() noexcept
    {
        switch (phase)
        {
        case CpuRoutedExpertAccessPhase::Prefill: ++impl_->counters.cache_hits_prefill; break;
        case CpuRoutedExpertAccessPhase::Decode: ++impl_->counters.cache_hits_decode; break;
        case CpuRoutedExpertAccessPhase::Verifier: ++impl_->counters.cache_hits_verifier; break;
        }
    };
    const auto recordMiss = [&]() noexcept
    {
        switch (phase)
        {
        case CpuRoutedExpertAccessPhase::Prefill: ++impl_->counters.cache_misses_prefill; break;
        case CpuRoutedExpertAccessPhase::Decode: ++impl_->counters.cache_misses_decode; break;
        case CpuRoutedExpertAccessPhase::Verifier: ++impl_->counters.cache_misses_verifier; break;
        }
    };

    // Release any partial pins if an exception occurs mid-acquisition.
    auto cleanupPartialPins = [&]() noexcept
    {
        std::vector<std::uint32_t> held;
        for (const auto s : pinned_slots)
        {
            if (s != std::numeric_limits<std::uint32_t>::max())
                held.push_back(s);
        }
        impl_->unpinSlots(held);
    };

    try
    {
        std::unique_lock<std::mutex> lock(impl_->mutex);
        if (impl_->poisoned)
            throw std::runtime_error("MoE storage cache is poisoned after fatal I/O failure: " + impl_->poison_error);

        if (impl_->trace_file.is_open())
        {
            const std::uint64_t step = ++impl_->trace_step;
            const char *phase_str = toString(phase);
            for (const int eid : unique_experts)
                impl_->trace_file << step << ',' << phase_str << ',' << layer_idx << ',' << class_idx << ',' << eid << '\n';
        }

        // Pass 1: pin every already-resident hit immediately and record TinyLFU demand.
        // Prefill sweeps do not blindly promote into Protected so hot decode experts stay warm.
        const bool allow_protected_promotion = (phase != CpuRoutedExpertAccessPhase::Prefill);
        std::vector<std::size_t> miss_positions;
        for (std::size_t i = 0; i < unique_experts.size(); ++i)
        {
            const int eid = unique_experts[i];
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);
            impl_->recordExpertAccessLocked(fidx);

            const std::int32_t sidx = impl_->expert_to_slot[fidx];
            if (sidx >= 0)
            {
                auto &slot = impl_->slots[static_cast<std::size_t>(sidx)];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count;
                if (slot.loaded_by_speculative && !slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_speculative_hits;
                    slot.ever_demanded = true;
                }
                else if (!slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_exact_hits;
                    slot.ever_demanded = true;
                }
                impl_->touchResidentSlot(slot, allow_protected_promotion);
                pinned_slots[i] = static_cast<std::uint32_t>(sidx);
                recordHit();
            }
            else
            {
                miss_positions.push_back(i);
            }
        }

        // Pass 2: join in-flight prefetches or allocate victim slots for misses.
        bool woke_workers = false;
        for (const std::size_t pos : miss_positions)
        {
            const int eid = unique_experts[pos];
            const ExpertKey key{layer_idx, eid};

            // Check again in case a background prefetch finished while waiting for a victim slot.
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);
            if (impl_->expert_to_slot[fidx] >= 0)
            {
                const std::uint32_t sidx = static_cast<std::uint32_t>(impl_->expert_to_slot[fidx]);
                auto &slot = impl_->slots[sidx];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count;
                if (slot.loaded_by_speculative && !slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_speculative_hits;
                    slot.ever_demanded = true;
                }
                else if (!slot.ever_demanded)
                {
                    ++impl_->counters.prefetch_exact_hits;
                    slot.ever_demanded = true;
                }
                impl_->touchResidentSlot(slot, allow_protected_promotion);
                pinned_slots[pos] = sidx;
                recordHit();
                continue;
            }

            // Already in-flight? Join it without issuing a duplicate disk read!
            if (auto inf_it = impl_->inflight.find(key); inf_it != impl_->inflight.end())
            {
                auto job = inf_it->second;
                job->promoted_to_demand = true;
                ++impl_->counters.prefetch_inflight_joins;
                if (job->is_speculative)
                    ++impl_->counters.prefetch_speculative_hits;
                else if (job->is_exact_prefetch)
                    ++impl_->counters.prefetch_exact_hits;
                auto &slot = impl_->slots[job->slot_index];
                if (slot.pin_count == 0)
                    ++impl_->counters.pinned_slots;
                ++slot.pin_count; // Caller's compute pin (held past job completion).
                pinned_slots[pos] = job->slot_index;
                pending_jobs.push_back(job);
                pending_positions.push_back(pos);
                recordMiss();
                // If still sitting in speculative_queue, move to exact_queue front so workers prioritize it!
                if (!job->started && job->is_speculative)
                {
                    auto qit = std::find(impl_->speculative_queue.begin(), impl_->speculative_queue.end(), job);
                    if (qit != impl_->speculative_queue.end())
                    {
                        impl_->speculative_queue.erase(qit);
                        impl_->exact_queue.push_front(job);
                        woke_workers = true;
                    }
                }
                continue;
            }

            // Acquire an unpinned victim slot (guaranteed to become available once any inflight prefetch finishes).
            std::optional<std::uint32_t> victim;
            for (;;)
            {
                if (impl_->poisoned)
                    throw std::runtime_error("MoE storage cache poisoned while waiting for slot: " + impl_->poison_error);
                victim = impl_->tryAcquireVictimSlotLocked(
                    class_idx, layer_idx, eid, /*for_speculative=*/false, &batch_keys);
                if (victim.has_value())
                    break;
                // Preempt any unstarted speculative job in this size class to reclaim its slot immediately.
                bool reclaimed_spec = false;
                for (auto qit = impl_->speculative_queue.begin(); qit != impl_->speculative_queue.end(); ++qit)
                {
                    auto &spec_job = *qit;
                    if (!spec_job->started &&
                        impl_->slots[spec_job->slot_index].class_idx == class_idx &&
                        !spec_job->promoted_to_demand)
                    {
                        auto stolen = spec_job;
                        impl_->speculative_queue.erase(qit);
                        impl_->inflight.erase(ExpertKey{stolen->layer_idx, stolen->expert_id});
                        auto &s = impl_->slots[stolen->slot_index];
                        if (s.pin_count > 0)
                        {
                            --s.pin_count;
                            if (s.pin_count == 0 && impl_->counters.pinned_slots > 0)
                                --impl_->counters.pinned_slots;
                        }
                        stolen->done = true;
                        if (s.pin_count == 0)
                        {
                            victim = stolen->slot_index;
                            reclaimed_spec = true;
                            break;
                        }
                    }
                }
                if (reclaimed_spec)
                    break;
                if (woke_workers)
                {
                    impl_->worker_cv.notify_all();
                    woke_workers = false;
                }
                // Wait for an in-flight background prefetch to complete and release its load pin.
                impl_->completion_cv.wait(lock);
            }

            auto &slot = impl_->slots[*victim];
            // Two pins: +1 for the async job load (released when executeJob finishes)
            // and +1 for this caller's PinnedExpertBatch (released after compute).
            if (slot.pin_count == 0)
                ++impl_->counters.pinned_slots;
            slot.pin_count += 2u;
            pinned_slots[pos] = *victim;
            recordMiss();

            auto job = std::make_shared<Impl::InflightJob>();
            job->layer_idx = layer_idx;
            job->expert_id = eid;
            job->slot_index = *victim;
            job->is_speculative = false;
            job->is_exact_prefetch = false;
            job->promoted_to_demand = true;

            impl_->inflight.emplace(key, job);
            impl_->exact_queue.push_front(job);
            pending_jobs.push_back(std::move(job));
            pending_positions.push_back(pos);
            woke_workers = true;
        }

        if (woke_workers)
            impl_->worker_cv.notify_all();

        // Pass 3: wait for all pending jobs in this batch to complete.
        for (const auto &job : pending_jobs)
        {
            impl_->completion_cv.wait(lock, [&]() { return job->done || impl_->poisoned; });
            if (job->failed)
                throw std::runtime_error("MoE storage cache fatal read error: " + job->error_msg);
            if (impl_->poisoned && !job->done)
                throw std::runtime_error("MoE storage cache poisoned: " + impl_->poison_error);
        }
    }
    catch (...)
    {
        cleanupPartialPins();
        throw;
    }

    // Build non-owning triple view for the caller's exact expert list.
    std::vector<PinnedRoutedExpertTriple> triples;
    triples.reserve(active_experts.size());
    if (unique_experts.size() == active_experts.size())
    {
        for (std::size_t i = 0; i < unique_experts.size(); ++i)
        {
            const auto &slot = impl_->slots[pinned_slots[i]];
            triples.push_back(PinnedRoutedExpertTriple{
                .expert_id = unique_experts[i],
                .gate = slot.gate.kernel.get(),
                .up = slot.up.kernel.get(),
                .down = slot.down.kernel.get(),
            });
        }
    }
    else
    {
        std::unordered_map<int, std::uint32_t> id_to_slot;
        id_to_slot.reserve(unique_experts.size() * 2u);
        for (std::size_t i = 0; i < unique_experts.size(); ++i)
            id_to_slot[unique_experts[i]] = pinned_slots[i];
        for (const int eid : active_experts)
        {
            const auto &slot = impl_->slots[id_to_slot.at(eid)];
            triples.push_back(PinnedRoutedExpertTriple{
                .expert_id = eid,
                .gate = slot.gate.kernel.get(),
                .up = slot.up.kernel.get(),
                .down = slot.down.kernel.get(),
            });
        }
    }

    return PinnedExpertBatch(impl_, std::move(pinned_slots), std::move(triples));
}

void CpuRoutedExpertStorageCache::prefetchExact(int layer_idx, std::span<const int> expert_ids)
{
    if (!impl_ || !impl_->geometry.policy().exactPrefetchEnabled())
        return;
    impl_->enqueuePrefetchInternal(layer_idx, expert_ids, /*is_speculative=*/false);
}

void CpuRoutedExpertStorageCache::registerHashRoutedLayer(
    int layer_idx,
    const std::int32_t *table,
    int vocab_size,
    int top_k)
{
    if (!impl_ || !table || vocab_size <= 0 || top_k <= 0)
        return;
    std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
    for (auto &entry : impl_->hash_layers)
    {
        if (entry.layer_idx == layer_idx)
        {
            entry = {layer_idx, table, vocab_size, top_k};
            return;
        }
    }
    impl_->hash_layers.push_back({layer_idx, table, vocab_size, top_k});
}

void CpuRoutedExpertStorageCache::registerScoreRoutedLayer(
    int layer_idx,
    const TensorBase *gate_weights,
    const TensorBase *score_bias,
    int top_k,
    bool use_sigmoid)
{
    if (!impl_ || !gate_weights || !gate_weights->raw_data() || top_k <= 0)
        return;
    const auto &shape = gate_weights->shape();
    if (shape.size() != 2u)
        return;
    std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
    impl_->score_layers[layer_idx] = Impl::ScoreRoutedLayerBinding{
        .gate_weights = gate_weights,
        .score_bias = score_bias,
        .num_experts = static_cast<int>(shape[0]),
        .d_model = static_cast<int>(shape[1]),
        .top_k = top_k,
        .use_sigmoid = use_sigmoid,
    };
}

void CpuRoutedExpertStorageCache::prefetchHashRoutedLayers(std::span<const std::int32_t> token_ids)
{
    if (!impl_ || token_ids.empty() || !impl_->geometry.policy().exactPrefetchEnabled())
        return;
    std::vector<Impl::HashRoutedLayerBinding> bindings;
    {
        std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
        bindings = impl_->hash_layers;
    }
    if (bindings.empty())
        return;

    std::vector<int> experts;
    std::unordered_set<int> seen;
    for (const auto &b : bindings)
    {
        experts.clear();
        seen.clear();
        const std::size_t cap = maxBatchPinSlots(b.layer_idx);
        for (const std::int32_t tok : token_ids)
        {
            if (tok < 0 || tok >= b.vocab_size)
                continue;
            const std::int32_t *row = b.table + static_cast<std::size_t>(tok) * static_cast<std::size_t>(b.top_k);
            for (int r = 0; r < b.top_k; ++r)
            {
                const int eid = static_cast<int>(row[r]);
                if (seen.insert(eid).second)
                {
                    experts.push_back(eid);
                    if (experts.size() >= cap)
                        break;
                }
            }
            if (experts.size() >= cap)
                break;
        }
        if (!experts.empty())
            prefetchExact(b.layer_idx, experts);
    }
}

void CpuRoutedExpertStorageCache::prefetchSpeculativeFromHidden(
    int next_layer,
    const float *hidden_fp32,
    int rows,
    int d_model)
{
    if (!impl_ || !hidden_fp32 || rows <= 0 || rows > 8 || d_model <= 0)
        return;
    if (!impl_->geometry.policy().speculativePrefetchEnabled())
        return;
    if (!managesLayer(next_layer))
        return;

    Impl::ScoreRoutedLayerBinding binding{};
    {
        std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
        const auto it = impl_->score_layers.find(next_layer);
        if (it == impl_->score_layers.end())
            return;
        binding = it->second;
    }
    if (!binding.gate_weights || binding.d_model != d_model || binding.num_experts <= 0)
        return;

    const int k = impl_->geometry.policy().speculative_prefetch_top_k > 0
                      ? std::min(impl_->geometry.policy().speculative_prefetch_top_k, binding.num_experts)
                      : std::min(binding.top_k, binding.num_experts);
    if (k <= 0)
        return;

    // Online precision feedback controller (APEX / SSD-LLaMA break-even law):
    // Under bandwidth-capped SSDs, mispredicted speculative reads directly displace demand I/O
    // and pollute the expert cache. Warm up cleanly (< 16 outcomes); thereafter target >= 90%
    // speculative precision by gating per-row depth, capping total speculative reads to what
    // can actually overlap layer-L compute, and ranking candidates by confidence margin over cutoff.
    int k_eff = k;
    int max_total_spec = std::min(binding.num_experts, std::max(k, 4));
    float min_margin = 0.0f;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        const std::uint64_t spec_hits = impl_->counters.prefetch_speculative_hits;
        const std::uint64_t spec_wasted = impl_->counters.prefetch_speculative_wasted;
        const std::uint64_t outcomes = spec_hits + spec_wasted;
        if (outcomes >= 16u)
        {
            const double precision = static_cast<double>(spec_hits) / static_cast<double>(outcomes);
            if (precision < 0.65)
            {
                // Auto-throttle low-precision speculative prefetch (probe 1 expert every 64 calls).
                if (((impl_->counters.prefetch_speculative_issued + outcomes) & 63u) != 0u)
                    return;
                k_eff = 1;
                max_total_spec = 1;
                min_margin = binding.use_sigmoid ? 0.06f : 0.35f;
            }
            else if (precision < 0.85)
            {
                k_eff = std::min(k, 2);
                max_total_spec = std::min(k, 3);
                min_margin = binding.use_sigmoid ? 0.035f : 0.20f;
            }
            else if (precision < 0.92)
            {
                k_eff = std::min(k, 4);
                max_total_spec = std::min(k, 4);
                min_margin = binding.use_sigmoid ? 0.015f : 0.10f;
            }
            else
            {
                max_total_spec = std::min(k, 6);
            }
        }
    }

    const int sort_k = std::min(binding.num_experts, k + 1);
    std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(binding.num_experts));
    std::vector<float> all_scores(static_cast<std::size_t>(rows) * static_cast<std::size_t>(binding.num_experts));
    std::unordered_map<int, float> best_margin_by_expert;
    best_margin_by_expert.reserve(static_cast<std::size_t>(rows) * static_cast<std::size_t>(k_eff) * 2u);

    // Read each router weight row ONCE across all `rows <= 8` hidden vectors (up to 6-8x less DRAM traffic!).
    for (int e = 0; e < binding.num_experts; ++e)
    {
        float row_dots[8]{};
        routerRowDotBatch(hidden_fp32, rows, d_model, *binding.gate_weights, e, row_dots);
        const float bias_e = readBiasElement(binding.score_bias, e);
        for (int r = 0; r < rows; ++r)
        {
            float s = row_dots[r];
            if (binding.use_sigmoid)
                s = 1.0f / (1.0f + std::exp(-s));
            s += bias_e;
            all_scores[static_cast<std::size_t>(r) * static_cast<std::size_t>(binding.num_experts) +
                       static_cast<std::size_t>(e)] = s;
        }
    }

    for (int r = 0; r < rows; ++r)
    {
        const float *r_scores =
            all_scores.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(binding.num_experts);
        for (int e = 0; e < binding.num_experts; ++e)
            scored[static_cast<std::size_t>(e)] = {r_scores[e], e};
        std::partial_sort(
            scored.begin(),
            scored.begin() + sort_k,
            scored.end(),
            [](const auto &a, const auto &b)
            {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
        const float cutoff = (sort_k > k) ? scored[static_cast<std::size_t>(k)].first : -std::numeric_limits<float>::infinity();
        for (int i = 0; i < k_eff; ++i)
        {
            const float margin = scored[static_cast<std::size_t>(i)].first - cutoff;
            if (min_margin > 0.0f && margin < min_margin)
                break;
            const int eid = scored[static_cast<std::size_t>(i)].second;
            auto it = best_margin_by_expert.find(eid);
            if (it == best_margin_by_expert.end() || margin > it->second)
                best_margin_by_expert[eid] = margin;
        }
    }

    if (best_margin_by_expert.empty())
        return;

    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(best_margin_by_expert.size());
    for (const auto &[eid, margin] : best_margin_by_expert)
        ranked.emplace_back(margin, eid);
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const std::size_t take = std::min<std::size_t>(ranked.size(), static_cast<std::size_t>(max_total_spec));
    std::vector<int> predicted;
    predicted.reserve(take);
    for (std::size_t i = 0; i < take; ++i)
        predicted.push_back(ranked[i].second);

    if (!predicted.empty())
        impl_->enqueuePrefetchInternal(next_layer, predicted, /*is_speculative=*/true);
}

void CpuRoutedExpertStorageCache::recordWaveSplit() noexcept
{
    if (!impl_)
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->counters.working_floor_wave_splits;
}

void CpuRoutedExpertStorageCache::resetForReplay(bool clear_cached_slots)
{
    if (!impl_)
        return;
    std::unique_lock<std::mutex> lock(impl_->mutex);
    // Cancel queued unstarted prefetches and wait for any active workers to drain cleanly.
    auto cancelQueue = [&](std::deque<std::shared_ptr<Impl::InflightJob>> &q)
    {
        while (!q.empty())
        {
            auto job = std::move(q.front());
            q.pop_front();
            auto &slot = impl_->slots[job->slot_index];
            auto &pool = impl_->class_pools[slot.class_idx];
            if (slot.pin_count > 0)
            {
                --slot.pin_count;
                if (slot.pin_count == 0 && impl_->counters.pinned_slots > 0)
                    --impl_->counters.pinned_slots;
            }
            pool.free_slots.push_back(slot.slot_index);
            job->done = true;
            impl_->inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
        }
    };
    cancelQueue(impl_->speculative_queue);
    cancelQueue(impl_->exact_queue);
    impl_->completion_cv.wait(lock, [&]() { return impl_->inflight.empty(); });

    if (clear_cached_slots)
    {
        for (const auto &slot : impl_->slots)
        {
            if (slot.pin_count > 0)
                throw std::logic_error("CpuRoutedExpertStorageCache::resetForReplay found leaked expert pin");
        }
        std::fill(impl_->expert_to_slot.begin(), impl_->expert_to_slot.end(), -1);
        for (std::size_t c = 0; c < impl_->class_pools.size(); ++c)
        {
            auto &pool = impl_->class_pools[c];
            pool.probation = {};
            pool.protected_lru = {};
            pool.free_slots.clear();
            for (std::uint32_t i = 0; i < pool.slot_count; ++i)
            {
                auto &slot = impl_->slots[pool.first_slot + i];
                slot.layer_idx = -1;
                slot.expert_id = -1;
                slot.compact_layer = 0u;
                slot.flat_idx = 0u;
                slot.last_touch = 0u;
                slot.in_protected = false;
                slot.in_lru = false;
                slot.loaded_by_speculative = false;
                slot.ever_demanded = false;
                slot.prev = -1;
                slot.next = -1;
                pool.free_slots.push_back(slot.slot_index);
            }
        }
        impl_->sketch.clear();
        std::fill(impl_->expert_scaled_score.begin(), impl_->expert_scaled_score.end(), 0.0);
        impl_->lrfu_scale = 1.0;
        impl_->lrfu_clock = 0u;
        impl_->counters.resident_slots = 0u;
    }
}

void CpuRoutedExpertStorageCache::setFaultInjectorForTest(FaultInjector injector)
{
    if (!impl_)
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->fault_injector = std::move(injector);
}

CpuRoutedExpertStorageStats CpuRoutedExpertStorageCache::stats() const
{
    if (!impl_)
        return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->counters;
}

void CpuRoutedExpertStorageCache::publishPerfStats(const std::string &device_label) const
{
    if (!impl_ || !PerfStatsCollector::isDomainEnabled("moe_storage_cache"))
        return;
    impl_->perf_published = true;
    const auto s = stats();
    auto emit = [&](const char *name, double value, const char *phase = "all")
    {
        PerfStatsCollector::addCounter("moe_storage_cache", name, value, phase, device_label, {});
    };
    emit("storage_reads", static_cast<double>(s.storage_reads));
    emit("storage_bytes_read", static_cast<double>(s.storage_bytes_read));
    emit("storage_io_errors", static_cast<double>(s.storage_io_errors));
    emit("cache_hits_prefill", static_cast<double>(s.cache_hits_prefill), "prefill");
    emit("cache_misses_prefill", static_cast<double>(s.cache_misses_prefill), "prefill");
    emit("cache_hits_decode", static_cast<double>(s.cache_hits_decode), "decode");
    emit("cache_misses_decode", static_cast<double>(s.cache_misses_decode), "decode");
    emit("cache_hits_verifier", static_cast<double>(s.cache_hits_verifier), "verifier");
    emit("cache_misses_verifier", static_cast<double>(s.cache_misses_verifier), "verifier");
    emit("promotions", static_cast<double>(s.promotions));
    emit("evictions", static_cast<double>(s.evictions));
    emit("working_floor_wave_splits", static_cast<double>(s.working_floor_wave_splits));
    emit("prefetch_exact_issued", static_cast<double>(s.prefetch_exact_issued));
    emit("prefetch_exact_hits", static_cast<double>(s.prefetch_exact_hits));
    emit("prefetch_speculative_issued", static_cast<double>(s.prefetch_speculative_issued));
    emit("prefetch_speculative_hits", static_cast<double>(s.prefetch_speculative_hits));
    emit("prefetch_speculative_wasted", static_cast<double>(s.prefetch_speculative_wasted));
    emit("prefetch_inflight_joins", static_cast<double>(s.prefetch_inflight_joins));
    PerfStatsCollector::recordTimingNs("moe_storage_cache", "storage_io_wait", s.storage_io_wait_ns, "all", device_label, {});
    PerfStatsCollector::recordTimingNs("moe_storage_cache", "storage_repack", s.storage_repack_ns, "all", device_label, {});
}

const CpuRoutedExpertStorageCacheGeometry &CpuRoutedExpertStorageCache::geometry() const noexcept
{
    return impl_->geometry;
}

} // namespace llaminar2
