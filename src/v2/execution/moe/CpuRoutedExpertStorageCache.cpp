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
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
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
#if defined(__linux__)
#include <linux/fs.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/vfs.h>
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

    /**
     * @brief Exact POSIX pread loop handling partial reads, EINTR, and unpadded O_DIRECT EOF tails.
     *
     * Passes up to @p bytes (4 KiB-aligned for `O_DIRECT`) to `pread`, and succeeds as soon as at
     * least @p min_required_bytes (`head_pad + raw_bytes`) have been transferred so real GGUF shards
     * not padded to 4096 bytes never retry past EOF.
     */
    std::size_t preadAllExact(
        int fd,
        void *dst,
        std::size_t bytes,
        std::uint64_t offset,
        const std::string &path,
        std::size_t min_required_bytes = 0u)
    {
#if !defined(_WIN32)
        const std::size_t required = (min_required_bytes > 0u && min_required_bytes <= bytes)
            ? min_required_bytes
            : bytes;
        auto *ptr = static_cast<std::uint8_t *>(dst);
        std::size_t done = 0u;
        std::uint64_t cur_off = offset;
        while (done < required)
        {
            const std::size_t remaining = bytes - done;
            const ssize_t n = ::pread(fd, ptr + done, remaining, static_cast<off_t>(cur_off));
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
                    " with " + std::to_string(required - done) + " required bytes remaining");
            }
            done += static_cast<std::size_t>(n);
            cur_off += static_cast<std::uint64_t>(n);
        }
        return done;
#else
        (void)fd; (void)dst; (void)bytes; (void)offset; (void)path; (void)min_required_bytes;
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
        for (int r0 = 0; r0 < rows; r0 += 8)
        {
            const int chunk_rows = std::min(8, rows - r0);
            const float *const chunk_hidden = hidden_rows + static_cast<std::size_t>(r0) * stride;
            float *const chunk_out = out_scores + r0;
            int i = 0;

            if (type == TensorType::BF16)
            {
                const auto *w = static_cast<const std::uint16_t *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
                if (chunk_rows == 1)
                {
                    __m512 s0 = _mm512_setzero_ps();
                    __m512 s1 = _mm512_setzero_ps();
                    for (; i + 32 <= d_model; i += 32)
                    {
                        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i + 16));
                        const __m512 wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
                        const __m512 wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
                        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i), wf0, s0);
                        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i + 16), wf1, s1);
                    }
                    chunk_out[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
                }
                else
                {
                    __m512 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm512_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                        const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = _mm512_reduce_add_ps(acc[r]);
                }
#elif defined(__AVX2__) && defined(__FMA__)
                if (chunk_rows == 1)
                {
                    __m256 s0 = _mm256_setzero_ps();
                    __m256 s1 = _mm256_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i + 8));
                        const __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                        const __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i), wf0, s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i + 8), wf1, s1);
                    }
                    chunk_out[0] = hsum256Ps(_mm256_add_ps(s0, s1));
                }
                else
                {
                    __m256 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm256_setzero_ps();
                    for (; i + 8 <= d_model; i += 8)
                    {
                        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                        const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = hsum256Ps(acc[r]);
                }
#endif
                for (; i < d_model; ++i)
                {
                    const float wf = simd::bf16_to_fp32(w[i]);
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] += chunk_hidden[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
                }
            }
            else if (type == TensorType::FP16)
            {
                const auto *w = static_cast<const std::uint16_t *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
                if (chunk_rows == 1)
                {
                    __m512 s0 = _mm512_setzero_ps();
                    __m512 s1 = _mm512_setzero_ps();
                    for (; i + 32 <= d_model; i += 32)
                    {
                        const __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                        const __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i + 16));
                        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i), _mm512_cvtph_ps(h0), s0);
                        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i + 16), _mm512_cvtph_ps(h1), s1);
                    }
                    chunk_out[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
                }
                else
                {
                    __m512 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm512_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i));
                        const __m512 wf = _mm512_cvtph_ps(h);
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = _mm512_reduce_add_ps(acc[r]);
                }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
                if (chunk_rows == 1)
                {
                    __m256 s0 = _mm256_setzero_ps();
                    __m256 s1 = _mm256_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i + 8));
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i), _mm256_cvtph_ps(h0), s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i + 8), _mm256_cvtph_ps(h1), s1);
                    }
                    chunk_out[0] = hsum256Ps(_mm256_add_ps(s0, s1));
                }
                else
                {
                    __m256 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm256_setzero_ps();
                    for (; i + 8 <= d_model; i += 8)
                    {
                        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
                        const __m256 wf = _mm256_cvtph_ps(h);
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = hsum256Ps(acc[r]);
                }
#endif
                for (; i < d_model; ++i)
                {
                    const float wf = fp16_to_fp32(w[i]);
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] += chunk_hidden[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
                }
            }
            else if (type == TensorType::FP32)
            {
                const auto *w = static_cast<const float *>(gate_weights.raw_data()) + row_off;
#if defined(__AVX512F__)
                if (chunk_rows == 1)
                {
                    __m512 s0 = _mm512_setzero_ps();
                    __m512 s1 = _mm512_setzero_ps();
                    for (; i + 32 <= d_model; i += 32)
                    {
                        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i), _mm512_loadu_ps(w + i), s0);
                        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + i + 16), _mm512_loadu_ps(w + i + 16), s1);
                    }
                    chunk_out[0] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
                }
                else
                {
                    __m512 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm512_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        const __m512 wf = _mm512_loadu_ps(w + i);
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = _mm512_reduce_add_ps(acc[r]);
                }
#elif defined(__AVX2__) && defined(__FMA__)
                if (chunk_rows == 1)
                {
                    __m256 s0 = _mm256_setzero_ps();
                    __m256 s1 = _mm256_setzero_ps();
                    for (; i + 16 <= d_model; i += 16)
                    {
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i), _mm256_loadu_ps(w + i), s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + i + 8), _mm256_loadu_ps(w + i + 8), s1);
                    }
                    chunk_out[0] = hsum256Ps(_mm256_add_ps(s0, s1));
                }
                else
                {
                    __m256 acc[8];
                    for (int r = 0; r < chunk_rows; ++r)
                        acc[r] = _mm256_setzero_ps();
                    for (; i + 8 <= d_model; i += 8)
                    {
                        const __m256 wf = _mm256_loadu_ps(w + i);
                        for (int r = 0; r < chunk_rows; ++r)
                            acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(chunk_hidden + static_cast<std::size_t>(r) * stride + i), wf, acc[r]);
                    }
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] = hsum256Ps(acc[r]);
                }
#endif
                for (; i < d_model; ++i)
                {
                    const float wf = w[i];
                    for (int r = 0; r < chunk_rows; ++r)
                        chunk_out[r] += chunk_hidden[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(i)] * wf;
                }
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
    CPUProjectionNumericalPolicy numerical_policy,
    bool has_gate)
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
    spec.has_gate = has_gate;
    spec.numerical_policy = numerical_policy;

    spec.gate_name = has_gate ? (prefix + "ffn_gate_exps.weight") : std::string{};
    spec.up_name = prefix + "ffn_up_exps.weight";
    spec.down_name = prefix + "ffn_down_exps.weight";

    spec.gate_type = has_gate ? gate_type : TensorType::FP32;
    spec.up_type = up_type;
    spec.down_type = down_type;

    spec.gate_raw_bytes_per_expert = has_gate
        ? rawExpertMatrixBytes(spec.gate_type, expert_intermediate, d_model) : 0u;
    spec.up_raw_bytes_per_expert = rawExpertMatrixBytes(spec.up_type, expert_intermediate, d_model);
    spec.down_raw_bytes_per_expert = rawExpertMatrixBytes(spec.down_type, d_model, expert_intermediate);

    spec.gate_prepared_bytes_per_expert = has_gate
        ? preparedExpertMatrixBytes(spec.gate_type, expert_intermediate, d_model) : 0u;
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
        if (!loader.hasTensor(up_name) || !loader.hasTensor(down_name))
            continue;
        const bool has_gate = loader.hasTensor(gate_name);

        const auto up_geom = loader.nativeWeightSourceGeometry(up_name);
        const auto down_geom = loader.nativeWeightSourceGeometry(down_name);
        const TensorType gate_type = has_gate
            ? loader.nativeWeightSourceGeometry(gate_name).original_type
            : TensorType::FP32;
        const int layer_d_in = (!up_geom.original_shape.empty() && up_geom.original_shape[0] > 0u)
            ? static_cast<int>(up_geom.original_shape[0])
            : d_model;

        auto spec = makeLayerSpec(
            layer_idx,
            num_experts,
            layer_d_in,
            expert_intermediate,
            top_k,
            gate_type,
            up_geom.original_type,
            down_geom.original_type,
            numerical_policy,
            has_gate);

        if (has_gate)
            spec.gate_file = loader.nativeWeightSourceFileLocation(gate_name);
        spec.up_file = loader.nativeWeightSourceFileLocation(up_name);
        spec.down_file = loader.nativeWeightSourceFileLocation(down_name);

        specs.push_back(std::move(spec));
    }
    return specs;
}

namespace
{
    void distributeSlotsAcrossClasses(
        std::vector<CpuRoutedExpertStorageCacheGeometry::SizeClass> &classes,
        std::size_t remaining_bytes,
        std::size_t remaining_slot_cap,
        bool bounded_by_explicit_slots)
    {
        double total_weight = 0.0;
        for (const auto &cls : classes)
        {
            const std::size_t headroom_experts =
                cls.total_logical_experts > cls.admitted_slots
                    ? (cls.total_logical_experts - cls.admitted_slots)
                    : 0u;
            total_weight += static_cast<double>(headroom_experts) * static_cast<double>(cls.slot_alloc_bytes);
        }

        if (total_weight <= 0.0 || remaining_bytes == 0u || remaining_slot_cap == 0u)
            return;

        const std::size_t initial_remaining_bytes = remaining_bytes;
        const std::size_t initial_remaining_slots = remaining_slot_cap;
        for (auto &cls : classes)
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
            if (bounded_by_explicit_slots)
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
        while (progress && remaining_slot_cap > 0u)
        {
            progress = false;
            for (auto &cls : classes)
            {
                if (remaining_slot_cap == 0u)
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
} // namespace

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
        if (layer.has_gate)
        {
            if (layer.gate_raw_bytes_per_expert == 0)
                layer.gate_raw_bytes_per_expert = rawExpertMatrixBytes(layer.gate_type, layer.expert_intermediate, layer.d_model);
            if (layer.gate_prepared_bytes_per_expert == 0)
                layer.gate_prepared_bytes_per_expert = preparedExpertMatrixBytes(layer.gate_type, layer.expert_intermediate, layer.d_model);
        }
        else
        {
            layer.gate_raw_bytes_per_expert = 0u;
            layer.gate_prepared_bytes_per_expert = 0u;
        }
        if (layer.up_raw_bytes_per_expert == 0)
            layer.up_raw_bytes_per_expert = rawExpertMatrixBytes(layer.up_type, layer.expert_intermediate, layer.d_model);
        if (layer.down_raw_bytes_per_expert == 0)
            layer.down_raw_bytes_per_expert = rawExpertMatrixBytes(layer.down_type, layer.d_model, layer.expert_intermediate);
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
                layer.has_gate ? repackScratchBytesForMatrix(layer.gate_type, layer.expert_intermediate, layer.d_model) : std::size_t{0},
                repackScratchBytesForMatrix(layer.up_type, layer.expert_intermediate, layer.d_model),
                repackScratchBytesForMatrix(layer.down_type, layer.d_model, layer.expert_intermediate),
            }));
        total_logical_experts += static_cast<std::size_t>(layer.num_experts);

        // Find or create exact size class for this layer's (has_gate, gate, up, down, d_model, F, policy).
        std::size_t cls_idx = geom.classes_.size();
        for (std::size_t c = 0; c < geom.classes_.size(); ++c)
        {
            const auto &cls = geom.classes_[c];
            if (cls.has_gate == layer.has_gate &&
                (!layer.has_gate || cls.gate_type == layer.gate_type) &&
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
            cls.has_gate = layer.has_gate;
            cls.gate_type = layer.has_gate ? layer.gate_type : TensorType::FP32;
            cls.up_type = layer.up_type;
            cls.down_type = layer.down_type;
            cls.d_model = layer.d_model;
            cls.expert_intermediate = layer.expert_intermediate;
            cls.numerical_policy = layer.numerical_policy;
            cls.gate_alloc_bytes = layer.has_gate
                ? placement.physicalBytes<std::uint8_t>(layer.gate_prepared_bytes_per_expert)
                : 0u;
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
        roundUp(max_raw_matrix_bytes, kDirectIOAlignment) + 2u * kDirectIOAlignment,
        kDirectIOAlignment);
    geom.per_worker_repack_scratch_bytes_ = max_repack_scratch_bytes > 0
        ? placement.physicalBytes<std::uint8_t>(roundUp(max_repack_scratch_bytes, kDirectIOAlignment))
        : placement.physicalBytes<std::uint8_t>(kDirectIOAlignment);
    const std::size_t workers = static_cast<std::size_t>(policy.io_threads);
    geom.io_ring_read_slots_ = workers;
    geom.repack_scratch_slots_ = workers;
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

    // Bounded metadata footprint (lookup table + slot descriptors + TinyLFU sketch + H-OPT horizon + token prior).
    const std::size_t lookup_bytes = total_logical_experts * sizeof(std::int32_t);
    const std::size_t sketch_bytes = std::max<std::size_t>(4096u, total_logical_experts * 2u);
    const std::size_t descriptor_bytes = total_logical_experts * 112u; // slots + LRFU + H-OPT horizon entries
    std::size_t token_prior_slots = 256u;
    while (token_prior_slots < total_logical_experts && token_prior_slots < 8192u)
        token_prior_slots <<= 1u;
    const std::size_t token_prior_bytes = token_prior_slots * 32u;
    geom.metadata_bytes_ = roundUp(lookup_bytes + sketch_bytes + descriptor_bytes + token_prior_bytes, kDirectIOAlignment);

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

    // Distribute remaining RAM budget: reserve extra parallel repack scratches (physical-core cap, max 4
    // to prevent SMT thrashing during demand stalls) and up to 24 total O_DIRECT io_uring read staging
    // buffers (capped at 1.5% of effective budget so tight-budget tests and slot capacity are preserved).
    std::size_t remaining_bytes = effective_budget - required_floor_total;
    const std::size_t ring_budget_cap =
        (effective_budget / 200u) * 3u + ((effective_budget % 200u) * 3u) / 200u;
    std::size_t max_ring_extra_bytes = std::min(remaining_bytes, ring_budget_cap);
    const std::size_t hw_threads = std::max<std::size_t>(1u, static_cast<std::size_t>(std::thread::hardware_concurrency()));
    const std::size_t phys_cores_est = std::max<std::size_t>(2u, hw_threads / 2u);
    const std::size_t target_repack_slots = std::max(workers, std::min<std::size_t>(phys_cores_est, 4u));
    if (geom.repack_scratch_slots_ < target_repack_slots && geom.per_worker_repack_scratch_bytes_ > 0u)
    {
        const std::size_t desired_repack = target_repack_slots - geom.repack_scratch_slots_;
        const std::size_t affordable_repack = max_ring_extra_bytes / geom.per_worker_repack_scratch_bytes_;
        const std::size_t granted_repack = std::min(desired_repack, affordable_repack);
        if (granted_repack > 0u)
        {
            const std::size_t extra_bytes = granted_repack * geom.per_worker_repack_scratch_bytes_;
            geom.repack_scratch_slots_ += granted_repack;
            geom.staging_bytes_ += extra_bytes;
            remaining_bytes -= extra_bytes;
            max_ring_extra_bytes -= extra_bytes;
        }
    }
    constexpr std::size_t kTargetIoRingReadSlots = 24u;
    if (geom.io_ring_read_slots_ < kTargetIoRingReadSlots && geom.per_worker_read_buf_bytes_ > 0u)
    {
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
    const std::size_t remaining_slot_cap =
        policy.max_cached_experts > 0
            ? (policy.max_cached_experts - geom.working_floor_slots_)
            : std::numeric_limits<std::size_t>::max();

    distributeSlotsAcrossClasses(
        geom.classes_,
        remaining_bytes,
        remaining_slot_cap,
        policy.max_cached_experts > 0);

    geom.total_slots_ = 0u;
    geom.slot_pool_bytes_ = 0u;
    for (const auto &cls : geom.classes_)
    {
        geom.total_slots_ += cls.admitted_slots;
        geom.slot_pool_bytes_ += cls.admitted_slots * cls.slot_alloc_bytes;
    }

    return geom;
}

CpuRoutedExpertStorageCacheGeometry CpuRoutedExpertStorageCacheGeometry::resolveWithinOwnerBudgets(
    std::vector<MoERoutedExpertStorageLayerSpec> layers,
    const MoERoutedExpertStoragePolicy &policy,
    std::size_t routed_expert_cap_bytes,
    std::size_t staging_cap_bytes,
    std::size_t metadata_cap_bytes,
    CPUStoragePlacement placement)
{
    // Build the exact base floor (working floor + base staging + metadata) without growing slots.
    MoERoutedExpertStoragePolicy floor_policy = policy;
    floor_policy.cache_budget_bytes = 0u;
    floor_policy.max_cached_experts = 0u;
    // Start by computing base floor via resolve with a large budget cap only for floor discovery,
    // then strictly clamp every independent owner against its own cap.
    CpuRoutedExpertStorageCacheGeometry base =
        resolve(std::move(layers), floor_policy, std::numeric_limits<std::size_t>::max(), placement);
    // Reset admitted slots and staging buffers back to exact working floor + base worker staging.
    const std::size_t workers = static_cast<std::size_t>(policy.io_threads);
    base.policy_ = policy;
    base.io_ring_read_slots_ = workers;
    base.repack_scratch_slots_ = workers;
    base.staging_bytes_ = workers * (base.per_worker_read_buf_bytes_ + base.per_worker_repack_scratch_bytes_);
    for (auto &cls : base.classes_)
        cls.admitted_slots = cls.working_floor_slots;

    if (base.working_floor_bytes_ > routed_expert_cap_bytes ||
        base.staging_bytes_ > staging_cap_bytes ||
        base.metadata_bytes_ > metadata_cap_bytes)
    {
        throw std::runtime_error(
            "MoE storage tier admission rejected under per-owner PMA budgets: need routed=" +
            std::to_string(base.working_floor_bytes_) + "/" + std::to_string(routed_expert_cap_bytes) +
            " staging=" + std::to_string(base.staging_bytes_) + "/" + std::to_string(staging_cap_bytes) +
            " metadata=" + std::to_string(base.metadata_bytes_) + "/" + std::to_string(metadata_cap_bytes));
    }
    if (policy.max_cached_experts > 0 && policy.max_cached_experts < base.working_floor_slots_)
    {
        throw std::runtime_error(
            "MoE storage tier admission rejected: explicit max_cached_experts (" +
            std::to_string(policy.max_cached_experts) +
            ") is smaller than required working floor (" +
            std::to_string(base.working_floor_slots_) + " slots)");
    }

    const std::size_t total_floor = base.working_floor_bytes_ + base.staging_bytes_ + base.metadata_bytes_;
    if (policy.cache_budget_bytes > 0 && policy.cache_budget_bytes < total_floor)
    {
        throw std::runtime_error(
            "MoE storage tier admission rejected: cache_budget_bytes (" +
            std::to_string(policy.cache_budget_bytes) + ") < minimum floor (" +
            std::to_string(total_floor) + ")");
    }

    // Grow extra staging strictly inside staging_cap_bytes (and optional policy.cache_budget_bytes).
    std::size_t extra_staging_budget = staging_cap_bytes - base.staging_bytes_;
    if (policy.cache_budget_bytes > 0)
    {
        const std::size_t total_extra = policy.cache_budget_bytes - total_floor;
        extra_staging_budget = std::min(extra_staging_budget, total_extra);
    }
    const std::size_t hw_threads = std::max<std::size_t>(1u, static_cast<std::size_t>(std::thread::hardware_concurrency()));
    const std::size_t phys_cores_est = std::max<std::size_t>(2u, hw_threads / 2u);
    const std::size_t target_repack_slots = std::max(workers, std::min<std::size_t>(phys_cores_est, 4u));
    if (base.repack_scratch_slots_ < target_repack_slots && base.per_worker_repack_scratch_bytes_ > 0u)
    {
        const std::size_t granted_repack = std::min(
            target_repack_slots - base.repack_scratch_slots_,
            extra_staging_budget / base.per_worker_repack_scratch_bytes_);
        if (granted_repack > 0u)
        {
            const std::size_t extra_bytes = granted_repack * base.per_worker_repack_scratch_bytes_;
            base.repack_scratch_slots_ += granted_repack;
            base.staging_bytes_ += extra_bytes;
            extra_staging_budget -= extra_bytes;
        }
    }
    constexpr std::size_t kTargetIoRingReadSlots = 24u;
    if (base.io_ring_read_slots_ < kTargetIoRingReadSlots && base.per_worker_read_buf_bytes_ > 0u)
    {
        const std::size_t granted_extra = std::min(
            kTargetIoRingReadSlots - base.io_ring_read_slots_,
            extra_staging_budget / base.per_worker_read_buf_bytes_);
        if (granted_extra > 0u)
        {
            const std::size_t extra_bytes = granted_extra * base.per_worker_read_buf_bytes_;
            base.io_ring_read_slots_ += granted_extra;
            base.staging_bytes_ += extra_bytes;
        }
    }

    // Grow slot pools strictly inside routed_expert_cap_bytes (and optional policy.cache_budget_bytes).
    std::size_t extra_slot_bytes = routed_expert_cap_bytes - base.working_floor_bytes_;
    if (policy.cache_budget_bytes > 0)
    {
        const std::size_t used_so_far = base.working_floor_bytes_ + base.staging_bytes_ + base.metadata_bytes_;
        const std::size_t total_left =
            policy.cache_budget_bytes > used_so_far ? (policy.cache_budget_bytes - used_so_far) : 0u;
        extra_slot_bytes = std::min(extra_slot_bytes, total_left);
    }
    const std::size_t remaining_slot_cap =
        policy.max_cached_experts > 0
            ? (policy.max_cached_experts - base.working_floor_slots_)
            : std::numeric_limits<std::size_t>::max();

    distributeSlotsAcrossClasses(
        base.classes_,
        extra_slot_bytes,
        remaining_slot_cap,
        policy.max_cached_experts > 0);

    base.total_slots_ = 0u;
    base.slot_pool_bytes_ = 0u;
    for (const auto &cls : base.classes_)
    {
        base.total_slots_ += cls.admitted_slots;
        base.slot_pool_bytes_ += cls.admitted_slots * cls.slot_alloc_bytes;
    }

    return base;
}

std::size_t CpuRoutedExpertStorageCacheGeometry::minimumRequiredBytes(
    const std::vector<MoERoutedExpertStorageLayerSpec> &layers,
    const MoERoutedExpertStoragePolicy &policy,
    CPUStoragePlacement placement)
{
    MoERoutedExpertStoragePolicy floor_policy = policy;
    floor_policy.cache_budget_bytes = 0u;
    floor_policy.max_cached_experts = 0u;
    const auto geom = resolve(layers, floor_policy, std::numeric_limits<std::size_t>::max(), placement);
    const std::size_t workers = static_cast<std::size_t>(policy.io_threads);
    const std::size_t base_staging =
        workers * (geom.per_worker_read_buf_bytes_ + geom.per_worker_repack_scratch_bytes_);
    return geom.working_floor_bytes_ + base_staging + geom.metadata_bytes_;
}

CpuRoutedExpertStorageCacheGeometry CpuRoutedExpertStorageCacheGeometry::bindLoaderFileLocations(
    IModelLoader &loader) const
{
    CpuRoutedExpertStorageCacheGeometry bound = *this;
    for (auto &layer : bound.layers_)
    {
        if ((layer.has_gate && !loader.hasTensor(layer.gate_name)) ||
            !loader.hasTensor(layer.up_name) ||
            !loader.hasTensor(layer.down_name))
        {
            throw std::runtime_error(
                "Planned CPU SSD storage cache layer " + std::to_string(layer.layer_idx) +
                " tensors are absent from the open model loader");
        }
        if (layer.has_gate)
            layer.gate_file = loader.nativeWeightSourceFileLocation(layer.gate_name);
        else
            layer.gate_file.reset();
        layer.up_file = loader.nativeWeightSourceFileLocation(layer.up_name);
        layer.down_file = loader.nativeWeightSourceFileLocation(layer.down_name);
    }
    return bound;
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
        std::uint64_t protected_epoch = 0u;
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
        std::atomic<bool> promoted_to_demand{false};
        bool started = false;
        bool done = false;
        bool failed = false;
        bool published = false;
        int remaining_mats = 3;
        std::uint64_t io_ns = 0u;
        std::uint64_t repack_ns = 0u;
        std::uint64_t bytes_read = 0u;
        std::uint64_t target_step = std::numeric_limits<std::uint64_t>::max();
        std::string error_msg;
    };

    struct MatrixRepackTask
    {
        std::shared_ptr<InflightJob> job;
        PreallocatedMatrixSlot *mat_slot = nullptr;
        std::size_t ring_buf_idx = 0u;
        std::size_t head_pad = 0u;
        std::size_t raw_bytes = 0u;
        std::size_t read_len = 0u;
    };

    /** @brief Epoch-tagged O(1)-expiring H-OPT next-use forecast entry per logical `(layer, expert)`. */
    struct ExpertHorizonEntry
    {
        std::uint64_t top_epoch = 0u;
        std::uint64_t top_nu = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t top_step = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t sec_epoch = 0u;
        std::uint64_t sec_nu = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t sec_step = std::numeric_limits<std::uint64_t>::max();
        std::uint16_t sec_rank = 0xFFFFu;
    };

    /** @brief Compact preallocated online `(token_id, compact_layer) -> top-k experts` prior slot. */
    struct TokenPriorSlot
    {
        static constexpr std::size_t kMaxExperts = 16u;
        std::uint64_t tag = 0u; // bit 63 = valid, bits [62:16] = token_id, bits [15:0] = compact_layer
        std::array<std::uint16_t, kMaxExperts> experts{};
        std::uint8_t count = 0u;
        std::uint8_t confirmations = 0u;
        std::uint16_t age = 0u;
    };

    struct HorizonCandidate
    {
        std::uint64_t nu = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t step = std::numeric_limits<std::uint64_t>::max();
        int layer_idx = -1;
        int expert_id = -1;
        float score = 0.0f;
        bool is_exact_hash = false;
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
    std::uint64_t batch_protect_epoch = 0u;

    // H-OPT (arXiv:2612.35846) finite-horizon next-use state & online zero-sidecar forecaster (protected by mutex).
    std::vector<ExpertHorizonEntry> horizon_entries;
    std::vector<TokenPriorSlot> token_priors;
    std::size_t token_prior_mask = 0u;
    std::uint16_t token_prior_clock = 0u;
    std::vector<std::vector<int>> last_layer_experts;
    std::vector<std::int32_t> active_step_tokens;
    CpuRoutedExpertAccessPhase active_step_phase = CpuRoutedExpertAccessPhase::Decode;
    std::vector<HorizonCandidate> horizon_candidates;
    std::uint64_t forecast_epoch = 1u;
    std::uint64_t hopt_step = 0u;
    std::uint64_t hopt_logical_now = 0u;
    bool hopt_horizon_active = false;

    // H-OPT budgeted prefetch controller & overrun feedback (Appendix B, arXiv:2612.35846).
    double hopt_safety = 0.95;
    std::vector<double> layer_window_ns;
    std::vector<std::uint32_t> layer_window_samples;
    double expert_copy_cost_ns = 0.0;
    std::uint64_t copy_cost_sample_tick = 0u;
    double row_dedup_ema = 0.75;
    std::uint64_t row_dedup_samples = 0u;
    bool has_prev_layer_entry = false;
    std::size_t prev_layer_compact = 0u;
    std::chrono::steady_clock::time_point prev_layer_entry_tp{};
    std::uint64_t prev_layer_demand_wait_ns = 0u;
    std::vector<std::shared_ptr<InflightJob>> last_prefetch_batch;
    bool suppress_next_prefetch_for_layer = false;
    std::size_t lrfu_step_access_accum = 0u;
    double lrfu_ema_step_accesses = 0.0;
    std::uint32_t lrfu_step_samples = 0u;

    // Open file descriptors keyed by GGUF shard path (read-only O_DIRECT or pread fallback).
    std::unordered_map<std::string, OpenShardFile> open_files;
    bool direct_io_active = false;

    // Preallocated PMA-leased staging buffers: per-worker + extra io_uring read slots + extra repack scratches.
    std::vector<WorkerScratch> worker_scratches;
    std::vector<AlignedVector<std::uint8_t>> extra_ring_read_bufs;
    std::vector<AlignedVector<std::uint8_t>> extra_repack_bufs;
    CpuDirectIORing io_ring;
    PhysicalMemoryAllocationLease metadata_lease;
    std::mutex caller_scratch_mutex;
    WorkerScratch caller_scratch;

    // Optional routing trace file (enabled only when LLAMINAR_MOE_STORAGE_TRACE is set).
    std::ofstream trace_file;
    std::uint64_t trace_step = 0u;

    // Async I/O + decoupled parallel repack worker pools & queues (protected by mutex).
    mutable std::mutex mutex;
    std::condition_variable worker_cv;
    std::condition_variable repack_cv;       ///< Background continuous worker 0 (zero thundering herd).
    std::condition_variable repack_turbo_cv; ///< Demand-turbo helper workers 1..N-1.
    void notifyAllRepackWorkers() noexcept
    {
        repack_cv.notify_one();
        repack_turbo_cv.notify_all();
    }
    std::condition_variable completion_cv;
    std::deque<std::shared_ptr<InflightJob>> exact_queue;
    std::deque<std::shared_ptr<InflightJob>> speculative_queue;
    std::deque<MatrixRepackTask> repack_demand_queue;
    std::deque<MatrixRepackTask> repack_spec_queue;
    std::vector<std::size_t> free_ring_bufs;
    std::vector<std::size_t> free_repack_scratches;
    std::size_t demand_waiters = 0u;
    bool io_ring_exited = false;
    std::unordered_map<ExpertKey, std::shared_ptr<InflightJob>, ExpertKeyHash> inflight;
    std::vector<std::thread> workers;
    std::vector<std::thread> repack_workers;
    std::atomic<bool> stop_requested{false};

    // Fatal poisoning state (Issue #76: storage read failure is fatal, never a silent fallback).
    std::atomic<bool> poisoned{false};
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
                if (cls.has_gate)
                {
                    slot.gate = allocateMatrixSlot(
                        cls.gate_type, cls.expert_intermediate, cls.d_model, cls.numerical_policy, slot_placement);
                }
                slot.up = allocateMatrixSlot(
                    cls.up_type, cls.expert_intermediate, cls.d_model, cls.numerical_policy, slot_placement);
                slot.down = allocateMatrixSlot(
                    cls.down_type, cls.d_model, cls.expert_intermediate, cls.numerical_policy, slot_placement);
                pool.free_slots.push_back(next_slot);
                ++next_slot;
            }
        }

        // Preallocate per-worker O_DIRECT read buffers, repack scratches, extra io_uring read buffers,
        // and extra parallel repack scratches strictly matching geometry.stagingBytes() under PMA.
        const std::size_t n_workers = static_cast<std::size_t>(geometry.policy().io_threads);
        worker_scratches.resize(n_workers);
        for (std::size_t w = 0; w < n_workers; ++w)
        {
            worker_scratches[w].read_buf =
                staging_placement.allocateAligned<std::uint8_t>(geometry.perWorkerReadBufferBytes(), kDirectIOAlignment);
            worker_scratches[w].repack_buf =
                staging_placement.allocate<std::uint8_t>(geometry.perWorkerRepackScratchBytes());
        }
        const std::size_t total_ring_slots = std::max(n_workers, geometry.ioRingReadSlots());
        const std::size_t extra_ring_slots = total_ring_slots - n_workers;
        extra_ring_read_bufs.resize(extra_ring_slots);
        for (std::size_t i = 0; i < extra_ring_slots; ++i)
        {
            extra_ring_read_bufs[i] =
                staging_placement.allocateAligned<std::uint8_t>(geometry.perWorkerReadBufferBytes(), kDirectIOAlignment);
        }
        const std::size_t total_repack_slots = std::max(n_workers, geometry.repackScratchSlots());
        const std::size_t extra_repack_slots = total_repack_slots - n_workers;
        extra_repack_bufs.resize(extra_repack_slots);
        for (std::size_t i = 0; i < extra_repack_slots; ++i)
        {
            extra_repack_bufs[i] =
                staging_placement.allocate<std::uint8_t>(geometry.perWorkerRepackScratchBytes());
        }

        free_ring_bufs.reserve(total_ring_slots);
        for (std::size_t i = total_ring_slots; i > 0u; --i)
            free_ring_bufs.push_back(i - 1u);
        free_repack_scratches.reserve(total_repack_slots);
        for (std::size_t i = total_repack_slots; i > 0u; --i)
            free_repack_scratches.push_back(i - 1u);

        // Initialize zero-dependency Linux io_uring if file descriptors are open and not disabled by env.
        const bool disable_uring = DebugEnv::isTruthyEnv("LLAMINAR_MOE_STORAGE_DISABLE_IO_URING");
        if (!disable_uring && !open_files.empty())
        {
            const std::uint32_t ring_entries = static_cast<std::uint32_t>(
                std::max<std::size_t>(64u, total_ring_slots * 2u));
            (void)io_ring.init(ring_entries);
        }

        // Opt-in routing trace recorder for offline Belady MIN cache simulation.
        if (const char *trace_path = DebugEnv::envValue("LLAMINAR_MOE_STORAGE_TRACE");
            trace_path && trace_path[0] != '\0')
        {
            trace_file.open(trace_path, std::ios::out | std::ios::trunc);
            if (trace_file.is_open())
                trace_file << "step,phase,layer,class_idx,expert_id\n";
        }

        sketch.init(geometry.totalSlots(), geometry.policy().aging_factor);
        expert_scaled_score.assign(expert_to_slot.size(), 0.0);
        horizon_entries.assign(expert_to_slot.size(), ExpertHorizonEntry{});
        std::size_t prior_slots = 256u;
        while (prior_slots < total_logical && prior_slots < 8192u)
            prior_slots <<= 1u;
        token_priors.assign(prior_slots, TokenPriorSlot{});
        token_prior_mask = prior_slots - 1u;
        last_layer_experts.resize(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i)
            last_layer_experts[i].reserve(static_cast<std::size_t>(std::max(1, layers[i].top_k)));
        layer_window_ns.assign(layers.size(), 0.0);
        layer_window_samples.assign(layers.size(), 0u);

        std::size_t pass_active_experts = 0u;
        for (const auto &layer : geometry.layers())
            pass_active_experts += static_cast<std::size_t>(std::max(1, layer.top_k));
        const double halflife_events = std::clamp(
            6.0 * static_cast<double>(std::max<std::size_t>(1u, pass_active_experts)),
            512.0,
            16384.0);
        lrfu_step_mul = std::exp2(1.0 / halflife_events);
        lrfu_phase_beta = (geometry.layers().size() > 1u) ? 0.50 : 0.0;
        lrfu_scale = 1.0;
        lrfu_clock = 0u;

        counters.total_slots = geometry.totalSlots();
        counters.working_floor_slots = geometry.workingFloorSlots();
        counters.slot_pool_bytes = geometry.slotPoolBytes();
        counters.staging_bytes = geometry.stagingBytes();
        counters.direct_io_active = direct_io_active;
        counters.io_ring_active = io_ring.active();
        counters.io_ring_queue_depth = io_ring.active() ? total_ring_slots : n_workers;

        // Launch either 1 decoupled io_uring dispatcher + 2-gear parallel repack pool,
        // or classic pread worker pool fallback.
        if (io_ring.active())
        {
            // Keep 1 scratch slot available for the waiting compute thread during demand stalls
            // (so all `total_repack_slots` cores run parallel repack on demand wait, while only
            // worker 0 runs in the background during active OpenMP compute!).
            const std::size_t n_repack =
                (total_repack_slots > 1u) ? (total_repack_slots - 1u) : 1u;
            counters.repack_worker_count = n_repack;
            workers.reserve(1u);
            workers.emplace_back([this]() { ioRingWorkerLoop(); });
            repack_workers.reserve(n_repack);
            for (std::size_t r = 0; r < n_repack; ++r)
                repack_workers.emplace_back([this, r]() { repackWorkerLoop(r); });
        }
        else
        {
            io_ring_exited = true;
            counters.repack_worker_count = n_workers;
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
                 << "(qd=" << counters.io_ring_queue_depth
                 << ",io_threads=" << workers.size()
                 << ",repack_workers=" << counters.repack_worker_count
                 << ",repack_scratches=" << total_repack_slots << ")"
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
        notifyAllRepackWorkers();
        completion_cv.notify_all();
        for (auto &t : workers)
        {
            if (t.joinable())
                t.join();
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            io_ring_exited = true;
        }
        notifyAllRepackWorkers();
        for (auto &t : repack_workers)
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
#if defined(__linux__)
            {
                struct statfs fs_info{};
                if (::fstatfs(fd, &fs_info) == 0 &&
                    static_cast<unsigned long>(fs_info.f_type) == static_cast<unsigned long>(BTRFS_SUPER_MAGIC))
                {
                    int inode_flags = 0;
                    if (::ioctl(fd, FS_IOC_GETFLAGS, &inode_flags) == 0 &&
                        (inode_flags & FS_NOCOW_FL) == 0)
                    {
                        LOG_WARN("[MoEStorageCache] GGUF shard '" << path
                                 << "' sits on btrfs with data checksums enabled; per-4KiB checksum "
                                    "verification can cap random NVMe reads by ~2.5x. Consider placing "
                                    "SSD-streamed shards in a 'chattr +C' (nodatasum) directory.");
                    }
                }
            }
#endif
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

    // ---- H-OPT Horizon & Online Token-Routing Prior Helpers (caller holds mutex) ----

    static constexpr std::uint64_t kHoptInf = std::numeric_limits<std::uint64_t>::max();

    [[nodiscard]] static std::uint64_t makeTokenPriorTag(std::int32_t token_id, std::size_t compact_layer) noexcept
    {
        return (1ULL << 63) |
               ((static_cast<std::uint64_t>(static_cast<std::uint32_t>(token_id)) & 0x7FFFFFFFFFFFULL) << 16) |
               (static_cast<std::uint64_t>(compact_layer) & 0xFFFFu);
    }

    [[nodiscard]] std::size_t tokenPriorBucket(std::int32_t token_id, std::size_t compact_layer) const noexcept
    {
        std::uint64_t x =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(token_id)) << 16) ^
            static_cast<std::uint64_t>(compact_layer);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (static_cast<std::size_t>(x) & token_prior_mask) & ~std::size_t(1u);
    }

    [[nodiscard]] const TokenPriorSlot *lookupTokenPriorLocked(std::int32_t token_id, std::size_t compact_layer) const noexcept
    {
        if (token_priors.empty() || token_id < 0)
            return nullptr;
        const std::uint64_t tag = makeTokenPriorTag(token_id, compact_layer);
        const std::size_t b = tokenPriorBucket(token_id, compact_layer);
        if (token_priors[b].tag == tag)
            return &token_priors[b];
        if (token_priors[b + 1u].tag == tag)
            return &token_priors[b + 1u];
        return nullptr;
    }

    void updateTokenPriorLocked(std::int32_t token_id, std::size_t compact_layer, const int *experts, int count) noexcept
    {
        if (token_priors.empty() || token_id < 0 || !experts || count <= 0)
            return;
        const std::uint64_t tag = makeTokenPriorTag(token_id, compact_layer);
        const std::size_t b = tokenPriorBucket(token_id, compact_layer);
        const std::uint8_t n = static_cast<std::uint8_t>(
            std::min<int>(count, static_cast<int>(TokenPriorSlot::kMaxExperts)));
        ++token_prior_clock;

        TokenPriorSlot *slot = nullptr;
        if (token_priors[b].tag == tag)
            slot = &token_priors[b];
        else if (token_priors[b + 1u].tag == tag)
            slot = &token_priors[b + 1u];

        if (slot)
        {
            int overlap = 0;
            for (std::uint8_t i = 0; i < n; ++i)
            {
                const std::uint16_t e = static_cast<std::uint16_t>(experts[i]);
                for (std::uint8_t j = 0; j < slot->count; ++j)
                {
                    if (slot->experts[j] == e)
                    {
                        ++overlap;
                        break;
                    }
                }
            }
            if (overlap * 2 >= static_cast<int>(n))
            {
                if (slot->confirmations < 255u)
                    ++slot->confirmations;
            }
            else
            {
                slot->confirmations = 1u;
            }
            slot->count = n;
            for (std::uint8_t i = 0; i < n; ++i)
                slot->experts[i] = static_cast<std::uint16_t>(experts[i]);
            slot->age = token_prior_clock;
            return;
        }

        // Miss: fill an empty slot or evict the older way in this 2-way set.
        if (token_priors[b].tag == 0u)
            slot = &token_priors[b];
        else if (token_priors[b + 1u].tag == 0u)
            slot = &token_priors[b + 1u];
        else
        {
            const std::uint16_t age0 = static_cast<std::uint16_t>(token_prior_clock - token_priors[b].age);
            const std::uint16_t age1 = static_cast<std::uint16_t>(token_prior_clock - token_priors[b + 1u].age);
            slot = (age0 >= age1) ? &token_priors[b] : &token_priors[b + 1u];
        }
        slot->tag = tag;
        slot->count = n;
        slot->confirmations = 1u;
        slot->age = token_prior_clock;
        for (std::uint8_t i = 0; i < n; ++i)
            slot->experts[i] = static_cast<std::uint16_t>(experts[i]);
    }

    void recordHorizonTopLocked(std::size_t fidx, std::uint64_t nu, std::uint64_t step) noexcept
    {
        if (fidx >= horizon_entries.size() || nu < hopt_logical_now)
            return;
        auto &he = horizon_entries[fidx];
        if (he.top_epoch != forecast_epoch || he.top_nu < hopt_logical_now || nu < he.top_nu)
        {
            he.top_epoch = forecast_epoch;
            he.top_nu = nu;
            he.top_step = step;
        }
    }

    void recordHorizonSecondaryLocked(std::size_t fidx, std::uint64_t nu, std::uint64_t step, std::uint16_t rank) noexcept
    {
        if (fidx >= horizon_entries.size() || nu < hopt_logical_now)
            return;
        auto &he = horizon_entries[fidx];
        if (he.sec_epoch != forecast_epoch || he.sec_nu < hopt_logical_now || nu < he.sec_nu)
        {
            he.sec_epoch = forecast_epoch;
            he.sec_nu = nu;
            he.sec_step = step;
            he.sec_rank = rank;
        }
        else if (nu == he.sec_nu && rank < he.sec_rank)
        {
            he.sec_rank = rank;
        }
    }

    /**
     * @brief Update H-OPT layer-entry timing window (`W_l`), logical clock, and overrun feedback
     *        when actual routing for @p compact layer becomes known (caller holds mutex).
     */
    void onLayerEntryLocked(
        std::size_t compact,
        int layer_idx,
        CpuRoutedExpertAccessPhase phase,
        const std::unordered_set<ExpertKey, ExpertKeyHash> *active_batch_keys = nullptr) noexcept
    {
        const std::size_t num_layers = std::max<std::size_t>(1u, geometry.layers().size());
        if (phase == CpuRoutedExpertAccessPhase::Prefill)
        {
            has_prev_layer_entry = false;
            suppress_next_prefetch_for_layer = false;
            last_prefetch_batch.clear();
            return;
        }

        // Advance logical clock monotonic with (hopt_step, compact). If compact wrapped around
        // without an explicit publishDraftHorizon() call (plain non-speculative decode), advance hopt_step.
        const bool wrapped_step = has_prev_layer_entry && compact <= prev_layer_compact;
        if (wrapped_step)
        {
            if (lrfu_step_access_accum > 0u)
            {
                const double sample = static_cast<double>(lrfu_step_access_accum);
                if (lrfu_ema_step_accesses <= 0.0)
                    lrfu_ema_step_accesses = sample;
                else
                    lrfu_ema_step_accesses = 0.7 * lrfu_ema_step_accesses + 0.3 * sample;
                ++lrfu_step_samples;
                if (lrfu_step_samples >= 2u)
                {
                    const double adaptive_hl = std::clamp(4.5 * lrfu_ema_step_accesses, 512.0, 16384.0);
                    lrfu_step_mul = std::exp2(1.0 / adaptive_hl);
                }
                lrfu_step_access_accum = 0u;
            }
            if ((hopt_step * num_layers + compact) < hopt_logical_now)
                ++hopt_step;
        }
        if (active_batch_keys)
            lrfu_step_access_accum += active_batch_keys->size();
        const std::uint64_t cur_tau = hopt_step * num_layers + compact;
        if (cur_tau > hopt_logical_now)
            hopt_logical_now = cur_tau;

        const auto now = std::chrono::steady_clock::now();
        if (has_prev_layer_entry && prev_layer_compact < layer_window_ns.size())
        {
            const std::uint64_t interval_ns = static_cast<std::uint64_t>(
                std::max<std::int64_t>(
                    0,
                    std::chrono::duration_cast<std::chrono::nanoseconds>(now - prev_layer_entry_tp).count()));
            const double net_window =
                (interval_ns > prev_layer_demand_wait_ns)
                    ? static_cast<double>(interval_ns - prev_layer_demand_wait_ns)
                    : 0.0;
            // Ignore pathological multi-second pauses (e.g., between user turns).
            if (net_window < 5e9)
            {
                if (layer_window_samples[prev_layer_compact] == 0u)
                    layer_window_ns[prev_layer_compact] = net_window;
                else
                    layer_window_ns[prev_layer_compact] =
                        0.9 * layer_window_ns[prev_layer_compact] + 0.1 * net_window;
                ++layer_window_samples[prev_layer_compact];
            }
        }
        prev_layer_entry_tp = now;
        prev_layer_compact = compact;
        has_prev_layer_entry = true;
        prev_layer_demand_wait_ns = 0u;

        // Cancel expired unstarted speculative prefetches from this step at or before this layer
        // that were NOT selected by this layer's actual routing: saves 100% of their NVMe bytes and repack CPU!
        if (!speculative_queue.empty())
        {
            for (auto qit = speculative_queue.begin(); qit != speculative_queue.end();)
            {
                auto &job = *qit;
                bool cancel = false;
                if (job && !job->started && !job->promoted_to_demand && job->target_step == hopt_step)
                {
                    if (const auto lit = layer_to_compact.find(job->layer_idx);
                        lit != layer_to_compact.end() && lit->second <= compact)
                    {
                        const bool demanded_now =
                            (job->layer_idx == layer_idx) && active_batch_keys &&
                            (active_batch_keys->count(ExpertKey{job->layer_idx, job->expert_id}) > 0u);
                        if (!demanded_now)
                            cancel = true;
                    }
                }
                if (cancel)
                {
                    auto stolen = std::move(*qit);
                    qit = speculative_queue.erase(qit);
                    inflight.erase(ExpertKey{stolen->layer_idx, stolen->expert_id});
                    auto &s = slots[stolen->slot_index];
                    auto &pool = class_pools[s.class_idx];
                    if (s.pin_count > 0)
                    {
                        --s.pin_count;
                        if (s.pin_count == 0 && counters.pinned_slots > 0)
                            --counters.pinned_slots;
                    }
                    stolen->done = true;
                    stolen->published = true;
                    if (s.pin_count == 0)
                        pool.free_slots.push_back(s.slot_index);
                }
                else
                {
                    ++qit;
                }
            }
        }

        // H-OPT overrun feedback (arXiv:2612.35846 Appendix B):
        // Count an overrun only when a STARTED, UNNEEDED speculative prefetch for this layer
        // is still occupying NVMe DMA when this layer enters (never penalize demanded hits or
        // already-cancelled unstarted jobs or future-layer horizon prefetches).
        suppress_next_prefetch_for_layer = false;
        if (!last_prefetch_batch.empty())
        {
            bool any_unneeded_unfinished = false;
            for (const auto &job : last_prefetch_batch)
            {
                if (!job || job->done || !job->started)
                    continue;
                if (job->layer_idx != layer_idx)
                    continue;
                const bool demanded_now =
                    active_batch_keys &&
                    (active_batch_keys->count(ExpertKey{job->layer_idx, job->expert_id}) > 0u);
                if (!demanded_now)
                {
                    any_unneeded_unfinished = true;
                    break;
                }
            }
            if (any_unneeded_unfinished)
            {
                ++counters.hopt_prefetch_overruns;
                hopt_safety = std::max(0.45, 0.90 * hopt_safety);
                suppress_next_prefetch_for_layer = true;
            }
            else
            {
                hopt_safety = std::min(0.95, hopt_safety + 0.03);
            }
            counters.hopt_safety_factor_milli = static_cast<std::uint64_t>(std::llround(hopt_safety * 1000.0));
            last_prefetch_batch.clear();
        }
    }

    void recordDemandCopyCostSampleLocked(std::uint64_t wait_ns, std::size_t miss_count) noexcept
    {
        prev_layer_demand_wait_ns += wait_ns;
        if (miss_count == 0u || wait_ns == 0u)
            return;
        ++copy_cost_sample_tick;
        // Sample on the first demand transfer and periodically thereafter (every 32 layer-steps, or during warmup).
        if (expert_copy_cost_ns <= 0.0 || copy_cost_sample_tick <= 8u || (copy_cost_sample_tick & 31u) == 0u)
        {
            const double per_exp = static_cast<double>(wait_ns) / static_cast<double>(miss_count);
            if (per_exp > 1e3 && per_exp < 5e9)
            {
                if (expert_copy_cost_ns <= 0.0)
                    expert_copy_cost_ns = per_exp;
                else
                    expert_copy_cost_ns = 0.9 * expert_copy_cost_ns + 0.1 * per_exp;
            }
        }
    }

    /** @brief Stamp O(1) batch protection epoch on every currently resident expert in @p expert_ids (caller holds mutex). */
    std::uint64_t stampProtectedBatchLocked(std::size_t compact, std::span<const int> expert_ids) noexcept
    {
        if (expert_ids.empty() || compact >= layer_lookup_base.size())
            return 0u;
        const std::uint64_t epoch = ++batch_protect_epoch;
        const int num_experts = geometry.layers()[compact].num_experts;
        const std::size_t base = layer_lookup_base[compact];
        for (const int eid : expert_ids)
        {
            if (eid < 0 || eid >= num_experts)
                continue;
            const std::int32_t sidx = expert_to_slot[base + static_cast<std::size_t>(eid)];
            if (sidx >= 0)
                slots[static_cast<std::size_t>(sidx)].protected_epoch = epoch;
        }
        return epoch;
    }

    /**
     * @brief Select and detach a victim slot from @p pool using H-OPT 3-Tier Finite-Horizon Next-Use
     *        Eviction with Phase-Aware LRFU tie-breaking (caller holds mutex).
     *
     * Eviction tier order (arXiv:2612.35846 Section 3.3):
     *   - Tier 0 (Unforecast): Phase-Aware LRFU (`decayed_freq - beta * d_ahead / N_layers`).
     *   - Tier 1 (Secondary, `nu_sec < nu_top`): worst predicted rank (largest `sec_rank`) first,
     *     ties by Phase-Aware LRFU.
     *   - Tier 2 (Top-K, `nu_top <= nu_sec < inf`): farthest predicted next-use (largest `nu_top`) first
     *     (Belady OPT), ties by expert ID / Phase-Aware LRFU.
     *
     * When `strict_prefetch_step` is true (prefetching for `candidate_step`), forecasted residents
     * (Tier 1 or Tier 2) are eligible ONLY if their assigned tier's next access falls in a strictly
     * later target step (`victim_step > candidate_step`).
     */
    std::optional<std::uint32_t> tryAcquireVictimSlotLocked(
        std::uint32_t class_idx,
        int request_layer_idx,
        int request_expert_id,
        bool for_speculative,
        std::uint64_t protect_epoch = 0u,
        bool use_hopt_tiers = true,
        bool strict_prefetch_step = false,
        std::uint64_t candidate_step = kHoptInf) noexcept
    {
        auto &pool = class_pools[class_idx];
        if (!pool.free_slots.empty())
        {
            const std::uint32_t idx = pool.free_slots.back();
            pool.free_slots.pop_back();
            return idx;
        }

        const std::size_t num_layers = std::max<std::size_t>(1u, geometry.layers().size());
        const auto cur_it = layer_to_compact.find(request_layer_idx);
        const std::size_t cur_compact = (cur_it != layer_to_compact.end()) ? cur_it->second : 0u;
        const double inv_scale = 1.0 / lrfu_scale;
        const double phase_pen_scale = lrfu_phase_beta / static_cast<double>(num_layers);
        const bool tiers_enabled = use_hopt_tiers && hopt_horizon_active;
        // During multi-layer prefill scans (outside H-OPT decode horizons), layers are visited
        // cyclically (0..L-1) across prompt chunks. Classic LRU evicts the oldest layer (layer 0)
        // right before the next chunk revisits it (0% hit rate). Preferring Probationary slots
        // with the largest cyclic forward distance d_ahead (just-finished layer L-1) implements
        // Belady-optimal cyclic scan resistance while keeping hot Protected decode experts safe.
        const bool prefill_belady_scan =
            (active_step_phase == CpuRoutedExpertAccessPhase::Prefill) &&
            !for_speculative &&
            !tiers_enabled &&
            (num_layers > 1u);

        std::int32_t best_victim = -1;
        int best_tier = 99;
        std::uint16_t best_sec_rank = 0u;
        std::uint64_t best_top_nu = 0u;
        double best_rank = std::numeric_limits<double>::infinity();
        std::size_t best_d_ahead = 0u;
        std::uint64_t best_touch = 0u;
        int best_expert_id = -1;
        bool best_is_unverified_spec = false;
        bool skipped_any_by_step = false;

        auto considerSlot = [&](std::uint32_t sidx) noexcept
        {
            const auto &s = slots[sidx];
            if (s.pin_count > 0 || s.layer_idx < 0 ||
                (protect_epoch != 0u && s.protected_epoch == protect_epoch))
                return;

            int tier = 0;
            std::uint16_t sec_rank = 0u;
            std::uint64_t top_nu = 0u;
            std::uint64_t victim_step = kHoptInf;

            if (tiers_enabled && s.flat_idx < horizon_entries.size())
            {
                const auto &he = horizon_entries[s.flat_idx];
                const std::uint64_t nu_top =
                    (he.top_epoch == forecast_epoch && he.top_nu >= hopt_logical_now)
                        ? he.top_nu
                        : kHoptInf;
                const std::uint64_t nu_sec =
                    (he.sec_epoch == forecast_epoch && he.sec_nu >= hopt_logical_now)
                        ? he.sec_nu
                        : kHoptInf;
                if (nu_top != kHoptInf && nu_top <= nu_sec)
                {
                    tier = 2;
                    top_nu = nu_top;
                    victim_step = he.top_step;
                }
                else if (nu_sec != kHoptInf)
                {
                    tier = 1;
                    sec_rank = he.sec_rank;
                    victim_step = he.sec_step;
                }
            }

            // H-OPT strict prefetch victim eligibility: forecasted resident must belong to a
            // strictly later target step than the prefetch candidate (later layer in same step ineligible).
            if (strict_prefetch_step && tier > 0 && candidate_step != kHoptInf && victim_step <= candidate_step)
            {
                skipped_any_by_step = true;
                return;
            }

            // Branchless cyclic forward distance in [1, num_layers] (zero integer division).
            const std::size_t d_ahead =
                (num_layers <= 1u)
                    ? 1u
                    : ((s.compact_layer > cur_compact)
                           ? (s.compact_layer - cur_compact)
                           : (s.compact_layer + num_layers - cur_compact));
            const double true_s =
                (s.flat_idx < expert_scaled_score.size())
                    ? (expert_scaled_score[s.flat_idx] * inv_scale)
                    : 0.0;
            const bool is_unverified_spec =
                for_speculative && tier == 0 && s.loaded_by_speculative && !s.ever_demanded && s.layer_idx != request_layer_idx;
            const double lrfu_rank = is_unverified_spec
                                         ? (-1e9 - static_cast<double>(d_ahead))
                                         : ((prefill_belady_scan && !s.in_protected)
                                                ? (-1e6 * static_cast<double>(d_ahead) + true_s)
                                                : (true_s - phase_pen_scale * static_cast<double>(d_ahead)));

            bool better = false;
            if (best_victim < 0)
            {
                better = true;
            }
            else if (tier != best_tier)
            {
                better = (tier < best_tier);
            }
            else if (tier == 0)
            {
                if (lrfu_rank < best_rank - 1e-12)
                {
                    better = true;
                }
                else if (std::abs(lrfu_rank - best_rank) <= 1e-12)
                {
                    if (d_ahead > best_d_ahead || (d_ahead == best_d_ahead && s.last_touch > best_touch))
                        better = true;
                }
            }
            else if (tier == 1)
            {
                // Secondary tier: evict worst rank (largest sec_rank) first, ties by Phase-Aware LRFU.
                if (sec_rank != best_sec_rank)
                    better = (sec_rank > best_sec_rank);
                else if (lrfu_rank < best_rank - 1e-12)
                    better = true;
                else if (std::abs(lrfu_rank - best_rank) <= 1e-12 && s.last_touch < best_touch)
                    better = true;
            }
            else
            {
                // Top-K tier: Belady OPT — evict farthest predicted next-use (largest top_nu) first,
                // breaking ties by expert ID (matching H-OPT Section 3.3).
                if (top_nu != best_top_nu)
                    better = (top_nu > best_top_nu);
                else if (s.expert_id != best_expert_id)
                    better = (s.expert_id > best_expert_id);
                else if (lrfu_rank < best_rank - 1e-12)
                    better = true;
            }

            if (better)
            {
                best_victim = static_cast<std::int32_t>(sidx);
                best_tier = tier;
                best_sec_rank = sec_rank;
                best_top_nu = top_nu;
                best_rank = lrfu_rank;
                best_d_ahead = d_ahead;
                best_touch = s.last_touch;
                best_expert_id = s.expert_id;
                best_is_unverified_spec = is_unverified_spec;
            }
        };

        // For large slot pools (>512 slots), sample the coldest LRU tails first in O(1) bounded time
        // instead of walking all 3K-5K slots under mutex on every eviction (which serialized OpenMP
        // routing stages). Under prefill Belady scan mode, also probe the MRU probation head
        // (skipping pinned current-layer slots) so the just-finished layer (largest d_ahead) is
        // found in O(1) instead of evicting layer 0 from the LRU tail.
        if (pool.slot_count > 512u)
        {
            if (prefill_belady_scan)
            {
                std::uint32_t eligible_seen = 0u;
                std::uint32_t hops = 0u;
                constexpr std::uint32_t kHeadEligibleBudget = 128u;
                constexpr std::uint32_t kHeadMaxHops = 768u;
                for (std::int32_t cur = pool.probation.head;
                     cur >= 0 && eligible_seen < kHeadEligibleBudget && hops < kHeadMaxHops;
                     ++hops)
                {
                    const auto &sl = slots[static_cast<std::size_t>(cur)];
                    const std::int32_t nxt = sl.next;
                    if (sl.pin_count == 0 && sl.layer_idx >= 0)
                    {
                        considerSlot(static_cast<std::uint32_t>(cur));
                        ++eligible_seen;
                    }
                    cur = nxt;
                }
            }
            const std::uint32_t prob_budget =
                (active_step_phase == CpuRoutedExpertAccessPhase::Prefill) ? 128u : 192u;
            constexpr std::uint32_t kProtBudget = 64u;
            std::uint32_t scanned = 0u;
            for (std::int32_t cur = pool.probation.tail; cur >= 0 && scanned < prob_budget; ++scanned)
            {
                const std::int32_t prev = slots[static_cast<std::size_t>(cur)].prev;
                considerSlot(static_cast<std::uint32_t>(cur));
                cur = prev;
            }
            if (best_victim < 0 || (tiers_enabled && best_tier > 0))
            {
                scanned = 0u;
                for (std::int32_t cur = pool.protected_lru.tail; cur >= 0 && scanned < kProtBudget; ++scanned)
                {
                    const std::int32_t prev = slots[static_cast<std::size_t>(cur)].prev;
                    considerSlot(static_cast<std::uint32_t>(cur));
                    cur = prev;
                }
            }
        }
        if (best_victim < 0 || (tiers_enabled && best_tier > 0))
        {
            for (std::uint32_t offset = 0u; offset < pool.slot_count; ++offset)
                considerSlot(pool.first_slot + offset);
        }

        if (best_victim < 0)
        {
            if (strict_prefetch_step && skipped_any_by_step)
                ++counters.hopt_prefetch_step_skips;
            if (for_speculative)
                ++counters.admission_rejections;
            return std::nullopt;
        }

        if (for_speculative && best_tier == 0 && !best_is_unverified_spec)
        {
            // Non-polluting speculative admission: allow recycling cold/just-finished unforecast experts
            // without ever evicting hot multi-hit core experts.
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
        FaultInjector local_fault_injector;
        {
            std::lock_guard<std::mutex> lock(mutex);
            local_fault_injector = fault_injector;
        }
        if (local_fault_injector)
            local_fault_injector(layer_idx, expert_id, role);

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
                const std::size_t min_required = head_pad + raw_bytes;
                const std::size_t read_len =
                    it->second.direct_io ? roundUp(min_required, kDirectIOAlignment)
                                         : raw_bytes;
                if (read_len > scratch.read_buf.size())
                    throw std::runtime_error("MoE storage cache staging buffer too small for aligned read");
                const std::size_t actual_read = preadAllExact(
                    it->second.fd, scratch.read_buf.data(), read_len, aligned_off, file_loc->file_path, min_required);
                if (!it->second.direct_io)
                {
#if defined(POSIX_FADV_DONTNEED)
                    (void)::posix_fadvise(
                        it->second.fd,
                        static_cast<off_t>(aligned_off),
                        static_cast<off_t>(actual_read),
                        POSIX_FADV_DONTNEED);
#endif
                }
                const auto t1 = std::chrono::steady_clock::now();
                io_ns_accum += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                bytes_read_accum += actual_read;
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

    AlignedVector<std::uint8_t> &repackScratchAt(std::size_t idx) noexcept
    {
        if (idx < worker_scratches.size())
            return worker_scratches[idx].repack_buf;
        return extra_repack_bufs[idx - worker_scratches.size()];
    }

    std::size_t totalRingReadBuffers() const noexcept
    {
        return worker_scratches.size() + extra_ring_read_bufs.size();
    }

    std::size_t totalRepackScratches() const noexcept
    {
        return worker_scratches.size() + extra_repack_bufs.size();
    }

    void finalizeJobLocked(
        const std::shared_ptr<InflightJob> &job,
        bool ok,
        const std::string &err,
        std::uint64_t io_ns,
        std::uint64_t repack_ns,
        std::uint64_t bytes_read)
    {
        if (job->published)
            return;
        job->published = true;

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
            // H-OPT Section 3.3: only actual demand updates recency; prefetched experts get no recency boost.
            slot.last_touch = job->promoted_to_demand ? lrfu_clock : 0u;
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

    void completeOneMatrixLocked(
        const std::shared_ptr<InflightJob> &job,
        bool mat_ok,
        const std::string &mat_err,
        std::uint64_t mat_io_ns,
        std::uint64_t mat_repack_ns,
        std::uint64_t mat_bytes)
    {
        job->io_ns += mat_io_ns;
        job->repack_ns += mat_repack_ns;
        job->bytes_read += mat_bytes;
        if (!mat_ok)
        {
            job->failed = true;
            if (job->error_msg.empty())
                job->error_msg = mat_err;
        }
        if (job->remaining_mats > 0)
            --job->remaining_mats;
        if (job->remaining_mats == 0 && !job->published)
        {
            const bool ok = !job->failed;
            const std::string err = ok ? std::string{} :
                (job->error_msg.empty() ? std::string("MoE storage cache fatal matrix error") : job->error_msg);
            finalizeJobLocked(job, ok, err, job->io_ns, job->repack_ns, job->bytes_read);
            completion_cv.notify_all();
        }
    }

    /** @brief Repack one completed io_uring matrix off-lock, then release staging + scratch and finalize job if last matrix. */
    void executeRepackTask(const MatrixRepackTask &task, std::size_t scratch_idx)
    {
        bool ok = true;
        std::string err;
        std::uint64_t mat_repack_ns = 0u;

        bool skip_repack = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (task.job->failed)
            {
                skip_repack = true;
                ok = false;
                err = !task.job->error_msg.empty()
                    ? task.job->error_msg
                    : "MoE storage cache expert read failed before repack";
            }
            else if (poisoned)
            {
                skip_repack = true;
                ok = false;
                err = !poison_error.empty()
                    ? poison_error
                    : "MoE storage cache poisoned before repack";
            }
        }

        if (!skip_repack)
        {
            try
            {
                const std::uint8_t *buf_ptr = ringReadBufferAt(task.ring_buf_idx).data();
                const std::span<const std::byte> raw_slice{
                    reinterpret_cast<const std::byte *>(buf_ptr + task.head_pad),
                    task.raw_bytes};
                repackRawIntoSlot(*task.mat_slot, raw_slice, repackScratchAt(scratch_idx), mat_repack_ns);
            }
            catch (const std::exception &ex)
            {
                ok = false;
                err = ex.what();
            }
            catch (...)
            {
                ok = false;
                err = "Unknown fatal error repacking routed expert";
            }
        }

        bool wake_io = false;
        bool wake_bg = false;
        bool wake_turbo = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            free_repack_scratches.push_back(scratch_idx);
            free_ring_bufs.push_back(task.ring_buf_idx);
            ++counters.repack_parallel_tasks;
            completeOneMatrixLocked(task.job, ok, err, /*mat_io_ns=*/0u, mat_repack_ns, task.read_len);
            wake_io = true;
            wake_bg = !repack_demand_queue.empty() || !repack_spec_queue.empty();
            wake_turbo = (demand_waiters > 0u) && !repack_demand_queue.empty();
        }
        if (wake_io)
            worker_cv.notify_one();
        if (wake_bg)
            repack_cv.notify_one();
        if (wake_turbo)
            repack_turbo_cv.notify_one();
    }

    /**
     * @brief 2-gear parallel repack worker loop:
     *   - Worker 0 runs continuously on `repack_cv` for background demand & speculative repacks.
     *   - Workers 1..N-1 are demand-turbo helpers on `repack_turbo_cv` that sleep during OpenMP compute
     *     and wake immediately when the compute thread blocks in `waitForJobsLocked()`.
     */
    void repackWorkerLoop(std::size_t worker_idx)
    {
        const bool turbo_only = (worker_idx >= 1u);
        std::condition_variable &my_cv = turbo_only ? repack_turbo_cv : repack_cv;
        for (;;)
        {
            MatrixRepackTask task;
            std::size_t scratch_idx = 0u;
            {
                std::unique_lock<std::mutex> lock(mutex);
                my_cv.wait(lock, [&]() {
                    if (stop_requested && io_ring_exited && repack_demand_queue.empty() && repack_spec_queue.empty())
                        return true;
                    if (free_repack_scratches.empty())
                        return false;
                    if (turbo_only)
                    {
                        if (stop_requested && (!repack_demand_queue.empty() || !repack_spec_queue.empty()))
                            return true;
                        return demand_waiters > 0u && !repack_demand_queue.empty();
                    }
                    return !repack_demand_queue.empty() || !repack_spec_queue.empty();
                });

                if (stop_requested && io_ring_exited && repack_demand_queue.empty() && repack_spec_queue.empty())
                    return;

                if (free_repack_scratches.empty())
                    continue;

                if (!repack_demand_queue.empty())
                {
                    task = std::move(repack_demand_queue.front());
                    repack_demand_queue.pop_front();
                }
                else if ((!turbo_only || stop_requested) && !repack_spec_queue.empty())
                {
                    task = std::move(repack_spec_queue.front());
                    repack_spec_queue.pop_front();
                }
                else
                {
                    continue;
                }

                scratch_idx = free_repack_scratches.back();
                free_repack_scratches.pop_back();
            }

            executeRepackTask(task, scratch_idx);
        }
    }

    /**
     * @brief Promote any queued speculative repack tasks belonging to @p job onto `repack_demand_queue`
     *        when a demand caller joins an in-flight prefetch (caller holds mutex).
     */
    void promoteRepackTasksForJobLocked(const std::shared_ptr<InflightJob> &job) noexcept
    {
        if (repack_spec_queue.empty())
            return;
        std::size_t moved = 0u;
        for (auto it = repack_spec_queue.begin(); it != repack_spec_queue.end();)
        {
            if (it->job == job)
            {
                repack_demand_queue.push_front(std::move(*it));
                it = repack_spec_queue.erase(it);
                ++moved;
            }
            else
            {
                ++it;
            }
        }
        if (moved > 0u)
            notifyAllRepackWorkers();
    }

    /**
     * @brief Wait for all demand jobs in @p jobs while waking turbo repack helpers and helping repack
     *        directly on the waiting compute thread (caller holds @p lock on `mutex`).
     */
    void waitForJobsLocked(
        std::unique_lock<std::mutex> &lock,
        std::span<const std::shared_ptr<InflightJob>> jobs)
    {
        auto allDoneOrPoisoned = [&]() noexcept -> bool
        {
            if (poisoned)
                return true;
            for (const auto &j : jobs)
            {
                if (!j->done)
                    return false;
            }
            return true;
        };

        const auto t_wait0 = std::chrono::steady_clock::now();
        if (!allDoneOrPoisoned())
        {
            ++demand_waiters;
            if (io_ring.active())
                notifyAllRepackWorkers();

            struct DemandWaitGuard
            {
                Impl *self;
                ~DemandWaitGuard() { --self->demand_waiters; }
            } guard{this};

            while (!allDoneOrPoisoned())
            {
                if (io_ring.active() && !free_repack_scratches.empty())
                {
                    if (!repack_demand_queue.empty())
                    {
                        MatrixRepackTask task = std::move(repack_demand_queue.front());
                        repack_demand_queue.pop_front();
                        const std::size_t scratch_idx = free_repack_scratches.back();
                        free_repack_scratches.pop_back();
                        lock.unlock();
                        executeRepackTask(task, scratch_idx);
                        lock.lock();
                        continue;
                    }
                    // Also help drain any speculative repack task whose job was promoted to demand.
                    auto pit = std::find_if(
                        repack_spec_queue.begin(), repack_spec_queue.end(),
                        [](const MatrixRepackTask &t) { return t.job && t.job->promoted_to_demand; });
                    if (pit != repack_spec_queue.end())
                    {
                        MatrixRepackTask task = std::move(*pit);
                        repack_spec_queue.erase(pit);
                        const std::size_t scratch_idx = free_repack_scratches.back();
                        free_repack_scratches.pop_back();
                        lock.unlock();
                        executeRepackTask(task, scratch_idx);
                        lock.lock();
                        continue;
                    }
                }
                completion_cv.wait(lock);
            }
        }

        const auto t_wait1 = std::chrono::steady_clock::now();
        const std::uint64_t wait_ns = static_cast<std::uint64_t>(
            std::max<std::int64_t>(
                0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait1 - t_wait0).count()));
        recordDemandCopyCostSampleLocked(wait_ns, jobs.size());

        for (const auto &job : jobs)
        {
            if (job->failed)
                throw std::runtime_error("MoE storage cache fatal read error: " + job->error_msg);
        }
        if (poisoned)
            throw std::runtime_error("MoE storage cache poisoned: " + poison_error);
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

            if (spec.has_gate)
            {
                materializeMatrixIntoSlot(
                    slot.gate, spec.gate_name, spec.gate_file, job->layer_idx, job->expert_id,
                    "gate", spec.gate_raw_bytes_per_expert, scratch, io_ns, repack_ns, bytes_read);
            }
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

    /**
     * @brief Continuous decoupled Linux io_uring dispatcher thread.
     *
     * Never blocks on CPU weight repacking: submits SQEs continuously from `exact_queue` (strict
     * priority) and `speculative_queue` into pooled O_DIRECT staging buffers, reaps CQEs, and
     * dispatches completed raw matrices to the parallel `repack_workers` pool so NVMe stays
     * saturated at full device bandwidth even across mixed demand/prefetch waves.
     */
    void ioRingWorkerLoop()
    {
        const std::size_t ring_buf_count = totalRingReadBuffers();
        const std::size_t qd_limit = std::max<std::size_t>(
            1u, std::min<std::size_t>(ring_buf_count, static_cast<std::size_t>(io_ring.capacity())));
        const std::size_t spec_qd_cap = std::min<std::size_t>(qd_limit, 6u);
        const std::size_t max_spec_pull = 1u;

        struct MatrixReadPrep
        {
            std::shared_ptr<InflightJob> job;
            PreallocatedMatrixSlot *mat_slot = nullptr;
            int fd = -1;
            bool direct_io = false;
            std::uint64_t aligned_off = 0u;
            std::size_t head_pad = 0u;
            std::size_t read_len = 0u;
            std::size_t raw_bytes = 0u;
            std::string file_path;
        };

        struct ActiveRingOp
        {
            bool in_use = false;
            std::shared_ptr<InflightJob> job;
            PreallocatedMatrixSlot *mat_slot = nullptr;
            int fd = -1;
            bool direct_io = false;
            std::uint64_t aligned_off = 0u;
            std::size_t head_pad = 0u;
            std::size_t read_len = 0u;
            std::size_t raw_bytes = 0u;
            std::size_t done = 0u;
            std::string file_path;
        };

        std::vector<ActiveRingOp> active_ops(ring_buf_count);
        std::deque<MatrixReadPrep> pending_exact_mats;
        std::deque<MatrixReadPrep> pending_spec_mats;
        std::vector<std::size_t> retry_buf_indices;
        retry_buf_indices.reserve(qd_limit);
        std::size_t inflight_sqes = 0u;

        auto abortPendingMats = [&](std::deque<MatrixReadPrep> &q, const std::string &reason)
        {
            if (q.empty())
                return;
            std::lock_guard<std::mutex> lock(mutex);
            while (!q.empty())
            {
                auto prep = std::move(q.front());
                q.pop_front();
                completeOneMatrixLocked(prep.job, /*mat_ok=*/false, reason, 0u, 0u, 0u);
            }
        };

        auto expandPulledJobs = [&](std::vector<std::shared_ptr<InflightJob>> &pulled, bool is_spec_batch)
        {
            std::vector<MatrixReadPrep> newly_added;
            newly_added.reserve(pulled.size() * 3u);

            for (auto &job : pulled)
            {
                int mats_prepared = 0;
                bool prep_failed = false;
                std::string prep_err;
                try
                {
                    const std::size_t compact = layer_to_compact.at(job->layer_idx);
                    const auto &spec = geometry.layers()[compact];
                    auto &slot = slots[job->slot_index];

                    const auto prepOne = [&](PreallocatedMatrixSlot &mat_slot,
                                             const std::string &tensor_name,
                                             const std::optional<IModelLoader::NativeWeightSourceFileLocation> &file_loc,
                                             const char *role,
                                             std::size_t raw_bytes)
                    {
                        FaultInjector local_fault_injector;
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            local_fault_injector = fault_injector;
                        }
                        if (local_fault_injector)
                            local_fault_injector(job->layer_idx, job->expert_id, role);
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
                                newly_added.push_back(MatrixReadPrep{
                                    .job = job,
                                    .mat_slot = &mat_slot,
                                    .fd = it->second.fd,
                                    .direct_io = it->second.direct_io,
                                    .aligned_off = aligned_off,
                                    .head_pad = head_pad,
                                    .read_len = read_len,
                                    .raw_bytes = raw_bytes,
                                    .file_path = file_loc->file_path,
                                });
                                ++mats_prepared;
                                return;
                            }
                        }
                        // Non-file fallback (mock loader): materialize synchronously using a free staging+scratch pair.
                        std::uint64_t fb_io = 0u, fb_repack = 0u, fb_bytes = 0u;
                        WorkerScratch tmp_scratch;
                        tmp_scratch.read_buf.resize(raw_bytes);
                        tmp_scratch.repack_buf.resize(geometry.perWorkerRepackScratchBytes());
                        materializeMatrixIntoSlot(
                            mat_slot, tensor_name, file_loc, job->layer_idx, job->expert_id, role,
                            raw_bytes, tmp_scratch, fb_io, fb_repack, fb_bytes);
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            completeOneMatrixLocked(job, /*mat_ok=*/true, {}, fb_io, fb_repack, fb_bytes);
                        }
                        ++mats_prepared;
                    };

                    if (spec.has_gate)
                        prepOne(slot.gate, spec.gate_name, spec.gate_file, "gate", spec.gate_raw_bytes_per_expert);
                    prepOne(slot.up, spec.up_name, spec.up_file, "up", spec.up_raw_bytes_per_expert);
                    prepOne(slot.down, spec.down_name, spec.down_file, "down", spec.down_raw_bytes_per_expert);
                }
                catch (const std::exception &ex)
                {
                    prep_failed = true;
                    prep_err = ex.what();
                }
                catch (...)
                {
                    prep_failed = true;
                    prep_err = "Unknown fatal error preparing routed expert read";
                }

                if (prep_failed)
                {
                    // Drop any unqueued mats we just added for this failed job and resolve all 3 mats cleanly.
                    newly_added.erase(
                        std::remove_if(newly_added.begin(), newly_added.end(),
                                       [&](const MatrixReadPrep &p) { return p.job == job; }),
                        newly_added.end());
                    std::lock_guard<std::mutex> lock(mutex);
                    const int rem = job->remaining_mats;
                    for (int m = 0; m < rem; ++m)
                        completeOneMatrixLocked(job, /*mat_ok=*/false, prep_err, 0u, 0u, 0u);
                }
            }

            if (!newly_added.empty())
            {
                // Offset-sort newly pulled reads by (fd, aligned_off) ascending for optimal NVMe sweep locality!
                std::sort(newly_added.begin(), newly_added.end(), [](const MatrixReadPrep &a, const MatrixReadPrep &b) {
                    if (a.fd != b.fd)
                        return a.fd < b.fd;
                    return a.aligned_off < b.aligned_off;
                });
                auto &dst = is_spec_batch ? pending_spec_mats : pending_exact_mats;
                for (auto &p : newly_added)
                    dst.push_back(std::move(p));
            }
        };

        std::vector<std::shared_ptr<InflightJob>> pulled_exact;
        std::vector<std::shared_ptr<InflightJob>> pulled_spec;
        pulled_exact.reserve(32u);
        pulled_spec.reserve(max_spec_pull);

        auto abortRetryBufs = [&](const std::string &reason)
        {
            if (retry_buf_indices.empty())
                return;
            std::lock_guard<std::mutex> lock(mutex);
            while (!retry_buf_indices.empty())
            {
                const std::size_t b = retry_buf_indices.back();
                retry_buf_indices.pop_back();
                if (b < ring_buf_count && active_ops[b].in_use)
                {
                    completeOneMatrixLocked(active_ops[b].job, /*mat_ok=*/false, reason, 0u, 0u, 0u);
                    active_ops[b].in_use = false;
                    active_ops[b].job.reset();
                    free_ring_bufs.push_back(b);
                }
            }
            completion_cv.notify_all();
        };

        for (;;)
        {
            pulled_exact.clear();
            pulled_spec.clear();
            bool should_exit = false;
            bool is_poisoned_now = false;
            std::string cur_poison_err;

            {
                std::unique_lock<std::mutex> lock(mutex);
                const bool have_local_work =
                    !retry_buf_indices.empty() || !pending_exact_mats.empty() || !pending_spec_mats.empty();
                const bool can_submit_more =
                    (!retry_buf_indices.empty()) ||
                    ((!pending_exact_mats.empty() || !pending_spec_mats.empty()) && !free_ring_bufs.empty());

                if (inflight_sqes == 0u && !can_submit_more)
                {
                    worker_cv.wait(lock, [&]() {
                        if (stop_requested)
                            return true;
                        if (poisoned && (have_local_work || !exact_queue.empty() || !speculative_queue.empty()))
                            return true;
                        if (have_local_work && !free_ring_bufs.empty())
                            return true;
                        if (!exact_queue.empty())
                            return true;
                        if (!speculative_queue.empty() && pending_exact_mats.empty() &&
                            pending_spec_mats.empty() && inflight_sqes < spec_qd_cap)
                            return true;
                        return false;
                    });
                }

                if (stop_requested && inflight_sqes == 0u)
                {
                    should_exit = true;
                }
                else if (poisoned)
                {
                    is_poisoned_now = true;
                    cur_poison_err = poison_error;
                    // Drain any queued jobs immediately while poisoned.
                    auto failQueue = [&](std::deque<std::shared_ptr<InflightJob>> &q) {
                        while (!q.empty())
                        {
                            auto job = std::move(q.front());
                            q.pop_front();
                            if (!job)
                                continue;
                            job->started = true;
                            finalizeJobLocked(job, /*ok=*/false, poison_error, 0u, 0u, 0u);
                        }
                    };
                    failQueue(exact_queue);
                    failQueue(speculative_queue);
                    completion_cv.notify_all();
                }
                else if (!stop_requested)
                {
                    // Always pull ALL newly arrived exact/demand jobs immediately!
                    while (!exact_queue.empty() && pulled_exact.size() < 32u)
                    {
                        auto job = std::move(exact_queue.front());
                        exact_queue.pop_front();
                        if (job)
                        {
                            job->started = true;
                            pulled_exact.push_back(std::move(job));
                        }
                    }
                    // Just-in-time pull of 1 speculative expert only when exact work is idle and
                    // in-flight SQEs are below spec_qd_cap so demand misses preempt immediately and
                    // remaining queued speculative jobs stay cancellable on layer entry.
                    if (pulled_exact.empty() && pending_exact_mats.empty() &&
                        pending_spec_mats.empty() && inflight_sqes < spec_qd_cap)
                    {
                        while (!speculative_queue.empty() && pulled_spec.size() < max_spec_pull)
                        {
                            auto job = std::move(speculative_queue.front());
                            speculative_queue.pop_front();
                            if (job)
                            {
                                job->started = true;
                                pulled_spec.push_back(std::move(job));
                            }
                        }
                    }
                }
            }

            if (should_exit)
            {
                abortRetryBufs("MoE storage cache shutting down");
                abortPendingMats(pending_exact_mats, "MoE storage cache shutting down");
                abortPendingMats(pending_spec_mats, "MoE storage cache shutting down");
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    io_ring_exited = true;
                }
                notifyAllRepackWorkers();
                completion_cv.notify_all();
                return;
            }

            if (is_poisoned_now)
            {
                abortRetryBufs(cur_poison_err);
                abortPendingMats(pending_exact_mats, cur_poison_err);
                abortPendingMats(pending_spec_mats, cur_poison_err);
                if (inflight_sqes == 0u)
                    continue;
            }
            else
            {
                if (!pulled_exact.empty())
                    expandPulledJobs(pulled_exact, /*is_spec_batch=*/false);
                if (!pulled_spec.empty())
                    expandPulledJobs(pulled_spec, /*is_spec_batch=*/true);
            }

            // Submit retries first, then exact/demand mats, then speculative mats up to qd_limit.
            if (!stop_requested && !is_poisoned_now)
            {
                while (inflight_sqes < qd_limit && !retry_buf_indices.empty())
                {
                    const std::size_t buf_idx = retry_buf_indices.back();
                    const auto &op = active_ops[buf_idx];
                    std::uint8_t *dst = ringReadBufferAt(buf_idx).data() + op.done;
                    if (!io_ring.trySubmitRead(
                            op.fd, dst, op.aligned_off + static_cast<std::uint64_t>(op.done),
                            op.read_len - op.done, static_cast<std::uint64_t>(buf_idx)))
                    {
                        break;
                    }
                    retry_buf_indices.pop_back();
                    ++inflight_sqes;
                }

                // Grab as many free ring buffers as we can submit in one lock acquisition.
                const std::size_t need_bufs =
                    (inflight_sqes < qd_limit)
                        ? std::min<std::size_t>(
                              qd_limit - inflight_sqes,
                              pending_exact_mats.size() + pending_spec_mats.size())
                        : 0u;
                std::vector<std::size_t> acquired_bufs;
                if (need_bufs > 0u)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    const std::size_t take = std::min(need_bufs, free_ring_bufs.size());
                    acquired_bufs.reserve(take);
                    for (std::size_t i = 0; i < take; ++i)
                    {
                        acquired_bufs.push_back(free_ring_bufs.back());
                        free_ring_bufs.pop_back();
                    }
                }

                std::size_t used_count = 0u;
                for (; used_count < acquired_bufs.size(); ++used_count)
                {
                    MatrixReadPrep *src_front = nullptr;
                    bool from_exact = false;
                    if (!pending_exact_mats.empty())
                    {
                        src_front = &pending_exact_mats.front();
                        from_exact = true;
                    }
                    else if (!pending_spec_mats.empty())
                    {
                        src_front = &pending_spec_mats.front();
                        from_exact = false;
                    }
                    else
                    {
                        break;
                    }

                    const std::size_t buf_idx = acquired_bufs[used_count];
                    std::uint8_t *dst = ringReadBufferAt(buf_idx).data();
                    if (!io_ring.trySubmitRead(
                            src_front->fd, dst, src_front->aligned_off,
                            src_front->read_len, static_cast<std::uint64_t>(buf_idx)))
                    {
                        break;
                    }

                    auto &op = active_ops[buf_idx];
                    op.in_use = true;
                    op.job = std::move(src_front->job);
                    op.mat_slot = src_front->mat_slot;
                    op.fd = src_front->fd;
                    op.direct_io = src_front->direct_io;
                    op.aligned_off = src_front->aligned_off;
                    op.head_pad = src_front->head_pad;
                    op.read_len = src_front->read_len;
                    op.raw_bytes = src_front->raw_bytes;
                    op.done = 0u;
                    op.file_path = std::move(src_front->file_path);

                    if (from_exact)
                        pending_exact_mats.pop_front();
                    else
                        pending_spec_mats.pop_front();
                    ++inflight_sqes;
                }

                if (used_count < acquired_bufs.size())
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (std::size_t i = used_count; i < acquired_bufs.size(); ++i)
                        free_ring_bufs.push_back(acquired_bufs[i]);
                }
            }

            if (inflight_sqes == 0u)
                continue;

            // Submit newly queued SQEs and wait for at least 1 CQE completion!
            const auto t_io0 = std::chrono::steady_clock::now();
            const int enter_err = io_ring.enter(/*min_complete=*/1u);
            const auto t_io1 = std::chrono::steady_clock::now();
            const std::uint64_t io_wait_ns = static_cast<std::uint64_t>(
                std::max<std::int64_t>(
                    0,
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_io1 - t_io0).count()));

            if (enter_err != 0)
            {
                const std::string msg =
                    "MoE storage cache io_uring_enter failed (errno=" + std::to_string(enter_err) + ")";
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    // Tear down the ring under mutex so waiter threads observing active() never race
                    // and no kernel DMA can outlive returned staging buffers.
                    io_ring.shutdown();
                    counters.storage_io_wait_ns += io_wait_ns;
                    for (std::size_t b = 0; b < ring_buf_count; ++b)
                    {
                        if (active_ops[b].in_use)
                        {
                            completeOneMatrixLocked(active_ops[b].job, /*mat_ok=*/false, msg, 0u, 0u, 0u);
                            active_ops[b].in_use = false;
                            active_ops[b].job.reset();
                            free_ring_bufs.push_back(b);
                        }
                    }
                    inflight_sqes = 0u;
                    retry_buf_indices.clear();
                }
                abortPendingMats(pending_exact_mats, msg);
                abortPendingMats(pending_spec_mats, msg);
                continue;
            }

            // Reap ALL ready CQEs and immediately hand completed raw buffers to the parallel repack pool!
            std::vector<MatrixRepackTask> newly_ready_demand;
            std::vector<MatrixRepackTask> newly_ready_spec;
            std::vector<std::size_t> failed_return_bufs;
            struct FailedMatNotice
            {
                std::shared_ptr<InflightJob> job;
                std::string err;
            };
            std::vector<FailedMatNotice> failed_mats;

            io_ring.reapCqes([&](std::uint64_t ud, std::int32_t res) {
                const std::size_t buf_idx = static_cast<std::size_t>(ud);
                if (inflight_sqes > 0u)
                    --inflight_sqes;
                if (buf_idx >= ring_buf_count || !active_ops[buf_idx].in_use)
                    return;

                auto &op = active_ops[buf_idx];
                const bool abort_retry = stop_requested || poisoned;
                if (res > 0)
                {
                    op.done += static_cast<std::size_t>(res);
                    const std::size_t min_required = op.head_pad + op.raw_bytes;
                    if (op.done < min_required)
                    {
                        if (!abort_retry)
                        {
                            retry_buf_indices.push_back(buf_idx);
                        }
                        else
                        {
                            failed_mats.push_back({
                                std::move(op.job),
                                stop_requested ? "MoE storage cache shutting down" : "MoE storage cache poisoned"});
                            op.in_use = false;
                            failed_return_bufs.push_back(buf_idx);
                        }
                        return;
                    }

                    if (!op.direct_io)
                    {
#if defined(POSIX_FADV_DONTNEED)
                        (void)::posix_fadvise(
                            op.fd, static_cast<off_t>(op.aligned_off),
                            static_cast<off_t>(op.done), POSIX_FADV_DONTNEED);
#endif
                    }

                    MatrixRepackTask task{
                        .job = std::move(op.job),
                        .mat_slot = op.mat_slot,
                        .ring_buf_idx = buf_idx,
                        .head_pad = op.head_pad,
                        .raw_bytes = op.raw_bytes,
                        .read_len = op.done,
                    };
                    op.in_use = false;
                    if (!task.job->is_speculative || task.job->promoted_to_demand)
                        newly_ready_demand.push_back(std::move(task));
                    else
                        newly_ready_spec.push_back(std::move(task));
                }
                else if (res == -EAGAIN || res == -EINTR)
                {
                    if (!abort_retry)
                    {
                        retry_buf_indices.push_back(buf_idx);
                    }
                    else
                    {
                        failed_mats.push_back({
                            std::move(op.job),
                            stop_requested ? "MoE storage cache shutting down" : "MoE storage cache poisoned"});
                        op.in_use = false;
                        failed_return_bufs.push_back(buf_idx);
                    }
                }
                else
                {
                    const int err_errno = (res < 0) ? -res : EIO;
                    const std::string err_msg =
                        "MoE storage cache io_uring read failed on '" + op.file_path +
                        "' at offset " + std::to_string(op.aligned_off) +
                        " (errno=" + std::to_string(err_errno) + ")";
                    failed_mats.push_back({std::move(op.job), err_msg});
                    op.in_use = false;
                    failed_return_bufs.push_back(buf_idx);
                }
            });

            bool notify_repack_all = false;
            bool notify_repack_one = false;
            bool notify_demand_waiters = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                counters.storage_io_wait_ns += io_wait_ns;
                for (const auto b : failed_return_bufs)
                    free_ring_bufs.push_back(b);
                for (auto &fm : failed_mats)
                    completeOneMatrixLocked(fm.job, /*mat_ok=*/false, fm.err, 0u, 0u, 0u);
                std::size_t added_demand = 0u;
                for (auto &t : newly_ready_demand)
                {
                    repack_demand_queue.push_back(std::move(t));
                    ++added_demand;
                    if (demand_waiters > 0u)
                        notify_demand_waiters = true;
                }
                for (auto &t : newly_ready_spec)
                {
                    // Re-check promoted_to_demand under lock so a just-promoted prefetch goes straight to demand!
                    if (t.job && t.job->promoted_to_demand)
                    {
                        repack_demand_queue.push_back(std::move(t));
                        ++added_demand;
                        if (demand_waiters > 0u)
                            notify_demand_waiters = true;
                    }
                    else
                    {
                        repack_spec_queue.push_back(std::move(t));
                        notify_repack_one = true;
                    }
                }
                if (added_demand > 0u)
                {
                    if (demand_waiters > 0u && repack_demand_queue.size() > 1u)
                        notify_repack_all = true;
                    else
                        notify_repack_one = true;
                }
            }
            if (notify_repack_all)
                notifyAllRepackWorkers();
            else if (notify_repack_one)
                repack_cv.notify_one();
            if (notify_demand_waiters)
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
                    job->published = true;
                    inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
                    completion_cv.notify_all();
                    continue;
                }
                job->started = true;
            }
            executeJob(job, scratch);
        }
    }

    void enqueuePrefetchInternal(
        int layer_idx,
        std::span<const int> expert_ids,
        bool is_speculative,
        std::uint64_t candidate_step = kHoptInf,
        bool strict_step = false,
        std::vector<std::shared_ptr<InflightJob>> *issued_out = nullptr)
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
            // For exact layer prefetches (from MoERoutingStage before acquireLayerExpertsSplit),
            // stamp every active resident expert in this batch with an O(1) protect_epoch so
            // prefetching a miss never self-evicts a resident hit of the same layer. Do NOT
            // advance hopt_logical_now here because publishDraftHorizon() also calls
            // enqueuePrefetchInternal() for future layers (e.g. DSV4 hash-routed layers 0..2).
            const std::uint64_t protect_epoch =
                (!is_speculative && expert_ids.size() > 1u)
                    ? stampProtectedBatchLocked(compact, expert_ids)
                    : 0u;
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
                    class_idx, layer_idx, expert_id, is_speculative, protect_epoch,
                    /*use_hopt_tiers=*/true,
                    /*strict_prefetch_step=*/strict_step,
                    candidate_step);
                if (!victim.has_value())
                    continue; // No free/eligible slot available right now; skip prefetch cleanly.

                auto &slot = slots[*victim];
                if (slot.pin_count == 0)
                    ++counters.pinned_slots;
                ++slot.pin_count; // Held by inflight load until completion.

                auto job = std::make_shared<InflightJob>();
                job->layer_idx = layer_idx;
                job->expert_id = expert_id;
                job->slot_index = *victim;
                job->is_speculative = is_speculative;
                job->is_exact_prefetch = !is_speculative;
                job->remaining_mats = geometry.layers()[compact].has_gate ? 3 : 2;
                job->target_step = candidate_step;

                inflight.emplace(key, job);
                if (issued_out)
                    issued_out->push_back(job);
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

    /**
     * @brief H-OPT budgeted prefetch dispatcher: submits up to @p budget nonresident candidates
     *        (ordered by increasing `nu_top`) using strict step victim eligibility and records the
     *        issued batch for next-layer overrun feedback (caller holds mutex).
     */
    bool dispatchHoptPrefetchLocked(
        std::span<const HorizonCandidate> candidates,
        int budget,
        int track_layer_idx = -1)
    {
        if (budget <= 0 || candidates.empty() || poisoned || stop_requested)
            return false;
        const std::size_t max_spec_queue = std::max<std::size_t>(
            16u, static_cast<std::size_t>(geometry.policy().io_threads) * 8u);
        int issued = 0;
        last_prefetch_batch.clear();
        for (const auto &cand : candidates)
        {
            if (issued >= budget || speculative_queue.size() >= max_spec_queue)
                break;
            const auto layer_it = layer_to_compact.find(cand.layer_idx);
            if (layer_it == layer_to_compact.end())
                continue;
            const std::size_t compact = layer_it->second;
            const auto &spec = geometry.layers()[compact];
            if (cand.expert_id < 0 || cand.expert_id >= spec.num_experts)
                continue;
            const std::size_t fidx = layer_lookup_base[compact] + static_cast<std::size_t>(cand.expert_id);
            if (expert_to_slot[fidx] >= 0)
                continue; // Already resident.
            const ExpertKey key{cand.layer_idx, cand.expert_id};
            if (inflight.count(key) > 0u)
                continue; // Already in-flight.

            const std::uint32_t class_idx = static_cast<std::uint32_t>(geometry.layerClassIndices()[compact]);
            const auto victim = tryAcquireVictimSlotLocked(
                class_idx, cand.layer_idx, cand.expert_id,
                /*for_speculative=*/!cand.is_exact_hash,
                /*protect_epoch=*/0u,
                /*use_hopt_tiers=*/true,
                /*strict_prefetch_step=*/true,
                cand.step);
            if (!victim.has_value())
                continue;

            auto &slot = slots[*victim];
            if (slot.pin_count == 0)
                ++counters.pinned_slots;
            ++slot.pin_count;

            auto job = std::make_shared<InflightJob>();
            job->layer_idx = cand.layer_idx;
            job->expert_id = cand.expert_id;
            job->slot_index = *victim;
            job->is_speculative = true;
            job->is_exact_prefetch = false;
            job->remaining_mats = spec.has_gate ? 3 : 2;
            job->target_step = cand.step;

            inflight.emplace(key, job);
            if (track_layer_idx >= 0 && cand.step == hopt_step && cand.layer_idx == track_layer_idx)
                last_prefetch_batch.push_back(job);
            speculative_queue.push_back(std::move(job));
            ++counters.prefetch_speculative_issued;
            if (cand.step > hopt_step || cand.is_exact_hash)
                ++counters.hopt_horizon_prefetch_issued;
            ++issued;
        }
        return issued > 0;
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
        owner->waitForJobsLocked(lock, st->jobs);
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

CpuRoutedExpertStorageCache::PinnedExpertBatch CpuRoutedExpertStorageCache::PendingExpertBatch::waitNextBatch(
    std::size_t min_batch,
    std::size_t max_batch)
{
    if (!state_ || state_->jobs.empty())
    {
        release();
        return PinnedExpertBatch{};
    }

    auto owner = state_->owner;
    const std::size_t target = std::min(std::max<std::size_t>(1u, min_batch), state_->jobs.size());
    const std::size_t cap = std::max(target, max_batch);

    std::vector<std::uint32_t> ready_slots;
    std::vector<PinnedRoutedExpertTriple> triples;
    std::string fatal_err;
    {
        std::unique_lock<std::mutex> lock(owner->mutex);
        auto scanReady = [&]() noexcept -> std::pair<std::size_t, const Impl::InflightJob *>
        {
            std::size_t ready = 0u;
            const Impl::InflightJob *failed = nullptr;
            for (const auto &j : state_->jobs)
            {
                if (j->done)
                {
                    ++ready;
                    if (j->failed && !failed)
                        failed = j.get();
                }
            }
            return {ready, failed};
        };

        const auto t_wait0 = std::chrono::steady_clock::now();
        auto [ready_cnt, failed_job] = scanReady();
        if (ready_cnt < target && !owner->poisoned && !failed_job)
        {
            ++owner->demand_waiters;
            if (owner->io_ring.active())
                owner->notifyAllRepackWorkers();
            struct DemandWaitGuard
            {
                Impl *self;
                ~DemandWaitGuard() { --self->demand_waiters; }
            } guard{owner.get()};

            while (ready_cnt < target && !owner->poisoned && !failed_job)
            {
                if (owner->io_ring.active() && !owner->free_repack_scratches.empty())
                {
                    if (!owner->repack_demand_queue.empty())
                    {
                        auto task = std::move(owner->repack_demand_queue.front());
                        owner->repack_demand_queue.pop_front();
                        const std::size_t scratch_idx = owner->free_repack_scratches.back();
                        owner->free_repack_scratches.pop_back();
                        lock.unlock();
                        owner->executeRepackTask(task, scratch_idx);
                        lock.lock();
                        std::tie(ready_cnt, failed_job) = scanReady();
                        continue;
                    }
                    auto pit = std::find_if(
                        owner->repack_spec_queue.begin(), owner->repack_spec_queue.end(),
                        [](const Impl::MatrixRepackTask &t) { return t.job && t.job->promoted_to_demand; });
                    if (pit != owner->repack_spec_queue.end())
                    {
                        auto task = std::move(*pit);
                        owner->repack_spec_queue.erase(pit);
                        const std::size_t scratch_idx = owner->free_repack_scratches.back();
                        owner->free_repack_scratches.pop_back();
                        lock.unlock();
                        owner->executeRepackTask(task, scratch_idx);
                        lock.lock();
                        std::tie(ready_cnt, failed_job) = scanReady();
                        continue;
                    }
                }
                owner->completion_cv.wait(lock);
                std::tie(ready_cnt, failed_job) = scanReady();
            }
        }

        const auto t_wait1 = std::chrono::steady_clock::now();
        const std::uint64_t wait_ns = static_cast<std::uint64_t>(
            std::max<std::int64_t>(
                0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait1 - t_wait0).count()));

        if (failed_job)
        {
            fatal_err = "MoE storage cache fatal read error: " + failed_job->error_msg;
        }
        else if (owner->poisoned)
        {
            fatal_err = "MoE storage cache poisoned: " + owner->poison_error;
        }
        else
        {
            const std::size_t take_reserve = std::min(ready_cnt, cap);
            ready_slots.reserve(take_reserve);
            triples.reserve(take_reserve);

            std::size_t keep_write = 0u;
            const std::size_t total = state_->jobs.size();
            for (std::size_t i = 0; i < total; ++i)
            {
                if (state_->jobs[i]->done && ready_slots.size() < cap)
                {
                    const std::uint32_t sidx = state_->slot_indices[i];
                    const auto &slot = owner->slots[sidx];
                    ready_slots.push_back(sidx);
                    triples.push_back(PinnedRoutedExpertTriple{
                        .expert_id = state_->expert_ids[i],
                        .gate = slot.gate.kernel.get(),
                        .up = slot.up.kernel.get(),
                        .down = slot.down.kernel.get(),
                    });
                }
                else
                {
                    if (keep_write != i)
                    {
                        state_->expert_ids[keep_write] = state_->expert_ids[i];
                        state_->slot_indices[keep_write] = state_->slot_indices[i];
                        state_->jobs[keep_write] = std::move(state_->jobs[i]);
                    }
                    ++keep_write;
                }
            }
            state_->expert_ids.resize(keep_write);
            state_->slot_indices.resize(keep_write);
            state_->jobs.resize(keep_write);
            owner->recordDemandCopyCostSampleLocked(wait_ns, ready_slots.size());
        }
    }

    if (!fatal_err.empty())
    {
        release();
        throw std::runtime_error(fatal_err);
    }
    if (state_ && state_->jobs.empty())
        state_.reset();
    return PinnedExpertBatch(std::move(owner), std::move(ready_slots), std::move(triples));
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
                     << "(qd=" << s.io_ring_queue_depth << ",repack_workers=" << s.repack_worker_count << ")"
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
                     << " hopt(horizons=" << s.hopt_horizons_published
                     << ",h_pref=" << s.hopt_horizon_prefetch_issued
                     << ",overruns=" << s.hopt_prefetch_overruns
                     << ",step_skips=" << s.hopt_prefetch_step_skips
                     << ",s=" << (static_cast<double>(s.hopt_safety_factor_milli) / 1000.0) << ")"
                     << " io_wait_ms=" << io_wait_ms
                     << " repack_cpu_ms=" << repack_ms
                     << " repack_tasks=" << s.repack_parallel_tasks);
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

        impl_->onLayerEntryLocked(compact, layer_idx, phase, &batch_keys);

        if (impl_->trace_file.is_open())
        {
            const std::uint64_t step = ++impl_->trace_step;
            const char *phase_str = toString(phase);
            for (const int eid : unique_experts)
                impl_->trace_file << step << ',' << phase_str << ',' << layer_idx << ',' << class_idx << ',' << eid << '\n';
        }

        const bool allow_protected_promotion = (phase != CpuRoutedExpertAccessPhase::Prefill);
        const bool use_hopt_tiers = (phase != CpuRoutedExpertAccessPhase::Prefill);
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

        std::uint64_t protect_epoch = impl_->stampProtectedBatchLocked(compact, unique_experts);
        bool woke_workers = false;
        for (const int eid : miss_eids)
        {
            const ExpertKey key{layer_idx, eid};
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);

            std::optional<std::uint32_t> victim;
            bool resolved_existing = false;
            for (;;)
            {
                if (impl_->poisoned)
                    throw std::runtime_error("MoE storage cache poisoned while waiting for slot: " + impl_->poison_error);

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
                    resolved_existing = true;
                    break;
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
                    impl_->promoteRepackTasksForJobLocked(job);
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
                    resolved_existing = true;
                    break;
                }

                victim = impl_->tryAcquireVictimSlotLocked(
                    class_idx, layer_idx, eid, /*for_speculative=*/false, protect_epoch, use_hopt_tiers);
                if (victim.has_value())
                    break;

                bool reclaimed_spec = false;
                for (auto qit = impl_->speculative_queue.begin(); qit != impl_->speculative_queue.end();)
                {
                    auto &spec_job = *qit;
                    auto &s = impl_->slots[spec_job->slot_index];
                    if (!spec_job->started &&
                        s.class_idx == class_idx &&
                        !spec_job->promoted_to_demand &&
                        s.pin_count == 1u)
                    {
                        auto stolen = spec_job;
                        qit = impl_->speculative_queue.erase(qit);
                        impl_->inflight.erase(ExpertKey{stolen->layer_idx, stolen->expert_id});
                        --s.pin_count;
                        if (impl_->counters.pinned_slots > 0)
                            --impl_->counters.pinned_slots;
                        stolen->done = true;
                        stolen->published = true;
                        victim = stolen->slot_index;
                        reclaimed_spec = true;
                        break;
                    }
                    ++qit;
                }
                if (reclaimed_spec)
                    break;
                if (woke_workers)
                {
                    impl_->worker_cv.notify_all();
                    woke_workers = false;
                }
                if (impl_->io_ring.active())
                    impl_->notifyAllRepackWorkers();
                impl_->completion_cv.wait(lock);
                protect_epoch = impl_->stampProtectedBatchLocked(compact, unique_experts);
            }
            if (resolved_existing)
                continue;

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
            job->remaining_mats = impl_->geometry.layers()[compact].has_gate ? 3 : 2;
            job->target_step = impl_->hopt_step;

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

        impl_->onLayerEntryLocked(compact, layer_idx, phase, &batch_keys);

        if (impl_->trace_file.is_open())
        {
            const std::uint64_t step = ++impl_->trace_step;
            const char *phase_str = toString(phase);
            for (const int eid : unique_experts)
                impl_->trace_file << step << ',' << phase_str << ',' << layer_idx << ',' << class_idx << ',' << eid << '\n';
        }

        // Pass 1: pin every already-resident hit immediately and record LRFU demand.
        // Prefill sweeps do not blindly promote into Protected or disturb decode H-OPT tiers.
        const bool allow_protected_promotion = (phase != CpuRoutedExpertAccessPhase::Prefill);
        const bool use_hopt_tiers = (phase != CpuRoutedExpertAccessPhase::Prefill);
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
        std::uint64_t protect_epoch = impl_->stampProtectedBatchLocked(compact, unique_experts);
        bool woke_workers = false;
        for (const std::size_t pos : miss_positions)
        {
            const int eid = unique_experts[pos];
            const ExpertKey key{layer_idx, eid};
            const std::size_t fidx = impl_->flatIndex(layer_idx, eid);

            // Acquire an unpinned victim slot (guaranteed to become available once any inflight prefetch finishes).
            std::optional<std::uint32_t> victim;
            bool resolved_existing = false;
            for (;;)
            {
                if (impl_->poisoned)
                    throw std::runtime_error("MoE storage cache poisoned while waiting for slot: " + impl_->poison_error);

                // Check again on entry and after any completion_cv.wait() in case a background prefetch or
                // concurrent caller already materialized or started loading this expert.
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
                    resolved_existing = true;
                    break;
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
                    impl_->promoteRepackTasksForJobLocked(job);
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
                    resolved_existing = true;
                    break;
                }

                victim = impl_->tryAcquireVictimSlotLocked(
                    class_idx, layer_idx, eid, /*for_speculative=*/false, protect_epoch, use_hopt_tiers);
                if (victim.has_value())
                    break;

                // Preempt any unstarted speculative job in this size class to reclaim its slot immediately.
                bool reclaimed_spec = false;
                for (auto qit = impl_->speculative_queue.begin(); qit != impl_->speculative_queue.end();)
                {
                    auto &spec_job = *qit;
                    auto &s = impl_->slots[spec_job->slot_index];
                    if (!spec_job->started &&
                        s.class_idx == class_idx &&
                        !spec_job->promoted_to_demand &&
                        s.pin_count == 1u)
                    {
                        auto stolen = spec_job;
                        qit = impl_->speculative_queue.erase(qit);
                        impl_->inflight.erase(ExpertKey{stolen->layer_idx, stolen->expert_id});
                        --s.pin_count;
                        if (impl_->counters.pinned_slots > 0)
                            --impl_->counters.pinned_slots;
                        stolen->done = true;
                        stolen->published = true;
                        victim = stolen->slot_index;
                        reclaimed_spec = true;
                        break;
                    }
                    ++qit;
                }
                if (reclaimed_spec)
                    break;
                if (woke_workers)
                {
                    impl_->worker_cv.notify_all();
                    woke_workers = false;
                }
                if (impl_->io_ring.active())
                    impl_->notifyAllRepackWorkers();
                // Wait for an in-flight background prefetch to complete and release its load pin.
                impl_->completion_cv.wait(lock);
                protect_epoch = impl_->stampProtectedBatchLocked(compact, unique_experts);
            }
            if (resolved_existing)
                continue;

            auto &slot = impl_->slots[*victim];
            // Two pins: +1 for the async job load (released when completion finalizes)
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
            job->remaining_mats = impl_->geometry.layers()[compact].has_gate ? 3 : 2;
            job->target_step = impl_->hopt_step;

            impl_->inflight.emplace(key, job);
            impl_->exact_queue.push_front(job);
            pending_jobs.push_back(std::move(job));
            pending_positions.push_back(pos);
            woke_workers = true;
        }

        if (woke_workers)
            impl_->worker_cv.notify_all();

        // Pass 3: wait for all pending jobs in this batch (waking turbo repack helpers + helping inline!).
        if (!pending_jobs.empty())
            impl_->waitForJobsLocked(lock, pending_jobs);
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

void CpuRoutedExpertStorageCache::publishDraftHorizon(
    std::uint64_t step_id,
    int verify_depth,
    std::span<const std::int32_t> horizon_tokens,
    std::span<const float> draft_confidences)
{
    if (!impl_ || horizon_tokens.empty())
        return;

    std::vector<Impl::HashRoutedLayerBinding> hash_bindings;
    {
        std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
        hash_bindings = impl_->hash_layers;
    }

    const int kv = std::max(0, verify_depth);
    const int stride = kv + 1; // H-OPT Eq. (1): j(d) = floor(d / (K_v + 1))
    const std::size_t num_layers = std::max<std::size_t>(1u, impl_->geometry.layers().size());

    struct ExactHashPrefetchBatch
    {
        int layer_idx = -1;
        std::vector<int> experts;
    };
    std::vector<ExactHashPrefetchBatch> j0_exact_batches;
    std::uint64_t base_step = step_id;

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->poisoned || impl_->stop_requested)
            return;

        if (base_step <= impl_->hopt_step && impl_->hopt_horizon_active)
            base_step = impl_->hopt_step + 1u;
        impl_->hopt_step = base_step;
        impl_->hopt_logical_now = base_step * num_layers;
        ++impl_->forecast_epoch;
        impl_->hopt_horizon_active = true;
        impl_->horizon_candidates.clear();
        ++impl_->counters.hopt_horizons_published;

        // Record the active step's verified input tokens `[0 .. min(K_v + 1, size))` for online prior updates.
        const std::size_t active_n = std::min<std::size_t>(static_cast<std::size_t>(stride), horizon_tokens.size());
        impl_->active_step_tokens.assign(horizon_tokens.begin(), horizon_tokens.begin() + static_cast<std::ptrdiff_t>(active_n));
        impl_->active_step_phase = (kv > 0) ? CpuRoutedExpertAccessPhase::Verifier : CpuRoutedExpertAccessPhase::Decode;

        std::unordered_set<std::size_t> hash_compact_set;
        hash_compact_set.reserve(hash_bindings.size() * 2u);

        // Signal 1 (100% exact): Hash-routed layers (e.g., DSV4 layers 0..2) across the full K_d horizon.
        for (const auto &b : hash_bindings)
        {
            const auto lit = impl_->layer_to_compact.find(b.layer_idx);
            if (lit == impl_->layer_to_compact.end())
                continue;
            const std::size_t compact_l = lit->second;
            hash_compact_set.insert(compact_l);
            const auto &spec = impl_->geometry.layers()[compact_l];
            const std::size_t cap = impl_->geometry.classes()[impl_->geometry.layerClassIndices()[compact_l]].admitted_slots;

            ExactHashPrefetchBatch j0_batch;
            j0_batch.layer_idx = b.layer_idx;
            std::unordered_set<int> j0_seen;

            float cum_conf = 1.0f;
            for (std::size_t d = 0; d < horizon_tokens.size(); ++d)
            {
                const std::int32_t tok = horizon_tokens[d];
                const float conf = (d < draft_confidences.size()) ? draft_confidences[d] : 1.0f;
                if (d > 0u)
                    cum_conf *= std::clamp(conf, 0.0f, 1.0f);
                if (tok < 0 || tok >= b.vocab_size)
                    continue;
                const std::uint64_t j = static_cast<std::uint64_t>(d / static_cast<std::size_t>(stride));
                const std::uint64_t eff_step = base_step + j;
                const std::uint64_t tau = num_layers * eff_step + compact_l; // H-OPT Eq. (2)
                const std::int32_t *row = b.table + static_cast<std::size_t>(tok) * static_cast<std::size_t>(b.top_k);
                for (int r = 0; r < b.top_k; ++r)
                {
                    const int eid = static_cast<int>(row[r]);
                    if (eid < 0 || eid >= spec.num_experts)
                        continue;
                    const std::size_t fidx = impl_->layer_lookup_base[compact_l] + static_cast<std::size_t>(eid);
                    impl_->recordHorizonTopLocked(fidx, tau, eff_step);
                    if (j == 0u)
                    {
                        if (j0_seen.insert(eid).second && j0_batch.experts.size() < cap)
                            j0_batch.experts.push_back(eid);
                    }
                    else if (j <= 2u && cum_conf >= 0.50f)
                    {
                        impl_->horizon_candidates.push_back(Impl::HorizonCandidate{
                            .nu = tau,
                            .step = eff_step,
                            .layer_idx = b.layer_idx,
                            .expert_id = eid,
                            .score = 10.0f + cum_conf,
                            .is_exact_hash = true,
                        });
                    }
                }
            }
            if (!j0_batch.experts.empty())
                j0_exact_batches.push_back(std::move(j0_batch));
        }

        // Signal 2 (online zero-sidecar token prior) & Signal 3 (last-step persistence secondary prior)
        // for all score-routed layers across the full K_d horizon.
        for (std::size_t compact_l = 0; compact_l < num_layers; ++compact_l)
        {
            if (hash_compact_set.count(compact_l) > 0u)
                continue;
            const auto &spec = impl_->geometry.layers()[compact_l];
            float cum_conf = 1.0f;
            for (std::size_t d = 0; d < horizon_tokens.size(); ++d)
            {
                const float conf = (d < draft_confidences.size()) ? draft_confidences[d] : 1.0f;
                if (d > 0u)
                    cum_conf *= std::clamp(conf, 0.0f, 1.0f);
                if (d > static_cast<std::size_t>(kv) && cum_conf < 0.25f)
                    continue;
                const auto *prior = impl_->lookupTokenPriorLocked(horizon_tokens[d], compact_l);
                if (!prior || prior->count == 0u)
                    continue;
                const std::uint64_t j = static_cast<std::uint64_t>(d / static_cast<std::size_t>(stride));
                const std::uint64_t eff_step = base_step + j;
                const std::uint64_t tau = num_layers * eff_step + compact_l;
                if (prior->confirmations >= 2u)
                {
                    for (std::uint8_t r = 0; r < prior->count; ++r)
                    {
                        const int eid = static_cast<int>(prior->experts[r]);
                        if (eid < 0 || eid >= spec.num_experts)
                            continue;
                        const std::size_t fidx = impl_->layer_lookup_base[compact_l] + static_cast<std::size_t>(eid);
                        impl_->recordHorizonTopLocked(fidx, tau, eff_step);
                        if (j <= 1u && cum_conf >= 0.40f)
                        {
                            impl_->horizon_candidates.push_back(Impl::HorizonCandidate{
                                .nu = tau,
                                .step = eff_step,
                                .layer_idx = spec.layer_idx,
                                .expert_id = eid,
                                .score = cum_conf * static_cast<float>(prior->confirmations),
                                .is_exact_hash = false,
                            });
                        }
                    }
                }
                else
                {
                    for (std::uint8_t r = 0; r < prior->count; ++r)
                    {
                        const int eid = static_cast<int>(prior->experts[r]);
                        if (eid < 0 || eid >= spec.num_experts)
                            continue;
                        const std::size_t fidx = impl_->layer_lookup_base[compact_l] + static_cast<std::size_t>(eid);
                        impl_->recordHorizonSecondaryLocked(
                            fidx, tau, eff_step, static_cast<std::uint16_t>(spec.top_k + 1 + r));
                    }
                }
            }

            // Signal 3: last-step working-set secondary protection (lowest secondary priority).
            const auto &prev_exps = impl_->last_layer_experts[compact_l];
            for (std::size_t r = 0; r < prev_exps.size(); ++r)
            {
                const int eid = prev_exps[r];
                if (eid < 0 || eid >= spec.num_experts)
                    continue;
                const std::size_t fidx = impl_->layer_lookup_base[compact_l] + static_cast<std::size_t>(eid);
                impl_->recordHorizonSecondaryLocked(
                    fidx,
                    num_layers * base_step + compact_l,
                    base_step,
                    static_cast<std::uint16_t>(spec.top_k * 2 + 1 + static_cast<int>(r)));
            }
        }

        // Sort H-OPT prefetch candidates strictly by earliest predicted next-use `nu_top` ascending.
        if (!impl_->horizon_candidates.empty())
        {
            std::sort(impl_->horizon_candidates.begin(), impl_->horizon_candidates.end(),
                      [](const Impl::HorizonCandidate &a, const Impl::HorizonCandidate &b) {
                          if (a.nu != b.nu)
                              return a.nu < b.nu;
                          if (a.is_exact_hash != b.is_exact_hash)
                              return a.is_exact_hash > b.is_exact_hash;
                          if (a.score != b.score)
                              return a.score > b.score;
                          if (a.layer_idx != b.layer_idx)
                              return a.layer_idx < b.layer_idx;
                          return a.expert_id < b.expert_id;
                      });
            // Deduplicate identical (layer_idx, expert_id), retaining earliest `nu`.
            std::unordered_set<ExpertKey, ExpertKeyHash> dedup;
            dedup.reserve(impl_->horizon_candidates.size() * 2u);
            std::vector<Impl::HorizonCandidate> unique_cands;
            unique_cands.reserve(impl_->horizon_candidates.size());
            for (const auto &c : impl_->horizon_candidates)
            {
                if (dedup.emplace(ExpertKey{c.layer_idx, c.expert_id}).second)
                    unique_cands.push_back(c);
            }
            impl_->horizon_candidates = std::move(unique_cands);
        }
    }

    // Immediately enqueue exact j == 0 hash-routed layer prefetches BEFORE layer 0 starts!
    if (impl_->geometry.policy().exactPrefetchEnabled() && !j0_exact_batches.empty())
    {
        for (const auto &batch : j0_exact_batches)
        {
            impl_->enqueuePrefetchInternal(
                batch.layer_idx, batch.experts,
                /*is_speculative=*/false,
                /*candidate_step=*/base_step,
                /*strict_step=*/false);
        }
    }
    else if (impl_->geometry.policy().speculativePrefetchEnabled() && j0_exact_batches.empty())
    {
        // Score-routed models (e.g. Qwen4 / QFN): overlap Layer 0 attention/GDN with earliest
        // high-confidence j == 0 online-prior horizon candidates under strict step eligibility.
        bool woke = false;
        {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            if (!impl_->horizon_candidates.empty() && !impl_->poisoned && !impl_->stop_requested)
            {
                const int first_top_k = impl_->geometry.layers().empty() ? 8 : impl_->geometry.layers()[0].top_k;
                const std::size_t j0_cap = std::clamp<std::size_t>(static_cast<std::size_t>(first_top_k), 8u, 16u);
                const int j0_budget = std::clamp<int>(first_top_k / 2, 4, 8);
                std::vector<Impl::HorizonCandidate> early_j0;
                early_j0.reserve(j0_cap);
                for (const auto &c : impl_->horizon_candidates)
                {
                    if (c.step == base_step && early_j0.size() < j0_cap)
                        early_j0.push_back(c);
                }
                if (!early_j0.empty())
                    woke = impl_->dispatchHoptPrefetchLocked(early_j0, /*budget=*/j0_budget);
            }
        }
        if (woke)
            impl_->worker_cv.notify_all();
    }
}

void CpuRoutedExpertStorageCache::clearDraftHorizon() noexcept
{
    if (!impl_)
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->hopt_horizon_active = false;
    impl_->horizon_candidates.clear();
    ++impl_->forecast_epoch;
    if (impl_->forecast_epoch == 0u)
        impl_->forecast_epoch = 1u;
}

void CpuRoutedExpertStorageCache::setActiveStepTokens(
    std::span<const std::int32_t> token_ids,
    CpuRoutedExpertAccessPhase phase)
{
    if (!impl_ || token_ids.empty())
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->active_step_tokens.assign(token_ids.begin(), token_ids.end());
    impl_->active_step_phase = phase;
}

void CpuRoutedExpertStorageCache::observeLayerRouting(
    int layer_idx,
    const int *routing_expert_ids,
    int rows,
    int top_k,
    CpuRoutedExpertAccessPhase phase)
{
    if (!impl_ || !routing_expert_ids || rows <= 0 || top_k <= 0)
        return;
    const auto lit = impl_->layer_to_compact.find(layer_idx);
    if (lit == impl_->layer_to_compact.end())
        return;
    const std::size_t compact_l = lit->second;

    std::lock_guard<std::mutex> lock(impl_->mutex);
    const std::size_t avail_tokens = impl_->active_step_tokens.size();
    const int learn_rows = std::min<int>(rows, static_cast<int>(avail_tokens));
    for (int r = 0; r < learn_rows; ++r)
    {
        impl_->updateTokenPriorLocked(
            impl_->active_step_tokens[static_cast<std::size_t>(r)],
            compact_l,
            routing_expert_ids + static_cast<std::size_t>(r) * static_cast<std::size_t>(top_k),
            top_k);
    }

    if (phase != CpuRoutedExpertAccessPhase::Prefill)
    {
        // Keep the last step's selected experts (deduplicated, bounded to min(2*top_k, 24)) for Signal 3 persistence.
        auto &prev = impl_->last_layer_experts[compact_l];
        prev.clear();
        const std::size_t cap = static_cast<std::size_t>(std::min(top_k * 2, 24));
        for (int r = 0; r < rows && prev.size() < cap; ++r)
        {
            const int *row = routing_expert_ids + static_cast<std::size_t>(r) * static_cast<std::size_t>(top_k);
            for (int k = 0; k < top_k && prev.size() < cap; ++k)
            {
                const int eid = row[k];
                if (std::find(prev.begin(), prev.end(), eid) == prev.end())
                    prev.push_back(eid);
            }
        }
        // Measure live cross-row expert deduplication on multi-row verifier batches
        // (zero hardcoded constants for liveStepIoEstimate marginal row cost).
        if (phase == CpuRoutedExpertAccessPhase::Verifier && rows >= 2 && rows <= 16)
        {
            std::array<int, 256> uniq{};
            std::size_t uniq_count = 0u;
            const int total = std::min(rows * top_k, static_cast<int>(uniq.size()));
            for (int idx = 0; idx < total; ++idx)
            {
                const int eid = routing_expert_ids[idx];
                bool seen = false;
                for (std::size_t u = 0u; u < uniq_count; ++u)
                {
                    if (uniq[u] == eid)
                    {
                        seen = true;
                        break;
                    }
                }
                if (!seen && uniq_count < uniq.size())
                    uniq[uniq_count++] = eid;
            }
            const double extra_experts = std::max(0.0, static_cast<double>(uniq_count) - static_cast<double>(top_k));
            const double denom = static_cast<double>(rows - 1) * static_cast<double>(top_k);
            if (denom > 0.0)
            {
                const double ratio = std::clamp(extra_experts / denom, 0.10, 1.0);
                if (impl_->row_dedup_samples == 0u)
                    impl_->row_dedup_ema = ratio;
                else
                    impl_->row_dedup_ema = 0.95 * impl_->row_dedup_ema + 0.05 * ratio;
                ++impl_->row_dedup_samples;
            }
        }
    }
}

void CpuRoutedExpertStorageCache::prefetchSpeculativeFromHidden(
    int next_layer,
    const float *hidden_fp32,
    int rows,
    int d_model)
{
    if (!impl_ || !impl_->geometry.policy().speculativePrefetchEnabled())
        return;

    const bool has_next = managesLayer(next_layer);
    Impl::ScoreRoutedLayerBinding binding{};
    bool have_next_router = false;
    if (hidden_fp32 && rows > 0 && rows <= 16 && d_model > 0)
    {
        std::lock_guard<std::mutex> lock(impl_->prefetch_reg_mutex);
        if (has_next)
        {
            if (const auto it = impl_->score_layers.find(next_layer); it != impl_->score_layers.end())
            {
                binding = it->second;
                have_next_router = (binding.gate_weights && binding.d_model == d_model && binding.num_experts > 0);
            }
        }
    }

    // If next_layer is past the final MoE layer, we still run H-OPT end-of-step horizon prefetching
    // across the huge LMHead + DSpark/MTP0 + Layer-0 window whenever a draft horizon is active!
    if (!have_next_router)
    {
        bool woke = false;
        {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            if (!impl_->hopt_horizon_active || impl_->horizon_candidates.empty() || impl_->poisoned || impl_->stop_requested)
                return;
            // Never suppress the large end-of-step LMHead + Drafter horizon window.
            impl_->suppress_next_prefetch_for_layer = false;
            const auto cur_it = impl_->layer_to_compact.find(next_layer - 1);
            const std::size_t cur_compact = (cur_it != impl_->layer_to_compact.end()) ? cur_it->second : 0u;
            int budget = 10; // End-of-step LMHead + Drafter window default during warmup.
            if (cur_compact < impl_->layer_window_samples.size() &&
                impl_->layer_window_samples[cur_compact] >= 3u &&
                impl_->expert_copy_cost_ns > 0.0)
            {
                const double raw = (impl_->hopt_safety * impl_->layer_window_ns[cur_compact]) / impl_->expert_copy_cost_ns;
                budget = (raw >= 0.25) ? std::clamp(static_cast<int>(std::ceil(raw)), 2, 24) : 0;
            }
            if (budget <= 0)
                return;
            thread_local std::vector<Impl::HorizonCandidate> unexpired;
            unexpired.clear();
            for (const auto &c : impl_->horizon_candidates)
            {
                if (c.nu >= impl_->hopt_logical_now)
                    unexpired.push_back(c);
            }
            woke = impl_->dispatchHoptPrefetchLocked(unexpired, budget, /*track_layer_idx=*/-1);
        }
        if (woke)
            impl_->worker_cv.notify_all();
        return;
    }

    const int k = impl_->geometry.policy().speculative_prefetch_top_k > 0
                      ? std::min(impl_->geometry.policy().speculative_prefetch_top_k, binding.num_experts)
                      : std::min(binding.top_k, binding.num_experts);
    if (k <= 0)
        return;

    // 1. Project hidden @ W_gate_{next_layer}^T once across all rows <= 16 using reused thread_local
    //    flat scratch (zero per-layer heap allocations / hash maps), collecting BOTH top-k
    //    (H-OPT Tier 2) and secondary ranks k..4k-1 (H-OPT Tier 1).
    const int n_exp = binding.num_experts;
    const int sec_end = std::min(n_exp, std::max(k * 4, 32));
    const int sort_k = std::min(n_exp, std::max(k + 1, sec_end));
    thread_local std::vector<std::pair<float, int>> scored;
    thread_local std::vector<float> all_scores;
    thread_local std::vector<float> top_margin_flat;
    thread_local std::vector<std::uint16_t> sec_rank_flat;
    thread_local std::vector<int> top_eids;
    thread_local std::vector<int> sec_eids;
    scored.resize(static_cast<std::size_t>(n_exp));
    all_scores.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_exp));
    top_margin_flat.assign(static_cast<std::size_t>(n_exp), -std::numeric_limits<float>::infinity());
    sec_rank_flat.assign(static_cast<std::size_t>(n_exp), std::numeric_limits<std::uint16_t>::max());
    top_eids.clear();
    sec_eids.clear();

    for (int e = 0; e < n_exp; ++e)
    {
        float row_dots[16]{};
        routerRowDotBatch(hidden_fp32, rows, d_model, *binding.gate_weights, e, row_dots);
        const float bias_e = readBiasElement(binding.score_bias, e);
        for (int r = 0; r < rows; ++r)
        {
            float s = row_dots[r];
            if (binding.use_sigmoid)
                s = 1.0f / (1.0f + std::exp(-s));
            s += bias_e;
            all_scores[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_exp) +
                       static_cast<std::size_t>(e)] = s;
        }
    }

    for (int r = 0; r < rows; ++r)
    {
        const float *r_scores =
            all_scores.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e)
            scored[static_cast<std::size_t>(e)] = {r_scores[e], e};
        std::partial_sort(
            scored.begin(),
            scored.begin() + sort_k,
            scored.end(),
            [](const auto &a, const auto &b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
        const float cutoff = (n_exp > k) ? scored[static_cast<std::size_t>(k)].first : -std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i)
        {
            const float margin = scored[static_cast<std::size_t>(i)].first - cutoff;
            const int eid = scored[static_cast<std::size_t>(i)].second;
            const auto ue = static_cast<std::size_t>(eid);
            if (top_margin_flat[ue] == -std::numeric_limits<float>::infinity())
                top_eids.push_back(eid);
            if (margin > top_margin_flat[ue])
                top_margin_flat[ue] = margin;
        }
        for (int i = k; i < sec_end; ++i)
        {
            const int eid = scored[static_cast<std::size_t>(i)].second;
            const auto ue = static_cast<std::size_t>(eid);
            const std::uint16_t rank = static_cast<std::uint16_t>(i + 1);
            if (sec_rank_flat[ue] == std::numeric_limits<std::uint16_t>::max())
                sec_eids.push_back(eid);
            if (rank < sec_rank_flat[ue])
                sec_rank_flat[ue] = rank;
        }
    }

    // 2. Publish L+1 top-k/secondary into H-OPT horizon table, then run
    //    H-OPT budgeted prefetching with overrun feedback & NVMe break-even precision gating.
    bool woke = false;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->poisoned || impl_->stop_requested)
            return;

        const std::size_t num_layers = std::max<std::size_t>(1u, impl_->geometry.layers().size());
        const auto next_it = impl_->layer_to_compact.find(next_layer);
        if (next_it == impl_->layer_to_compact.end())
            return;
        const std::size_t next_compact = next_it->second;
        const int next_num_experts = impl_->geometry.layers()[next_compact].num_experts;
        const std::uint64_t step_now = impl_->hopt_step;
        const std::uint64_t tau_next = num_layers * step_now + next_compact;
        impl_->hopt_horizon_active = true;

        for (const int eid : top_eids)
        {
            if (eid >= 0 && eid < next_num_experts)
            {
                const std::size_t fidx = impl_->layer_lookup_base[next_compact] + static_cast<std::size_t>(eid);
                impl_->recordHorizonTopLocked(fidx, tau_next, step_now);
            }
        }
        for (const int eid : sec_eids)
        {
            const auto ue = static_cast<std::size_t>(eid);
            if (top_margin_flat[ue] != -std::numeric_limits<float>::infinity())
                continue;
            if (eid >= 0 && eid < next_num_experts)
            {
                const std::size_t fidx = impl_->layer_lookup_base[next_compact] + static_cast<std::size_t>(eid);
                impl_->recordHorizonSecondaryLocked(fidx, tau_next, step_now, sec_rank_flat[ue]);
            }
        }

        // H-OPT overrun feedback: if preceding layer's started unneeded prefetch overran, suppress new prefetches this layer.
        if (impl_->suppress_next_prefetch_for_layer)
        {
            impl_->suppress_next_prefetch_for_layer = false;
            return;
        }

        // Compute H-OPT transfer allowance b_l = ceil(s * W_l / c) once warmed up (>= 3 samples).
        const int max_budget = std::min(n_exp, std::min(16, std::max(k, rows * 4)));
        int budget = std::min(n_exp, std::min(max_budget, std::max(k, rows * 2)));
        const auto cur_it = impl_->layer_to_compact.find(next_layer - 1);
        const std::size_t cur_compact = (cur_it != impl_->layer_to_compact.end()) ? cur_it->second : next_compact;
        double window_ratio = 1.0;
        if (cur_compact < impl_->layer_window_samples.size() &&
            impl_->layer_window_samples[cur_compact] >= 3u &&
            impl_->expert_copy_cost_ns > 0.0)
        {
            window_ratio = impl_->layer_window_ns[cur_compact] / impl_->expert_copy_cost_ns;
            const double raw = impl_->hopt_safety * window_ratio;
            const int hopt_b = (raw >= 0.20) ? static_cast<int>(std::ceil(raw)) : 0;
            budget = std::clamp(hopt_b, 0, max_budget);
        }

        // NVMe break-even precision guard: on bandwidth-bound NVMe, wasted speculative reads steal
        // both NVMe bandwidth and repack CPU from demand misses, so enforce an 86-92% precision gate
        // (and tighten further when giant experts exceed the inter-layer compute window, W_l/c < 0.75).
        float min_margin = binding.use_sigmoid ? 0.025f : 0.25f;
        int router_cap = budget;
        const std::uint64_t spec_hits = impl_->counters.prefetch_speculative_hits;
        const std::uint64_t spec_wasted = impl_->counters.prefetch_speculative_wasted;
        const std::uint64_t outcomes = spec_hits + spec_wasted;
        if (outcomes >= 16u)
        {
            const double precision = static_cast<double>(spec_hits) / static_cast<double>(outcomes);
            const bool giant_expert_regime = (window_ratio < 0.75);
            if (precision < (giant_expert_regime ? 0.82 : 0.78))
            {
                router_cap = std::min(budget, giant_expert_regime ? 1 : 2);
                min_margin = binding.use_sigmoid ? 0.08f : 0.85f;
            }
            else if (precision < (giant_expert_regime ? 0.88 : 0.86))
            {
                router_cap = std::min(budget, giant_expert_regime ? 2 : std::max(2, rows));
                min_margin = binding.use_sigmoid ? 0.055f : 0.55f;
            }
            else if (precision < (giant_expert_regime ? 0.93 : 0.92))
            {
                router_cap = std::min(budget, std::max(3, rows * 2));
                min_margin = binding.use_sigmoid ? 0.035f : 0.35f;
            }
            else
            {
                min_margin = binding.use_sigmoid ? 0.015f : 0.18f;
            }
        }

        if (budget <= 0)
            return;

        // Build unified H-OPT candidate list ordered by increasing `nu_top` (earliest needed first):
        // Filter out already-resident and already-in-flight L+1 experts BEFORE capping to `router_cap`.
        thread_local std::vector<Impl::HorizonCandidate> merged;
        thread_local std::vector<std::pair<float, int>> ranked;
        merged.clear();
        if (router_cap > 0)
        {
            ranked.clear();
            for (const int eid : top_eids)
            {
                if (eid < 0 || eid >= next_num_experts)
                    continue;
                const float margin = top_margin_flat[static_cast<std::size_t>(eid)];
                if (min_margin > 0.0f && margin < min_margin)
                    continue;
                const std::size_t fidx = impl_->layer_lookup_base[next_compact] + static_cast<std::size_t>(eid);
                if (impl_->expert_to_slot[fidx] >= 0)
                    continue; // Already resident in RAM.
                if (impl_->inflight.count(ExpertKey{next_layer, eid}) > 0u)
                    continue; // Already in-flight.
                ranked.emplace_back(margin, eid);
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            const std::size_t take_r = std::min<std::size_t>(ranked.size(), static_cast<std::size_t>(router_cap));
            for (std::size_t i = 0; i < take_r; ++i)
            {
                merged.push_back(Impl::HorizonCandidate{
                    .nu = tau_next,
                    .step = step_now,
                    .layer_idx = next_layer,
                    .expert_id = ranked[i].second,
                    .score = ranked[i].first,
                    .is_exact_hash = false,
                });
            }
        }
        for (const auto &hc : impl_->horizon_candidates)
        {
            if (hc.nu >= impl_->hopt_logical_now && hc.layer_idx != next_layer)
                merged.push_back(hc);
        }

        woke = impl_->dispatchHoptPrefetchLocked(merged, budget, /*track_layer_idx=*/next_layer);
    }
    if (woke)
        impl_->worker_cv.notify_all();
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
    // Cancel queued unstarted prefetches and wait for any active workers & repacks to drain cleanly.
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
            if (slot.pin_count == 0)
            {
                pool.free_slots.push_back(slot.slot_index);
            }
            else
            {
                job->failed = true;
                job->error_msg = "MoE storage cache job cancelled by resetForReplay";
            }
            job->done = true;
            job->published = true;
            impl_->inflight.erase(ExpertKey{job->layer_idx, job->expert_id});
        }
    };
    cancelQueue(impl_->speculative_queue);
    cancelQueue(impl_->exact_queue);
    impl_->completion_cv.notify_all();
    if (impl_->io_ring.active())
        impl_->notifyAllRepackWorkers();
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
                slot.protected_epoch = 0u;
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
        impl_->batch_protect_epoch = 0u;
        impl_->counters.resident_slots = 0u;

        // Reset H-OPT horizon, online token prior, and prefetch controller cleanly.
        ++impl_->forecast_epoch;
        impl_->hopt_step = 0u;
        impl_->hopt_logical_now = 0u;
        impl_->hopt_horizon_active = false;
        impl_->horizon_candidates.clear();
        impl_->last_prefetch_batch.clear();
        impl_->suppress_next_prefetch_for_layer = false;
        impl_->has_prev_layer_entry = false;
        impl_->prev_layer_demand_wait_ns = 0u;
        impl_->hopt_safety = 0.95;
        impl_->counters.hopt_safety_factor_milli = 950u;
        std::fill(impl_->layer_window_ns.begin(), impl_->layer_window_ns.end(), 0.0);
        std::fill(impl_->layer_window_samples.begin(), impl_->layer_window_samples.end(), 0u);
        impl_->expert_copy_cost_ns = 0.0;
        impl_->copy_cost_sample_tick = 0u;
        impl_->row_dedup_ema = 0.75;
        impl_->row_dedup_samples = 0u;
        for (auto &tp : impl_->token_priors)
            tp = Impl::TokenPriorSlot{};
        for (auto &le : impl_->last_layer_experts)
            le.clear();
        impl_->active_step_tokens.clear();
    }
}

void CpuRoutedExpertStorageCache::setFaultInjectorForTest(FaultInjector injector)
{
    if (!impl_)
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->fault_injector = std::move(injector);
}

bool CpuRoutedExpertStorageCache::isResidentForTest(int layer_idx, int expert_id) const noexcept
{
    if (!impl_)
        return false;
    const auto it = impl_->layer_to_compact.find(layer_idx);
    if (it == impl_->layer_to_compact.end())
        return false;
    const std::size_t compact = it->second;
    if (expert_id < 0 || expert_id >= impl_->geometry.layers()[compact].num_experts)
        return false;
    const std::size_t fidx = impl_->layer_lookup_base[compact] + static_cast<std::size_t>(expert_id);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return fidx < impl_->expert_to_slot.size() && impl_->expert_to_slot[fidx] >= 0;
}

CpuRoutedExpertStorageCache::LiveStepIoEstimate
CpuRoutedExpertStorageCache::liveStepIoEstimate() const noexcept
{
    LiveStepIoEstimate est{};
    if (!impl_)
        return est;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    double avg_expert_ns = impl_->expert_copy_cost_ns;
    if (!(avg_expert_ns > 0.0) && impl_->counters.storage_reads > 0u && impl_->counters.storage_io_wait_ns > 0u)
    {
        avg_expert_ns = static_cast<double>(impl_->counters.storage_io_wait_ns) /
                        static_cast<double>(impl_->counters.storage_reads);
    }
    if (!(avg_expert_ns > 0.0))
        return est;

    std::size_t total_top_k_per_step = 0u;
    std::size_t total_logical_experts = 0u;
    for (const auto &spec : impl_->geometry.layers())
    {
        total_top_k_per_step += static_cast<std::size_t>(std::max(0, spec.top_k));
        total_logical_experts += static_cast<std::size_t>(std::max(0, spec.num_experts));
    }
    if (total_top_k_per_step == 0u)
        return est;

    const std::uint64_t dec_hits = impl_->counters.cache_hits_decode + impl_->counters.cache_hits_verifier;
    const std::uint64_t dec_misses = impl_->counters.cache_misses_decode + impl_->counters.cache_misses_verifier;
    const std::uint64_t dec_total = dec_hits + dec_misses;
    double miss_rate = 0.0;
    if (dec_total >= total_top_k_per_step)
    {
        miss_rate = static_cast<double>(dec_misses) / static_cast<double>(dec_total);
    }
    else
    {
        const double cap_frac = (total_logical_experts > 0u)
            ? std::min(1.0, static_cast<double>(impl_->geometry.totalSlots()) /
                                static_cast<double>(total_logical_experts))
            : 1.0;
        miss_rate = std::clamp(1.0 - std::min(0.95, 2.5 * cap_frac), 0.05, 0.85);
    }
    const double avg_expert_us = avg_expert_ns * 1e-3;
    const double dedup = std::clamp(impl_->row_dedup_ema, 0.10, 1.0);
    const std::size_t total_slots = impl_->geometry.totalSlots();
    int safe_depth = 15;
    if (total_slots < total_logical_experts)
    {
        // Keep a single verifier step's unique expert footprint within <= 42% of total cache slots
        // so wide speculative batches never evict the hot temporal working set (Belady thrash cliff).
        const double ratio = (0.42 * static_cast<double>(total_slots)) /
                             static_cast<double>(total_top_k_per_step);
        if (ratio <= 1.0)
            safe_depth = 1;
        else
            safe_depth = std::clamp(static_cast<int>(std::floor((ratio - 1.0) / dedup)), 1, 15);
    }
    est.avg_expert_io_us = avg_expert_us;
    est.miss_rate = miss_rate;
    est.row_dedup_factor = dedup;
    est.base_step_io_us = static_cast<double>(total_top_k_per_step) * miss_rate * avg_expert_us;
    est.marginal_row_io_us = est.base_step_io_us * dedup;
    est.max_safe_draft_depth = safe_depth;
    est.valid = (est.marginal_row_io_us > 0.0);
    return est;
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
    emit("hopt_horizons_published", static_cast<double>(s.hopt_horizons_published));
    emit("hopt_horizon_prefetch_issued", static_cast<double>(s.hopt_horizon_prefetch_issued));
    emit("hopt_prefetch_overruns", static_cast<double>(s.hopt_prefetch_overruns));
    emit("hopt_prefetch_step_skips", static_cast<double>(s.hopt_prefetch_step_skips));
    emit("hopt_safety_factor_milli", static_cast<double>(s.hopt_safety_factor_milli));
    emit("repack_parallel_tasks", static_cast<double>(s.repack_parallel_tasks));
    PerfStatsCollector::recordTimingNs("moe_storage_cache", "storage_io_wait", s.storage_io_wait_ns, "all", device_label, {});
    PerfStatsCollector::recordTimingNs("moe_storage_cache", "storage_repack", s.storage_repack_ns, "all", device_label, {});
}

const CpuRoutedExpertStorageCacheGeometry &CpuRoutedExpertStorageCache::geometry() const noexcept
{
    return impl_->geometry;
}

} // namespace llaminar2
