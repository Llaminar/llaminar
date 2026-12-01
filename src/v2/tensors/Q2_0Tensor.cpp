/**
 * @file Q2_0Tensor.cpp
 * @brief Q2_0 quantized tensor implementation (2-bit symmetric quantization, 64 elements / 18 bytes).
 *
 * Exact upstream llama.cpp / GGML Q2_0 layout:
 *   block_q2_0 = { fp16 d; uint8_t qs[16]; } (64 elements, 2.25 bpw)
 *   q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;  // 00=-1, 01=0, 10=+1, 11=+2
 *   y[j] = ((int)q - 1) * fp16_to_fp32(d);
 *
 * Splits losslessly into two 32-element K32 execution blocks sharing `d`
 * (qs[0..7] and qs[8..15], 8 payload bytes per K32 block, codebook_id = 25).
 */

#include "TensorClasses.h"
#include "../utils/OpenMPUtils.h"
#include "VnniPackContext.h"
#include "../kernels/KernelFactory.h"
#include "../utils/CPUFeatures.h"
#include "../utils/Logger.h"
#include "SIMDHelpers.h"
#include "FP16Utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2
{
    namespace
    {
        inline void unpackQ2_0SubblockScalar(const uint8_t *qs8, int8_t *dst32) noexcept
        {
            for (int b = 0; b < 8; ++b)
            {
                const uint8_t v = qs8[b];
                dst32[b * 4 + 0] = static_cast<int8_t>(static_cast<int>((v >> 0) & 3u) - 1);
                dst32[b * 4 + 1] = static_cast<int8_t>(static_cast<int>((v >> 2) & 3u) - 1);
                dst32[b * 4 + 2] = static_cast<int8_t>(static_cast<int>((v >> 4) & 3u) - 1);
                dst32[b * 4 + 3] = static_cast<int8_t>(static_cast<int>((v >> 6) & 3u) - 1);
            }
        }
    } // namespace

    Q2_0Tensor::Q2_0Tensor(
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw_data)
        : Q2_0Tensor(shape, AlignedVector<uint8_t>(raw_data))
    {
    }

    Q2_0Tensor::Q2_0Tensor(
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data,
        DeviceId device)
        : shape_(shape),
          is_view_(false),
          raw_data_(std::move(raw_data)),
          raw_data_ptr_(nullptr),
          view_byte_offset_(0),
          parent_(nullptr),
          device_(device),
          device_blocks_(nullptr)
    {
        if (!device.is_valid() || !device.is_cpu())
            throw std::invalid_argument("Q2_0Tensor owned native storage requires its exact CPU allocator");
        if (shape.empty())
            throw std::invalid_argument("Q2_0Tensor: shape cannot be empty");

        size_t n_elems = 1;
        for (auto dim : shape)
            n_elems *= dim;

        const size_t n_blocks = (n_elems + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const size_t expected_bytes = n_blocks * sizeof(Q2_0Block);
        if (raw_data_.size() < expected_bytes)
            throw std::invalid_argument("Q2_0Tensor: insufficient raw data");
    }

    Q2_0Tensor::Q2_0Tensor(
        const std::vector<size_t> &shape,
        const uint8_t *parent_raw_data,
        size_t byte_offset,
        std::shared_ptr<TensorBase> parent)
        : shape_(shape),
          is_view_(true),
          raw_data_(),
          raw_data_ptr_(parent_raw_data),
          view_byte_offset_(byte_offset),
          parent_(std::move(parent)),
          device_(parent_ ? parent_->home_device() : DeviceId::cpu()),
          device_blocks_(nullptr)
    {
    }

    Q2_0Tensor::Q2_0Tensor(
        const std::vector<size_t> &shape,
        const uint8_t *mmap_data,
        size_t byte_size,
        std::shared_ptr<void> mmap_lifetime_owner)
        : shape_(shape),
          is_view_(true),
          raw_data_(),
          raw_data_ptr_(mmap_data),
          view_byte_offset_(0),
          parent_(nullptr),
          mmap_owner_(std::move(mmap_lifetime_owner)),
          data_byte_size_(byte_size),
          device_(DeviceId::cpu()),
          device_blocks_(nullptr)
    {
        if (shape.empty())
            throw std::invalid_argument("Q2_0Tensor: shape cannot be empty");

        size_t n_elems = 1;
        for (auto dim : shape)
            n_elems *= dim;

        const size_t n_blocks = (n_elems + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const size_t expected_bytes = n_blocks * sizeof(Q2_0Block);
        if (byte_size < expected_bytes)
        {
            throw std::invalid_argument("Q2_0Tensor: insufficient mmap data (" +
                                        std::to_string(byte_size) + " bytes, expected " +
                                        std::to_string(expected_bytes) + ")");
        }
    }

    Q2_0Tensor::~Q2_0Tensor()
    {
        retireHostTransferLifetimeBeforeStorageDestruction();
        { AlignedVector<uint8_t>().swap(raw_data_); }
        { std::vector<size_t>().swap(shape_); }
    }

    std::shared_ptr<TensorBase> Q2_0Tensor::create_view(
        const std::vector<size_t> &new_shape,
        size_t offset)
    {
        if (new_shape.size() != 2)
            throw std::invalid_argument("Q2_0Tensor::create_view: only 2D views supported");

        size_t K = 0;
        size_t total_rows = 0;
        if (shape_.size() == 2)
        {
            K = shape_[1];
            total_rows = shape_[0];
        }
        else if (shape_.size() == 3)
        {
            K = shape_[0];
            total_rows = shape_[1] * shape_[2];
        }
        else
        {
            throw std::invalid_argument("Q2_0Tensor::create_view: parent must be 2D or 3D");
        }

        if (new_shape[1] != K)
            throw std::invalid_argument("Q2_0Tensor::create_view: K dimension must match parent");
        if (offset % K != 0)
            throw std::invalid_argument("Q2_0Tensor::create_view: offset must be row-aligned");

        const size_t start_row = offset / K;
        const size_t end_row = start_row + new_shape[0];
        if (end_row > total_rows)
            throw std::out_of_range("Q2_0Tensor::create_view: view exceeds parent bounds");

        const size_t blocks_per_row = (K + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const size_t byte_offset = start_row * blocks_per_row * sizeof(Q2_0Block);

        const uint8_t *root_data_ptr = nullptr;
        size_t cumulative_byte_offset = 0;
        std::shared_ptr<TensorBase> root_parent;
        if (is_view_)
        {
            root_data_ptr = raw_data_ptr_;
            cumulative_byte_offset = view_byte_offset_ + byte_offset;
            root_parent = parent_;
        }
        else
        {
            root_data_ptr = raw_data_.data();
            cumulative_byte_offset = byte_offset;
            root_parent = std::static_pointer_cast<TensorBase>(shared_from_this());
        }

        return std::shared_ptr<Q2_0Tensor>(new Q2_0Tensor(
            new_shape, root_data_ptr, cumulative_byte_offset, std::move(root_parent)));
    }

    std::unique_ptr<ITensorGemm> Q2_0Tensor::createGemm()
    {
        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device_);
        return llaminar::v2::kernels::KernelFactory::createGemm(this, dev_type);
    }

    void Q2_0Tensor::decodeBlock(const Q2_0Block &block, float *output)
    {
#if defined(__AVX512F__)
        if (cpu_supports_avx512())
        {
            decodeBlockAVX512(block, output);
            return;
        }
#endif
#if defined(__AVX2__)
        if (cpu_supports_avx2())
        {
            decodeBlockAVX2(block, output);
            return;
        }
#endif
        decodeBlockScalar(block, output);
    }

    void Q2_0Tensor::decodeBlockScalar(const Q2_0Block &block, float *output)
    {
        const float scale = fp16_to_fp32(block.d);
        for (size_t b = 0; b < 16; ++b)
        {
            const uint8_t v = block.qs[b];
            output[b * 4 + 0] = static_cast<float>(static_cast<int>((v >> 0) & 3u) - 1) * scale;
            output[b * 4 + 1] = static_cast<float>(static_cast<int>((v >> 2) & 3u) - 1) * scale;
            output[b * 4 + 2] = static_cast<float>(static_cast<int>((v >> 4) & 3u) - 1) * scale;
            output[b * 4 + 3] = static_cast<float>(static_cast<int>((v >> 6) & 3u) - 1) * scale;
        }
    }

#if defined(__AVX512F__)
    void Q2_0Tensor::decodeBlockAVX512(const Q2_0Block &block, float *output)
    {
        const float scale = fp16_to_fp32(block.d);
        const __m512 vscale = _mm512_set1_ps(scale);
        alignas(64) int8_t q[64];
        unpackQ2_0SubblockScalar(block.qs, q);
        unpackQ2_0SubblockScalar(block.qs + 8, q + 32);
        for (int g = 0; g < 4; ++g)
        {
            const __m128i qi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + g * 16));
            const __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qi)), vscale);
            _mm512_storeu_ps(output + g * 16, vf);
        }
    }
#endif

#if defined(__AVX2__)
    void Q2_0Tensor::decodeBlockAVX2(const Q2_0Block &block, float *output)
    {
        const float scale = fp16_to_fp32(block.d);
        const __m256 vscale = _mm256_set1_ps(scale);
        alignas(32) int8_t q[64];
        unpackQ2_0SubblockScalar(block.qs, q);
        unpackQ2_0SubblockScalar(block.qs + 8, q + 32);
        for (int g = 0; g < 8; ++g)
        {
            const __m128i qi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + g * 8));
            const __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qi)), vscale);
            _mm256_storeu_ps(output + g * 8, vf);
        }
    }
#endif

    const float *Q2_0Tensor::data() const
    {
        assertValid("Q2_0Tensor::data");
        if (dequant_cache_.empty())
        {
            if (raw_data_released_)
            {
                LOG_DEBUG("Q2_0Tensor::data() called but raw data was released after GEMM packing");
                return nullptr;
            }
            const size_t total_elements = element_count();
            dequant_cache_.resize(total_elements);
            to_fp32(dequant_cache_.data());
        }
        return dequant_cache_.data();
    }

    float *Q2_0Tensor::mutable_data()
    {
        throw std::runtime_error("Q2_0Tensor::mutable_data: quantized tensors are immutable");
    }

    bool Q2_0Tensor::copyFrom(const TensorBase *src)
    {
        (void)src;
        LOG_ERROR("[Q2_0Tensor::copyFrom] Not implemented");
        return false;
    }

    void Q2_0Tensor::to_bf16(uint16_t *dst) const
    {
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());
        ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
            dst[i] = simd::fp32_to_bf16(temp_fp32[i]);
    }

    void Q2_0Tensor::to_fp16(uint16_t *dst) const
    {
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());
        ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
            dst[i] = fp32_to_fp16(temp_fp32[i]);
    }

    void Q2_0Tensor::to_int8_blocked(int8_t *dst_int8, float *dst_scales, size_t block_size) const
    {
        const size_t total_elements = element_count();
        std::vector<float> temp_fp32(total_elements);
        to_fp32(temp_fp32.data());
        const size_t num_blocks = (total_elements + block_size - 1) / block_size;
        ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t block_idx = 0; block_idx < num_blocks; ++block_idx)
        {
            const size_t offset = block_idx * block_size;
            const size_t count = std::min(block_size, total_elements - offset);
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
                max_abs = std::max(max_abs, std::abs(temp_fp32[offset + i]));
            const float scale = (max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f;
            dst_scales[block_idx] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            for (size_t i = 0; i < count; ++i)
            {
                const float val = temp_fp32[offset + i] * scale;
                dst_int8[offset + i] = static_cast<int8_t>(std::round(std::max(-127.0f, std::min(127.0f, val))));
            }
            for (size_t i = count; i < block_size; ++i)
                dst_int8[offset + i] = 0;
        }
    }

    void Q2_0Tensor::to_fp32_row(size_t row_idx, float *buffer) const
    {
        const auto &shp = shape();
        if (shp.size() != 2)
            throw std::runtime_error("Q2_0Tensor::to_fp32_row() requires 2D tensor");
        if (row_idx >= shp[0])
            throw std::out_of_range("Q2_0Tensor::to_fp32_row(): row index out of bounds");

        const size_t cols = shp[1];
        const size_t blocks_per_row = (cols + block_size() - 1) / block_size();
        for (size_t kb = 0; kb < blocks_per_row; ++kb)
        {
            const size_t offset = kb * block_size();
            const size_t count = std::min(block_size(), cols - offset);
            float temp[32];
            decode_block_at(row_idx, kb, temp);
            std::memcpy(buffer + offset, temp, count * sizeof(float));
        }
    }

    void Q2_0Tensor::to_fp32_span(size_t offset, size_t count, float *buffer) const
    {
        if (offset + count > element_count())
            throw std::out_of_range("Q2_0Tensor::to_fp32_span: span exceeds bounds");
        std::vector<float> temp_fp32(element_count());
        to_fp32(temp_fp32.data());
        std::memcpy(buffer, temp_fp32.data() + offset, count * sizeof(float));
    }

    void Q2_0Tensor::decode_block_at(size_t row_idx, size_t k_block_offset, float *output) const
    {
        const size_t raw_bpr = (shape_[1] + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr)
            throw std::runtime_error("Native tensor raw source was retired");
        const Q2_0Block *blocks = reinterpret_cast<const Q2_0Block *>(data_ptr);
        const Q2_0Block &blk = blocks[row_idx * raw_bpr + (k_block_offset >> 1)];
        const float scale = fp16_to_fp32(blk.d);
        int8_t q[32];
        unpackQ2_0SubblockScalar(blk.qs + (k_block_offset & 1u) * 8u, q);
        for (int i = 0; i < 32; ++i)
            output[i] = static_cast<float>(q[i]) * scale;
    }

    void Q2_0Tensor::decode_to_q8_0(size_t row_idx, size_t k_block_offset, Q8_0Block *output) const
    {
        if (!output)
            throw std::invalid_argument("Q2_0Tensor::decode_to_q8_0: output must not be null");
        if (shape_.size() != 2)
            throw std::runtime_error("Q2_0Tensor::decode_to_q8_0: tensor must be 2D");
        if (row_idx >= shape_[0])
            throw std::out_of_range("Q2_0Tensor::decode_to_q8_0: row index out of bounds");

        const size_t k32_bpr = (shape_[1] + 31) / 32;
        if (k_block_offset >= k32_bpr)
            throw std::out_of_range("Q2_0Tensor::decode_to_q8_0: block offset out of bounds");

        const size_t raw_bpr = (shape_[1] + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr)
            throw std::runtime_error("Native tensor raw source was retired");
        const Q2_0Block *blocks = reinterpret_cast<const Q2_0Block *>(data_ptr);
        const Q2_0Block &blk = blocks[row_idx * raw_bpr + (k_block_offset >> 1)];
        unpackQ2_0SubblockScalar(blk.qs + (k_block_offset & 1u) * 8u, output->qs);
        output->d = blk.d;
    }

    void Q2_0Tensor::unpack_block_to_int8(size_t row_idx, size_t k_block_offset, int8_t *output) const
    {
        if (!output)
            throw std::invalid_argument("Q2_0Tensor::unpack_block_to_int8: output must not be null");
        if (shape_.size() != 2)
            throw std::runtime_error("Q2_0Tensor::unpack_block_to_int8: tensor must be 2D");
        if (row_idx >= shape_[0])
            throw std::out_of_range("Q2_0Tensor::unpack_block_to_int8: row index out of bounds");

        const size_t k32_bpr = (shape_[1] + 31) / 32;
        if (k_block_offset >= k32_bpr)
            throw std::out_of_range("Q2_0Tensor::unpack_block_to_int8: block offset out of bounds");

        const size_t raw_bpr = (shape_[1] + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr)
            throw std::runtime_error("Native tensor raw source was retired");
        const Q2_0Block *blocks = reinterpret_cast<const Q2_0Block *>(data_ptr);
        const Q2_0Block &blk = blocks[row_idx * raw_bpr + (k_block_offset >> 1)];
        unpackQ2_0SubblockScalar(blk.qs + (k_block_offset & 1u) * 8u, output);
    }

    float Q2_0Tensor::get_block_scale(size_t row_idx, size_t k_block_offset) const
    {
        if (shape_.size() != 2)
            throw std::runtime_error("Q2_0Tensor::get_block_scale: tensor must be 2D");
        if (row_idx >= shape_[0])
            throw std::out_of_range("Q2_0Tensor::get_block_scale: row index out of bounds");

        const size_t k32_bpr = (shape_[1] + 31) / 32;
        if (k_block_offset >= k32_bpr)
            throw std::out_of_range("Q2_0Tensor::get_block_scale: block offset out of bounds");

        const size_t raw_bpr = (shape_[1] + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr)
            throw std::runtime_error("Native tensor raw source was retired");
        const Q2_0Block *blocks = reinterpret_cast<const Q2_0Block *>(data_ptr);
        const Q2_0Block &blk = blocks[row_idx * raw_bpr + (k_block_offset >> 1)];
        return fp16_to_fp32(blk.d);
    }

    void Q2_0Tensor::packVnniBlock(const VnniPackContext &ctx, int source_n, int destination_n, int b) const
    {
        const size_t linear = vnniLinearIdx(ctx, destination_n, b);
        const size_t raw_bpr = (static_cast<size_t>(ctx.K) + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *blk = &typed_data()[static_cast<size_t>(source_n) * raw_bpr + static_cast<size_t>(b >> 1)];
        std::memcpy(vnniPayloadDst(ctx, linear), blk->qs + static_cast<size_t>(b & 1) * 8u, 8);
        ctx.scales_array[linear] = blk->d;
    }

    void Q2_0Tensor::unpack_superblock_to_int8(
        size_t row_idx,
        size_t superblock_idx,
        int8_t *output,
        float *scales,
        float *mins) const
    {
        const size_t raw_bpr = (shape_[1] + Q2_0Block::BLOCK_SIZE - 1) / Q2_0Block::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr)
            throw std::runtime_error("Native tensor raw source was retired");
        const Q2_0Block *blocks = reinterpret_cast<const Q2_0Block *>(data_ptr);
        const Q2_0Block *src = &blocks[row_idx * raw_bpr + superblock_idx * 4];

        for (int i = 0; i < 4; ++i)
        {
            unpackQ2_0SubblockScalar(src[i].qs, output + i * 64);
            unpackQ2_0SubblockScalar(src[i].qs + 8, output + i * 64 + 32);
            if (scales)
            {
                const float d = fp16_to_fp32(src[i].d);
                scales[i * 2 + 0] = d;
                scales[i * 2 + 1] = d;
            }
        }
        if (mins)
            std::memset(mins, 0, 8 * sizeof(float));
    }

} // namespace llaminar2
