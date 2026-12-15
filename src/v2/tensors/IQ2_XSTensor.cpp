/**
 * @file IQ2_XSTensor.cpp
 * @brief IQ2_XS quantized tensor implementation (2-bit extra-small IQ with per-block scales)
 * @author David Sanftenberg
 * Aligned final storage keeps its original CPU allocator identity and lease;
 * row views inherit that endpoint without copying native blocks.
 */

#include "TensorClasses.h"
#include "../utils/OpenMPUtils.h"
#include "VnniPackContext.h"
#include "../kernels/KernelFactory.h"
#include "TensorKernels.h"
#include "IQQuantTables.h"
#include "../utils/CPUFeatures.h"
#include "../utils/DebugEnv.h"
#include "../utils/Logger.h"
#include "SIMDHelpers.h"
#include <cstring>
#include <stdexcept>

#include "FP16Utils.h"
#include <algorithm>
#include <cmath>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace llaminar2
{

    IQ2_XSTensor::IQ2_XSTensor(
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw_data)
        : IQ2_XSTensor(shape, AlignedVector<uint8_t>(raw_data))
    {
    }

    IQ2_XSTensor::IQ2_XSTensor(
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data, DeviceId device)
        : shape_(shape), is_view_(false), raw_data_(std::move(raw_data)), raw_data_ptr_(nullptr), view_byte_offset_(0), parent_(nullptr), device_(device), device_blocks_(nullptr)
    {
        if (!device.is_valid() || !device.is_cpu())
            throw std::invalid_argument("IQ2_XSTensor owned native storage requires its exact CPU allocator");
        if (shape.empty())
        {
            throw std::invalid_argument("IQ2_XSTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(IQ2_XSBlock);

        if (raw_data_.size() < expected_bytes)
        {
            throw std::invalid_argument("IQ2_XSTensor: insufficient raw data");
        }
    }

    // Private view constructor (borrows parent data)
    IQ2_XSTensor::IQ2_XSTensor(const std::vector<size_t> &shape, const uint8_t *raw_data_ptr,
                               size_t view_byte_offset, std::shared_ptr<TensorBase> parent)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(raw_data_ptr),
          view_byte_offset_(view_byte_offset), parent_(parent), device_(parent ? parent->home_device() : DeviceId::cpu()), device_blocks_(nullptr)
    {
    }
    // Zero-copy constructor for mmap-backed data
    IQ2_XSTensor::IQ2_XSTensor(const std::vector<size_t> &shape,
                               const uint8_t *mmap_data,
                               size_t byte_size,
                               std::shared_ptr<void> mmap_lifetime_owner)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(mmap_data),
          view_byte_offset_(0), parent_(nullptr), mmap_owner_(std::move(mmap_lifetime_owner)),
          data_byte_size_(byte_size), device_(DeviceId::cpu()), device_blocks_(nullptr)
    {
        if (shape.empty())
        {
            throw std::invalid_argument("IQ2_XSTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(IQ2_XSBlock);

        if (byte_size < expected_bytes)
        {
            throw std::invalid_argument("IQ2_XSTensor: insufficient mmap data (" +
                                        std::to_string(byte_size) + " bytes, expected " +
                                        std::to_string(expected_bytes) + ")");
        }
    }

    // View creation (row-slice only - preserves K dimension)
    std::shared_ptr<TensorBase> IQ2_XSTensor::create_view(
        const std::vector<size_t> &new_shape, size_t offset)
    {
        if (new_shape.size() != 2)
        {
            throw std::invalid_argument("IQ2_XSTensor::create_view: only 2D views supported");
        }

        // Compute effective 2D layout (supports both 2D and 3D parents).
        // GGUF 3D: shape=[ne0, ne1, ne2] where ne0=cols (fastest), ne2=outermost.
        // Flattened to 2D [ne1*ne2, ne0] = [total_rows, K].
        size_t K, total_rows;
        if (shape_.size() == 2)
        {
            K = shape_[1];
            total_rows = shape_[0];
        }
        else if (shape_.size() == 3)
        {
            // GGUF 3D: shape = [ne[0], ne[1], ne[2]], ne[0] is fastest-varying (cols/K)
            K = shape_[0];
            total_rows = shape_[1] * shape_[2];
        }
        else
        {
            throw std::invalid_argument("IQ2_XSTensor::create_view: parent must be 2D or 3D");
        }

        if (new_shape[1] != K)
        {
            throw std::invalid_argument("IQ2_XSTensor::create_view: K dimension must match parent");
        }

        if (offset % K != 0)
        {
            throw std::invalid_argument("IQ2_XSTensor::create_view: offset must be row-aligned");
        }

        const size_t offset_rows = offset / K;
        const size_t view_rows = new_shape[0];

        if (offset_rows + view_rows > total_rows)
        {
            throw std::out_of_range("IQ2_XSTensor::create_view: view exceeds parent bounds");
        }

        const size_t blocks_per_row = (K + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        const size_t bytes_per_row = blocks_per_row * sizeof(IQ2_XSBlock);
        const size_t new_byte_offset = offset_rows * bytes_per_row;

        const uint8_t *parent_data_ptr = is_view_ ? raw_data_ptr_ : raw_data_.data();
        const size_t cumulative_offset = is_view_ ? (view_byte_offset_ + new_byte_offset) : new_byte_offset;

        std::shared_ptr<TensorBase> ultimate_parent = is_view_ ? parent_ : shared_from_this();

        return std::shared_ptr<TensorBase>(
            new IQ2_XSTensor(new_shape, parent_data_ptr, cumulative_offset, ultimate_parent));
    }

    std::unique_ptr<ITensorGemm> IQ2_XSTensor::createGemm()
    {
        // Use centralized KernelFactory for device-aware dispatch
        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device_);
        return llaminar::v2::kernels::KernelFactory::createGemm(this, dev_type);
    }

    void IQ2_XSTensor::decodeBlock(const IQ2_XSBlock &block, float *output)
    {
#if defined(__AVX512F__)
        if (simd::cpu_supports_avx512())
        {
            decodeBlockAVX512(block, output);
            return;
        }
#endif

#if defined(__AVX2__)
        if (simd::cpu_supports_avx2())
        {
            decodeBlockAVX2(block, output);
            return;
        }
#endif

        // Scalar fallback
        decodeBlockScalar(block, output);
    }

    void IQ2_XSTensor::decodeBlockScalar(const IQ2_XSBlock &block, float *output)
    {
        // IQ2_XS: 256 elements per super-block, using iq2xs_grid[512]
        // Matches llama.cpp's dequantize_row_iq2_xs implementation
        const float d = fp16_to_fp32(block.d);
        float db[2];

        // Process in 8 iterations (QK_K/32 = 256/32 = 8)
        // Each iteration handles 32 elements (4 groups of 8)
        for (size_t ib32 = 0; ib32 < 8; ++ib32)
        {
            // Two sub-scales per iteration
            db[0] = d * (0.5f + (block.scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (block.scales[ib32] >> 4)) * 0.25f;

            for (size_t l = 0; l < 4; ++l)
            {
                // Extract 9-bit grid index (lower 9 bits of qs)
                const uint8_t *grid = reinterpret_cast<const uint8_t *>(iq2xs_grid + (block.qs[4 * ib32 + l] & 511));
                // Extract 7-bit sign pattern (upper 7 bits of qs)
                const uint8_t signs = ksigns_iq2xs[block.qs[4 * ib32 + l] >> 9];

                for (size_t j = 0; j < 8; ++j)
                {
                    output[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.0f : 1.0f);
                }
                output += 8;
            }
        }
    }

#ifdef __AVX512F__
    void IQ2_XSTensor::decodeBlockAVX512(const IQ2_XSBlock &block, float *output)
    {
        // TODO: Implement AVX512 vectorization
        // For now, fall back to scalar
        decodeBlockScalar(block, output);
    }
#endif

#ifdef __AVX2__
    void IQ2_XSTensor::decodeBlockAVX2(const IQ2_XSBlock &block, float *output)
    {
        // TODO: Implement AVX2 vectorization
        // For now, fall back to scalar
        decodeBlockScalar(block, output);
    }
#endif

    IQ2_XSTensor::~IQ2_XSTensor()
    {
        retireHostTransferLifetimeBeforeStorageDestruction();
        // Pre-destroy heap vectors to avoid glibc free(): invalid pointer crash
        // during implicit member destruction of large 3D MoE expert weight tensors.
        // See Q4_KTensor teardown investigation for details.
        { AlignedVector<uint8_t>().swap(raw_data_); }
        { std::vector<size_t>().swap(shape_); }
    }

    const float *IQ2_XSTensor::data() const
    {
        assertValid("IQ2_XSTensor::data");
        if (dequant_cache_.empty())
        {
            // Check if raw data was released after GEMM packing
            if (raw_data_released_)
            {
                LOG_DEBUG("IQ2_XSTensor::data() called but raw data was released after GEMM packing");
                return nullptr;
            }
            size_t total_elements = shape_[0] * shape_[1];
            dequant_cache_.resize(total_elements);

            // View-aware data pointer selection
            const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
            const IQ2_XSBlock *blocks = reinterpret_cast<const IQ2_XSBlock *>(data_ptr);
            size_t blocks_per_row = (shape_[1] + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static) if (total_elements > 10000)
            for (size_t r = 0; r < shape_[0]; ++r)
            {
                for (size_t b = 0; b < blocks_per_row; ++b)
                {
                    const size_t row_offset = r * shape_[1];
                    const size_t col_offset = b * IQ2_XSBlock::BLOCK_SIZE;
                    const size_t remaining = shape_[1] > col_offset ? (shape_[1] - col_offset) : 0;
                    const size_t valid_count = std::min(static_cast<size_t>(IQ2_XSBlock::BLOCK_SIZE), remaining);

                    if (valid_count == 0)
                    {
                        continue;
                    }

                    if (valid_count == IQ2_XSBlock::BLOCK_SIZE)
                    {
                        decodeBlock(blocks[r * blocks_per_row + b], &dequant_cache_[row_offset + col_offset]);
                    }
                    else
                    {
                        float temp[IQ2_XSBlock::BLOCK_SIZE];
                        decodeBlock(blocks[r * blocks_per_row + b], temp);
                        std::memcpy(&dequant_cache_[row_offset + col_offset], temp, valid_count * sizeof(float));
                    }
                }
            }
        }
        return dequant_cache_.data();
    }

    float *IQ2_XSTensor::mutable_data()
    {
        throw std::runtime_error("IQ2_XSTensor::mutable_data: quantized tensors are immutable");
    }

    bool IQ2_XSTensor::copyFrom(const TensorBase *src)
    {
        // Quantized tensors are read-only weights - no transfer needed
        (void)src;
        LOG_ERROR("[IQ2_XSTensor::copyFrom] Not implemented");
        return false;
    }

    // ===== Format Conversion Methods (TensorBase interface) =====

    void IQ2_XSTensor::to_bf16(uint16_t *dst) const
    {
        // Decode to FP32 first, then convert to BF16
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = simd::fp32_to_bf16(temp_fp32[i]);
        }
    }

    void IQ2_XSTensor::to_fp16(uint16_t *dst) const
    {
        // Decode to FP32 first, then convert to FP16
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = fp32_to_fp16(temp_fp32[i]);
        }
    }

    void IQ2_XSTensor::to_int8_blocked(int8_t *dst_int8, float *dst_scales, size_t block_size) const
    {
        // Decode to FP32 first, then quantize to int8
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

            // Find max absolute value in block
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
            {
                max_abs = std::max(max_abs, std::abs(temp_fp32[offset + i]));
            }

            // Compute scale factor (avoid division by zero)
            const float scale = (max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f;
            dst_scales[block_idx] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            // Quantize block to int8 with rounding
            for (size_t i = 0; i < count; ++i)
            {
                const float val = temp_fp32[offset + i] * scale;
                const float clamped = std::max(-127.0f, std::min(127.0f, val));
                dst_int8[offset + i] = static_cast<int8_t>(std::round(clamped));
            }

            // Zero-fill partial block tail (if any)
            for (size_t i = count; i < block_size; ++i)
            {
                dst_int8[offset + i] = 0;
            }
        }
    }

    void IQ2_XSTensor::to_fp32_row(size_t row_idx, float *buffer) const
    {
        const auto &shp = shape();
        if (shp.size() != 2)
        {
            throw std::runtime_error("to_fp32_row() requires 2D tensor");
        }
        if (row_idx >= shp[0])
        {
            throw std::out_of_range("Row index out of bounds");
        }

        const size_t cols = shp[1];
        const size_t blocks_per_row = (cols + block_size() - 1) / block_size();

        for (size_t kb = 0; kb < blocks_per_row; ++kb)
        {
            const size_t offset = kb * block_size();
            const size_t count = std::min(block_size(), cols - offset);

            float temp[256]; // Max block size
            decode_block_at(row_idx, kb, temp);

            for (size_t i = 0; i < count; ++i)
            {
                buffer[offset + i] = temp[i];
            }
        }
    }

    void IQ2_XSTensor::to_fp32_span(size_t offset, size_t count, float *buffer) const
    {
        if (offset + count > element_count())
        {
            throw std::out_of_range("Span exceeds tensor bounds");
        }

        // Decode full tensor (inefficient but simple)
        std::vector<float> temp_fp32(element_count());
        to_fp32(temp_fp32.data());
        std::memcpy(buffer, temp_fp32.data() + offset, count * sizeof(float));
    }

    void IQ2_XSTensor::decode_to_q8_0(size_t row_idx, size_t k_block_offset, Q8_0Block *output) const
    {
        // IQ2_XS: 256-element super-block → 8 sub-blocks of 32 elements each
        // Each Q8_0Block holds 32 elements, so we decode all 8 sub-blocks
        const auto &shp = shape();
        if (shp.size() != 2)
        {
            throw std::runtime_error("decode_to_q8_0() requires 2D tensor");
        }
        if (row_idx >= shp[0])
        {
            throw std::out_of_range("Row index out of bounds");
        }

        const size_t cols = shp[1];
        const size_t blocks_per_row = (cols + block_size() - 1) / block_size();
        if (k_block_offset >= blocks_per_row)
        {
            throw std::out_of_range("K block offset out of bounds");
        }

        // Get the IQ2_XS super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const IQ2_XSBlock *blocks = reinterpret_cast<const IQ2_XSBlock *>(data_ptr);
        const IQ2_XSBlock &super_block = blocks[row_idx * blocks_per_row + k_block_offset];

        // Decode all 8 sub-blocks (32 elements each → Q8_0Block)
        for (size_t sub_idx = 0; sub_idx < 8; ++sub_idx)
        {
            simd::decode_iq2xs_to_q8_0(super_block, sub_idx, output[sub_idx].qs, &output[sub_idx].d);
        }
    }

    void IQ2_XSTensor::unpack_superblock_to_int8(
        size_t row_idx,
        size_t superblock_idx,
        int8_t *output,
        float *scales,
        float *mins) const
    {
        if (!output)
        {
            throw std::invalid_argument("IQ2_XSTensor::unpack_superblock_to_int8: output must not be null");
        }

        const size_t blocks_per_row = (shape_[1] + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const IQ2_XSBlock *blocks = reinterpret_cast<const IQ2_XSBlock *>(data_ptr);
        const IQ2_XSBlock &super_block = blocks[row_idx * blocks_per_row + superblock_idx];

        // Unpack all 8 sub-blocks (256 elements total)
        simd::unpack_iq2_xs_superblock_to_int8(super_block, output, scales, mins);
    }

    void IQ2_XSTensor::packVnniBlock(const VnniPackContext &ctx, int source_n, int destination_n, int b) const
    {
        const size_t linear = vnniLinearIdx(ctx, destination_n, b);
        const int sb_per_row = vnniSuperBlocksPerRow(ctx.K);
        const int sb_idx = b / 8;
        const int sub_idx = b % 8;
        const auto *blk = &typed_data()[static_cast<size_t>(source_n) * sb_per_row + sb_idx];

        uint8_t payload_buf[9];
        uint8_t qh_byte = 0;
        for (int l = 0; l < 4; ++l)
        {
            const uint16_t entry = blk->qs[sub_idx * 4 + l];
            payload_buf[l] = static_cast<uint8_t>(entry & 0xFF);
            qh_byte |= static_cast<uint8_t>(((entry >> 8) & 1) << l);
            payload_buf[5 + l] = ksigns_iq2xs[entry >> 9];
        }
        payload_buf[4] = qh_byte;

        const float d_val = fp16_to_fp32(blk->d);
        const uint8_t sc = blk->scales[sub_idx];

        std::memcpy(vnniPayloadDst(ctx, linear), payload_buf, 9);
        if (vnniCoded(ctx))
        {
            native_quantised_superblock::embedCodeInPayload<14>(vnniPayloadDst(ctx, linear), sc);
            vnniStoreCoded(ctx, linear, destination_n, b, sc, blk->d);
            return;
        }
        ctx.scales_array[linear] = fp32_to_fp16(d_val * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f);
        ctx.mins_array[linear] = fp32_to_fp16(d_val * (0.5f + static_cast<float>(sc >> 4)) * 0.25f);
    }


    void IQ2_XSTensor::unpack_block_to_int8(size_t row_idx, size_t k_block_offset, int8_t *output) const
    {
        const size_t super_blocks_per_row = (shape_[1] + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr) throw std::runtime_error("Native tensor raw source was retired");
        const IQ2_XSBlock *blocks = reinterpret_cast<const IQ2_XSBlock *>(data_ptr);

        const size_t super_block_idx = (row_idx * super_blocks_per_row) + (k_block_offset / 8);
        const size_t sub_block_idx = k_block_offset % 8;

        simd::unpack_iq2_xs_to_int8(blocks[super_block_idx], sub_block_idx, output);
    }

    float IQ2_XSTensor::get_block_scale(size_t row_idx, size_t k_block_offset) const
    {
        const size_t super_blocks_per_row = (shape_[1] + IQ2_XSBlock::BLOCK_SIZE - 1) / IQ2_XSBlock::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr) throw std::runtime_error("Native tensor raw source was retired");
        const IQ2_XSBlock *blocks = reinterpret_cast<const IQ2_XSBlock *>(data_ptr);

        const size_t super_block_idx = (row_idx * super_blocks_per_row) + (k_block_offset / 8);
        const size_t sub_block_idx = k_block_offset % 8;

        return simd::get_iq2_xs_scale(blocks[super_block_idx], sub_block_idx);
    }

} // namespace llaminar2
