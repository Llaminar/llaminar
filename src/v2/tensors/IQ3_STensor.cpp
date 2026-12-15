/**
 * @file IQ3_STensor.cpp
 * @brief IQ3_S source-grid tensor with lossless original factor publication.
 * Native preparation retains original half d plus its raw nibble; no derived
 * scale is narrowed. Signed-grid payload bytes and source decoding stay intact.
 * @author David Sanftenberg
 * Aligned final storage keeps its original CPU allocator identity and lease;
 * row views inherit that endpoint without copying native blocks.
 */

#include "TensorClasses.h"
#include "../utils/OpenMPUtils.h"
#include "NativeQuantisedIQ3SScale.h"
#include "VnniPackContext.h"
#include "../kernels/KernelFactory.h"
#include "TensorKernels.h"
#include "IQQuantTables.h"
#include <cstring>
#include <stdexcept>
#include "../utils/Logger.h"
#include "../utils/CPUFeatures.h"
#include "../utils/DebugEnv.h"
#include "SIMDHelpers.h"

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

    IQ3_STensor::IQ3_STensor(
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw_data)
        : IQ3_STensor(shape, AlignedVector<uint8_t>(raw_data))
    {
    }

    IQ3_STensor::IQ3_STensor(
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data, DeviceId device)
        : shape_(shape), is_view_(false), raw_data_(std::move(raw_data)), raw_data_ptr_(nullptr), view_byte_offset_(0), parent_(nullptr), device_(device), device_blocks_(nullptr)
    {
        if (!device.is_valid() || !device.is_cpu())
            throw std::invalid_argument("IQ3_STensor owned native storage requires its exact CPU allocator");
        if (shape.empty())
        {
            throw std::invalid_argument("IQ3_STensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(IQ3_SBlock);

        if (raw_data_.size() < expected_bytes)
        {
            throw std::invalid_argument("IQ3_STensor: insufficient raw data");
        }
    }

    IQ3_STensor::IQ3_STensor(const std::vector<size_t> &shape, const uint8_t *raw_data_ptr,
                             size_t byte_offset, std::shared_ptr<TensorBase> parent)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(raw_data_ptr),
          view_byte_offset_(byte_offset), parent_(parent), device_(parent ? parent->home_device() : DeviceId::cpu()), device_blocks_(nullptr) {}
    // Zero-copy constructor for mmap-backed data
    IQ3_STensor::IQ3_STensor(const std::vector<size_t> &shape,
                             const uint8_t *mmap_data,
                             size_t byte_size,
                             std::shared_ptr<void> mmap_lifetime_owner)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(mmap_data),
          view_byte_offset_(0), parent_(nullptr), mmap_owner_(std::move(mmap_lifetime_owner)),
          data_byte_size_(byte_size), device_(DeviceId::cpu()), device_blocks_(nullptr)
    {
        if (shape.empty())
        {
            throw std::invalid_argument("IQ3_STensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(IQ3_SBlock);

        if (byte_size < expected_bytes)
        {
            throw std::invalid_argument("IQ3_STensor: insufficient mmap data (" +
                                        std::to_string(byte_size) + " bytes, expected " +
                                        std::to_string(expected_bytes) + ")");
        }
    }

    std::shared_ptr<TensorBase> IQ3_STensor::create_view(
        const std::vector<size_t> &view_shape, size_t offset_elements)
    {
        if (view_shape.size() != 2)
            throw std::invalid_argument("IQ3_STensor::create_view: only 2D views supported");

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
            throw std::invalid_argument("IQ3_STensor::create_view: parent must be 2D or 3D");
        }

        if (view_shape[1] != K)
            throw std::invalid_argument("IQ3_STensor::create_view: K dimension must match parent");
        if (offset_elements % K != 0)
            throw std::invalid_argument("IQ3_STensor::create_view: offset must be row-aligned");

        size_t offset_rows = offset_elements / K;
        size_t view_end_row = offset_rows + view_shape[0];
        if (view_end_row > total_rows)
            throw std::out_of_range("IQ3_STensor::create_view: view exceeds parent bounds");

        size_t blocks_per_row = (K + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        size_t byte_offset_in_parent = offset_rows * blocks_per_row * sizeof(IQ3_SBlock);
        size_t new_total_byte_offset = view_byte_offset_ + byte_offset_in_parent;

        const uint8_t *parent_data_ptr = is_view_ ? raw_data_ptr_ : raw_data_.data();

        return std::shared_ptr<TensorBase>(
            new IQ3_STensor(view_shape, parent_data_ptr, new_total_byte_offset,
                            is_view_ ? parent_ : shared_from_this()));
    }

    std::unique_ptr<ITensorGemm> IQ3_STensor::createGemm()
    {
        // Use centralized KernelFactory for device-aware dispatch
        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device_);
        return llaminar::v2::kernels::KernelFactory::createGemm(this, dev_type);
    }

    void IQ3_STensor::decodeBlock(const IQ3_SBlock &block, float *output)
    {
#ifdef __AVX512F__
        if (simd::cpu_supports_avx512())
        {
            decodeBlockAVX512(block, output);
            return;
        }
#endif

#ifdef __AVX2__
        if (simd::cpu_supports_avx2())
        {
            decodeBlockAVX2(block, output);
            return;
        }
#endif

        decodeBlockScalar(block, output);
    }

    void IQ3_STensor::decodeBlockScalar(const IQ3_SBlock &block, float *output)
    {
        // IQ3_S: 256 elements per super-block, using iq3s_grid[512]
        // Based on llama.cpp dequantize_row_iq3_s

        const float d = fp16_to_fp32(block.d);
        const uint8_t *qs = block.qs;
        const uint8_t *qh = block.qh;
        const uint8_t *signs = block.signs;

        for (int ib32 = 0; ib32 < 8; ib32 += 2)
        { // QK_K/32 = 8, process in pairs
            const float db1 = d * (1 + 2 * (block.scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (block.scales[ib32 / 2] >> 4));

            for (int l = 0; l < 4; ++l)
            {
                const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j)
                {
                    output[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    output[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                output += 8;
            }
            qs += 8;
            signs += 4;

            for (int l = 0; l < 4; ++l)
            {
                const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j)
                {
                    output[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    output[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                output += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }

#ifdef __AVX512F__
    void IQ3_STensor::decodeBlockAVX512(const IQ3_SBlock &block, float *output)
    {
        for (size_t i = 0; i < 8; ++i)
        {
            simd::decode_iq3s_subblock_to_fp32_avx512(block, i, output + i * 32);
        }
    }
#endif

#ifdef __AVX2__
    void IQ3_STensor::decodeBlockAVX2(const IQ3_SBlock &block, float *output)
    {
        // Stub: call scalar implementation
        decodeBlockScalar(block, output);
    }
#endif

    IQ3_STensor::~IQ3_STensor()
    {
        retireHostTransferLifetimeBeforeStorageDestruction();
        // Pre-destroy heap vectors to avoid glibc free(): invalid pointer crash
        // during implicit member destruction of large 3D MoE expert weight tensors.
        // See Q4_KTensor teardown investigation for details.
        { AlignedVector<uint8_t>().swap(raw_data_); }
        { std::vector<size_t>().swap(shape_); }
    }

    const float *IQ3_STensor::data() const
    {
        assertValid("IQ3_STensor::data");
        if (dequant_cache_.empty())
        {
            // Check if raw data was released after GEMM packing
            if (raw_data_released_)
            {
                LOG_DEBUG("IQ3_STensor::data() called but raw data was released after GEMM packing");
                return nullptr;
            }
            size_t total_elements = shape_[0] * shape_[1];
            dequant_cache_.resize(total_elements);

            // View-aware data pointer selection
            const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
            const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);
            size_t blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static) if (total_elements > 10000)
            for (size_t r = 0; r < shape_[0]; ++r)
            {
                for (size_t b = 0; b < blocks_per_row; ++b)
                {
                    const size_t row_offset = r * shape_[1];
                    const size_t col_offset = b * IQ3_SBlock::BLOCK_SIZE;
                    const size_t remaining = shape_[1] > col_offset ? (shape_[1] - col_offset) : 0;
                    const size_t valid_count = std::min(static_cast<size_t>(IQ3_SBlock::BLOCK_SIZE), remaining);

                    if (valid_count == 0)
                    {
                        continue;
                    }

                    if (valid_count == IQ3_SBlock::BLOCK_SIZE)
                    {
                        decodeBlock(blocks[r * blocks_per_row + b], &dequant_cache_[row_offset + col_offset]);
                    }
                    else
                    {
                        float temp[IQ3_SBlock::BLOCK_SIZE];
                        decodeBlock(blocks[r * blocks_per_row + b], temp);
                        std::memcpy(&dequant_cache_[row_offset + col_offset], temp, valid_count * sizeof(float));
                    }
                }
            }
        }
        return dequant_cache_.data();
    }

    float *IQ3_STensor::mutable_data()
    {
        throw std::runtime_error("IQ3_STensor::mutable_data: quantized tensors are immutable");
    }

    bool IQ3_STensor::copyFrom(const TensorBase *src)
    {
        // Quantized tensors are read-only weights - no transfer needed
        (void)src;
        LOG_ERROR("[IQ3_STensor::copyFrom] Not implemented");
        return false;
    }

    // ===== Format Conversion Methods (TensorBase interface) =====

    void IQ3_STensor::to_bf16(uint16_t *dst) const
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

    void IQ3_STensor::to_fp16(uint16_t *dst) const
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

    void IQ3_STensor::to_int8_blocked(int8_t *dst_int8, float *dst_scales, size_t block_size) const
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

    void IQ3_STensor::to_fp32_row(size_t row_idx, float *buffer) const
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

    void IQ3_STensor::to_fp32_span(size_t offset, size_t count, float *buffer) const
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

    void IQ3_STensor::decode_to_q8_0(size_t row_idx, size_t k_block_offset, Q8_0Block *output) const
    {
        // IQ3_S: 256 elements per super-block → 8 Q8_0 sub-blocks of 32 elements
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);

        size_t blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        size_t super_block_idx = k_block_offset / 8; // 8 Q8_0 blocks per IQ3_S super-block
        size_t sub_block_idx = k_block_offset % 8;   // Which Q8_0 sub-block within super-block

        const IQ3_SBlock &super_block = blocks[row_idx * blocks_per_row + super_block_idx];

        // Decode all 8 sub-blocks from the super-block
        for (size_t sub_idx = 0; sub_idx < 8; ++sub_idx)
        {
            simd::decode_iq3s_to_q8_0(super_block, sub_idx, output[sub_idx].qs, &output[sub_idx].d);
        }
    }

    void IQ3_STensor::unpack_superblock_to_int8(
        size_t row_idx,
        size_t superblock_idx,
        int8_t *output,
        float *scales,
        float *mins) const
    {
        if (!output)
        {
            throw std::invalid_argument("IQ3_STensor::unpack_superblock_to_int8: output must not be null");
        }

        const size_t blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);
        const IQ3_SBlock &super_block = blocks[row_idx * blocks_per_row + superblock_idx];

        // Unpack all 8 sub-blocks (256 elements total) - single decode call per sub-block
        simd::unpack_iq3_s_superblock_to_int8(super_block, output, scales);
        if (mins)
        {
            for (int i = 0; i < 8; ++i)
                mins[i] = 0.0f;
        }
    }

    void IQ3_STensor::packVnniBlock(const VnniPackContext &ctx, int source_n, int destination_n, int b) const
    {
        const size_t linear = vnniLinearIdx(ctx, destination_n, b);
        const int sb_per_row = vnniSuperBlocksPerRow(ctx.K);
        const int sb_idx = b / 8;
        const int sub_idx = b % 8;
        const auto *blk = &typed_data()[static_cast<size_t>(source_n) * sb_per_row + sb_idx];

        uint8_t payload_buf[13];
        std::memcpy(payload_buf, blk->qs + sub_idx * 8, 8);
        payload_buf[8] = blk->qh[sub_idx];
        std::memcpy(payload_buf + 9, blk->signs + sub_idx * 4, 4);

        const uint8_t sc_byte = blk->scales[sub_idx / 2];
        const int nibble = (sub_idx & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);

        std::memcpy(vnniPayloadDst(ctx, linear), payload_buf, 13);
        if (vnniCoded(ctx))
        {
            vnniStoreCoded(ctx, linear, destination_n, b, static_cast<uint32_t>(nibble), blk->d);
            return;
        }
        if (!ctx.mins_array)
            throw std::invalid_argument("IQ3_S source preparation requires raw coefficient storage");
        ctx.scales_array[linear] = blk->d;
        ctx.mins_array[linear] = native_quantised_iq3s_scale::encodeSourceCoefficient(
            static_cast<uint8_t>(nibble));
    }


    void IQ3_STensor::decode_block_at(size_t row_idx, size_t k_block_offset, float *output) const
    {
        const size_t super_blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr) throw std::runtime_error("Native tensor raw source was retired");
        const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);

        const size_t super_block_idx = (row_idx * super_blocks_per_row) + (k_block_offset / 8);
        const size_t sub_block_idx = k_block_offset % 8;

        simd::decode_iq3s_subblock_to_fp32(blocks[super_block_idx], sub_block_idx, output);
    }

    void IQ3_STensor::unpack_block_to_int8(size_t row_idx, size_t k_block_offset, int8_t *output) const
    {
        const size_t super_blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr) throw std::runtime_error("Native tensor raw source was retired");
        const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);

        const size_t super_block_idx = (row_idx * super_blocks_per_row) + (k_block_offset / 8);
        const size_t sub_block_idx = k_block_offset % 8;

        simd::unpack_iq3_s_to_int8(blocks[super_block_idx], sub_block_idx, output);
    }

    float IQ3_STensor::get_block_scale(size_t row_idx, size_t k_block_offset) const
    {
        const size_t super_blocks_per_row = (shape_[1] + IQ3_SBlock::BLOCK_SIZE - 1) / IQ3_SBlock::BLOCK_SIZE;
        const auto *data_ptr = static_cast<const uint8_t *>(raw_host_data_ptr());
        if (!data_ptr) throw std::runtime_error("Native tensor raw source was retired");
        const IQ3_SBlock *blocks = reinterpret_cast<const IQ3_SBlock *>(data_ptr);

        const size_t super_block_idx = (row_idx * super_blocks_per_row) + (k_block_offset / 8);
        const size_t sub_block_idx = k_block_offset % 8;

        return simd::get_iq3_s_scale(blocks[super_block_idx], sub_block_idx);
    }

} // namespace llaminar2
