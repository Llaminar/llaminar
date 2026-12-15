/**
 * @file Q3_KTensor.cpp
 * @brief Q3_K quantized tensor implementation (3-bit K-quant, 256-element super-blocks)
 *
 * Native bytes remain in source order. Matrix views normalize ordinary [N,K]
 * and routed [K,N,experts] parents without copying or repacking; the parent
 * owns payload lifetime while each view carries a checked row-aligned offset.
 * This lets expert preparation use the same tensor interface as dense GEMM.
 * @author David Sanftenberg
 * Aligned final storage keeps its original CPU allocator identity and lease;
 * row views inherit that endpoint without copying native blocks.
 */

#include "TensorClasses.h"
#include "../utils/OpenMPUtils.h"
#include "VnniPackContext.h"
#include "../kernels/KernelFactory.h"
#include "SIMDHelpers.h"
#include <cstring>
#include <stdexcept>
#include <limits>
#include "../utils/Logger.h"

#include "FP16Utils.h"
#include <algorithm>
#include <cmath>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace llaminar2
{

    Q3_KTensor::Q3_KTensor(
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw_data)
        : Q3_KTensor(shape, AlignedVector<uint8_t>(raw_data))
    {
    }

    Q3_KTensor::Q3_KTensor(
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data, DeviceId device)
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
            throw std::invalid_argument("Q3_KTensor owned native storage requires its exact CPU allocator");
        if (shape.empty())
        {
            throw std::invalid_argument("Q3_KTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(Q3_KBlock);

        if (raw_data_.size() < expected_bytes)
        {
            throw std::invalid_argument("Q3_KTensor: insufficient raw data");
        }
    }

    // Private view constructor
    Q3_KTensor::Q3_KTensor(const std::vector<size_t> &shape,
                           const uint8_t *parent_raw_data,
                           size_t byte_offset,
                           std::shared_ptr<TensorBase> parent)
        : shape_(shape),
          is_view_(true),
          raw_data_(),
          raw_data_ptr_(parent_raw_data),
          view_byte_offset_(byte_offset),
          parent_(parent),
          device_(parent ? parent->home_device() : DeviceId::cpu()),
          device_blocks_(nullptr)
    {
    }
    // Zero-copy constructor for mmap-backed data
    Q3_KTensor::Q3_KTensor(const std::vector<size_t> &shape,
                           const uint8_t *mmap_data,
                           size_t byte_size,
                           std::shared_ptr<void> mmap_lifetime_owner)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(mmap_data),
          view_byte_offset_(0), parent_(nullptr), mmap_owner_(std::move(mmap_lifetime_owner)),
          data_byte_size_(byte_size), device_(DeviceId::cpu()), device_blocks_(nullptr)
    {
        if (shape.empty())
        {
            throw std::invalid_argument("Q3_KTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(Q3_KBlock);

        if (byte_size < expected_bytes)
        {
            throw std::invalid_argument("Q3_KTensor: insufficient mmap data (" +
                                        std::to_string(byte_size) + " bytes, expected " +
                                        std::to_string(expected_bytes) + ")");
        }
    }

    /**
     * @brief Borrow a row-aligned 2-D matrix from a dense or routed expert parent.
     * @param new_shape Positive [N,K] with the parent's native inner dimension.
     * @param offset Logical element offset relative to this parent/view.
     * @return A source-native view retaining the root allocation owner.
     * @throws std::invalid_argument for rank, inner-dimension or alignment errors.
     * @throws std::out_of_range for an interval outside the parent.
     * @throws std::overflow_error for an unrepresentable 3-D row extent.
     */
    std::shared_ptr<TensorBase> Q3_KTensor::create_view(
        const std::vector<size_t> &new_shape,
        size_t offset)
    {
        if ((shape_.size() != 2 && shape_.size() != 3) || new_shape.size() != 2)
        {
            throw std::invalid_argument("Q3_KTensor::create_view: 2D view requires a 2D or 3D parent");
        }
        // GGUF preserves expert parents as [K,N,experts], whereas an ordinary
        // matrix is already [N,K]. Flatten only the two outer expert axes.
        const size_t cols = shape_[shape_.size() == 3 ? 0 : 1];
        size_t total_rows = shape_[shape_.size() == 3 ? 1 : 0];
        if (shape_.size() == 3)
        {
            if (shape_[2] && total_rows > std::numeric_limits<size_t>::max() / shape_[2])
                throw std::overflow_error("Q3_KTensor::create_view: expert row extent overflow");
            total_rows *= shape_[2];
        }
        if (cols == 0 || new_shape[0] == 0 || new_shape[1] != cols)
        {
            throw std::invalid_argument("Q3_KTensor::create_view: K dimension must match parent");
        }
        if (offset % cols != 0)
        {
            throw std::invalid_argument("Q3_KTensor::create_view: offset must be row-aligned");
        }
        const size_t first_row = offset / cols;
        // Subtraction after checking the start prevents wrapped addition from
        // admitting an out-of-bounds view of otherwise valid source storage.
        if (first_row > total_rows || new_shape[0] > total_rows - first_row)
        {
            throw std::out_of_range("Q3_KTensor::create_view: view exceeds parent bounds");
        }

        const size_t blocks_per_row = cols / Q3_KBlock::BLOCK_SIZE + (cols % Q3_KBlock::BLOCK_SIZE != 0);
        const size_t block_offset = first_row * blocks_per_row;
        const size_t byte_offset = block_offset * sizeof(Q3_KBlock);

        const uint8_t *root_data_ptr;
        size_t cumulative_byte_offset;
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

        return std::shared_ptr<Q3_KTensor>(new Q3_KTensor(
            new_shape, root_data_ptr, cumulative_byte_offset, root_parent));
    }

    std::unique_ptr<ITensorGemm> Q3_KTensor::createGemm()
    {
        // Use centralized KernelFactory for device-aware dispatch
        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device_);
        return llaminar::v2::kernels::KernelFactory::createGemm(this, dev_type);
    }

    void Q3_KTensor::decodeBlockScalar(const Q3_KBlock &block, float *output)
    {
        // Scalar implementation for Q3_K: 256 elements in super-block
        // Q3_K uses 3 bits per value: 2 bits in qs[] + 1 high bit in hmask[]
        // Formula: output[i] = d * scale * (low_bits - (high_bit ? 0 : 4))

        const float d_all = fp16_to_fp32(block.d);

        const uint8_t *q = block.qs;
        const uint8_t *hm = block.hmask;
        uint8_t m = 1; // Mask for hmask bit testing

        // Unpack 16 6-bit scales from 12 bytes (complex bit manipulation)
        const uint32_t kmask1 = 0x03030303;
        const uint32_t kmask2 = 0x0f0f0f0f;

        uint32_t aux[4];
        memcpy(aux, block.scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        const int8_t *scales = (const int8_t *)aux;

        float *y = output;
        int is = 0; // Scale index

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            int shift = 0;

            // 4 groups per chunk
            for (int j = 0; j < 4; ++j)
            {
                // First group of 16 elements
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                {
                    *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }

                // Second group of 16 elements
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                {
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }

    void Q3_KTensor::decodeBlock(const Q3_KBlock &block, float *output)
    {
#if defined(__AVX512F__)
        decodeBlockAVX512(block, output);
#elif defined(__AVX2__)
        decodeBlockAVX2(block, output);
#else
        decodeBlockScalar(block, output);
#endif
    }

#if defined(__AVX2__)
    void Q3_KTensor::decodeBlockAVX2(const Q3_KBlock &block, float *output)
    {
        // AVX2 implementation for Q3_K: 256 elements with 3-bit precision
        const float d_all = fp16_to_fp32(block.d);

        const uint8_t *q = block.qs;
        const uint8_t *hm = block.hmask;
        uint8_t m = 1;

        // Unpack scales (same as scalar)
        const uint32_t kmask1 = 0x03030303;
        const uint32_t kmask2 = 0x0f0f0f0f;

        uint32_t aux[4];
        memcpy(aux, block.scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        const int8_t *scales = (const int8_t *)aux;

        float *y = output;
        int is = 0;

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            int shift = 0;

            // 4 groups per chunk
            for (int j = 0; j < 4; ++j)
            {
                // First group of 16 elements - process 8 at a time with AVX2
                float dl = d_all * (scales[is++] - 32);
                __m256 vdl = _mm256_set1_ps(dl);

                for (int l = 0; l < 16; l += 8)
                {
                    // Load 8 bytes
                    __m128i q_bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&q[l]));
                    __m256i q_32 = _mm256_cvtepu8_epi32(q_bytes);

                    // Shift and mask to get 2-bit low values
                    __m256i shift_vec = _mm256_set1_epi32(shift);
                    __m256i low_bits = _mm256_and_si256(_mm256_srlv_epi32(q_32, shift_vec), _mm256_set1_epi32(3));

                    // Load hmask bits for high bit
                    __m128i hm_bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&hm[l]));
                    __m256i hm_32 = _mm256_cvtepu8_epi32(hm_bytes);
                    __m256i high_bits = _mm256_and_si256(hm_32, _mm256_set1_epi32(m));

                    // Compute: low_bits - (high_bit ? 0 : 4)
                    // If high_bit == 0, subtract 4; if high_bit != 0, subtract 0
                    __m256i is_zero_mask = _mm256_cmpeq_epi32(high_bits, _mm256_setzero_si256());
                    __m256i offset = _mm256_and_si256(is_zero_mask, _mm256_set1_epi32(4));
                    __m256i q3_vals = _mm256_sub_epi32(low_bits, offset);

                    // Convert to float and apply scale
                    __m256 vq = _mm256_cvtepi32_ps(q3_vals);
                    __m256 result = _mm256_mul_ps(vdl, vq);

                    _mm256_storeu_ps(&y[l], result);
                }
                y += 16;

                // Second group of 16 elements
                dl = d_all * (scales[is++] - 32);
                vdl = _mm256_set1_ps(dl);

                for (int l = 0; l < 16; l += 8)
                {
                    __m128i q_bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&q[l + 16]));
                    __m256i q_32 = _mm256_cvtepu8_epi32(q_bytes);
                    __m256i shift_vec = _mm256_set1_epi32(shift);
                    __m256i low_bits = _mm256_and_si256(_mm256_srlv_epi32(q_32, shift_vec), _mm256_set1_epi32(3));

                    __m128i hm_bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&hm[l + 16]));
                    __m256i hm_32 = _mm256_cvtepu8_epi32(hm_bytes);
                    __m256i high_bits = _mm256_and_si256(hm_32, _mm256_set1_epi32(m));

                    __m256i is_zero_mask = _mm256_cmpeq_epi32(high_bits, _mm256_setzero_si256());
                    __m256i offset = _mm256_and_si256(is_zero_mask, _mm256_set1_epi32(4));
                    __m256i q3_vals = _mm256_sub_epi32(low_bits, offset);

                    __m256 vq = _mm256_cvtepi32_ps(q3_vals);
                    __m256 result = _mm256_mul_ps(vdl, vq);

                    _mm256_storeu_ps(&y[l], result);
                }
                y += 16;

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
#endif

#if defined(__AVX512F__)
    void Q3_KTensor::decodeBlockAVX512(const Q3_KBlock &block, float *output)
    {
        // AVX512 implementation for Q3_K: 256 elements with 3-bit precision
        const float d_all = fp16_to_fp32(block.d);

        const uint8_t *q = block.qs;
        const uint8_t *hm = block.hmask;
        uint8_t m = 1;

        // Unpack scales (same as scalar)
        const uint32_t kmask1 = 0x03030303;
        const uint32_t kmask2 = 0x0f0f0f0f;

        uint32_t aux[4];
        memcpy(aux, block.scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        const int8_t *scales = (const int8_t *)aux;

        float *y = output;
        int is = 0;

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            int shift = 0;

            // 4 groups per chunk
            for (int j = 0; j < 4; ++j)
            {
                // First group of 16 elements - process all 16 with AVX512
                float dl = d_all * (scales[is++] - 32);
                __m512 vdl = _mm512_set1_ps(dl);

                // Load all 16 bytes
                __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&q[0]));
                __m512i q_32 = _mm512_cvtepu8_epi32(q_bytes);

                // Shift and mask to get 2-bit low values
                __m512i shift_vec = _mm512_set1_epi32(shift);
                __m512i low_bits = _mm512_and_epi32(_mm512_srlv_epi32(q_32, shift_vec), _mm512_set1_epi32(3));

                // Load hmask bits for high bit
                __m128i hm_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&hm[0]));
                __m512i hm_32 = _mm512_cvtepu8_epi32(hm_bytes);
                __mmask16 high_bits_mask = _mm512_test_epi32_mask(hm_32, _mm512_set1_epi32(m));

                // Compute: low_bits - (high_bit ? 0 : 4)
                // If high_bit is set (mask bit = 1), subtract 0; otherwise subtract 4
                __m512i q3_vals = _mm512_mask_sub_epi32(low_bits, ~high_bits_mask, low_bits, _mm512_set1_epi32(4));

                // Convert to float and apply scale
                __m512 vq = _mm512_cvtepi32_ps(q3_vals);
                __m512 result = _mm512_mul_ps(vdl, vq);

                _mm512_storeu_ps(y, result);
                y += 16;

                // Second group of 16 elements
                dl = d_all * (scales[is++] - 32);
                vdl = _mm512_set1_ps(dl);

                q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&q[16]));
                q_32 = _mm512_cvtepu8_epi32(q_bytes);
                low_bits = _mm512_and_epi32(_mm512_srlv_epi32(q_32, shift_vec), _mm512_set1_epi32(3));

                hm_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&hm[16]));
                hm_32 = _mm512_cvtepu8_epi32(hm_bytes);
                high_bits_mask = _mm512_test_epi32_mask(hm_32, _mm512_set1_epi32(m));

                q3_vals = _mm512_mask_sub_epi32(low_bits, ~high_bits_mask, low_bits, _mm512_set1_epi32(4));

                vq = _mm512_cvtepi32_ps(q3_vals);
                result = _mm512_mul_ps(vdl, vq);

                _mm512_storeu_ps(y, result);
                y += 16;

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
#endif

    Q3_KTensor::~Q3_KTensor()
    {
        retireHostTransferLifetimeBeforeStorageDestruction();
        // Pre-destroy heap vectors to avoid glibc free(): invalid pointer crash
        // during implicit member destruction of large 3D MoE expert weight tensors.
        // See Q4_KTensor teardown investigation for details.
        { AlignedVector<uint8_t>().swap(raw_data_); }
        { std::vector<size_t>().swap(shape_); }
    }

    const float *Q3_KTensor::data() const
    {
        assertValid("Q3_KTensor::data");
        if (dequant_cache_.empty())
        {
            // Check if raw data was released after GEMM packing
            if (raw_data_released_)
            {
                LOG_DEBUG("Q3_KTensor::data() called but raw data was released after GEMM packing");
                return nullptr;
            }
            size_t total_elements = shape_[0] * shape_[1];
            dequant_cache_.resize(total_elements);
            // Use view-aware data pointer
            const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
            const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
            size_t blocks_per_row = (shape_[1] + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static) if (total_elements > 10000)
            for (size_t r = 0; r < shape_[0]; ++r)
            {
                for (size_t b = 0; b < blocks_per_row; ++b)
                {
                    const size_t row_offset = r * shape_[1];
                    const size_t col_offset = b * Q3_KBlock::BLOCK_SIZE;
                    const size_t remaining = shape_[1] > col_offset ? (shape_[1] - col_offset) : 0;
                    const size_t valid_count = std::min(static_cast<size_t>(Q3_KBlock::BLOCK_SIZE), remaining);

                    if (valid_count == 0)
                    {
                        continue;
                    }

                    if (valid_count == Q3_KBlock::BLOCK_SIZE)
                    {
                        decodeBlock(blocks[r * blocks_per_row + b], &dequant_cache_[row_offset + col_offset]);
                    }
                    else
                    {
                        float temp[Q3_KBlock::BLOCK_SIZE];
                        decodeBlock(blocks[r * blocks_per_row + b], temp);
                        std::memcpy(&dequant_cache_[row_offset + col_offset], temp, valid_count * sizeof(float));
                    }
                }
            }
        }
        return dequant_cache_.data();
    }

    float *Q3_KTensor::mutable_data()
    {
        throw std::runtime_error("Q3_KTensor::mutable_data: quantized tensors are immutable");
    }

    void Q3_KTensor::unpack_block_to_int8(
        size_t row_idx,
        size_t k_block_offset,
        int8_t *output) const
    {
        if (!output)
        {
            throw std::invalid_argument("Q3_KTensor::unpack_block_to_int8: output must not be null");
        }

        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q3_KTensor::unpack_block_to_int8: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q3_KTensor::unpack_block_to_int8: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q3_KTensor::unpack_block_to_int8: block offset out of bounds");
        }

        // Get Q3_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
        const Q3_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        float scale, min_val;
        simd::transcode_q3_k_to_int8(block, sub_block_idx, output, &scale, &min_val);
    }

    float Q3_KTensor::get_block_scale(
        size_t row_idx,
        size_t k_block_offset) const
    {
        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q3_KTensor::get_block_scale: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q3_KTensor::get_block_scale: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q3_KTensor::get_block_scale: block offset out of bounds");
        }

        // Get Q3_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
        const Q3_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        int8_t temp_i8[32];
        float scale, min_val;
        simd::transcode_q3_k_to_int8(block, sub_block_idx, temp_i8, &scale, &min_val);

        return scale;
    }

    float Q3_KTensor::get_block_min(
        size_t row_idx,
        size_t k_block_offset) const
    {
        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q3_KTensor::get_block_min: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q3_KTensor::get_block_min: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q3_KTensor::get_block_min: block offset out of bounds");
        }

        // Get Q3_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
        const Q3_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        int8_t temp_i8[32];
        float scale, min_val;
        simd::transcode_q3_k_to_int8(block, sub_block_idx, temp_i8, &scale, &min_val);

        return min_val;
    }

    void Q3_KTensor::unpack_superblock_to_int8(
        size_t row_idx,
        size_t superblock_idx,
        int8_t *output,
        float *scales,
        float *mins) const
    {
        if (!output)
        {
            throw std::invalid_argument("Q3_KTensor::unpack_superblock_to_int8: output must not be null");
        }

        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q3_KTensor::unpack_superblock_to_int8: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q3_KTensor::unpack_superblock_to_int8: row index out of bounds");
        }

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;

        if (superblock_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q3_KTensor::unpack_superblock_to_int8: superblock index out of bounds");
        }

        // Get Q3_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
        const Q3_KBlock &block = blocks[row_idx * super_blocks_per_row + superblock_idx];

        // Unpack all 8 sub-blocks (256 elements total)
        simd::unpack_q3_k_superblock_to_int8(block, output, scales, mins);
    }

    void Q3_KTensor::decode_to_q8_0(size_t row_idx, size_t k_block_offset, Q8_0Block *output) const
    {
        if (output == nullptr)
        {
            throw std::invalid_argument("Q3_KTensor::decode_to_q8_0: output must not be null");
        }

        if (shape_.size() < 2)
        {
            throw std::runtime_error("Q3_KTensor::decode_to_q8_0: tensor shape is invalid");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q3_KTensor::decode_to_q8_0: row index out of bounds");
        }

        const size_t blocks_per_row = (shape_[1] + Q3_KBlock::BLOCK_SIZE - 1) / Q3_KBlock::BLOCK_SIZE;
        const size_t sub_blocks_per_super = Q3_KBlock::BLOCK_SIZE / Q8_0Block::BLOCK_SIZE; // 256 / 32 = 8
        const size_t total_q8_blocks = (shape_[1] + Q8_0Block::BLOCK_SIZE - 1) / Q8_0Block::BLOCK_SIZE;

        if (k_block_offset >= total_q8_blocks)
        {
            throw std::out_of_range("Q3_KTensor::decode_to_q8_0: block offset exceeds row length");
        }

        const size_t superblock_idx = k_block_offset / sub_blocks_per_super;
        const size_t subblock_idx = k_block_offset % sub_blocks_per_super;

        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q3_KBlock *blocks = reinterpret_cast<const Q3_KBlock *>(data_ptr);
        const Q3_KBlock &block = blocks[row_idx * blocks_per_row + superblock_idx];

        simd::decode_q3_k_to_q8_0(block, subblock_idx, output->qs, &output->d);
    }

    bool Q3_KTensor::copyFrom(const TensorBase *src)
    {
        // Quantized tensors are read-only weights - no transfer needed
        (void)src;
        LOG_ERROR("[Q3_KTensor::copyFrom] Not implemented");
        return false;
    }

    // ===== Format Conversion Methods (TensorBase interface) =====

    void Q3_KTensor::to_bf16(uint16_t *dst) const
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

    void Q3_KTensor::to_fp16(uint16_t *dst) const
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

    void Q3_KTensor::to_int8_blocked(int8_t *dst_int8, float *dst_scales, size_t block_size) const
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

    void Q3_KTensor::to_fp32_row(size_t row_idx, float *buffer) const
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

    void Q3_KTensor::to_fp32_span(size_t offset, size_t count, float *buffer) const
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

    void Q3_KTensor::packVnniBlock(const VnniPackContext &ctx, int source_n, int destination_n, int b) const
    {
        const size_t linear = vnniLinearIdx(ctx, destination_n, b);
        const int sb_per_row = vnniSuperBlocksPerRow(ctx.K);
        const int sb_idx = b / 8;
        const int sub_idx = b % 8;
        const auto *blk = &typed_data()[static_cast<size_t>(source_n) * sb_per_row + sb_idx];

        const int base = sub_idx * 32;
        uint8_t raw3[32];
        for (int e = 0; e < 32; ++e)
        {
            const int i = base + e;
            const int qs_byte = (i / 128) * 32 + (i % 32);
            const int shift = ((i % 128) / 32) * 2;
            const int low2 = (blk->qs[qs_byte] >> shift) & 3;
            const int hbit = (blk->hmask[i % 32] >> (i / 32)) & 1;
            raw3[e] = static_cast<uint8_t>(low2 | (hbit << 2));
        }

        uint8_t payload_buf[12];
        for (int h = 0; h < 2; ++h)
        {
            const int hbase = h * 16;
            for (int j = 0; j < 4; ++j)
            {
                payload_buf[h * 4 + j] = static_cast<uint8_t>(
                    (raw3[hbase + j] & 3) |
                    ((raw3[hbase + j + 4] & 3) << 2) |
                    ((raw3[hbase + j + 8] & 3) << 4) |
                    ((raw3[hbase + j + 12] & 3) << 6));
            }
        }

        uint32_t hbits_u32 = 0;
        for (int e = 0; e < 32; ++e)
            hbits_u32 |= static_cast<uint32_t>((raw3[e] >> 2) & 1) << e;
        std::memcpy(payload_buf + 8, &hbits_u32, 4);

        std::memcpy(vnniPayloadDst(ctx, linear), payload_buf, 12);

        int8_t unpacked_scales[16];
        {
            const uint32_t kmask1 = 0x03030303;
            const uint32_t kmask2 = 0x0f0f0f0f;
            uint32_t aux[4];
            std::memcpy(aux, blk->scales, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            std::memcpy(unpacked_scales, aux, 16);
        }

        if (vnniCoded(ctx))
        {
            // Code: the two unpacked 6-bit scales (low, high); d per superblock.
            vnniStoreCoded(ctx, linear, destination_n, b,
                           (static_cast<uint32_t>(unpacked_scales[sub_idx * 2]) & 63u) |
                               ((static_cast<uint32_t>(unpacked_scales[sub_idx * 2 + 1]) & 63u) << 6),
                           blk->d);
            return;
        }
        const float d = fp16_to_fp32(blk->d);
        const int sc_lo_idx = sub_idx * 2;
        const int sc_hi_idx = sub_idx * 2 + 1;
        ctx.scales_array[linear] = fp32_to_fp16(d * static_cast<float>(unpacked_scales[sc_lo_idx] - 32));
        ctx.mins_array[linear] = fp32_to_fp16(d * static_cast<float>(unpacked_scales[sc_hi_idx] - 32));
    }

} // namespace llaminar2
