/**
 * @file ROCmExpertTierWeightKernels.hip
 * @brief HIP kernels for direct GPU/CPU ExpertOverlay weight streaming.
 *
 * CUDA and ROCm consume the same separated GPU representation. This backend
 * therefore implements the identical one-block-per-CPU-unit arithmetic and
 * differs only in runtime launch/error handling. Complete unit ownership keeps
 * writes deterministic on both 32- and 64-lane hardware execution widths.
 * Coded formats such as IQ3_S retain their source payload and metadata planes,
 * without decoding or re-encoding signed grids at the tier boundary.
 */

#include "kernels/rocm/repack/ROCmExpertTierWeightKernels.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "tensors/MXFP4Format.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace llaminar2
{
    namespace
    {
        constexpr int kColumnsPerUnit = 64;
        /// Cap every background dynamic-rebalance repack and peer-copy kernel to
        /// 2 CTAs per stream so up to 4 concurrent physical-fabric streams stay
        /// strictly inside the 6-CU co-residency reservation (<= 8 CTAs total)
        /// and can never starve resident decode grid barriers on gfx906/gfx1100.
        constexpr std::uint32_t kMaxBackgroundTierRepackBlocks = 2u;

        // The coded and native single-scale converters own every resident unit:
        // Q6_K and IQ4_XS are superblock-coded, nibble units are compensation-free.
        // The retired compensated-nibble and per-block Q6 converters stay retired.
        static_assert(cpu::native_quantised::preparedSuperblockCoded(
                          cpu::native_quantised::CPUNativeQuantisedEncoding::Q6KNativeDualScale) &&
                      cpu::native_quantised::preparedSuperblockCoded(
                          cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUTSourceScale) &&
                      expertTierPreservesNativeSingleScale(
                          cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUT, 0));

        /** @brief Transpose a compensation-free CPU unit without decoding payloads or staging scale words. */
        template <bool ToCpu>
        __device__ __forceinline__ void nativeSingleScaleUnitsROCmUnit(
            ExpertTierGpuConstProjectionView source, ExpertTierGpuMutableProjectionView destination,
            const uint8_t *wire_in, uint8_t *wire_out, ExpertTierWeightDeviceLayout layout,
            uint32_t first_unit, uint32_t local_unit, bool active = true)
        {
            if (!active)
                return;
            const auto unit = first_unit + local_unit;
            const unsigned column = threadIdx.x % kColumnsPerUnit;
            const unsigned columns = expertTierWireColumns(layout, unit);
            if (column >= columns)
                return;
            const auto block = unit % layout.blocks_per_row + layout.gpu_first_column / 32;
            const auto row = unit / layout.blocks_per_row * 64 + layout.gpu_first_row + column;
            const auto linear = size_t(block) * layout.gpu_N + row;
            const auto offset = expertTierWireOffset(layout, first_unit, local_unit);
            const unsigned bytes = layout.gpu_payload_bytes_per_block;
            const bool q5 = layout.cpu_encoding == cpu::native_quantised::CPUNativeQuantisedEncoding::Q5NativeSingleScale;
            for (unsigned byte = 0; byte < (q5 ? 16u : bytes); ++byte)
            {
                const auto wire_byte = offset + (byte / 4) * (4 * columns) + column * 4 + byte % 4;
                if constexpr (ToCpu)
                    wire_out[wire_byte] = source.payload[linear * bytes + byte];
                else
                    destination.payload[linear * bytes + byte] = wire_in[wire_byte];
            }
            if (q5)
            {
                const auto qh = offset + 16 * columns + 4 * column;
                for (unsigned byte = 0; byte < 4; ++byte)
                    if constexpr (ToCpu)
                        wire_out[qh + byte] = expertTierQ5FifthFromGpu(source.payload + linear * bytes + 16, byte);
                    else
                        destination.payload[linear * bytes + 16 + byte] = expertTierQ5FifthFromCpu(wire_in + qh, byte);
            }
            const unsigned width = nativeQuantisedScalePlaneBytes(layout.gpu_codebook_id);
            const auto primary = offset + bytes * columns + column * width;
            if (width == 1)
            {
                const auto exponent = ToCpu ? reinterpret_cast<const uint8_t *>(source.scales)[linear] : wire_in[primary];
                if (exponent != 0 && !mxfp4::exponentFitsNativeE8M0(exponent))
                {
                    __builtin_trap();
                    return;
                }
            }
            for (unsigned byte = 0; byte < width; ++byte)
                if constexpr (ToCpu)
                    wire_out[primary + byte] = reinterpret_cast<const uint8_t *>(source.scales)[linear * width + byte];
                else
                    reinterpret_cast<uint8_t *>(destination.scales)[linear * width + byte] = wire_in[primary + byte];
            if (layout.gpu_is_asymmetric)
            {
                const auto secondary = offset + (bytes + width) * columns + column * 2;
                for (unsigned byte = 0; byte < 2; ++byte)
                    if constexpr (ToCpu)
                        wire_out[secondary + byte] = reinterpret_cast<const uint8_t *>(source.mins)[linear * 2 + byte];
                    else
                        reinterpret_cast<uint8_t *>(destination.mins)[linear * 2 + byte] = wire_in[secondary + byte];
            }
        }

        /** @brief Grid-stride native wire units capped to the co-residency CU reservation. */
        template <bool ToCpu>
        __global__ void nativeSingleScaleUnitsROCm(
            ExpertTierGpuConstProjectionView source, ExpertTierGpuMutableProjectionView destination,
            const uint8_t *wire_in, uint8_t *wire_out, ExpertTierWeightDeviceLayout layout,
            uint32_t first_unit, uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
                nativeSingleScaleUnitsROCmUnit<ToCpu>(source, destination, wire_in, wire_out, layout, first_unit, local_unit);
        }

        /**
         * @brief Transpose one live coded CPU wire unit and its GPU plane coordinates.
         *
         * Payload lanes are disjoint, including the short final payload plane.
         * On download one lane owns each complete packed code byte (or 16-bit
         * field), so unused boundary bits are zero without initialization or
         * CTA synchronization. On upload, adjacent resident codes may belong
         * to different units or pooled matrices; only their own bits change.
         */
        template <bool ToCpu>
        __device__ __forceinline__ void compactMultiScaleUnitsROCmUnit(
            ExpertTierGpuConstProjectionView source,
            ExpertTierGpuMutableProjectionView destination,
            const std::uint8_t *cpu_source,
            std::uint8_t *cpu_destination,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint32_t local_unit, bool active = true)
        {
            namespace sb = native_quantised_superblock;
            if (!active)
                return;
            const unsigned unit = first_unit + local_unit;
            const unsigned column = threadIdx.x % kColumnsPerUnit;
            const unsigned columns = expertTierWireColumns(layout, unit);
            if (column >= columns)
                return;
            const unsigned kb = unit % layout.blocks_per_row;
            const unsigned gpu_kb = kb + layout.gpu_first_column / 32;
            const unsigned gpu_row = (unit / layout.blocks_per_row) * 64 + layout.gpu_first_row + column;
            const auto address = sb::blockMajorAddress(gpu_kb, gpu_row, layout.gpu_N, layout.gpu_superblock_phase);
            const auto offset = expertTierWireOffset(layout, first_unit, local_unit);
            const unsigned payload_bytes = layout.gpu_payload_bytes_per_block;
            const auto planes = expertTierCodedPlanes(layout.gpu_codebook_id);
            const unsigned code_bits = planes.low_bits + planes.high_bits;
            const size_t metadata = offset + payload_bytes * columns;
            const auto bit_shift = layout.gpu_code_bit_shift;
            for (unsigned byte = 0; byte < payload_bytes; ++byte)
            {
                const auto cpu_offset = offset + expertTierCodedPayloadOffset(payload_bytes, columns, column, byte);
                const auto gpu_offset = address.linear * payload_bytes + byte;
                if constexpr (ToCpu)
                    cpu_destination[cpu_offset] = source.payload[gpu_offset];
                else
                    destination.payload[gpu_offset] = cpu_source[cpu_offset];
            }
            if (code_bits)
            {
                if constexpr (ToCpu)
                {
                    const auto *codes = reinterpret_cast<const uint8_t *>(source.scales);
                    const auto put = [&](size_t plane, unsigned width, unsigned code_shift) {
                        if (!width)
                            return;
                        const unsigned field_count = width >= 8 ? 1 : 8 / width;
                        if (column % field_count != 0)
                            return;
                        uint32_t word = 0;
                        for (unsigned i = 0; i < field_count && column + i < columns; ++i)
                        {
                            const auto code = sb::loadPackedBits(codes, (address.linear + i) * code_bits + bit_shift, code_bits);
                            word |= ((code >> code_shift) & ((1u << width) - 1)) << (i * width);
                        }
                        auto *out = cpu_destination + plane + size_t(column) * width / 8;
                        out[0] = uint8_t(word);
                        if (width == 16)
                            out[1] = uint8_t(word >> 8);
                    };
                    put(metadata, planes.low_bits, 0);
                    put(metadata + planes.bytes(columns, planes.low_bits), planes.high_bits, planes.low_bits);
                }
                else
                {
                    const auto code = expertTierLoadCodedColumn(cpu_source + metadata, planes, columns, column);
                    const auto byte_address = reinterpret_cast<uintptr_t>(destination.scales);
                    // A pooled descriptor may point to an interior, unaligned
                    // byte. Align the atomic word down and preserve other bits.
                    sb::storePackedBits(reinterpret_cast<void *>(byte_address & ~uintptr_t{3}),
                        address.linear * code_bits + bit_shift + (byte_address & 3u) * 8, code_bits, code);
                }
            }
            const auto wire = layout.cpuStorage().wireGeometry(columns);
            if (wire.closesSuperblock(kb))
            {
                const auto field = sb::superblockFieldBytes(layout.gpu_codebook_id);
                const auto gpu = address.superblock * field;
                const auto cpu = offset + wire.block_stride + column * field;
                for (unsigned byte = 0; byte < field; ++byte)
                {
                    if constexpr (ToCpu)
                        cpu_destination[cpu + byte] = reinterpret_cast<const uint8_t *>(source.mins)[gpu + byte];
                    else
                        reinterpret_cast<uint8_t *>(destination.mins)[gpu + byte] = cpu_source[cpu + byte];
                }
            }
        }

        /** Grid-stride coded units capped to the co-residency CU reservation. */
        template <bool ToCpu>
        __global__ void compactMultiScaleUnitsROCm(
            ExpertTierGpuConstProjectionView source,
            ExpertTierGpuMutableProjectionView destination,
            const std::uint8_t *cpu_source,
            std::uint8_t *cpu_destination,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
                compactMultiScaleUnitsROCmUnit<ToCpu>(
                    source, destination, cpu_source, cpu_destination, layout, first_unit, local_unit);
        }

        /**
         * @brief Validate a complete chunk before any HIP runtime interaction.
         * @param layout Immutable device layout.
         * @param first_unit First global unit in the chunk.
         * @param unit_count Number of complete units.
         * @param cpu_chunk_capacity Available staging bytes.
         * @param stream Exact stream, which must be non-null.
         * @return Whether range and capacity satisfy the capture identity.
         */
        bool validChunkROCm(
            const ExpertTierWeightDeviceLayout &layout,
            std::uint32_t first_unit,
            std::uint32_t unit_count,
            std::size_t cpu_chunk_capacity,
            const void *stream) noexcept
        {
            return layout.valid() && stream != nullptr && unit_count != 0 &&
                   first_unit < layout.unit_count &&
                   unit_count <= layout.unit_count - first_unit &&
                   unit_count <= layout.maximum_units_per_chunk &&
                   cpu_chunk_capacity >= layout.chunkBytes(unit_count,first_unit);
        }
        /** @brief Grid-stride copy of one logical bit span without replacing bits owned by neighboring matrices. */
        __global__ void copyCodedExpertBitsROCm(const uint8_t *source, void *destination, size_t bits,
            unsigned source_shift, unsigned destination_shift)
        {
            namespace sb = native_quantised_superblock;
            const auto address = reinterpret_cast<uintptr_t>(destination);
            auto *word = reinterpret_cast<void *>(address & ~uintptr_t{3});
            const unsigned dst_bias = destination_shift + static_cast<unsigned>((address & 3u) * 8u);
            const size_t stride = size_t(gridDim.x) * blockDim.x * 8u;
            for (size_t bit = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8u; bit < bits; bit += stride)
            {
                const auto width = static_cast<unsigned>(bits - bit < 8u ? bits - bit : 8u);
                const auto value = sb::loadPackedBits(source, bit + source_shift, width);
                sb::storePackedBits(word, bit + dst_bias, width, value);
            }
        }
        /** @brief Grid-stride copy of live blocks; only the first live block of each source superblock writes its header. */
        __global__ void copyCodedPeerRectangleROCm(ROCmCodedPeerProjectionRectangle r)
        {
            namespace sb = native_quantised_superblock;
            const size_t total = size_t(r.rows) * r.blocks;
            const size_t stride = size_t(gridDim.x) * blockDim.x;
            const auto bits = sb::superblockCodePlaneBits(r.codebook);
            const auto src_phase = nativeQuantisedLayoutPhase(r.source.metadata_layout);
            const auto dst_phase = nativeQuantisedLayoutPhase(r.destination.metadata_layout);
            const auto src_shift = nativeQuantisedLayoutCodeBitShift(r.source.metadata_layout);
            const auto dst_shift = nativeQuantisedLayoutCodeBitShift(r.destination.metadata_layout);
            const auto address = reinterpret_cast<uintptr_t>(r.destination.scales);
            auto *aligned = reinterpret_cast<void *>(address & ~uintptr_t{3});
            const auto dst_bias = dst_shift + static_cast<unsigned>((address & 3u) * 8u);
            const auto field = sb::superblockFieldBytes(r.codebook);
            for (size_t item = size_t(blockIdx.x) * blockDim.x + threadIdx.x; item < total; item += stride)
            {
                const unsigned n = static_cast<unsigned>(item % r.rows);
                const unsigned kb = static_cast<unsigned>(item / r.rows);
                const auto from = sb::blockMajorAddress(r.src_block + kb, r.src_row + n, r.src_n, src_phase);
                const auto to = sb::blockMajorAddress(r.dst_block + kb, r.dst_row + n, r.dst_n, dst_phase);
                for (unsigned byte = 0; byte < r.payload_bytes; ++byte)
                    r.destination.payload[to.linear * r.payload_bytes + byte] =
                        r.source.payload[from.linear * r.payload_bytes + byte];
                if (bits)
                {
                    const auto src_bit = from.linear * bits + src_shift;
                    const auto code = sb::loadPackedBits(reinterpret_cast<const uint8_t *>(r.source.scales), src_bit, bits);
                    const auto dst_bit = to.linear * bits + dst_bias;
                    sb::storePackedBits(aligned, dst_bit, bits, code);
                }
                if (kb == 0 || sb::superblockPhase(r.src_block + kb + src_phase) == 0)
                {
                    const auto *input = reinterpret_cast<const uint8_t *>(r.source.mins) + from.superblock * field;
                    auto *output = reinterpret_cast<uint8_t *>(r.destination.mins) + to.superblock * field;
                    for (unsigned byte = 0; byte < field; ++byte)
                        output[byte] = input[byte];
                }
            }
        }
    } // namespace

    namespace detail
    {
    bool launchCodedExpertBitCopyROCm(const void *source, void *destination, size_t bits,
        unsigned source_shift, unsigned destination_shift, void *stream) noexcept
    {
        if (reinterpret_cast<uintptr_t>(stream) <= 2 || !source || !destination || !bits ||
            source == destination || source_shift > 7 || destination_shift > 7)
            return false;
        constexpr unsigned threads = 128;
        const auto needed = (bits - 1) / (threads * 8) + 1;
        const unsigned blocks = static_cast<unsigned>(
            needed < kMaxBackgroundTierRepackBlocks ? needed : kMaxBackgroundTierRepackBlocks);
        copyCodedExpertBitsROCm<<<blocks, threads, 0, static_cast<hipStream_t>(stream)>>>(
            static_cast<const uint8_t *>(source), destination, bits, source_shift, destination_shift);
        return hipPeekAtLastError() == hipSuccess;
    }

    } // namespace detail

    bool launchROCmCodedPeerProjectionRectangle(ROCmCodedPeerProjectionRectangle rectangle, void *stream) noexcept
    {
        const auto &r = rectangle;
        if (reinterpret_cast<uintptr_t>(stream) <= 2 || !r.rows || !r.blocks || !r.payload_bytes ||
            r.src_row > r.src_n || r.rows > r.src_n - r.src_row ||
            r.dst_row > r.dst_n || r.rows > r.dst_n - r.dst_row ||
            !r.source.payload || !r.destination.payload || !r.source.scales || !r.destination.scales ||
            !r.source.mins || !r.destination.mins || !r.source.metadata_layout || !r.destination.metadata_layout ||
            !nativeQuantisedLayoutValid(r.codebook, r.source.metadata_layout) ||
            !nativeQuantisedLayoutValid(r.codebook, r.destination.metadata_layout) ||
            native_quantised_superblock::superblockPhase(r.src_block + nativeQuantisedLayoutPhase(r.source.metadata_layout)) !=
                native_quantised_superblock::superblockPhase(r.dst_block + nativeQuantisedLayoutPhase(r.destination.metadata_layout)))
            return false;
        constexpr size_t threads = 128;
        const auto needed = (size_t(rectangle.rows) * rectangle.blocks - 1) / threads + 1;
        const unsigned grid = static_cast<unsigned>(
            needed < kMaxBackgroundTierRepackBlocks ? needed : kMaxBackgroundTierRepackBlocks);
        copyCodedPeerRectangleROCm<<<grid, threads, 0, static_cast<hipStream_t>(stream)>>>(rectangle);
        return hipPeekAtLastError() == hipSuccess;
    }

    /**
     * @brief Validate and launch one asynchronous GPU-to-CPU-format HIP chunk.
     * @return `true` when the exact specialized kernel was enqueued.
     */
    bool launchGpuToCpuExpertTierChunkROCm(
        const ExpertTierGpuConstProjectionView &source,
        const ExpertTierWeightDeviceLayout &layout,
        std::uint32_t first_unit,
        std::uint32_t unit_count,
        std::uint8_t *device_cpu_chunk,
        std::size_t device_cpu_chunk_capacity,
        void *stream) noexcept
    {
        if (layout.direction !=
                ExpertTierWeightConversionDirection::GpuToCpu ||
            device_cpu_chunk == nullptr || !source.validFor(layout) ||
            !validChunkROCm(
                layout, first_unit, unit_count,
                device_cpu_chunk_capacity, stream) ||
            hipPeekAtLastError() != hipSuccess)
        {
            return false;
        }

        const dim3 grid(unit_count < kMaxBackgroundTierRepackBlocks ? unit_count : kMaxBackgroundTierRepackBlocks);
        const dim3 block(kColumnsPerUnit);
        auto hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (layout.cpuStorage().coded())
        {
            auto coded_layout = layout;
            coded_layout.gpu_code_bit_shift = nativeQuantisedLayoutCodeBitShift(source.metadata_layout);
            compactMultiScaleUnitsROCm<true><<<grid, block, 0, hip_stream>>>(
                source, {}, nullptr, device_cpu_chunk, coded_layout, first_unit, unit_count);
            return hipPeekAtLastError() == hipSuccess;
        }
        if (expertTierPreservesNativeSingleScale(layout.cpu_encoding, layout.cpu_codebook_id))
        {
            nativeSingleScaleUnitsROCm<true><<<grid, block, 0, hip_stream>>>(
                source, {}, nullptr, device_cpu_chunk, layout, first_unit, unit_count);
            return hipPeekAtLastError() == hipSuccess;
        }
        // Q6_K and IQ4_XS units are superblock-coded and NibbleLUT units are
        // native single-scale, both handled above; any other encoding fails closed.
        return false;
    }

    /**
     * @brief Validate and launch one asynchronous CPU-format-to-GPU HIP chunk.
     * @return `true` when the exact specialized kernel was enqueued.
     */
    bool launchCpuToGpuExpertTierChunkROCm(
        const std::uint8_t *device_cpu_chunk,
        std::size_t device_cpu_chunk_bytes,
        const ExpertTierWeightDeviceLayout &layout,
        std::uint32_t first_unit,
        std::uint32_t unit_count,
        const ExpertTierGpuMutableProjectionView &destination,
        void *stream) noexcept
    {
        if (layout.direction !=
                ExpertTierWeightConversionDirection::CpuToGpu ||
            device_cpu_chunk == nullptr || !destination.validFor(layout) ||
            !validChunkROCm(
                layout, first_unit, unit_count,
                device_cpu_chunk_bytes, stream) ||
            hipPeekAtLastError() != hipSuccess)
        {
            return false;
        }

        const dim3 grid(unit_count < kMaxBackgroundTierRepackBlocks ? unit_count : kMaxBackgroundTierRepackBlocks);
        const dim3 block(kColumnsPerUnit);
        auto hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (layout.cpuStorage().coded())
        {
            auto coded_layout = layout;
            coded_layout.gpu_code_bit_shift = nativeQuantisedLayoutCodeBitShift(destination.metadata_layout);
            compactMultiScaleUnitsROCm<false><<<grid, block, 0, hip_stream>>>(
                {}, destination, device_cpu_chunk, nullptr, coded_layout, first_unit, unit_count);
            return hipPeekAtLastError() == hipSuccess;
        }
        if (expertTierPreservesNativeSingleScale(layout.cpu_encoding, layout.cpu_codebook_id))
        {
            nativeSingleScaleUnitsROCm<false><<<grid, block, 0, hip_stream>>>(
                {}, destination, device_cpu_chunk, nullptr, layout, first_unit, unit_count);
            return hipPeekAtLastError() == hipSuccess;
        }
        // Q6_K and IQ4_XS units are superblock-coded and NibbleLUT units are
        // native single-scale, both handled above; any other encoding fails closed.
        return false;
    }
} // namespace llaminar2
