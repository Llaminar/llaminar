/**
 * @file CUDAExpertTierWeightKernels.cu
 * @brief CUDA kernels for direct GPU/CPU ExpertOverlay weight streaming.
 *
 * One thread block owns one complete 64-column by 32-K CPU unit. This gives
 * every output byte exactly one writer, including Q6_K high-bit planes, and
 * makes arbitrary ordered chunks independent. Padding bytes are initialized
 * deterministically so the transmitted CPU representation is byte-exact.
 * Native launches and the graph-resident transfer worker call the same unit
 * functions. Conversion is therefore not a separately queued prerequisite of
 * background copying and cannot be stranded behind a future inference reader.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 */

#include "kernels/cuda/repack/CUDAExpertTierWeightKernels.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "backends/cuda/MappedTransferServiceCUDA.h"
#include "backends/cuda/MappedTransferServiceDevice.cuh"
#include "transfer/MappedTransferPackedWork.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2
{
    namespace
    {
        constexpr int kColumnsPerUnit = 64;

        __device__ __constant__ __align__(16) std::int8_t kTierIQ4ValuesCUDA[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113};
        __device__ __constant__ __align__(16) std::int8_t kTierIQ3XXSValuesCUDA[16] = {
            -62, -52, -44, -36, -28, -20, -12, -4,
            4, 12, 20, 28, 36, 44, 52, 62};
        __device__ __constant__ __align__(16) std::int8_t kTierIQ2XXSValuesCUDA[16] = {
            0, -43, -25, -8, 8, 25, 43, 0,
            0, 0, 0, 0, 0, 0, 0, 0};

        template <std::uint8_t CpuCodebook>
        __device__ __forceinline__ std::uint8_t encodeRepackedNibbleCUDA(std::int8_t v)
        {
            if constexpr (CpuCodebook == 11)
                return static_cast<std::uint8_t>((static_cast<int>(v) + 15) >> 1);
            if constexpr (CpuCodebook == 12)
            {
                const int iv = static_cast<int>(v);
                const int mag = iv < 0 ? -iv : iv;
                const int idx = (mag == 62) ? 7 : ((mag - 4) >> 3);
                return static_cast<std::uint8_t>(iv > 0 ? (8 + idx) : (7 - idx));
            }
            if constexpr (CpuCodebook == 15)
            {
                const int iv = static_cast<int>(v);
                return static_cast<std::uint8_t>(
                    iv < -30 ? 1 : iv < -15 ? 2 : iv < 0 ? 3 : iv < 15 ? 4 : iv < 30 ? 5 : 6);
            }
            if constexpr (CpuCodebook == 16)
                return static_cast<std::uint8_t>(v == 0 ? 0 : (v > 0 ? 1 : 2));
            if constexpr (CpuCodebook == kNativeQuantisedQ2_0Codebook)
                return static_cast<std::uint8_t>(v == 0 ? 0 : (v == -1 ? 1 : (v == 1 ? 2 : 3)));
            return 0u;
        }

        template <std::uint8_t CpuCodebook>
        __device__ __forceinline__ std::int8_t decodeRepackedNibbleCUDA(std::uint8_t nib)
        {
            if constexpr (CpuCodebook == 11)
                return static_cast<std::int8_t>(static_cast<int>(nib) * 2 - 15);
            if constexpr (CpuCodebook == 12)
                return kTierIQ3XXSValuesCUDA[nib & 0x0fu];
            if constexpr (CpuCodebook == 15)
                return kTierIQ2XXSValuesCUDA[nib & 0x0fu];
            if constexpr (CpuCodebook == 16)
                return static_cast<std::int8_t>(nib == 1u ? 1 : (nib == 2u ? -1 : 0));
            if constexpr (CpuCodebook == kNativeQuantisedQ2_0Codebook)
                return static_cast<std::int8_t>(nib == 1u ? -1 : (nib == 2u ? 1 : (nib == 3u ? 2 : 0)));
            return 0;
        }

        /**
         * @brief Locate one payload byte using the actual live wire-column stride.
         * @param local_column Live column within this compact unit.
         * @param value_index Native payload byte within that column.
         * @param columns Actual live columns; retained64-column capacity is never the wire stride.
         * @return Byte offset in this unit's compact encoded payload.
         */
        __device__ __forceinline__ std::size_t interleavedValueOffset(
            int local_column,
            int value_index, unsigned columns)
        {
            const int group = value_index / 4;
            const int index = value_index % 4;
            const int zmm = local_column / 16;
            const int lane = local_column % 16;
            return static_cast<std::size_t>(group) * (columns*4u) +
                   static_cast<std::size_t>(zmm) * 64u +
                   static_cast<std::size_t>(lane) * 4u +
                   static_cast<std::size_t>(index);
        }

        /** @brief Read one native payload word without assuming a compact-tail alignment. */
        __device__ __forceinline__ unsigned loadTierWord(const std::uint8_t* p)
        {
            if((reinterpret_cast<std::uintptr_t>(p)&3u)==0)return *reinterpret_cast<const unsigned*>(p);
            return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
        }
        /** @brief Store one exact native word, including two-byte-aligned compact tails. */
        __device__ __forceinline__ void storeTierWord(std::uint8_t* p,unsigned value)
        {
            if((reinterpret_cast<std::uintptr_t>(p)&3u)==0)*reinterpret_cast<unsigned*>(p)=value;
            else for(unsigned byte=0;byte<4;++byte)p[byte]=static_cast<uint8_t>(value>>(8*byte));
        }

        /**
         * @brief Gather CPU-interleaved words into aligned GPU payload vectors.
         * @tparam Bytes Complete physical payload width, a multiple of 16 bytes.
         * @param unit One CPU-format unit in device-local staging.
         * @param column This group's unique logical column, from zero through 63.
         * @tparam Alignment Guaranteed physical block alignment (Q6_K uses eight).
         * @param destination Packed GPU block with the declared aligned base/stride.
         *
         * Word loads are coalesced across columns. Vector stores avoid issuing
         * 16/32 separate byte stores per column while retaining every payload bit.
         * The same helper serves native repacking and the background worker.
         */
        template <unsigned Bytes, unsigned Alignment = 16u>
        __device__ __forceinline__ void gatherCpuPayloadVectors(
            const std::uint8_t *unit, int column, std::uint8_t *destination, unsigned columns=64)
        {
            static_assert(Bytes % sizeof(uint4) == 0);
#pragma unroll
            for (unsigned offset = 0u; offset < Bytes; offset += sizeof(uint4))
            {
                const uint4 payload{
                    loadTierWord(unit + interleavedValueOffset(column, offset, columns)),
                    loadTierWord(unit + interleavedValueOffset(column, offset + 4u, columns)),
                    loadTierWord(unit + interleavedValueOffset(column, offset + 8u, columns)),
                    loadTierWord(unit + interleavedValueOffset(column, offset + 12u, columns))};
                if constexpr (Alignment >= alignof(uint4))
                    *reinterpret_cast<uint4 *>(destination + offset) = payload;
                else
                {
                    static_assert(Alignment >= alignof(uint2));
                    reinterpret_cast<uint2 *>(destination + offset)[0] = uint2{payload.x, payload.y};
                    reinterpret_cast<uint2 *>(destination + offset)[1] = uint2{payload.z, payload.w};
                }
            }
        }

        /** One 64-lane unit group initializes its bytes and metadata gaps. */
        __device__ __forceinline__ void initializeCpuUnit(
            std::uint8_t *unit,
            std::uint32_t stride)
        {
            for (std::uint32_t offset = threadIdx.x % kColumnsPerUnit; offset < stride;
                 offset += kColumnsPerUnit)
            {
                unit[offset] = 0;
            }
        }

        /** Decode one nibble solely for the CPU compensation vector. */
        template <std::uint8_t Codebook>
        __device__ __forceinline__ int decodeNibbleForCompensation(
            std::uint8_t value)
        {
            if constexpr (Codebook == 0)
                return static_cast<int>(value) - 8;
            if constexpr (Codebook == 4 || Codebook == kNativeQuantisedIQ4XSSourceScaleCodebook)
            {
                // Divergent constant-memory indices serialize each warp by
                // distinct index. Read four warp-uniform words, then select
                // the nibble's exact signed byte in registers instead.
                const auto *words = reinterpret_cast<const unsigned *>(kTierIQ4ValuesCUDA);
                const unsigned packed = value < 4u ? words[0] : value < 8u ? words[1]
                    : value < 12u ? words[2] : words[3];
                return static_cast<std::int8_t>(packed >> ((value & 3u) * 8u));
            }
            return static_cast<int>(value);
        }

        /**
         * @brief Lossless native-payload transpose for all compact multi-scale formats.
         * @tparam ToCpu True for demotion, false for promotion.
         * @param source Immutable separated GPU source (demotion only).
         * @param destination Mutable separated GPU destination (promotion only).
         * @param cpu_source Complete received CPU units (promotion only).
         * @param cpu_destination Complete outgoing CPU units (demotion only).
         * @param layout Validated immutable format and stride contract.
         * @param first_unit Absolute unit origin of this bounded transfer chunk.
         * @param local_unit Chunk-relative unit selected by this 64-lane group.
         * @param active False for an unused tail group; it still joins CTA barriers.
         *
         * One CTA owns a unit; each lane owns one output column. Padding and
         * unused metadata are zeroed before valid lanes publish. No floating
         * arithmetic, lookup, allocation or synchronization with inference is
         * required: scale/minimum bits and IQ1_M delta signs move unchanged.
         */
        template <bool ToCpu>
        __device__ __forceinline__ void compactMultiScaleUnitsCUDAUnit(
            ExpertTierGpuConstProjectionView source,
            ExpertTierGpuMutableProjectionView destination,
            const std::uint8_t *cpu_source,
            std::uint8_t *cpu_destination,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint32_t local_unit, bool active = true)
        {
            const unsigned unit_index = first_unit + local_unit;
            const int N=layout.N,blocks_per_row=layout.blocks_per_row;
            const unsigned columns=expertTierWireColumns(layout,unit_index);
            const unsigned cpu_stride=(layout.cpu_block_stride/64)*columns;
            const int column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            const int n = static_cast<int>(unit_index / layout.blocks_per_row) * 64 + column;
            const int kb = static_cast<int>(unit_index % layout.blocks_per_row);
            const size_t offset = expertTierWireOffset(layout,first_unit,local_unit);
            if constexpr (ToCpu)
            {
                if (active) initializeCpuUnit(cpu_destination + offset, cpu_stride);
                __syncthreads();
            }
            if (!active || n >= layout.N)
                return;
            const size_t linear = static_cast<size_t>(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            const int payload_bytes = layout.gpu_payload_bytes_per_block;
            for (int byte = 0; byte < payload_bytes; ++byte)
            {
                const size_t cpu_offset = offset + (byte / 4) * (4*columns) + column * 4 + byte % 4;
                if constexpr (ToCpu)
                    cpu_destination[cpu_offset] = source.payload[linear * payload_bytes + byte];
                else
                    destination.payload[linear * payload_bytes + byte] = cpu_source[cpu_offset];
            }
            const size_t metadata = offset + (layout.cpu_data_stride/64)*columns;
            if constexpr (ToCpu)
            {
                reinterpret_cast<uint16_t *>(cpu_destination + metadata)[column] = source.scales[linear];
                reinterpret_cast<uint16_t *>(cpu_destination + metadata + 2*columns)[column] = source.mins[linear];
                if (layout.gpu_has_emins)
                    reinterpret_cast<uint32_t *>(cpu_destination + metadata + 4*columns)[column] = source.emins[linear];
            }
            else
            {
                destination.scales[linear] = reinterpret_cast<const uint16_t *>(cpu_source + metadata)[column];
                destination.mins[linear] = reinterpret_cast<const uint16_t *>(cpu_source + metadata + 2*columns)[column];
                if (layout.gpu_has_emins)
                    destination.emins[linear] = reinterpret_cast<const uint32_t *>(cpu_source + metadata + 4*columns)[column];
            }
        }

        /// Cap background dynamic-rebalance repack CTAs so concurrent transfers stay strictly
        /// inside the co-residency SM reservation and never starve resident decode barriers.
        constexpr std::uint32_t kMaxBackgroundTierRepackBlocks = 8u;

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        template <bool ToCpu>
        __global__ void compactMultiScaleUnitsCUDA(
            ExpertTierGpuConstProjectionView source,
            ExpertTierGpuMutableProjectionView destination,
            const std::uint8_t *cpu_source,
            std::uint8_t *cpu_destination,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                compactMultiScaleUnitsCUDAUnit<ToCpu>(
                    source, destination, cpu_source, cpu_destination, layout, first_unit, local_unit);
                if constexpr (ToCpu)
                    __syncthreads();
            }
        }

        /** GPU-separated nibble projection to final CPU unit bytes. */
        template <std::uint8_t Codebook, bool Asymmetric, bool WithComp = true>
        __device__ __forceinline__ void gpuToCpuNibbleUnitsCUDAUnit(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t local_unit, bool active = true)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N=layout.N,blocks_per_row=layout.blocks_per_row;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned cpu_stride=(layout.cpu_block_stride/64)*columns;
            const int n_chunk =
                static_cast<int>(global_unit / blocks_per_row);
            const int kb =
                static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            std::uint8_t *unit =
                cpu_chunk + expertTierWireOffset(layout,first_unit,local_unit);

            if (active) initializeCpuUnit(unit, cpu_stride);
            __syncthreads();

            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (!active || n >= N)
                return;
            const std::size_t linear =
                static_cast<size_t>(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            const std::uint8_t *source = payload + linear * 16u;
            int compensation = 0;
            for (int value = 0; value < 16; ++value)
            {
                const std::uint8_t packed = source[value];
                unit[interleavedValueOffset(local_column, value, columns)] = packed;
                if constexpr (WithComp)
                {
                    compensation += decodeNibbleForCompensation<Codebook>(
                        static_cast<std::uint8_t>(packed & 0x0fu));
                    compensation += decodeNibbleForCompensation<Codebook>(
                        static_cast<std::uint8_t>(packed >> 4));
                }
            }
            if constexpr (WithComp)
            {
                reinterpret_cast<std::int16_t *>(unit + (1024u/64)*columns)[local_column] =
                    static_cast<std::int16_t>(compensation);
            }
            constexpr unsigned scale_base = WithComp ? 1152u : 1024u;
            constexpr unsigned min_base = WithComp ? 1280u : 1152u;
            reinterpret_cast<std::uint16_t *>(unit + (scale_base/64)*columns)[local_column] =
                scales[linear];
            if constexpr (Asymmetric || Codebook == kNativeQuantisedIQ4XSSourceScaleCodebook)
            {
                reinterpret_cast<std::uint16_t *>(unit + (min_base/64)*columns)[local_column] =
                    mins[linear];
            }
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        template <std::uint8_t Codebook, bool Asymmetric, bool WithComp = true>
        __global__ void gpuToCpuNibbleUnitsCUDA(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                gpuToCpuNibbleUnitsCUDAUnit<Codebook, Asymmetric, WithComp>(
                    payload, scales, mins, layout, first_unit, cpu_chunk, local_unit);
                __syncthreads();
            }
        }

        /**
         * @brief Extract one signed decoded byte from eight packed DP4A groups.
         * @param groups NativeQuantised decoder output, four values per group.
         * @param value_index Logical value in the 32-element execution block.
         * @return Sign-extended quantized value.
         */
        __device__ __forceinline__ int decodedGroupValue(
            const std::int32_t (&groups)[8],
            int value_index, unsigned columns=64)
        {
            const std::uint32_t packed =
                static_cast<std::uint32_t>(groups[value_index / 4]);
            const std::uint8_t byte = static_cast<std::uint8_t>(
                packed >> (8 * (value_index % 4)));
            return static_cast<int>(static_cast<std::int8_t>(byte));
        }

        /**
         * @brief Losslessly expand a single-scale source into CPU unit bytes.
         * @tparam Codebook One of 6, 7, 11, 12, 15, 16, raw-INT8 19, or normalized
         *         asymmetric INT8+minimum 23.
         *
         * Each thread owns one logical output column.  The shared production
         * decoder reconstructs source integers; direct Q5/Q8 formats retain
         * those integers, single-scale IQ formats preserve their native grids
         * and scale/minimum without any floating-point conversion. Padded columns remain
         * deterministic zeros from `initializeCpuUnit`.
         */
        template <std::uint8_t Codebook, bool UnsignedCompFree = false>
        __device__ __forceinline__ void gpuToCpuDecodedUnitsCUDAUnit(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            const std::uint32_t *__restrict__ emins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t local_unit, bool active = true)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N=layout.N,blocks_per_row=layout.blocks_per_row;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned cpu_stride=(layout.cpu_block_stride/64)*columns;
            const int n_chunk =
                static_cast<int>(global_unit / blocks_per_row);
            const int kb = static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            std::uint8_t *unit =
                cpu_chunk + expertTierWireOffset(layout,first_unit,local_unit);

            if (active) initializeCpuUnit(unit, cpu_stride);
            __syncthreads();

            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (!active || n >= N)
                return;
            const std::size_t linear =
                static_cast<size_t>(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            constexpr int payload_bytes =
                cuda_native_quantised::CodebookTraits<Codebook>::payload_bytes;
            const std::uint8_t *source =
                payload + linear * static_cast<std::size_t>(payload_bytes);
            std::int32_t decoded_groups[8]{};
            cuda_native_quantised::decode_groups<Codebook>(
                source, decoded_groups);

            static_assert(Codebook == 6 || Codebook == 7 || Codebook == 11 ||
                          Codebook == 12 || Codebook == 15 || Codebook == 16 ||
                          Codebook == 19 || Codebook == kNativeQuantisedExpandedInt8MinCodebook ||
                          Codebook == kNativeQuantisedQ2_0Codebook);
            // These single-scale formats retain their exact integer domain.
            // Multi-scale sources use the native transposition kernel instead.
            for (int group = 0; group < 8; ++group)
            {
                const uint32_t word = static_cast<uint32_t>(decoded_groups[group]) ^
                    (UnsignedCompFree ? 0x80808080u : 0u);
                storeTierWord(unit+interleavedValueOffset(local_column,group*4,columns), word);
            }

            if constexpr (UnsignedCompFree)
            {
                reinterpret_cast<std::uint16_t *>(unit + (2048u/64)*columns)[local_column] =
                    scales[linear];
                if constexpr (
                    Codebook == 7 || Codebook == 11 || Codebook == 16 ||
                    Codebook == kNativeQuantisedExpandedInt8MinCodebook)
                {
                    reinterpret_cast<std::uint16_t *>(unit + (2176u/64)*columns)[local_column] =
                        mins[linear];
                }
            }
            else
            {
                // CPU VNNI kernels shift activations to unsigned and require the
                // exact signed-weight sum for every expanded block.
                int compensation = 0;
                for (int value = 0; value < 32; ++value)
                {
                    compensation += decodedGroupValue(decoded_groups, value);
                }
                reinterpret_cast<std::int16_t *>(unit + (2048u/64)*columns)[local_column] =
                    static_cast<std::int16_t>(compensation);
                reinterpret_cast<std::uint16_t *>(unit + (2176u/64)*columns)[local_column] =
                    scales[linear];
                if constexpr (
                    Codebook == 7 || Codebook == 11 || Codebook == 16 ||
                    Codebook == kNativeQuantisedExpandedInt8MinCodebook)
                {
                    reinterpret_cast<std::uint16_t *>(unit + (2304u/64)*columns)[local_column] =
                        mins[linear];
                }
            }
        }

        /** GPU-separated IQ3_S/IQ3_XXS/IQ2_XXS/IQ1_S (or normalized 19/23) to compact CPU 4-bit NibbleLUT / NibbleLUTSourceScale. */
        template <std::uint8_t GpuCodebook, std::uint8_t CpuCodebook>
        __device__ __forceinline__ void gpuToCpuRepackedNibbleUnitsCUDAUnit(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t local_unit, bool active = true)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N = layout.N, blocks_per_row = layout.blocks_per_row;
            const unsigned columns = expertTierWireColumns(layout, global_unit);
            const unsigned cpu_stride = (layout.cpu_block_stride / 64) * columns;
            const int n_chunk = static_cast<int>(global_unit / blocks_per_row);
            const int kb = static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            std::uint8_t *unit = cpu_chunk + expertTierWireOffset(layout, first_unit, local_unit);
            if (active) initializeCpuUnit(unit, cpu_stride);
            __syncthreads();
            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (!active || n >= N) return;
            const std::size_t linear =
                static_cast<size_t>(kb + layout.gpu_first_column / 32) * layout.gpu_N + n + layout.gpu_first_row;
            constexpr int payload_bytes = cuda_native_quantised::CodebookTraits<GpuCodebook>::payload_bytes;
            const std::uint8_t *source = payload + linear * static_cast<std::size_t>(payload_bytes);
            std::int32_t decoded_groups[8]{};
            cuda_native_quantised::decode_groups<GpuCodebook>(source, decoded_groups);
            int compensation = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                const std::int8_t v0 = static_cast<std::int8_t>(decodedGroupValue(decoded_groups, i));
                const std::int8_t v1 = static_cast<std::int8_t>(decodedGroupValue(decoded_groups, i + 16));
                compensation += static_cast<int>(v0) + static_cast<int>(v1);
                const std::uint8_t packed = static_cast<std::uint8_t>(
                    encodeRepackedNibbleCUDA<CpuCodebook>(v0) |
                    (encodeRepackedNibbleCUDA<CpuCodebook>(v1) << 4));
                unit[interleavedValueOffset(local_column, i, columns)] = packed;
            }
            reinterpret_cast<std::int16_t *>(unit + (1024u / 64) * columns)[local_column] =
                static_cast<std::int16_t>(compensation);
            reinterpret_cast<std::uint16_t *>(unit + (1152u / 64) * columns)[local_column] = scales[linear];
            if constexpr (CpuCodebook == 11 || CpuCodebook == 16)
                reinterpret_cast<std::uint16_t *>(unit + (1280u / 64) * columns)[local_column] = mins[linear];
        }

        template <std::uint8_t GpuCodebook, std::uint8_t CpuCodebook>
        __global__ void gpuToCpuRepackedNibbleUnitsCUDA(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                gpuToCpuRepackedNibbleUnitsCUDAUnit<GpuCodebook, CpuCodebook>(
                    payload, scales, mins, layout, first_unit, cpu_chunk, local_unit);
                __syncthreads();
            }
        }

        /** CPU compact 4-bit NibbleLUT/NibbleLUTSourceScale (IQ3_S/IQ3_XXS/IQ2_XXS/IQ1_S) to separated GPU projection. */
        template <std::uint8_t CpuCodebook>
        __device__ __forceinline__ void cpuToGpuRepackedNibbleUnitsCUDAUnit(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t local_unit)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N = layout.N, blocks_per_row = layout.blocks_per_row;
            const unsigned columns = expertTierWireColumns(layout, global_unit);
            const int n_chunk = static_cast<int>(global_unit / blocks_per_row);
            const int kb = static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (n >= N) return;
            const std::uint8_t *unit = cpu_chunk + expertTierWireOffset(layout, first_unit, local_unit);
            const std::size_t linear =
                static_cast<size_t>(kb + layout.gpu_first_column / 32) * layout.gpu_N + n + layout.gpu_first_row;
            std::int8_t decoded[32];
#pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                const std::uint8_t packed = unit[interleavedValueOffset(local_column, i, columns)];
                decoded[i] = decodeRepackedNibbleCUDA<CpuCodebook>(packed & 0x0fu);
                decoded[i + 16] = decodeRepackedNibbleCUDA<CpuCodebook>(packed >> 4);
            }
            if constexpr (CpuCodebook == 11)
            {
                const uint16_t secondary = reinterpret_cast<const uint16_t *>(unit + (1280u / 64) * columns)[local_column];
                if (!native_quantised_iq3s_scale::valid(secondary)) { __trap(); return; }
                uint32_t low_words[2]{}, sign_word = 0;
                uint8_t high = 0;
                for (int group = 0; group < 8; ++group)
                {
                    const auto encoded = native_quantised_iq3s_scale::encodeGridQuartet(
                        decoded + group * 4, cuda_native_quantised::d_iq3s_grid);
                    if (!encoded.valid()) { __trap(); return; }
                    low_words[group / 4] |= uint32_t{static_cast<uint8_t>(encoded.index)} << (8 * (group % 4));
                    high |= static_cast<uint8_t>((encoded.index >> 8) << group);
                    sign_word |= uint32_t{encoded.signs} << (4 * group);
                }
                std::uint8_t *destination = payload + linear * 13u;
                for (int i = 0; i < 8; ++i) destination[i] = static_cast<uint8_t>(low_words[i / 4] >> (8 * (i % 4)));
                destination[8] = high;
                for (int i = 0; i < 4; ++i) destination[9 + i] = static_cast<uint8_t>(sign_word >> (8 * i));
                scales[linear] = reinterpret_cast<const uint16_t *>(unit + (1152u / 64) * columns)[local_column];
                mins[linear] = secondary;
                return;
            }
            if constexpr (CpuCodebook == kNativeQuantisedQ2_0Codebook)
            {
                std::uint8_t *destination = payload + linear * 8u;
#pragma unroll
                for (int g = 0; g < 8; ++g)
                {
                    std::uint8_t packed = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        const int q = static_cast<int>(decoded[4 * g + k]) + 1;
                        packed |= static_cast<std::uint8_t>((q & 0x3) << (2 * k));
                    }
                    destination[g] = packed;
                }
                scales[linear] = reinterpret_cast<const uint16_t *>(unit + (1152u / 64) * columns)[local_column];
                return;
            }
            std::uint8_t *destination = payload + linear * 32u;
#pragma unroll
            for (int i = 0; i < 32; ++i) destination[i] = static_cast<std::uint8_t>(decoded[i]);
            scales[linear] = reinterpret_cast<const uint16_t *>(unit + (1152u / 64) * columns)[local_column];
            if constexpr (CpuCodebook == 16)
                mins[linear] = reinterpret_cast<const uint16_t *>(unit + (1280u / 64) * columns)[local_column];
        }

        template <std::uint8_t CpuCodebook>
        __global__ void cpuToGpuRepackedNibbleUnitsCUDA(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                cpuToGpuRepackedNibbleUnitsCUDAUnit<CpuCodebook>(
                    cpu_chunk, layout, first_unit, payload, scales, mins, local_unit);
            }
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        template <std::uint8_t Codebook, bool UnsignedCompFree = false>
        __global__ void gpuToCpuDecodedUnitsCUDA(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            const std::uint32_t *__restrict__ emins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                gpuToCpuDecodedUnitsCUDAUnit<Codebook, UnsignedCompFree>(
                    payload, scales, mins, emins, layout, first_unit, cpu_chunk, local_unit);
                __syncthreads();
            }
        }

        /** GPU-separated native Q6_K projection to CPU dual-scale unit bytes. */
        __device__ __forceinline__ void gpuToCpuQ6UnitsCUDAUnit(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ secondary_scales,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t local_unit, bool active = true)
        {
            const unsigned global_unit=first_unit+local_unit;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned column=static_cast<unsigned>(threadIdx.x % 64);
            auto *unit=cpu_chunk+expertTierWireOffset(layout,first_unit,local_unit);
            if(active) initializeCpuUnit(unit,(layout.cpu_block_stride/64)*columns);
            __syncthreads();
            if(!active || column>=columns)return;
            const unsigned n=(global_unit/layout.blocks_per_row)*64+column;
            const unsigned kb=global_unit%layout.blocks_per_row;
            const size_t linear=size_t(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            for(unsigned value=0;value<16;++value) {
                const size_t encoded=(value/4)*(columns*4)+column*4+value%4;
                unit[encoded]=payload[linear*24+value];
            }
            if(columns==64) {
                // Preserve the existing complete-unit bit-plane representation.
                // One lane owns each full plane pair; there is no shared-word RMW.
                if(column<32) {
                    const unsigned group=column/4,zmm=column%4;
                    uint64_t low=0,high=0;
                    for(unsigned lane=0;lane<16;++lane) {
                        const unsigned source_n=(global_unit/layout.blocks_per_row)*64+zmm*16+lane+layout.gpu_first_row;
                        const size_t source_index=size_t(kb+layout.gpu_first_column/32)*layout.gpu_N+source_n;
                        const unsigned original=payload[source_index*24+16+group];
                        for(unsigned index=0;index<4;++index) {
                            low|=uint64_t((original>>(2*index))&1)<<(lane*4+index);
                            high|=uint64_t((original>>(2*index+1))&1)<<(lane*4+index);
                        }
                    }
                    auto* planes=reinterpret_cast<uint64_t*>(unit+1024+group*64+zmm*16);
                    planes[0]=low;planes[1]=high;
                }
            } else for(unsigned group=0;group<8;++group) {
                unsigned converted=0;const unsigned original=payload[linear*24+16+group];
                for(unsigned index=0;index<4;++index) {
                    converted|=((original>>(2*index))&1)<<index;
                    converted|=((original>>(2*index+1))&1)<<(4+index);
                }
                unit[16*columns+group*columns+column]=static_cast<uint8_t>(converted);
            }
            reinterpret_cast<uint16_t*>(unit+24*columns)[column]=scales[linear];
            reinterpret_cast<uint16_t*>(unit+26*columns)[column]=secondary_scales[linear];
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        __global__ void gpuToCpuQ6UnitsCUDA(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ secondary_scales,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                gpuToCpuQ6UnitsCUDAUnit(
                    payload, scales, secondary_scales, layout, first_unit, cpu_chunk, local_unit);
                __syncthreads();
            }
        }

        /** GPU-separated native Q5_0/Q5_1/Q5_K projection to CPU CompactFiveBit unit bytes. */
        __device__ __forceinline__ void gpuToCpuFiveBitUnitsCUDAUnit(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t local_unit, bool active = true)
        {
            const unsigned global_unit = first_unit + local_unit;
            const unsigned columns = expertTierWireColumns(layout, global_unit);
            const unsigned column = static_cast<unsigned>(threadIdx.x % 64);
            auto *unit = cpu_chunk + expertTierWireOffset(layout, first_unit, local_unit);
            if (active) initializeCpuUnit(unit, (layout.cpu_block_stride / 64) * columns);
            __syncthreads();
            if (!active || column >= columns) return;
            const unsigned n = (global_unit / layout.blocks_per_row) * 64 + column;
            const unsigned kb = global_unit % layout.blocks_per_row;
            const size_t linear = size_t(kb + layout.gpu_first_column / 32) * layout.gpu_N + n + layout.gpu_first_row;
            for (unsigned value = 0; value < 16; ++value)
            {
                const size_t encoded = (value / 4) * (columns * 4) + column * 4 + value % 4;
                unit[encoded] = payload[linear * 20 + value];
            }
            if (columns == 64)
            {
                if (column < 32)
                {
                    const unsigned group = column / 4, zmm = column % 4;
                    uint64_t mask = 0;
                    for (unsigned lane = 0; lane < 16; ++lane)
                    {
                        const unsigned source_n = (global_unit / layout.blocks_per_row) * 64 + zmm * 16 + lane + layout.gpu_first_row;
                        const size_t source_index = size_t(kb + layout.gpu_first_column / 32) * layout.gpu_N + source_n;
                        const unsigned qh_byte = payload[source_index * 20 + 16 + group / 2];
                        const unsigned nib = (qh_byte >> ((group % 2) * 4)) & 0xFu;
                        mask |= uint64_t(nib) << (lane * 4);
                    }
                    *reinterpret_cast<uint64_t *>(unit + 1024 + group * 32 + zmm * 8) = mask;
                }
            }
            else
            {
                for (unsigned b = 0; b < 4; ++b)
                    unit[16 * columns + b * columns + column] = payload[linear * 20 + 16 + b];
            }
            reinterpret_cast<uint16_t *>(unit + 20 * columns)[column] = scales[linear];
            if (layout.cpu_is_asymmetric != 0)
                reinterpret_cast<uint16_t *>(unit + 22 * columns)[column] = mins[linear];
        }

        __global__ void gpuToCpuFiveBitUnitsCUDA(
            const std::uint8_t *__restrict__ payload,
            const std::uint16_t *__restrict__ scales,
            const std::uint16_t *__restrict__ mins,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ cpu_chunk,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                gpuToCpuFiveBitUnitsCUDAUnit(payload, scales, mins, layout, first_unit, cpu_chunk, local_unit);
                __syncthreads();
            }
        }

        /** CPU CompactFiveBit units to separated GPU Q5_0/Q5_1/Q5_K projection. */
        __device__ __forceinline__ void cpuToGpuFiveBitUnitsCUDAUnit(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t local_unit)
        {
            const unsigned global_unit = first_unit + local_unit;
            const unsigned columns = expertTierWireColumns(layout, global_unit);
            const unsigned column = static_cast<unsigned>(threadIdx.x % 64);
            const auto *unit = cpu_chunk + expertTierWireOffset(layout, first_unit, local_unit);
            if (column >= columns) return;
            const unsigned n = (global_unit / layout.blocks_per_row) * 64 + column;
            const unsigned kb = global_unit % layout.blocks_per_row;
            const size_t linear = size_t(kb + layout.gpu_first_column / 32) * layout.gpu_N + n + layout.gpu_first_row;
            for (unsigned value = 0; value < 16; ++value)
            {
                const size_t encoded = (value / 4) * (columns * 4) + column * 4 + value % 4;
                payload[linear * 20 + value] = unit[encoded];
            }
            if (columns == 64)
            {
                const unsigned zmm = column / 16, bit = (column % 16) * 4;
                for (unsigned b = 0; b < 4; ++b)
                {
                    const uint64_t lo = *reinterpret_cast<const uint64_t *>(unit + 1024 + (2 * b) * 32 + zmm * 8);
                    const uint64_t hi = *reinterpret_cast<const uint64_t *>(unit + 1024 + (2 * b + 1) * 32 + zmm * 8);
                    payload[linear * 20 + 16 + b] = static_cast<uint8_t>(((lo >> bit) & 0xFu) | (((hi >> bit) & 0xFu) << 4));
                }
            }
            else
            {
                for (unsigned b = 0; b < 4; ++b)
                    payload[linear * 20 + 16 + b] = unit[16 * columns + b * columns + column];
            }
            scales[linear] = reinterpret_cast<const uint16_t *>(unit + 20 * columns)[column];
            if (layout.cpu_is_asymmetric != 0)
                mins[linear] = reinterpret_cast<const uint16_t *>(unit + 22 * columns)[column];
        }

        __global__ void cpuToGpuFiveBitUnitsCUDA(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                cpuToGpuFiveBitUnitsCUDAUnit(cpu_chunk, layout, first_unit, payload, scales, mins, local_unit);
            }
        }

        /** CPU nibble units to separated GPU projection. */
        template <bool Asymmetric, bool WithComp = true>
        __device__ __forceinline__ void cpuToGpuNibbleUnitsCUDAUnit(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t local_unit)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N=layout.N,blocks_per_row=layout.blocks_per_row;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned cpu_stride=(layout.cpu_block_stride/64)*columns;
            const int n_chunk =
                static_cast<int>(global_unit / blocks_per_row);
            const int kb =
                static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (n >= N)
                return;

            const std::uint8_t *unit =
                cpu_chunk + expertTierWireOffset(layout,first_unit,local_unit);
            const std::size_t linear =
                static_cast<size_t>(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            std::uint8_t *destination = payload + linear * 16u;
            gatherCpuPayloadVectors<16>(unit, local_column, destination, columns);
            constexpr unsigned scale_base = WithComp ? 1152u : 1024u;
            constexpr unsigned min_base = WithComp ? 1280u : 1152u;
            scales[linear] =
                reinterpret_cast<const std::uint16_t *>(unit + (scale_base/64)*columns)[local_column];
            if constexpr (Asymmetric)
            {
                mins[linear] = reinterpret_cast<const std::uint16_t *>(
                    unit + (min_base/64)*columns)[local_column];
            }
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        template <bool Asymmetric, bool WithComp = true>
        __global__ void cpuToGpuNibbleUnitsCUDA(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                cpuToGpuNibbleUnitsCUDAUnit<Asymmetric, WithComp>(
                    cpu_chunk, layout, first_unit, payload, scales, mins, local_unit);
            }
        }

        /** CPU expanded INT8 units to separated GPU projection. */
        template <bool Asymmetric, uint8_t SourceCodebook = 19, bool UnsignedCompFree = false>
        __device__ __forceinline__ void cpuToGpuExpandedUnitsCUDAUnit(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t local_unit)
        {
            const std::uint32_t global_unit = first_unit + local_unit;
            const int N=layout.N,blocks_per_row=layout.blocks_per_row;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned cpu_stride=(layout.cpu_block_stride/64)*columns;
            const int n_chunk =
                static_cast<int>(global_unit / blocks_per_row);
            const int kb =
                static_cast<int>(global_unit % blocks_per_row);
            const int local_column = static_cast<int>(threadIdx.x % kColumnsPerUnit);
            const int n = n_chunk * kColumnsPerUnit + local_column;
            if (n >= N)
                return;

            const std::uint8_t *unit =
                cpu_chunk + expertTierWireOffset(layout,first_unit,local_unit);
            const std::size_t linear =
                static_cast<size_t>(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            static_assert(SourceCodebook == 19 || SourceCodebook == 11);
            std::uint8_t *destination = payload + linear * (SourceCodebook == 11 ? 13u : 32u);
            if constexpr (SourceCodebook == 11)
            {
                // Exact cold movement inverse; no re-quantization/normalized19.
                const uint16_t secondary=reinterpret_cast<const uint16_t*>(unit+(2304u/64)*columns)[local_column];
                if (!native_quantised_iq3s_scale::valid(secondary)) { __trap(); return; }
                uint32_t low_words[2]{},sign_word=0;uint8_t high=0;
                for (int group = 0; group < 8; ++group)
                {
                    int8_t values[4];
                    for (int lane = 0; lane < 4; ++lane)
                        values[lane] = static_cast<int8_t>(unit[interleavedValueOffset(local_column,group*4+lane,columns)]);
                    const auto encoded = native_quantised_iq3s_scale::encodeGridQuartet(values,cuda_native_quantised::d_iq3s_grid);
                    if (!encoded.valid()) { __trap(); return; }
                    low_words[group/4] |= uint32_t{static_cast<uint8_t>(encoded.index)} << (8*(group%4));
                    high |= static_cast<uint8_t>((encoded.index >> 8) << group);
                    sign_word |= uint32_t{encoded.signs} << (4*group);
                }
                // No byte of this block is published before all membership and
                // coefficient checks succeed. Packed registers avoid a13B local mirror.
                for(int i=0;i<8;++i) destination[i]=static_cast<uint8_t>(low_words[i/4]>>(8*(i%4)));
                destination[8]=high;
                for(int i=0;i<4;++i) destination[9+i]=static_cast<uint8_t>(sign_word>>(8*i));
                scales[linear]=reinterpret_cast<const uint16_t*>(unit+(2176u/64)*columns)[local_column];
                mins[linear]=secondary;
                return;
            }
            else if constexpr (UnsignedCompFree)
            {
                for (int value = 0; value < 32; ++value)
                    destination[value] = static_cast<uint8_t>(
                        unit[interleavedValueOffset(local_column, value, columns)] ^ 0x80u);
            }
            else gatherCpuPayloadVectors<32>(unit, local_column, destination, columns);
            constexpr unsigned scale_unit_offset = UnsignedCompFree ? 2048u : 2176u;
            constexpr unsigned min_unit_offset = UnsignedCompFree ? 2176u : 2304u;
            scales[linear] =
                reinterpret_cast<const std::uint16_t *>(unit + (scale_unit_offset/64)*columns)[local_column];
            if constexpr (Asymmetric)
            {
                const uint16_t secondary = reinterpret_cast<const std::uint16_t *>(unit+(min_unit_offset/64)*columns)[local_column];
                mins[linear] = secondary;
            }
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        template <bool Asymmetric, uint8_t SourceCodebook = 19, bool UnsignedCompFree = false>
        __global__ void cpuToGpuExpandedUnitsCUDA(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ mins,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                cpuToGpuExpandedUnitsCUDAUnit<Asymmetric, SourceCodebook, UnsignedCompFree>(
                    cpu_chunk, layout, first_unit, payload, scales, mins, local_unit);
            }
        }

        /** CPU native Q6_K units to separated GPU projection. */
        __device__ __forceinline__ void cpuToGpuQ6UnitsCUDAUnit(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ secondary_scales,
            std::uint32_t local_unit)
        {
            const unsigned global_unit=first_unit+local_unit;
            const unsigned columns=expertTierWireColumns(layout,global_unit);
            const unsigned column=static_cast<unsigned>(threadIdx.x % 64);
            auto *unit=cpu_chunk+expertTierWireOffset(layout,first_unit,local_unit);
            if(column>=columns)return;
            const unsigned n=(global_unit/layout.blocks_per_row)*64+column;
            const unsigned kb=global_unit%layout.blocks_per_row;
            const size_t linear=size_t(kb+layout.gpu_first_column/32)*layout.gpu_N+n+layout.gpu_first_row;
            for(unsigned value=0;value<16;++value) {
                const size_t encoded=(value/4)*(columns*4)+column*4+value%4;
                payload[linear*24+value]=unit[encoded];
            }
            for(unsigned group=0;group<8;++group) {
                unsigned original;
                if(columns==64) {
                    const auto* planes=reinterpret_cast<const uint64_t*>(unit+1024+group*64+(column/16)*16);
                    const auto bit=(column%16)*4;
                    original=static_cast<unsigned>(((planes[0]>>bit)&15)|(((planes[1]>>bit)&15)<<4));
                } else original=unit[16*columns+group*columns+column];
                unsigned converted=0;
                for(unsigned index=0;index<4;++index) {
                    converted|=((original>>index)&1)<<(2*index);
                    converted|=((original>>(4+index))&1)<<(2*index+1);
                }
                payload[linear*24+16+group]=static_cast<uint8_t>(converted);
            }
            scales[linear]=reinterpret_cast<const uint16_t*>(unit+24*columns)[column];
            secondary_scales[linear]=reinterpret_cast<const uint16_t*>(unit+26*columns)[column];
        }

        /** Native entry loops grid-stride across units within a bounded SM budget. */
        __global__ void cpuToGpuQ6UnitsCUDA(
            const std::uint8_t *__restrict__ cpu_chunk,
            ExpertTierWeightDeviceLayout layout,
            std::uint32_t first_unit,
            std::uint8_t *__restrict__ payload,
            std::uint16_t *__restrict__ scales,
            std::uint16_t *__restrict__ secondary_scales,
            std::uint32_t unit_count)
        {
            for (std::uint32_t local_unit = blockIdx.x; local_unit < unit_count; local_unit += gridDim.x)
            {
                cpuToGpuQ6UnitsCUDAUnit(
                    cpu_chunk, layout, first_unit, payload, scales, secondary_scales, local_unit);
            }
        }

        /**
         * @brief One operation implementation under the shared GPU claim lifecycle.
         *
         * The descriptor is immutable until the service receipt releases it.
         * A quantum contains whole CPU units; the existing staging allocation
         * absorbs scattered unit accesses while only coalesced copies cross the
         * mapped-host link. No launch, allocation or host wait occurs here.
         */
        struct CUDAQueuedTransferPayload
        {
            /**
             * @brief Access parameters after the common worker checked every complement.
             * @param command Immutable snapshot held by the device claim.
             * @return Typed scalar snapshot; no host pointer is followed.
             */
            __device__ static __forceinline__ MappedTransferPackedWork work(
                const MappedTransferProgressCommand &command)
            {
                // Copy the object representation instead of aliasing an integer
                // array as a different C++ object. Fixed-size inlining keeps the
                // used fields in registers; no allocation or runtime copy API.
                MappedTransferPackedWork result;
                memcpy(&result, command.work, sizeof(result));
                return result;
            }

            /**
             * @brief Reject malformed dispatch geometry before division or dereference.
             * @param command Complement-validated snapshot of one generation.
             * @return Whether the operation has a complete supported device dispatch.
             */
            __device__ static __forceinline__ bool valid(
                const MappedTransferProgressCommand &command)
            {
                const auto &description = work(command);
                if (description.kind == MappedTransferWorkKind::Bytes) return true;
                const bool to_cpu = description.kind == MappedTransferWorkKind::PackedGpuToCpu;
                if (!to_cpu && description.kind != MappedTransferWorkKind::PackedCpuToGpu)
                    return false;
                const auto &layout = description.layout;
                // Full format/footprint validation belongs to the canonical
                // host layout. These device checks protect the dynamic loop;
                // exact word complements cover its immutable format metadata.
                if (!description.device_staging || !description.scales ||
                    (layout.gpu_is_asymmetric && !description.mins) ||
                    (layout.gpu_has_emins && !description.emins) ||
                    layout.N <= 0 || layout.K <= 0 || layout.K % 32 != 0 ||
                    layout.blocks_per_row != layout.K / 32 ||
                    !layout.cpu_block_stride || description.first_unit>=layout.unit_count ||
                    (to_cpu ? layout.direction != ExpertTierWeightConversionDirection::GpuToCpu
                            : layout.direction != ExpertTierWeightConversionDirection::CpuToGpu))
                    return false;
                const auto first_bytes=expertTierWirePrefix(layout,description.first_unit);
                const auto complete_bytes=expertTierWirePrefix(layout,layout.unit_count);
                if(command.bytes>complete_bytes-first_bytes)return false;
                const auto final_unit=expertTierWireUnitAt(layout,first_bytes+command.bytes);
                if(expertTierWirePrefix(layout,final_unit)!=first_bytes+command.bytes)return false;
                const auto units=final_unit-description.first_unit;
                if (!units || description.first_unit >= layout.unit_count ||
                    units > layout.unit_count - description.first_unit ||
                    units > layout.maximum_units_per_chunk)
                    return false;
                // This is dispatch totality, not a second footprint authority.
                // Never acknowledge bytes for a codebook with no device branch.
                using Encoding = cpu::native_quantised::CPUNativeQuantisedEncoding;
                switch (layout.cpu_encoding)
                {
                case Encoding::UnsignedNibble:
                    return layout.gpu_codebook_id == 0 || layout.gpu_codebook_id == 5;
                case Encoding::NibbleLUT:
                    if (layout.cpu_codebook_id == 12 || layout.cpu_codebook_id == 15)
                        return layout.gpu_codebook_id == 19 ||
                               (to_cpu && layout.gpu_codebook_id == layout.cpu_codebook_id);
                    if (layout.cpu_codebook_id == 16)
                        return layout.gpu_codebook_id == kNativeQuantisedExpandedInt8MinCodebook ||
                               (to_cpu && layout.gpu_codebook_id == 16);
                    if (layout.cpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                        return layout.gpu_codebook_id == kNativeQuantisedQ2_0Codebook ||
                               (to_cpu && layout.gpu_codebook_id == 19);
                    return layout.gpu_codebook_id == 0 || layout.gpu_codebook_id == 4 ||
                        layout.gpu_codebook_id == 5;
                case Encoding::NibbleLUTSourceScale:
                    return layout.gpu_codebook_id == kNativeQuantisedIQ4XSSourceScaleCodebook ||
                           layout.gpu_codebook_id == 11;
                case Encoding::Q6KNativeDualScale:
                    return layout.gpu_codebook_id == 8;
                case Encoding::CompactFiveBit:
                    return layout.gpu_codebook_id == 6 || layout.gpu_codebook_id == 7;
                case Encoding::UnsignedInt8:
                    return layout.gpu_codebook_id == 19;
                case Encoding::CompactMultiScale:
                    return layout.gpu_codebook_id == 9 || layout.gpu_codebook_id == 10 ||
                        layout.gpu_codebook_id == 13 || layout.gpu_codebook_id == 14 ||
                        layout.gpu_codebook_id == 17;
                case Encoding::ExpandedInt8:
                    if (!to_cpu)
                        return layout.gpu_codebook_id == 19 ||
                            layout.gpu_codebook_id == kNativeQuantisedExpandedInt8MinCodebook;
                    switch (layout.gpu_codebook_id)
                    {
                    case 6: case 7: case 11: case 12: case 15: case 16: case 19:
                    case kNativeQuantisedExpandedInt8MinCodebook:
                    case kNativeQuantisedQ2_0Codebook:
                        return true;
                    default:
                        return false;
                    }
                }
                return false;
            }

            /**
             * @brief Cooperatively copy a bounded range, including unaligned tails.
             * @param destination Unique writable extent owned by this command.
             * @param source Immutable readable extent owned by this command.
             * @param bytes Exact extent; all CTA lanes must pass the same value.
             */
            __device__ static __forceinline__ void copy(
                unsigned char *destination, const unsigned char *source, std::uint64_t bytes)
            {
                if (((reinterpret_cast<std::uintptr_t>(destination) |
                      reinterpret_cast<std::uintptr_t>(source)) & 15u) == 0u)
                {
                    const auto vectors = bytes / sizeof(uint4);
                    for (auto index = static_cast<std::uint64_t>(threadIdx.x);
                         index < vectors; index += blockDim.x)
                        reinterpret_cast<uint4 *>(destination)[index] =
                            reinterpret_cast<const uint4 *>(source)[index];
                    for (auto index = vectors * sizeof(uint4) + threadIdx.x;
                         index < bytes; index += blockDim.x)
                        destination[index] = source[index];
                }
                else
                    for (auto index = static_cast<std::uint64_t>(threadIdx.x);
                         index < bytes; index += blockDim.x)
                        destination[index] = source[index];
            }

            /**
             * @brief Convert one complete unit using the native launch arithmetic.
             * @param command Validated source, destination and staging geometry.
             * @param unit Chunk-local unit index; the descriptor owns its global origin.
             * @param active Whether this 64-lane group owns a complete unit in the batch.
             */
            __device__ static __forceinline__ void convertUnit(
                const MappedTransferProgressCommand &command, std::uint32_t unit, bool active)
            {
                const auto &description = work(command);
                const auto &layout = description.layout;
                auto *chunk = reinterpret_cast<std::uint8_t *>(description.device_staging);
                const bool to_cpu = description.kind == MappedTransferWorkKind::PackedGpuToCpu;
                const auto gpu_address = to_cpu ? command.source_address : command.destination_address;
                ExpertTierGpuConstProjectionView source{};
                source.payload = reinterpret_cast<const std::uint8_t *>(gpu_address);
                source.scales = reinterpret_cast<const std::uint16_t *>(description.scales);
                source.mins = reinterpret_cast<const std::uint16_t *>(description.mins);
                source.emins = reinterpret_cast<const std::uint32_t *>(description.emins);
                ExpertTierGpuMutableProjectionView destination{};
                destination.payload = reinterpret_cast<std::uint8_t *>(gpu_address);
                destination.scales = reinterpret_cast<std::uint16_t *>(description.scales);
                destination.mins = reinterpret_cast<std::uint16_t *>(description.mins);
                destination.emins = reinterpret_cast<std::uint32_t *>(description.emins);
                using Encoding = cpu::native_quantised::CPUNativeQuantisedEncoding;
                if (layout.cpu_encoding == Encoding::CompactMultiScale)
                {
                    if (to_cpu)
                        compactMultiScaleUnitsCUDAUnit<true>(source, {}, nullptr, chunk,
                            layout, description.first_unit, unit, active);
                    else
                        compactMultiScaleUnitsCUDAUnit<false>({}, destination, chunk, nullptr,
                            layout, description.first_unit, unit, active);
                    return;
                }
                if (to_cpu)
                {
#define LLAMINAR_TRANSFER_DEMOTE_UNIT(FUNCTION, ...) \
    FUNCTION<__VA_ARGS__>(source.payload, source.scales, source.mins, layout, description.first_unit, chunk, unit, active)
                    if (layout.cpu_encoding == Encoding::UnsignedNibble)
                    {
                        if (layout.gpu_codebook_id == 0)
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit, 0, false, false);
                        else
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit, 5, true, false);
                    }
                    else if (layout.cpu_encoding == Encoding::NibbleLUT)
                    {
                        if (layout.cpu_codebook_id == 12)
                        {
                            if (layout.gpu_codebook_id == 12)
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 12, 12);
                            else
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 19, 12);
                        }
                        else if (layout.cpu_codebook_id == 15)
                        {
                            if (layout.gpu_codebook_id == 15)
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 15, 15);
                            else
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 19, 15);
                        }
                        else if (layout.cpu_codebook_id == 16)
                        {
                            if (layout.gpu_codebook_id == 16)
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 16, 16);
                            else
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, kNativeQuantisedExpandedInt8MinCodebook, 16);
                        }
                        else if (layout.cpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                        {
                            if (layout.gpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook);
                            else
                                LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 19, kNativeQuantisedQ2_0Codebook);
                        }
                        else if (layout.gpu_codebook_id == 0)
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit, 0, false);
                        else if (layout.gpu_codebook_id == 4)
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit, 4, false);
                        else
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit, 5, true);
                    }
                    else if (layout.cpu_encoding == Encoding::NibbleLUTSourceScale)
                    {
                        if (layout.gpu_codebook_id == 11)
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuRepackedNibbleUnitsCUDAUnit, 11, 11);
                        else
                            LLAMINAR_TRANSFER_DEMOTE_UNIT(gpuToCpuNibbleUnitsCUDAUnit,
                                kNativeQuantisedIQ4XSSourceScaleCodebook, false);
                    }
                    else if (layout.cpu_encoding == Encoding::UnsignedInt8)
                    {
                        gpuToCpuDecodedUnitsCUDAUnit<19, true>(source.payload, source.scales,
                            source.mins, source.emins, layout, description.first_unit, chunk, unit, active);
                    }
                    else if (layout.cpu_encoding == Encoding::ExpandedInt8)
                    {
#define LLAMINAR_TRANSFER_DECODED_UNIT(CODEBOOK) \
    case CODEBOOK: gpuToCpuDecodedUnitsCUDAUnit<CODEBOOK>(source.payload, source.scales, \
        source.mins, source.emins, layout, description.first_unit, chunk, unit, active); break
                        switch (layout.gpu_codebook_id)
                        {
                        LLAMINAR_TRANSFER_DECODED_UNIT(6);
                        LLAMINAR_TRANSFER_DECODED_UNIT(7);
                        LLAMINAR_TRANSFER_DECODED_UNIT(11);
                        LLAMINAR_TRANSFER_DECODED_UNIT(12);
                        LLAMINAR_TRANSFER_DECODED_UNIT(15);
                        LLAMINAR_TRANSFER_DECODED_UNIT(16);
                        LLAMINAR_TRANSFER_DECODED_UNIT(19);
                        LLAMINAR_TRANSFER_DECODED_UNIT(kNativeQuantisedExpandedInt8MinCodebook);
                        LLAMINAR_TRANSFER_DECODED_UNIT(kNativeQuantisedQ2_0Codebook);
                        }
#undef LLAMINAR_TRANSFER_DECODED_UNIT
                    }
                    else if (layout.cpu_encoding == Encoding::CompactFiveBit)
                        gpuToCpuFiveBitUnitsCUDAUnit(source.payload, source.scales, source.mins,
                            layout, description.first_unit, chunk, unit, active);
                    else
                        gpuToCpuQ6UnitsCUDAUnit(source.payload, source.scales, source.mins,
                            layout, description.first_unit, chunk, unit, active);
#undef LLAMINAR_TRANSFER_DEMOTE_UNIT
                    return;
                }
                // Promotion has no internal CTA barrier. Demotion above must
                // let unused tail groups join its initialization barrier first.
                if (!active) return;
#define LLAMINAR_TRANSFER_PROMOTE_UNIT(FUNCTION, ASYMMETRIC) \
    FUNCTION<ASYMMETRIC>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit)
                if (layout.cpu_encoding == Encoding::UnsignedNibble)
                {
                    if (layout.cpu_is_asymmetric)
                        cpuToGpuNibbleUnitsCUDAUnit<true, false>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else
                        cpuToGpuNibbleUnitsCUDAUnit<false, false>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                }
                else if (layout.cpu_encoding == Encoding::NibbleLUT)
                {
                    if (layout.cpu_codebook_id == 12)
                        cpuToGpuRepackedNibbleUnitsCUDAUnit<12>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else if (layout.cpu_codebook_id == 15)
                        cpuToGpuRepackedNibbleUnitsCUDAUnit<15>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else if (layout.cpu_codebook_id == 16)
                        cpuToGpuRepackedNibbleUnitsCUDAUnit<16>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else if (layout.cpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                        cpuToGpuRepackedNibbleUnitsCUDAUnit<kNativeQuantisedQ2_0Codebook>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else if (layout.cpu_is_asymmetric)
                        LLAMINAR_TRANSFER_PROMOTE_UNIT(cpuToGpuNibbleUnitsCUDAUnit, true);
                    else
                        LLAMINAR_TRANSFER_PROMOTE_UNIT(cpuToGpuNibbleUnitsCUDAUnit, false);
                }
                else if (layout.cpu_encoding == Encoding::NibbleLUTSourceScale)
                {
                    if (layout.cpu_codebook_id == 11)
                        cpuToGpuRepackedNibbleUnitsCUDAUnit<11>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else
                        // The true parameter means copy the raw secondary word;
                        // no minimum arithmetic or half conversion occurs here.
                        LLAMINAR_TRANSFER_PROMOTE_UNIT(cpuToGpuNibbleUnitsCUDAUnit, true);
                }
                else if (layout.cpu_encoding == Encoding::UnsignedInt8)
                {
                    if (layout.cpu_is_asymmetric)
                        cpuToGpuExpandedUnitsCUDAUnit<true, 19, true>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                    else
                        cpuToGpuExpandedUnitsCUDAUnit<false, 19, true>(chunk, layout, description.first_unit, destination.payload, destination.scales, destination.mins, unit);
                }
                else if (layout.cpu_encoding == Encoding::ExpandedInt8)
                {
                    if (layout.cpu_is_asymmetric)
                        LLAMINAR_TRANSFER_PROMOTE_UNIT(cpuToGpuExpandedUnitsCUDAUnit, true);
                    else
                        LLAMINAR_TRANSFER_PROMOTE_UNIT(cpuToGpuExpandedUnitsCUDAUnit, false);
                }
                else if (layout.cpu_encoding == Encoding::CompactFiveBit)
                    cpuToGpuFiveBitUnitsCUDAUnit(chunk, layout, description.first_unit,
                        destination.payload, destination.scales, destination.mins, unit);
                else
                    cpuToGpuQ6UnitsCUDAUnit(chunk, layout, description.first_unit,
                        destination.payload, destination.scales, destination.mins, unit);
#undef LLAMINAR_TRANSFER_PROMOTE_UNIT
            }

            /**
             * @brief Advance one coalesced byte quantum or complete-unit batch.
             * @param command Immutable, validated snapshot held under the GPU claim.
             * @param position Already-published byte extent of this generation.
             * @param quantum Maximum ordinary batch size; one whole unit always fits.
             * @return Exact completed extent, which every CTA lane computes identically.
             */
            __device__ static __forceinline__ std::uint64_t advance(
                const MappedTransferProgressCommand &command, std::uint64_t position,
                std::uint64_t quantum)
            {
                const auto remaining = command.bytes - position;
                const auto &description = work(command);
                auto *destination = reinterpret_cast<unsigned char *>(command.destination_address);
                const auto *source = reinterpret_cast<const unsigned char *>(command.source_address);
                if (description.kind == MappedTransferWorkKind::Bytes)
                {
                    const auto count = remaining < quantum ? remaining : quantum;
                    copy(destination + position, source + position, count);
                    return count;
                }
                const auto& layout=description.layout;
                const auto chunk_origin=expertTierWirePrefix(layout,description.first_unit);
                const auto first=expertTierWireUnitAt(layout,chunk_origin+position);
                const auto final=expertTierWireUnitAt(layout,chunk_origin+command.bytes);
                const auto stride=(layout.cpu_block_stride/64)*expertTierWireColumns(layout,first);
                const auto batch_units=quantum/stride?quantum/stride:1u;
                const auto full_units=static_cast<unsigned>(layout.N/64)*layout.blocks_per_row;
                const auto phase_end=first<full_units && full_units<final?full_units:final;
                const auto available_units=phase_end-first;
                const auto units=available_units<batch_units?available_units:batch_units;
                const auto count=units*stride;
                auto *staging = reinterpret_cast<unsigned char *>(description.device_staging);
                if (description.kind == MappedTransferWorkKind::PackedCpuToGpu)
                    copy(staging + position, source + position, count);
                __syncthreads();
                const auto unit_groups = blockDim.x / kColumnsPerUnit;
                for (std::uint64_t batch = 0u; batch < units; batch += unit_groups)
                {
                    // Every group owns one whole unit and preserves the native
                    // arithmetic. All groups take the same number of barriers;
                    // absent tail groups use a valid address but perform no IO.
                    const auto offset = batch + threadIdx.x / kColumnsPerUnit;
                    const bool active = offset < units;
                    const auto unit = first-description.first_unit+(active ? offset : 0u);
                    convertUnit(command, static_cast<std::uint32_t>(unit), active);
                    __syncthreads();
                }
                if (description.kind == MappedTransferWorkKind::PackedGpuToCpu)
                    copy(destination + position, staging + position, count);
                return count;
            }
        };

        /** Validate one complete ordered chunk without touching the runtime. */
        bool validChunk(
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
    } // namespace

    bool prepareMappedTransferServiceCUDA() noexcept
    {
        cudaFuncAttributes attributes{};
        return cudaFuncGetAttributes(&attributes,
            mappedTransferServiceKernel<CUDAQueuedTransferPayload>) == cudaSuccess;
    }

    bool launchMappedTransferServiceCUDA(
        const MappedTransferProgressCommand *commands,
        MappedTransferProgressCompletion *completions,
        MappedTransferServiceCursor *cursors, std::size_t capacity,
        std::size_t maximum_bytes, const std::uint64_t *wake,
        MappedTransferServiceRun run, void *stream) noexcept
    {
        if (!stream || !commands || !completions || !cursors || !capacity ||
            !maximum_bytes ||
            (run != MappedTransferServiceRun::CapturedInterval &&
             run != MappedTransferServiceRun::FinitePass) ||
            (run == MappedTransferServiceRun::CapturedInterval && !wake) ||
            cudaPeekAtLastError() != cudaSuccess)
            return false;
        // Four independent 64-lane unit groups expose enough outstanding reads
        // for mapped-host upload without adding service CTAs/SMs. Native repack
        // launches still use one unit per CTA and the exact same arithmetic.
        const auto blocks = run == MappedTransferServiceRun::CapturedInterval
            ? 1u : static_cast<unsigned>(capacity < 4u ? capacity : 4u);
        mappedTransferServiceKernel<CUDAQueuedTransferPayload><<<blocks, 256u, 0u,
            reinterpret_cast<cudaStream_t>(stream)>>>(
                commands, completions, cursors, capacity, maximum_bytes, wake, run);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchGpuToCpuExpertTierChunkCUDA(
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
            !validChunk(
                layout, first_unit, unit_count,
                device_cpu_chunk_capacity, stream) ||
            cudaPeekAtLastError() != cudaSuccess)
        {
            return false;
        }

        const dim3 grid(unit_count < kMaxBackgroundTierRepackBlocks ? unit_count : kMaxBackgroundTierRepackBlocks);
        const dim3 block(kColumnsPerUnit);
        auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
        if (layout.cpu_encoding == cpu::native_quantised::CPUNativeQuantisedEncoding::CompactMultiScale)
        {
            compactMultiScaleUnitsCUDA<true><<<grid, block, 0, cuda_stream>>>(
                source, {}, nullptr, device_cpu_chunk, layout, first_unit, unit_count);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        if (layout.cpu_encoding ==
            cpu::native_quantised::CPUNativeQuantisedEncoding::UnsignedNibble)
        {
            if (layout.gpu_codebook_id == 0)
            {
                gpuToCpuNibbleUnitsCUDA<0, false, false><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
            else
            {
                gpuToCpuNibbleUnitsCUDA<5, true, false><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
            cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUT)
        {
            if (layout.cpu_codebook_id == 12)
            {
                if (layout.gpu_codebook_id == 12)
                    gpuToCpuRepackedNibbleUnitsCUDA<12, 12><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
                else
                    gpuToCpuRepackedNibbleUnitsCUDA<19, 12><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
            }
            else if (layout.cpu_codebook_id == 15)
            {
                if (layout.gpu_codebook_id == 15)
                    gpuToCpuRepackedNibbleUnitsCUDA<15, 15><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
                else
                    gpuToCpuRepackedNibbleUnitsCUDA<19, 15><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
            }
            else if (layout.cpu_codebook_id == 16)
            {
                if (layout.gpu_codebook_id == 16)
                    gpuToCpuRepackedNibbleUnitsCUDA<16, 16><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
                else
                    gpuToCpuRepackedNibbleUnitsCUDA<kNativeQuantisedExpandedInt8MinCodebook, 16><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
            }
            else if (layout.cpu_codebook_id == kNativeQuantisedQ2_0Codebook)
            {
                if (layout.gpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                    gpuToCpuRepackedNibbleUnitsCUDA<kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
                else
                    gpuToCpuRepackedNibbleUnitsCUDA<19, kNativeQuantisedQ2_0Codebook><<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit, device_cpu_chunk, unit_count);
            }
            else if (layout.gpu_codebook_id == 0)
            {
                gpuToCpuNibbleUnitsCUDA<0, false><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
            else if (layout.gpu_codebook_id == 4)
            {
                gpuToCpuNibbleUnitsCUDA<4, false><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
            else
            {
                gpuToCpuNibbleUnitsCUDA<5, true><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
                 cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
        {
            if (layout.gpu_codebook_id == 11)
            {
                gpuToCpuRepackedNibbleUnitsCUDA<11, 11><<<grid, block, 0, cuda_stream>>>(
                    source.payload, source.scales, source.mins, layout, first_unit,
                    device_cpu_chunk, unit_count);
            }
            else
            {
                gpuToCpuNibbleUnitsCUDA<kNativeQuantisedIQ4XSSourceScaleCodebook, false>
                    <<<grid, block, 0, cuda_stream>>>(
                        source.payload, source.scales, source.mins, layout, first_unit,
                        device_cpu_chunk, unit_count);
            }
        }
        else if (layout.cpu_encoding == cpu::native_quantised::CPUNativeQuantisedEncoding::UnsignedInt8)
        {
            gpuToCpuDecodedUnitsCUDA<19, true><<<grid, block, 0, cuda_stream>>>(
                source.payload, source.scales, source.mins, source.emins,
                layout, first_unit, device_cpu_chunk, unit_count);
        }
        else if (layout.cpu_encoding ==
                 cpu::native_quantised::CPUNativeQuantisedEncoding::ExpandedInt8)
        {
#define LLAMINAR_LAUNCH_DECODED_SOURCE(CODEBOOK)                         \
    gpuToCpuDecodedUnitsCUDA<CODEBOOK><<<grid, block, 0, cuda_stream>>>( \
        source.payload, source.scales, source.mins, source.emins,         \
        layout, first_unit, device_cpu_chunk, unit_count)
            switch (layout.gpu_codebook_id)
            {
            case 6:
                LLAMINAR_LAUNCH_DECODED_SOURCE(6);
                break;
            case 7:
                LLAMINAR_LAUNCH_DECODED_SOURCE(7);
                break;
            case 11:
                LLAMINAR_LAUNCH_DECODED_SOURCE(11);
                break;
            case 12:
                LLAMINAR_LAUNCH_DECODED_SOURCE(12);
                break;
            case 15:
                LLAMINAR_LAUNCH_DECODED_SOURCE(15);
                break;
            case 16:
                LLAMINAR_LAUNCH_DECODED_SOURCE(16);
                break;
            case 19:
                LLAMINAR_LAUNCH_DECODED_SOURCE(19);
                break;
            case kNativeQuantisedExpandedInt8MinCodebook:
                LLAMINAR_LAUNCH_DECODED_SOURCE(
                    kNativeQuantisedExpandedInt8MinCodebook);
                break;
            case kNativeQuantisedQ2_0Codebook:
                LLAMINAR_LAUNCH_DECODED_SOURCE(kNativeQuantisedQ2_0Codebook);
                break;
            default:
                return false;
            }
#undef LLAMINAR_LAUNCH_DECODED_SOURCE
        }
        else if (layout.cpu_encoding == cpu::native_quantised::CPUNativeQuantisedEncoding::CompactFiveBit)
        {
            gpuToCpuFiveBitUnitsCUDA<<<grid, block, 0, cuda_stream>>>(
                source.payload, source.scales, source.mins, layout, first_unit,
                device_cpu_chunk, unit_count);
        }
        else
        {
            gpuToCpuQ6UnitsCUDA<<<grid, block, 0, cuda_stream>>>(
                source.payload, source.scales, source.mins, layout, first_unit,
                device_cpu_chunk, unit_count);
        }
        return cudaPeekAtLastError() == cudaSuccess;
    }

    bool launchCpuToGpuExpertTierChunkCUDA(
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
            !validChunk(
                layout, first_unit, unit_count,
                device_cpu_chunk_bytes, stream) ||
            cudaPeekAtLastError() != cudaSuccess)
        {
            return false;
        }

        const dim3 grid(unit_count < kMaxBackgroundTierRepackBlocks ? unit_count : kMaxBackgroundTierRepackBlocks);
        const dim3 block(kColumnsPerUnit);
        auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
        if (layout.cpu_encoding ==
            cpu::native_quantised::CPUNativeQuantisedEncoding::CompactMultiScale)
        {
            compactMultiScaleUnitsCUDA<false><<<grid, block, 0, cuda_stream>>>(
                {}, destination, device_cpu_chunk, nullptr, layout, first_unit, unit_count);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        if (layout.cpu_encoding ==
            cpu::native_quantised::CPUNativeQuantisedEncoding::UnsignedNibble)
        {
            if (layout.cpu_is_asymmetric != 0)
            {
                cpuToGpuNibbleUnitsCUDA<true, false><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
            else
            {
                cpuToGpuNibbleUnitsCUDA<false, false><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
            cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUT)
        {
            if (layout.cpu_codebook_id == 12)
                cpuToGpuRepackedNibbleUnitsCUDA<12><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload, destination.scales, destination.mins, unit_count);
            else if (layout.cpu_codebook_id == 15)
                cpuToGpuRepackedNibbleUnitsCUDA<15><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload, destination.scales, destination.mins, unit_count);
            else if (layout.cpu_codebook_id == 16)
                cpuToGpuRepackedNibbleUnitsCUDA<16><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload, destination.scales, destination.mins, unit_count);
            else if (layout.cpu_codebook_id == kNativeQuantisedQ2_0Codebook)
                cpuToGpuRepackedNibbleUnitsCUDA<kNativeQuantisedQ2_0Codebook><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload, destination.scales, destination.mins, unit_count);
            else if (layout.cpu_is_asymmetric != 0)
            {
                cpuToGpuNibbleUnitsCUDA<true><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
            else
            {
                cpuToGpuNibbleUnitsCUDA<false><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
                 cpu::native_quantised::CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
        {
            if (layout.cpu_codebook_id == 11)
            {
                cpuToGpuRepackedNibbleUnitsCUDA<11><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
            else
            {
                // Raw source coefficient words share the existing secondary slot.
                cpuToGpuNibbleUnitsCUDA<true><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
                 cpu::native_quantised::CPUNativeQuantisedEncoding::UnsignedInt8)
        {
            if (layout.cpu_is_asymmetric != 0)
            {
                cpuToGpuExpandedUnitsCUDA<true, 19, true><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
            else
            {
                cpuToGpuExpandedUnitsCUDA<false, 19, true><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
        }
        else if (layout.cpu_encoding ==
                 cpu::native_quantised::CPUNativeQuantisedEncoding::ExpandedInt8)
        {
            if (layout.cpu_is_asymmetric != 0)
            {
                cpuToGpuExpandedUnitsCUDA<true><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
            else
            {
                cpuToGpuExpandedUnitsCUDA<false><<<grid, block, 0, cuda_stream>>>(
                    device_cpu_chunk, layout, first_unit, destination.payload,
                    destination.scales, destination.mins, unit_count);
            }
        }
        else if (layout.cpu_encoding == cpu::native_quantised::CPUNativeQuantisedEncoding::CompactFiveBit)
        {
            cpuToGpuFiveBitUnitsCUDA<<<grid, block, 0, cuda_stream>>>(
                device_cpu_chunk, layout, first_unit, destination.payload,
                destination.scales, destination.mins, unit_count);
        }
        else
        {
            cpuToGpuQ6UnitsCUDA<<<grid, block, 0, cuda_stream>>>(
                device_cpu_chunk, layout, first_unit, destination.payload,
                destination.scales, destination.mins, unit_count);
        }
        return cudaPeekAtLastError() == cudaSuccess;
    }
} // namespace llaminar2
