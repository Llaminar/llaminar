/**
 * @file CUDAPeerPushRowShardedKernels.cu
 * @brief Streaming Bulk128/Bulk256 row-sharded CUDA PeerPush collectives for Sequence-Parallel HC (0-ULP, 0B spills).
 *
 * Delegates ReduceScatter (FP32 / FP32ViaFP16) and AllGather (FP32) directly to
 * `CUDAPeerPushRowShardedInline.cuh` so standalone replay tests and fused persistent
 * `CUDARetainedPrefillSPHC` megakernels share one exact bit-identical implementation.
 */
#include "kernels/cuda/ops/CUDAPeerPushRowShardedInline.cuh"
#include <climits>

namespace llaminar2
{
    namespace
    {
        using namespace llaminar2::cuda::peer_push_row_sharded;

        /** @brief Streaming Bulk128 CUDA rank-ordered FP32 row-sharded ReduceScatter (`0-ULP`). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushReduceScatterRowsFP32Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                asm volatile("trap;");
            if (live == 0)
                return;
            (void)cudaPeerPushReduceScatterRowsFP32Inline(
                binding, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Streaming Bulk256 CUDA rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (`0-ULP`). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushReduceScatterRowsFP32ViaFP16Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                asm volatile("trap;");
            if (live == 0)
                return;
            (void)cudaPeerPushReduceScatterRowsFP32ViaFP16Inline(
                binding, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Streaming Bulk128 CUDA bit-exact uint32 contiguous row-sharded AllGather (`[r_count, cols] -> [live, cols]`). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushAllGatherRowsFP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ input, std::uint32_t *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                asm volatile("trap;");
            if (live == 0)
                return;
            (void)cudaPeerPushAllGatherRowsFP32Inline(
                binding, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Streaming Bulk128 CUDA bit-exact dynamic-owner broadcast of global row `(live - 1)`. */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushBroadcastLastRowFP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ trunk_shard, std::uint32_t *__restrict__ trunk_row0, std::size_t trunk_cols,
            const std::uint32_t *__restrict__ gates_shard, std::uint32_t *__restrict__ gates_row0, std::size_t gate_cols,
            const std::int32_t *__restrict__ live_rows, std::size_t rows,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                asm volatile("trap;");
            if (live == 0)
                return;

            const std::size_t total_elems = trunk_cols + gate_cols;
            const std::size_t total_chunks = (total_elems + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
            if (static_cast<std::size_t>(blockIdx.x) >= total_chunks)
                return;

            const auto owner_info = locateQwen4ExpSPLastRow(live, P);
            const int owner = owner_info.owner_rank;
            const std::size_t loc_row = static_cast<std::size_t>(owner_info.local_row);
            const std::uint32_t *owner_trunk = trunk_shard + loc_row * trunk_cols;
            const std::uint32_t *owner_gates = (gates_shard && gate_cols > 0u) ? (gates_shard + loc_row * gate_cols) : nullptr;

            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x)
            {
                epoch = nextEpoch(epoch);
                const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
                const std::size_t elem_off = chunk * kRowFP32ElemsPerChunk + static_cast<std::size_t>(threadIdx.x) * 4u;

                uint4 v = zero4;
                if (r == owner && elem_off < total_elems)
                {
                    auto readWord = [&](std::size_t idx) noexcept -> std::uint32_t {
                        return (idx < trunk_cols) ? owner_trunk[idx] : owner_gates[idx - trunk_cols];
                    };
                    if (elem_off + 4u <= trunk_cols && ((reinterpret_cast<std::uintptr_t>(owner_trunk + elem_off) & 15u) == 0u))
                    {
                        v = *reinterpret_cast<const uint4 *>(owner_trunk + elem_off);
                    }
                    else
                    {
                        v.x = readWord(elem_off);
                        if (elem_off + 1u < total_elems) v.y = readWord(elem_off + 1u);
                        if (elem_off + 2u < total_elems) v.z = readWord(elem_off + 2u);
                        if (elem_off + 3u < total_elems) v.w = readWord(elem_off + 3u);
                    }
                    const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                    for (int peer = 0; peer < P; ++peer)
                    {
                        if (peer != r)
                        {
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                            storeRelaxedSysU128(dst + threadIdx.x, v);
                        }
                    }
                }

                if (cudaExchangeChunkFlags(binding, flag_index, epoch))
                    return;

                if (elem_off < total_elems)
                {
                    uint4 rv = v;
                    if (r != owner)
                    {
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) +
                            slot_base + static_cast<std::size_t>(owner) * ll_stride + inbox_block_base);
                        rv = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                    }
                    if (elem_off + 4u <= trunk_cols && ((reinterpret_cast<std::uintptr_t>(trunk_row0 + elem_off) & 15u) == 0u))
                    {
                        *reinterpret_cast<uint4 *>(trunk_row0 + elem_off) = rv;
                    }
                    else
                    {
                        const std::uint32_t words[4] = {rv.x, rv.y, rv.z, rv.w};
                        for (std::size_t c = 0u; c < 4u && elem_off + c < total_elems; ++c)
                        {
                            if (elem_off + c < trunk_cols) trunk_row0[elem_off + c] = words[c];
                            else gates_row0[elem_off + c - trunk_cols] = words[c];
                        }
                    }
                }
                __syncthreads();
            }

            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes && r == owner)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(total_elems * sizeof(float) * static_cast<std::size_t>(P - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(total_chunks * sizeof(std::uint64_t) * static_cast<std::size_t>(P - 1)));
            }
        }

        bool validateCommonCUDARowPeerPush(const PeerPushBinding &binding, const void *input, const void *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns, void *stream) noexcept
        {
            return binding.endpoints && binding.abort && binding.rank >= 0 &&
                   binding.rank < binding.layout.participants && binding.layout.participants >= 2 &&
                   input && output && reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                   rows > 0u && rows <= std::size_t(INT_MAX) && columns > 0u &&
                   columns <= std::numeric_limits<std::size_t>::max() / rows &&
                   binding.layout.bank_elements / PeerPushLayout::elements_per_block == binding.layout.blocks &&
                   binding.layout.blocks > 0u &&
                   reinterpret_cast<std::uintptr_t>(input) % alignof(float) == 0u &&
                   reinterpret_cast<std::uintptr_t>(output) % alignof(float) == 0u &&
                   reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) == 0u;
        }
    } // namespace

    bool launchCUDAPeerPushReduceScatterRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonCUDARowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = rows * columns * sizeof(float);
        const std::size_t out_bytes = max_local_rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t total_chunks = (max_local_rows * columns + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
        const std::size_t grid = total_chunks < binding.layout.blocks ? total_chunks : binding.layout.blocks;
        cudaPeerPushReduceScatterRowsFP32Kernel<<<dim3(static_cast<unsigned>(grid)), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushReduceScatterRowsFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonCUDARowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = rows * columns * sizeof(float);
        const std::size_t out_bytes = max_local_rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t pairs = (max_local_rows * columns + 1u) / 2u;
        const std::size_t total_chunks = (pairs + kRowFP16PairsPerChunk - 1u) / kRowFP16PairsPerChunk;
        const std::size_t grid = total_chunks < binding.layout.blocks ? total_chunks : binding.layout.blocks;
        cudaPeerPushReduceScatterRowsFP32ViaFP16Kernel<<<dim3(static_cast<unsigned>(grid)), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushAllGatherRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonCUDARowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = max_local_rows * columns * sizeof(float);
        const std::size_t out_bytes = rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t total_chunks = (max_local_rows * columns + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
        const std::size_t grid = total_chunks < binding.layout.blocks ? total_chunks : binding.layout.blocks;
        cudaPeerPushAllGatherRowsFP32Kernel<<<dim3(static_cast<unsigned>(grid)), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, reinterpret_cast<const std::uint32_t *>(input), reinterpret_cast<std::uint32_t *>(output),
            live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushBroadcastLastRowFP32(const PeerPushBinding &binding,
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonCUDARowPeerPush(binding, trunk_shard, trunk_row0, live_rows, rows, trunk_cols, stream))
            return false;
        if (gate_cols > 0u && (!gates_shard || !gates_row0 ||
            reinterpret_cast<std::uintptr_t>(gates_shard) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(gates_row0) % alignof(float) != 0u))
            return false;
        const std::size_t total_elems = trunk_cols + gate_cols;
        const std::size_t total_chunks = (total_elems + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
        const std::size_t grid = total_chunks < binding.layout.blocks ? total_chunks : binding.layout.blocks;
        cudaPeerPushBroadcastLastRowFP32Kernel<<<dim3(static_cast<unsigned>(grid)), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding,
            reinterpret_cast<const std::uint32_t *>(trunk_shard), reinterpret_cast<std::uint32_t *>(trunk_row0), trunk_cols,
            reinterpret_cast<const std::uint32_t *>(gates_shard), reinterpret_cast<std::uint32_t *>(gates_row0), gate_cols,
            live_rows, rows, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }
} // namespace llaminar2
