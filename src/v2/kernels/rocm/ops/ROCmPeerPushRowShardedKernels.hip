/**
 * @file ROCmPeerPushRowShardedKernels.hip
 * @brief Mode-3 streaming row-sharded PeerPush collectives for Sequence-Parallel HyperConnections (0-ULP, 0B spills).
 *
 * Delegates ReduceScatter (FP32 / FP32ViaFP16) and AllGather (FP32) directly to
 * `ROCmPeerPushRowShardedInline.cuh` so standalone replay tests and fused persistent
 * `ROCmRetainedPrefillSPHC` megakernels share one exact bit-identical implementation.
 */
#include "kernels/rocm/ops/ROCmPeerPushRowShardedInline.cuh"
#include <climits>

namespace llaminar2
{
    namespace
    {
        using namespace llaminar2::rocm::peer_push_row_sharded;

        /** @brief Mode 3 streaming rank-ordered FP32 row-sharded ReduceScatter (`0-ULP` vs PeerPushFP32). */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushReduceScatterRowsFP32Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                __builtin_trap();
            if (live == 0)
                return;
            __shared__ PeerPushMode3Shared smem;
            (void)rocmPeerPushReduceScatterRowsFP32Inline(
                binding, smem, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Mode 3 streaming rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (`0-ULP`). */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushReduceScatterRowsFP32ViaFP16Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                __builtin_trap();
            if (live == 0)
                return;
            __shared__ PeerPushMode3Shared smem;
            (void)rocmPeerPushReduceScatterRowsFP32ViaFP16Inline(
                binding, smem, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Mode 3 streaming bit-exact uint32 contiguous row-sharded AllGather (`[r_count, cols] -> [live, cols]`). */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushAllGatherRowsFP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ input, std::uint32_t *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                __builtin_trap();
            if (live == 0)
                return;
            __shared__ PeerPushMode3Shared smem;
            (void)rocmPeerPushAllGatherRowsFP32Inline(
                binding, smem, input, output, live, columns,
                static_cast<std::size_t>(gridDim.x), payload_bytes, metadata_bytes);
        }

        /** @brief Mode 3 bit-exact dynamic-owner broadcast of global row `(live - 1)` (trunk + optional gates). */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushBroadcastLastRowFP32Kernel(PeerPushBinding binding,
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
                __builtin_trap();
            if (live == 0)
                return;

            const std::size_t total_elems = trunk_cols + gate_cols;
            const std::size_t total_tiles = (total_elems + kRowFP32ShardElems - 1u) / kRowFP32ShardElems;
            const std::size_t bid = blockIdx.x;
            if (bid >= total_tiles)
                return;

            const auto owner_info = locateQwen4ExpSPLastRow(live, P);
            const int owner = owner_info.owner_rank;
            const std::size_t loc_row = static_cast<std::size_t>(owner_info.local_row);

            __shared__ PeerPushMode3Shared smem;
            populatePeerCache(binding.endpoints, P, smem.cached_inboxes, smem.cached_flags);
            __syncthreads();

            std::size_t own_line = 0u;
            std::uint64_t enter_ep = 0u, base_tile_ep = 0u;
            bool need_enter = false;
            if (mode3Enter(binding, smem.cached_inboxes, smem.cached_flags, smem.shared_aborted,
                           own_line, enter_ep, base_tile_ep, need_enter))
                return;

            const auto own = binding.endpoints[r];
            std::uint32_t *own_in = reinterpret_cast<std::uint32_t *>(own.inbox);
            const std::size_t pm1 = static_cast<std::size_t>(P - 1);
            const std::size_t blk_stride = static_cast<std::size_t>(gridDim.x);
            auto slotOff = [&](std::size_t slot, int peer_slot) noexcept -> std::size_t {
                return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kRowFP32ShardElems
                       + bid * kRowFP32ShardElems;
            };

            const std::uint32_t *owner_trunk = trunk_shard + loc_row * trunk_cols;
            const std::uint32_t *owner_gates = (gates_shard && gate_cols > 0u) ? (gates_shard + loc_row * gate_cols) : nullptr;
            const std::size_t e_thr = static_cast<std::size_t>(threadIdx.x) * 4u;

            std::size_t n_iters = 0u;
            for (std::size_t tile = bid; tile < total_tiles; tile += gridDim.x, ++n_iters)
            {
                const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
                const std::size_t slot = n_iters & 1u;
                const std::size_t off_base = tile * kRowFP32ShardElems;

                if (n_iters >= 2u && mode3WaitTile(binding, smem.shared_aborted, tile_ep - 1u))
                    return;

                const std::size_t e = off_base + e_thr;
                if (r == owner && e < total_elems)
                {
                    auto readWord = [&](std::size_t idx) noexcept -> std::uint32_t {
                        return (idx < trunk_cols) ? owner_trunk[idx] : owner_gates[idx - trunk_cols];
                    };
                    UInt4Vec v{0u, 0u, 0u, 0u};
                    const bool full4 = (e + 3u < total_elems);
                    if (full4 && e + 4u <= trunk_cols)
                    {
                        v = loadUInt4Safe(owner_trunk + e);
                    }
                    else
                    {
                        for (std::size_t c = 0u; c < 4u && e + c < total_elems; ++c)
                            v[c] = readWord(e + c);
                    }
                    for (int s = 1; s < P; ++s)
                    {
                        const int dst = (r + s < P) ? (r + s) : (r + s - P);
                        const int r_slot = (r < dst) ? r : (r - 1);
                        auto *dst_ptr = reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, smem.cached_inboxes, dst)) + slotOff(slot, r_slot);
                        if (full4)
                            storeGlobal<UInt4Vec>(dst_ptr + e_thr, v);
                        else
                            for (std::size_t c = 0u; c < 4u && e + c < total_elems; ++c)
                                storeGlobal<std::uint32_t>(dst_ptr + e_thr + c, v[c]);
                    }
                    if (full4 && e + 4u <= trunk_cols)
                    {
                        storeUInt4Safe(trunk_row0 + e, v);
                    }
                    else
                    {
                        for (std::size_t c = 0u; c < 4u && e + c < total_elems; ++c)
                        {
                            if (e + c < trunk_cols) trunk_row0[e + c] = v[c];
                            else gates_row0[e + c - trunk_cols] = v[c];
                        }
                    }
                }
                __syncthreads();
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                        __hip_atomic_store(peerFlagsPtr(binding.endpoints, smem.cached_flags, peer) + own_line + 2u,
                            tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

                if (mode3WaitTile(binding, smem.shared_aborted, tile_ep))
                    return;

                if (r != owner && e < total_elems)
                {
                    const int owner_slot = (owner < r) ? owner : (owner - 1);
                    const std::uint32_t *src = own_in + slotOff(slot, owner_slot) + e_thr;
                    const bool full4 = (e + 3u < total_elems);
                    if (full4 && e + 4u <= trunk_cols)
                    {
                        const UInt4Vec v = *reinterpret_cast<const volatile UInt4Vec *>(src);
                        storeUInt4Safe(trunk_row0 + e, v);
                    }
                    else
                    {
                        const volatile std::uint32_t *sv = reinterpret_cast<const volatile std::uint32_t *>(src);
                        for (std::size_t c = 0u; c < 4u && e + c < total_elems; ++c)
                        {
                            const std::uint32_t w = sv[c];
                            if (e + c < trunk_cols) trunk_row0[e + c] = w;
                            else gates_row0[e + c - trunk_cols] = w;
                        }
                    }
                }
                __syncthreads();
            }

            if (mode3Exit(binding, smem.cached_flags, smem.shared_aborted, own_line, enter_ep, base_tile_ep, n_iters))
                return;

            if (bid == 0u && threadIdx.x == 0u)
            {
                const std::size_t active_blocks = total_tiles < gridDim.x ? total_tiles : std::size_t(gridDim.x);
                if (payload_bytes && r == owner)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(total_elems * sizeof(float) * pm1));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        active_blocks * (n_iters + (need_enter ? 2u : 1u)) * sizeof(std::uint64_t) * pm1));
            }
        }

        bool validateCommonROCmRowPeerPush(const PeerPushBinding &binding, const void *input, const void *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns, void *stream) noexcept
        {
            return binding.endpoints && binding.abort && binding.rank >= 0 &&
                   binding.rank < binding.layout.participants && binding.layout.participants >= 2 &&
                   input && output && reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                   rows > 0u && rows <= std::size_t(INT_MAX) && columns > 0u &&
                   columns <= std::numeric_limits<std::size_t>::max() / rows &&
                   binding.layout.bank_elements / PeerPushLayout::elements_per_block == binding.layout.blocks &&
                   reinterpret_cast<std::uintptr_t>(input) % alignof(float) == 0u &&
                   reinterpret_cast<std::uintptr_t>(output) % alignof(float) == 0u &&
                   reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) == 0u;
        }

        std::size_t rocmRowLaunchBlocks(const PeerPushLayout &layout, std::size_t max_shard_elems,
            std::size_t shard_elems_per_block, std::size_t elem_bytes) noexcept
        {
            const std::size_t participants = static_cast<std::size_t>(layout.participants);
            const std::size_t pm1 = participants - 1u;
            const std::size_t slot_bytes = participants * layout.bank_elements * sizeof(float);
            const std::size_t per_block_bytes = pm1 * shard_elems_per_block * elem_bytes;
            if (per_block_bytes == 0u || layout.blocks == 0u) return 0u;
            const std::size_t max_by_inbox = slot_bytes / per_block_bytes;
            if (max_by_inbox == 0u) return 0u;
            std::size_t max_blocks = kRowStreamingMaxBlocks < max_by_inbox ? kRowStreamingMaxBlocks : max_by_inbox;
            if (layout.blocks < max_blocks) max_blocks = layout.blocks;
            const std::size_t max_tiles = (max_shard_elems + shard_elems_per_block - 1u) / shard_elems_per_block;
            return max_tiles < max_blocks ? max_tiles : max_blocks;
        }
    } // namespace

    bool launchROCmPeerPushReduceScatterRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonROCmRowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = rows * columns * sizeof(float);
        const std::size_t out_bytes = max_local_rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t blocks = rocmRowLaunchBlocks(binding.layout, max_local_rows * columns, kRowFP32ShardElems, sizeof(float));
        if (blocks == 0u) return false;
        hipLaunchKernelGGL(peerPushReduceScatterRowsFP32Kernel, dim3(blocks), dim3(PeerPushLayout::threads),
            0, static_cast<hipStream_t>(stream),
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushReduceScatterRowsFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonROCmRowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = rows * columns * sizeof(float);
        const std::size_t out_bytes = max_local_rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t blocks = rocmRowLaunchBlocks(binding.layout, max_local_rows * columns, kRowFP16ShardElems, sizeof(__half));
        if (blocks == 0u) return false;
        hipLaunchKernelGGL(peerPushReduceScatterRowsFP32ViaFP16Kernel, dim3(blocks), dim3(PeerPushLayout::threads),
            0, static_cast<hipStream_t>(stream),
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushAllGatherRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonROCmRowPeerPush(binding, input, output, live_rows, rows, columns, stream))
            return false;
        const std::size_t max_local_rows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(rows), binding.layout.participants));
        const std::size_t in_bytes = max_local_rows * columns * sizeof(float);
        const std::size_t out_bytes = rows * columns * sizeof(float);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t blocks = rocmRowLaunchBlocks(binding.layout, max_local_rows * columns, kRowFP32ShardElems, sizeof(float));
        if (blocks == 0u) return false;
        hipLaunchKernelGGL(peerPushAllGatherRowsFP32Kernel, dim3(blocks), dim3(PeerPushLayout::threads),
            0, static_cast<hipStream_t>(stream),
            binding, reinterpret_cast<const std::uint32_t *>(input), reinterpret_cast<std::uint32_t *>(output),
            live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushBroadcastLastRowFP32(const PeerPushBinding &binding,
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!validateCommonROCmRowPeerPush(binding, trunk_shard, trunk_row0, live_rows, rows, trunk_cols, stream))
            return false;
        if (gate_cols > 0u && (!gates_shard || !gates_row0 ||
            reinterpret_cast<std::uintptr_t>(gates_shard) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(gates_row0) % alignof(float) != 0u))
            return false;
        const std::size_t total_elems = trunk_cols + gate_cols;
        const std::size_t blocks = rocmRowLaunchBlocks(binding.layout, total_elems, kRowFP32ShardElems, sizeof(float));
        if (blocks == 0u) return false;
        hipLaunchKernelGGL(peerPushBroadcastLastRowFP32Kernel, dim3(blocks), dim3(PeerPushLayout::threads),
            0, static_cast<hipStream_t>(stream),
            binding,
            reinterpret_cast<const std::uint32_t *>(trunk_shard), reinterpret_cast<std::uint32_t *>(trunk_row0), trunk_cols,
            reinterpret_cast<const std::uint32_t *>(gates_shard), reinterpret_cast<std::uint32_t *>(gates_row0), gate_cols,
            live_rows, rows, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }
} // namespace llaminar2
