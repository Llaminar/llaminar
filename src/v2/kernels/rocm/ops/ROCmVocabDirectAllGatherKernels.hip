/**
 * @file ROCmVocabDirectAllGatherKernels.hip
 * @brief Bit-exact ROCm Mode-3 streaming PeerPush AllGather with direct row-major column-shard placement.
 *
 * Interoperates seamlessly with ROCm Mode-1 (+0), Mode-2 (+5), and Mode-3 (+1/+2/+4)
 * PeerPush collectives over the already-admitted `PeerPushBinding` uncached HBM inboxes
 * and flags, streaming `[live_rows, local_vocab]` shards in 2D `(row, col_tile)` tiles
 * directly into final row-major vocabulary layout:
 *   `output[row * (P * columns) + peer * columns + col]`.
 *
 * Eliminates the `M * V * 4` `rank_major` staging write, the `assembleLiveColumnShardsFP32`
 * kernel launch, and its full-vocabulary read + write (`1.987 MB / live row` on QFN).
 * Preserves every raw 32-bit pattern (including `-0.0f` and NaN payloads) with `0B` spills
 * across both `gfx906` and `gfx1100`.
 */
#include "collective/VocabDirectAllGather.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    namespace
    {
        using UInt4Vec = std::uint32_t __attribute__((ext_vector_type(4)));
        constexpr int kCachedPeerLimit = 32;

        template <typename T>
        __device__ __forceinline__ void storeGlobal(void *ptr, T val) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            *reinterpret_cast<T __attribute__((address_space(1))) *>(reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
            *reinterpret_cast<T *>(ptr) = val;
#endif
        }

        template <typename T>
        __device__ __forceinline__ T loadGlobal(const void *ptr) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            return *reinterpret_cast<const T __attribute__((address_space(1))) *>(reinterpret_cast<std::uintptr_t>(ptr));
#else
            return *reinterpret_cast<const T *>(ptr);
#endif
        }

        template <typename T>
        __device__ __forceinline__ T loadUncachedInbox(const T *ptr) noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            const auto *gptr = reinterpret_cast<const T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            return __builtin_nontemporal_load(gptr);
#else
            return *reinterpret_cast<const volatile T *>(ptr);
#endif
        }

        __device__ __forceinline__ bool waitPeerEpochSystem(
            const std::uint64_t *flag_addr, std::uint64_t target,
            const volatile std::uint32_t *abort_flag) noexcept
        {
            unsigned spins = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            const auto *gflag = reinterpret_cast<const std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(flag_addr));
            const auto *gabort = reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(abort_flag));
            while (__scoped_atomic_load_n(gflag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < target)
            {
                if ((spins & 63u) == 63u)
                {
                    if (__scoped_atomic_load_n(gabort, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM))
                        return true;
                }
                ++spins;
            }
#else
            while (__hip_atomic_load(flag_addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target)
            {
                if ((spins & 63u) == 63u)
                {
                    if (__atomic_load_n(abort_flag, __ATOMIC_RELAXED))
                        return true;
                }
                ++spins;
            }
#endif
#if defined(__gfx906__)
            asm volatile("" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
            return false;
        }

        __device__ __forceinline__ bool blockJoinAbort(
            bool local_aborted, int participants, int &shared_aborted) noexcept
        {
            if (participants <= warpSize)
            {
                if (threadIdx.x < static_cast<unsigned>(warpSize))
                {
                    const auto mask = __ballot(local_aborted ? 1 : 0);
                    if (threadIdx.x == 0u)
                        shared_aborted = (mask != 0u) ? 1 : 0;
                }
                __syncthreads();
                return shared_aborted != 0;
            }
            return __syncthreads_or(local_aborted);
        }

        __device__ __forceinline__ void populatePeerCache(
            const PeerPushEndpoint *endpoints, int P,
            float **cached_inboxes, std::uint64_t **cached_flags) noexcept
        {
            if (P <= kCachedPeerLimit && static_cast<int>(threadIdx.x) < P)
            {
                cached_inboxes[threadIdx.x] = endpoints[threadIdx.x].inbox;
                cached_flags[threadIdx.x] = endpoints[threadIdx.x].flags;
            }
        }

        __device__ __forceinline__ float *peerInboxPtr(
            const PeerPushEndpoint *endpoints, float *const *cached_inboxes, int peer) noexcept
        {
            return (peer < kCachedPeerLimit) ? cached_inboxes[peer] : endpoints[peer].inbox;
        }

        __device__ __forceinline__ std::uint64_t *peerFlagsPtr(
            const PeerPushEndpoint *endpoints, std::uint64_t *const *cached_flags, int peer) noexcept
        {
            return (peer < kCachedPeerLimit) ? cached_flags[peer] : endpoints[peer].flags;
        }

        __device__ __forceinline__ UInt4Vec loadTileVec(
            const std::uint32_t *src, std::size_t e, std::size_t tile_len, bool aligned16) noexcept
        {
            UInt4Vec v{0u, 0u, 0u, 0u};
            if (e + 4u <= tile_len)
            {
                if (aligned16)
                {
                    v = loadGlobal<UInt4Vec>(src + e);
                }
                else
                {
                    v[0] = src[e];
                    v[1] = src[e + 1u];
                    v[2] = src[e + 2u];
                    v[3] = src[e + 3u];
                }
            }
            else if (e < tile_len)
            {
                v[0] = src[e];
                if (e + 1u < tile_len) v[1] = src[e + 1u];
                if (e + 2u < tile_len) v[2] = src[e + 2u];
                if (e + 3u < tile_len) v[3] = src[e + 3u];
            }
            return v;
        }

        __device__ __forceinline__ void storeTileVec(
            std::uint32_t *dst, std::size_t e, std::size_t tile_len, UInt4Vec v, bool aligned16) noexcept
        {
            if (e + 4u <= tile_len)
            {
                if (aligned16)
                {
                    storeGlobal<UInt4Vec>(dst + e, v);
                }
                else
                {
                    dst[e] = v[0];
                    dst[e + 1u] = v[1];
                    dst[e + 2u] = v[2];
                    dst[e + 3u] = v[3];
                }
            }
            else if (e < tile_len)
            {
                dst[e] = v[0];
                if (e + 1u < tile_len) dst[e + 1u] = v[1];
                if (e + 2u < tile_len) dst[e + 2u] = v[2];
                if (e + 3u < tile_len) dst[e + 3u] = v[3];
            }
        }

        template <std::size_t kVecsPerThread>
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void rocmVocabDirectAllGatherFP32Kernel(
            PeerPushBinding binding,
            const std::uint32_t *__restrict__ in_u32,
            std::uint32_t *__restrict__ out_u32,
            const std::int32_t *__restrict__ live_rows,
            std::size_t rows,
            std::size_t columns,
            unsigned long long *payload_bytes)
        {
            constexpr std::size_t kShardElems = kVecsPerThread * PeerPushLayout::elements_per_block;
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                __builtin_trap();

            const std::size_t tiles_per_row = (columns + kShardElems - 1u) / kShardElems;
            const std::size_t live_tiles = static_cast<std::size_t>(live) * tiles_per_row;
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);
            if (bid >= live_tiles)
                return;

            const std::size_t own_line = (static_cast<std::size_t>(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = (static_cast<std::size_t>(r) * layout.blocks) * layout.flag_stride;
            const std::uint64_t prev_exit_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u);
            const std::uint64_t small_ep =
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line) +
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line + 5u);
            const std::uint64_t last_small_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u);
            const std::uint64_t enter_ep = prev_exit_ep + 1u;
            const std::uint64_t base_tile_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u);
            if (!enter_ep || enter_ep + 1u == 0u)
                __builtin_trap();

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            populatePeerCache(binding.endpoints, P, cached_inboxes, cached_flags);
            __syncthreads();

            bool aborted = false;
            const bool need_enter_handshake = (prev_exit_ep == 0u) || (small_ep != last_small_ep);
            if (need_enter_handshake)
            {
                if (threadIdx.x == 0u)
                    *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = enter_ep;
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                        __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 1u,
                            enter_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const std::size_t peer_line =
                            (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 1u, enter_ep, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                if (blockJoinAbort(aborted, P, shared_aborted)) return;
                if (threadIdx.x == 0u)
                    *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u) = small_ep;
            }

            std::uint32_t *own_in = reinterpret_cast<std::uint32_t *>(own.inbox);
            const std::size_t pm1 = static_cast<std::size_t>(P - 1);
            const std::size_t blk_stride = static_cast<std::size_t>(gridDim.x);
            auto slotOff = [&](std::size_t slot, int peer_slot) noexcept -> std::size_t {
                return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kShardElems +
                       bid * kShardElems;
            };

            const std::size_t full_vocab = static_cast<std::size_t>(P) * columns;
            const bool col_aligned4 = ((columns & 3u) == 0u);
            const bool in_aligned16 = col_aligned4 && ((reinterpret_cast<std::uintptr_t>(in_u32) & 15u) == 0u);
            const bool out_aligned16 = col_aligned4 && ((reinterpret_cast<std::uintptr_t>(out_u32) & 15u) == 0u);

            const std::size_t stride = static_cast<std::size_t>(gridDim.x);
            const std::size_t row_step = stride / tiles_per_row;
            const std::size_t col_step = stride % tiles_per_row;
            std::size_t row = bid / tiles_per_row;
            std::size_t col_tile = bid % tiles_per_row;

            std::size_t n_iters = 0u;
            for (std::size_t tile = bid; tile < live_tiles; tile += stride, ++n_iters)
            {
                const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
                const std::size_t slot = n_iters & 1u;
                const std::size_t col_base = col_tile * kShardElems;
                const std::size_t tile_len =
                    (col_base + kShardElems <= columns) ? kShardElems : (columns - col_base);

                if (n_iters >= 2u)
                {
                    for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                        if (peer != r)
                        {
                            const std::size_t peer_line =
                                (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                            if (waitPeerEpochSystem(own.flags + peer_line + 2u, tile_ep - 1u, binding.abort))
                            {
                                aborted = true;
                                break;
                            }
                        }
                    if (blockJoinAbort(aborted, P, shared_aborted)) return;
                }

                const std::uint32_t *in_tile = in_u32 + row * columns + col_base;
                UInt4Vec own_v[kVecsPerThread];
                #pragma unroll
                for (std::size_t v = 0u; v < kVecsPerThread; ++v)
                {
                    const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                    own_v[v] = loadTileVec(in_tile, e, tile_len, in_aligned16);
                    if (e < tile_len)
                    {
                        for (int s = 1; s < P; ++s)
                        {
                            const int dst = (r + s < P) ? (r + s) : (r + s - P);
                            const int r_slot = (r < dst) ? r : (r - 1);
                            auto *dst_ptr =
                                reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, cached_inboxes, dst)) +
                                slotOff(slot, r_slot);
                            storeGlobal<UInt4Vec>(dst_ptr + e, own_v[v]);
                        }
                    }
                }
                __syncthreads();
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                        __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 2u,
                            tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

                // Overlap own-shard direct row-major placement with remote peer arrival.
                std::uint32_t *row_out_base = out_u32 + row * full_vocab + col_base;
                std::uint32_t *own_out_tile = row_out_base + static_cast<std::size_t>(r) * columns;
                #pragma unroll
                for (std::size_t v = 0u; v < kVecsPerThread; ++v)
                {
                    const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                    storeTileVec(own_out_tile, e, tile_len, own_v[v], out_aligned16);
                }

                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const std::size_t peer_line =
                            (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 2u, tile_ep, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                if (blockJoinAbort(aborted, P, shared_aborted)) return;

                for (int s = 1; s < P; ++s)
                {
                    const int p = (r + s < P) ? (r + s) : (r + s - P);
                    const int p_slot = (p < r) ? p : (p - 1);
                    const std::uint32_t *src = own_in + slotOff(slot, p_slot);
                    std::uint32_t *dst_out = row_out_base + static_cast<std::size_t>(p) * columns;
                    #pragma unroll
                    for (std::size_t v = 0u; v < kVecsPerThread; ++v)
                    {
                        const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                        if (e < tile_len)
                        {
                            const UInt4Vec val = loadUncachedInbox(reinterpret_cast<const UInt4Vec *>(src + e));
                            storeTileVec(dst_out, e, tile_len, val, out_aligned16);
                        }
                    }
                }
                __syncthreads();

                row += row_step;
                col_tile += col_step;
                if (col_tile >= tiles_per_row)
                {
                    col_tile -= tiles_per_row;
                    ++row;
                }
            }

            const std::uint64_t exit_ep = enter_ep + 1u;
            if (threadIdx.x == 0u)
            {
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u) = base_tile_ep + n_iters;
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = exit_ep;
            }
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 1u,
                        exit_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                if (peer != r)
                {
                    const std::size_t peer_line =
                        (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + peer_line + 1u, exit_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (payload_bytes && bid == 0u && threadIdx.x == 0u)
            {
                atomicAdd(payload_bytes,
                          static_cast<unsigned long long>(
                              static_cast<std::size_t>(P - 1) * static_cast<std::size_t>(live) * columns * sizeof(float)));
            }
        }
    } // namespace

    bool launchROCmVocabDirectAllGatherFP32(
        const PeerPushBinding &binding,
        const float *input,
        float *output,
        const std::int32_t *live_rows,
        std::size_t rows,
        std::size_t columns,
        unsigned long long *payload_bytes,
        int device_ordinal,
        void *stream)
    {
        if (!canUseVocabDirectAllGather(binding, rows, columns, /*is_rocm=*/true) ||
            device_ordinal < 0 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) != 0u ||
            reinterpret_cast<std::uintptr_t>(payload_bytes) % alignof(unsigned long long) != 0u)
        {
            return false;
        }
        const std::size_t participants = static_cast<std::size_t>(binding.layout.participants);
        const std::size_t in_bytes = rows * columns * sizeof(float);
        const std::size_t out_bytes = in_bytes * participants;
        const auto a = reinterpret_cast<std::uintptr_t>(input);
        const auto b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
        {
            return false;
        }
        if (hipSetDevice(device_ordinal) != hipSuccess)
            return false;
        const std::size_t pm1 = participants - 1u;
        const std::size_t max_blocks_2v =
            (participants * binding.layout.bank_elements) / (pm1 * kROCmVocabDirectShardElems);
        if (max_blocks_2v >= 1u)
        {
            std::size_t max_blocks = kROCmVocabDirectMaxBlocks < max_blocks_2v ? kROCmVocabDirectMaxBlocks : max_blocks_2v;
            if (binding.layout.blocks < max_blocks) max_blocks = binding.layout.blocks;
            const std::size_t tiles_per_row = (columns + kROCmVocabDirectShardElems - 1u) / kROCmVocabDirectShardElems;
            const std::size_t max_tiles = rows * tiles_per_row;
            const std::size_t launch_blocks = max_tiles < max_blocks ? max_tiles : max_blocks;
            hipLaunchKernelGGL(rocmVocabDirectAllGatherFP32Kernel<2u>,
                dim3(static_cast<unsigned>(launch_blocks)),
                dim3(static_cast<unsigned>(PeerPushLayout::threads)),
                0, static_cast<hipStream_t>(stream),
                binding,
                reinterpret_cast<const std::uint32_t *>(input),
                reinterpret_cast<std::uint32_t *>(output),
                live_rows,
                rows,
                columns,
                payload_bytes);
            return hipGetLastError() == hipSuccess;
        }
        const std::size_t max_blocks_1v =
            (participants * binding.layout.bank_elements) / (pm1 * PeerPushLayout::elements_per_block);
        if (max_blocks_1v < 1u)
            return false;
        std::size_t max_blocks = kROCmVocabDirectMaxBlocks < max_blocks_1v ? kROCmVocabDirectMaxBlocks : max_blocks_1v;
        if (binding.layout.blocks < max_blocks) max_blocks = binding.layout.blocks;
        const std::size_t tiles_per_row = (columns + PeerPushLayout::elements_per_block - 1u) / PeerPushLayout::elements_per_block;
        const std::size_t max_tiles = rows * tiles_per_row;
        const std::size_t launch_blocks = max_tiles < max_blocks ? max_tiles : max_blocks;
        hipLaunchKernelGGL(rocmVocabDirectAllGatherFP32Kernel<1u>,
            dim3(static_cast<unsigned>(launch_blocks)),
            dim3(static_cast<unsigned>(PeerPushLayout::threads)),
            0, static_cast<hipStream_t>(stream),
            binding,
            reinterpret_cast<const std::uint32_t *>(input),
            reinterpret_cast<std::uint32_t *>(output),
            live_rows,
            rows,
            columns,
            payload_bytes);
        return hipGetLastError() == hipSuccess;
    }
} // namespace llaminar2
