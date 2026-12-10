/**
 * @file ROCmPeerPushRowShardedInline.cuh
 * @brief Shared inline Mode-3 streaming row-sharded PeerPush device routines (0-ULP, 0B spills).
 *
 * Used by both standalone row-sharded collective kernels (`ROCmPeerPushRowShardedKernels.hip`)
 * and the fused persistent cooperative `ROCmRetainedPrefillSPHC` megakernel (Phase 0 ReduceScatter
 * + Phases 1..3 local HC + Phase 4 AllGather in a single captured HIP graph kernel node).
 *
 * Every routine parameterizes active collective blocks by `peer_blocks` (`<= min(gridDim.x,
 * layout.blocks, 60)`) so cooperative megakernels launched at full CU occupancy (`180` CTAs on
 * MI50) safely execute Mode-3 streaming on `bid < peer_blocks` while inactive CTAs skip straight
 * to the grid barrier without touching PeerPush inboxes or flags.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::peer_push_row_sharded
{
    using Float4Vec = float __attribute__((ext_vector_type(4)));
    using UInt4Vec = std::uint32_t __attribute__((ext_vector_type(4)));
    using Half8Bits = std::uint32_t __attribute__((ext_vector_type(4)));

    union Half8Pack
    {
        Half8Bits u;
        __half h[8];
    };

    inline constexpr int kCachedPeerLimit = 32;
    inline constexpr std::size_t kRowFP32ShardElems = PeerPushLayout::elements_per_block; // 1024 floats = 4 KB/block
    inline constexpr std::size_t kRowFP16ShardElems = PeerPushLayout::threads * 8u;       // 2048 halfs  = 4 KB/block
    inline constexpr std::size_t kRowStreamingMaxBlocks = 60u;

    /** @brief Phase-exclusive LDS workspace for Mode-3 PeerPush peer cache & abort join (528 B). */
    struct alignas(16) PeerPushMode3Shared
    {
        float *cached_inboxes[kCachedPeerLimit];
        std::uint64_t *cached_flags[kCachedPeerLimit];
        int shared_aborted;
    };

    __host__ __device__ __forceinline__ std::size_t rocmFusedPeerPushBlocks(
        const PeerPushLayout &layout, std::size_t grid_blocks) noexcept
    {
        std::size_t b = grid_blocks;
        if (layout.blocks < b)
            b = layout.blocks;
        if (kRowStreamingMaxBlocks < b)
            b = kRowStreamingMaxBlocks;
        return b;
    }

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

    __device__ __forceinline__ Float4Vec loadFloat4Safe(const float *p) noexcept
    {
        if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
            return loadGlobal<Float4Vec>(p);
        return Float4Vec{p[0], p[1], p[2], p[3]};
    }

    __device__ __forceinline__ void storeFloat4Safe(float *p, Float4Vec v) noexcept
    {
        if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
            storeGlobal<Float4Vec>(p, v);
        else
            for (int i = 0; i < 4; ++i)
                p[i] = v[i];
    }

    __device__ __forceinline__ UInt4Vec loadUInt4Safe(const std::uint32_t *p) noexcept
    {
        if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
            return loadGlobal<UInt4Vec>(p);
        return UInt4Vec{p[0], p[1], p[2], p[3]};
    }

    __device__ __forceinline__ void storeUInt4Safe(std::uint32_t *p, UInt4Vec v) noexcept
    {
        if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
            storeGlobal<UInt4Vec>(p, v);
        else
            for (int i = 0; i < 4; ++i)
                p[i] = v[i];
    }

    __device__ __forceinline__ Half8Pack loadFloat8AsHalf8(const float *p) noexcept
    {
        const Float4Vec a = loadFloat4Safe(p);
        const Float4Vec b = loadFloat4Safe(p + 4);
        Half8Pack out;
        out.h[0] = __float2half(a[0]);
        out.h[1] = __float2half(a[1]);
        out.h[2] = __float2half(a[2]);
        out.h[3] = __float2half(a[3]);
        out.h[4] = __float2half(b[0]);
        out.h[5] = __float2half(b[1]);
        out.h[6] = __float2half(b[2]);
        out.h[7] = __float2half(b[3]);
        return out;
    }

    __device__ __forceinline__ void storeHalf8AsFloat8(float *p, const Half8Pack &v) noexcept
    {
        storeFloat4Safe(p, Float4Vec{__half2float(v.h[0]), __half2float(v.h[1]), __half2float(v.h[2]), __half2float(v.h[3])});
        storeFloat4Safe(p + 4, Float4Vec{__half2float(v.h[4]), __half2float(v.h[5]), __half2float(v.h[6]), __half2float(v.h[7])});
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

    __device__ __forceinline__ bool blockJoinAbort(bool local_aborted, int participants, int &shared_aborted) noexcept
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

    /** @brief Shared Mode 3 entry handshake (skipped when prior collective was already Mode 3). */
    __device__ __forceinline__ bool mode3Enter(
        const PeerPushBinding &binding,
        float *const *cached_inboxes, std::uint64_t *const *cached_flags,
        int &shared_aborted,
        std::size_t &own_line, std::uint64_t &enter_ep, std::uint64_t &base_tile_ep,
        bool &need_enter_handshake) noexcept
    {
        (void)cached_inboxes;
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own = binding.endpoints[r];
        const std::size_t bid = blockIdx.x;

        own_line = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
        const std::size_t own_blk0_line = (std::size_t(r) * layout.blocks) * layout.flag_stride;
        const std::uint64_t prev_exit_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u);
        const std::uint64_t small_ep =
            *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line) +
            *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line + 5u);
        const std::uint64_t last_small_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u);
        enter_ep = prev_exit_ep + 1u;
        base_tile_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u);
        if (!enter_ep || enter_ep + 1u == 0u)
            __builtin_trap();

        need_enter_handshake = (prev_exit_ep == 0u) || (small_ep != last_small_ep);
        if (!need_enter_handshake)
            return false;

        if (threadIdx.x == 0u)
            *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = enter_ep;
        for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            if (peer != r)
                __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 1u,
                    enter_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        bool aborted = false;
        for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            if (peer != r)
            {
                const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                if (waitPeerEpochSystem(own.flags + peer_line + 1u, enter_ep, binding.abort))
                {
                    aborted = true;
                    break;
                }
            }
        if (blockJoinAbort(aborted, P, shared_aborted))
            return true;
        if (threadIdx.x == 0u)
            *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u) = small_ep;
        return false;
    }

    /** @brief Shared Mode 3 quiescent exit handshake so next collective (Mode 1/2/3) is race-free. */
    __device__ __forceinline__ bool mode3Exit(
        const PeerPushBinding &binding,
        std::uint64_t *const *cached_flags,
        int &shared_aborted,
        std::size_t own_line, std::uint64_t enter_ep, std::uint64_t base_tile_ep,
        std::size_t n_iters) noexcept
    {
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own = binding.endpoints[r];
        const std::size_t bid = blockIdx.x;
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
        bool aborted = false;
        for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            if (peer != r)
            {
                const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                if (waitPeerEpochSystem(own.flags + peer_line + 1u, exit_ep, binding.abort))
                {
                    aborted = true;
                    break;
                }
            }
        return blockJoinAbort(aborted, P, shared_aborted);
    }

    __device__ __forceinline__ bool mode3WaitTile(
        const PeerPushBinding &binding, int &shared_aborted, std::uint64_t target_ep) noexcept
    {
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own = binding.endpoints[r];
        const std::size_t bid = blockIdx.x;
        bool aborted = false;
        for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            if (peer != r)
            {
                const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                if (waitPeerEpochSystem(own.flags + peer_line + 2u, target_ep, binding.abort))
                {
                    aborted = true;
                    break;
                }
            }
        return blockJoinAbort(aborted, P, shared_aborted);
    }

    /** @brief Inline Mode-3 streaming rank-ordered FP32 row-sharded ReduceScatter (`0-ULP`). */
    __device__ __forceinline__ bool rocmPeerPushReduceScatterRowsFP32Inline(
        const PeerPushBinding &binding,
        PeerPushMode3Shared &smem,
        const float *__restrict__ input,
        float *__restrict__ output,
        int live,
        std::size_t columns,
        std::size_t peer_blocks,
        unsigned long long *payload_bytes = nullptr,
        unsigned long long *metadata_bytes = nullptr) noexcept
    {
        if (live <= 0)
            return false;
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own_slice = computeQwen4ExpSPRowSlice(live, r, P);
        const std::size_t chunk_elems = static_cast<std::size_t>(own_slice.chunk_rows) * columns;
        const std::size_t total_tiles = (chunk_elems + kRowFP32ShardElems - 1u) / kRowFP32ShardElems;
        const std::size_t bid = blockIdx.x;
        if (bid >= peer_blocks || bid >= total_tiles)
            return false;

        populatePeerCache(binding.endpoints, P, smem.cached_inboxes, smem.cached_flags);
        __syncthreads();

        std::size_t own_line = 0u;
        std::uint64_t enter_ep = 0u, base_tile_ep = 0u;
        bool need_enter = false;
        if (mode3Enter(binding, smem.cached_inboxes, smem.cached_flags, smem.shared_aborted,
                       own_line, enter_ep, base_tile_ep, need_enter))
            return true;

        const auto own = binding.endpoints[r];
        float *own_in = own.inbox;
        const std::size_t pm1 = static_cast<std::size_t>(P - 1);
        const std::size_t blk_stride = peer_blocks;
        auto slotOff = [&](std::size_t slot, int peer_slot) noexcept -> std::size_t {
            return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kRowFP32ShardElems
                   + bid * kRowFP32ShardElems;
        };

        const std::size_t own_start_elem = static_cast<std::size_t>(own_slice.row_start) * columns;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const std::size_t e_thr = static_cast<std::size_t>(threadIdx.x) * 4u;

        std::size_t n_iters = 0u;
        #pragma unroll 1
        for (std::size_t tile = bid; tile < total_tiles; tile += peer_blocks, ++n_iters)
        {
            const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
            const std::size_t slot = n_iters & 1u;
            const std::size_t off_base = tile * kRowFP32ShardElems;

            if (n_iters >= 2u && mode3WaitTile(binding, smem.shared_aborted, tile_ep - 1u))
                return true;

            for (int s = 1; s < P; ++s)
            {
                const int dst = (r + s < P) ? (r + s) : (r + s - P);
                const auto dst_slice = computeQwen4ExpSPRowSlice(live, dst, P);
                const std::size_t dst_elems = static_cast<std::size_t>(dst_slice.row_count) * columns;
                const std::size_t e = off_base + e_thr;
                if (e < dst_elems)
                {
                    const int r_slot = (r < dst) ? r : (r - 1);
                    float *dst_ptr = peerInboxPtr(binding.endpoints, smem.cached_inboxes, dst) + slotOff(slot, r_slot);
                    const float *src_ptr = input + static_cast<std::size_t>(dst_slice.row_start) * columns + e;
                    if (e + 3u < dst_elems)
                    {
                        storeGlobal<Float4Vec>(dst_ptr + e_thr, loadFloat4Safe(src_ptr));
                    }
                    else
                    {
                        for (std::size_t c = 0u; c < 4u && e + c < dst_elems; ++c)
                            storeGlobal<float>(dst_ptr + e_thr + c, src_ptr[c]);
                    }
                }
            }
            __syncthreads();
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, smem.cached_flags, peer) + own_line + 2u,
                        tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

            const std::size_t own_e = off_base + e_thr;
            Float4Vec own_v{0.0f, 0.0f, 0.0f, 0.0f};
            if (own_e + 3u < own_elems)
            {
                own_v = loadFloat4Safe(input + own_start_elem + own_e);
            }
            else if (own_e < own_elems)
            {
                for (std::size_t c = 0u; c < 4u && own_e + c < own_elems; ++c)
                    own_v[c] = input[own_start_elem + own_e + c];
            }

            if (mode3WaitTile(binding, smem.shared_aborted, tile_ep))
                return true;

            if (own_e < own_elems)
            {
                auto loadPeer4 = [&](int p) noexcept -> Float4Vec {
                    if (p == r) return own_v;
                    const int p_slot = (p < r) ? p : (p - 1);
                    const float *src = own_in + slotOff(slot, p_slot) + e_thr;
                    if (own_e + 3u < own_elems)
                        return *reinterpret_cast<const volatile Float4Vec *>(src);
                    Float4Vec v{0.0f, 0.0f, 0.0f, 0.0f};
                    const volatile float *sv = reinterpret_cast<const volatile float *>(src);
                    for (std::size_t c = 0u; c < 4u && own_e + c < own_elems; ++c)
                        v[c] = sv[c];
                    return v;
                };
                Float4Vec sum = loadPeer4(0);
                for (int p = 1; p < P; ++p)
                {
                    const Float4Vec pv = loadPeer4(p);
                    sum = sum + pv;
                }
                if (own_e + 3u < own_elems)
                {
                    storeFloat4Safe(output + own_e, sum);
                }
                else
                {
                    for (std::size_t c = 0u; c < 4u && own_e + c < own_elems; ++c)
                        output[own_e + c] = sum[c];
                }
            }
            __syncthreads();
        }

        if (mode3Exit(binding, smem.cached_flags, smem.shared_aborted, own_line, enter_ep, base_tile_ep, n_iters))
            return true;

        if ((payload_bytes || metadata_bytes) && bid == 0u && threadIdx.x == 0u)
        {
            const std::size_t active_blocks = total_tiles < peer_blocks ? total_tiles : peer_blocks;
            const std::size_t sent_elems = (static_cast<std::size_t>(live) - static_cast<std::size_t>(own_slice.row_count)) * columns;
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(sent_elems * sizeof(float)));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                    active_blocks * (n_iters + (need_enter ? 2u : 1u)) * sizeof(std::uint64_t) * pm1));
        }
        return false;
    }

    /** @brief Inline Mode-3 streaming rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (`0-ULP`). */
    __device__ __forceinline__ bool rocmPeerPushReduceScatterRowsFP32ViaFP16Inline(
        const PeerPushBinding &binding,
        PeerPushMode3Shared &smem,
        const float *__restrict__ input,
        float *__restrict__ output,
        int live,
        std::size_t columns,
        std::size_t peer_blocks,
        unsigned long long *payload_bytes = nullptr,
        unsigned long long *metadata_bytes = nullptr) noexcept
    {
        if (live <= 0)
            return false;
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own_slice = computeQwen4ExpSPRowSlice(live, r, P);
        const std::size_t chunk_elems = static_cast<std::size_t>(own_slice.chunk_rows) * columns;
        const std::size_t total_tiles = (chunk_elems + kRowFP16ShardElems - 1u) / kRowFP16ShardElems;
        const std::size_t bid = blockIdx.x;
        if (bid >= peer_blocks || bid >= total_tiles)
            return false;

        populatePeerCache(binding.endpoints, P, smem.cached_inboxes, smem.cached_flags);
        __syncthreads();

        std::size_t own_line = 0u;
        std::uint64_t enter_ep = 0u, base_tile_ep = 0u;
        bool need_enter = false;
        if (mode3Enter(binding, smem.cached_inboxes, smem.cached_flags, smem.shared_aborted,
                       own_line, enter_ep, base_tile_ep, need_enter))
            return true;

        const auto own = binding.endpoints[r];
        __half *own_in = reinterpret_cast<__half *>(own.inbox);
        const std::size_t pm1 = static_cast<std::size_t>(P - 1);
        const std::size_t blk_stride = peer_blocks;
        auto slotOff = [&](std::size_t slot, int peer_slot) noexcept -> std::size_t {
            return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kRowFP16ShardElems
                   + bid * kRowFP16ShardElems;
        };

        const std::size_t own_start_elem = static_cast<std::size_t>(own_slice.row_start) * columns;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const std::size_t e_thr = static_cast<std::size_t>(threadIdx.x) * 8u;

        std::size_t n_iters = 0u;
        #pragma unroll 1
        for (std::size_t tile = bid; tile < total_tiles; tile += peer_blocks, ++n_iters)
        {
            const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
            const std::size_t slot = n_iters & 1u;
            const std::size_t off_base = tile * kRowFP16ShardElems;

            if (n_iters >= 2u && mode3WaitTile(binding, smem.shared_aborted, tile_ep - 1u))
                return true;

            for (int s = 1; s < P; ++s)
            {
                const int dst = (r + s < P) ? (r + s) : (r + s - P);
                const auto dst_slice = computeQwen4ExpSPRowSlice(live, dst, P);
                const std::size_t dst_elems = static_cast<std::size_t>(dst_slice.row_count) * columns;
                const std::size_t e = off_base + e_thr;
                if (e < dst_elems)
                {
                    const int r_slot = (r < dst) ? r : (r - 1);
                    __half *dst_ptr = reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, smem.cached_inboxes, dst)) + slotOff(slot, r_slot);
                    const float *src_ptr = input + static_cast<std::size_t>(dst_slice.row_start) * columns + e;
                    if (e + 7u < dst_elems)
                    {
                        const Half8Pack pk = loadFloat8AsHalf8(src_ptr);
                        storeGlobal<Half8Bits>(dst_ptr + e_thr, pk.u);
                    }
                    else
                    {
                        Half8Pack pk{};
                        #pragma unroll
                        for (std::size_t c = 0u; c < 8u; ++c)
                            pk.h[c] = (e + c < dst_elems) ? __float2half(src_ptr[c]) : __float2half(0.0f);
                        storeGlobal<Half8Bits>(dst_ptr + e_thr, pk.u);
                    }
                }
            }
            __syncthreads();
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, smem.cached_flags, peer) + own_line + 2u,
                        tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

            const std::size_t own_e = off_base + e_thr;
            Half8Pack own_h{};
            if (own_e + 7u < own_elems)
            {
                own_h = loadFloat8AsHalf8(input + own_start_elem + own_e);
            }
            else if (own_e < own_elems)
            {
                #pragma unroll
                for (std::size_t c = 0u; c < 8u; ++c)
                    own_h.h[c] = (own_e + c < own_elems) ? __float2half(input[own_start_elem + own_e + c]) : __float2half(0.0f);
            }

            if (mode3WaitTile(binding, smem.shared_aborted, tile_ep))
                return true;

            if (own_e < own_elems)
            {
                auto loadPeerH8 = [&](int p) noexcept -> Half8Pack {
                    if (p == r) return own_h;
                    const int p_slot = (p < r) ? p : (p - 1);
                    Half8Pack v;
                    v.u = *reinterpret_cast<const volatile Half8Bits *>(own_in + slotOff(slot, p_slot) + e_thr);
                    return v;
                };
                Half8Pack sum = loadPeerH8(0);
                Half8Pack cur = loadPeerH8(1);
                for (int p = 1; p < P; ++p)
                {
                    Half8Pack next{};
                    if (p + 1 < P) next = loadPeerH8(p + 1);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        sum.h[c] = __hadd(sum.h[c], cur.h[c]);
                    cur = next;
                }
                if (own_e + 7u < own_elems)
                {
                    storeHalf8AsFloat8(output + own_e, sum);
                }
                else
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 8u; ++c)
                        if (own_e + c < own_elems)
                            output[own_e + c] = __half2float(sum.h[c]);
                }
            }
            __syncthreads();
        }

        if (mode3Exit(binding, smem.cached_flags, smem.shared_aborted, own_line, enter_ep, base_tile_ep, n_iters))
            return true;

        if ((payload_bytes || metadata_bytes) && bid == 0u && threadIdx.x == 0u)
        {
            const std::size_t active_blocks = total_tiles < peer_blocks ? total_tiles : peer_blocks;
            const std::size_t sent_elems = (static_cast<std::size_t>(live) - static_cast<std::size_t>(own_slice.row_count)) * columns;
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(sent_elems * sizeof(__half)));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                    active_blocks * (n_iters + (need_enter ? 2u : 1u)) * sizeof(std::uint64_t) * pm1));
        }
        return false;
    }

    /** @brief Inline Mode-3 streaming bit-exact uint32 contiguous row-sharded AllGather (`[r_count, cols] -> [live, cols]`). */
    __device__ __forceinline__ bool rocmPeerPushAllGatherRowsFP32Inline(
        const PeerPushBinding &binding,
        PeerPushMode3Shared &smem,
        const std::uint32_t *__restrict__ input,
        std::uint32_t *__restrict__ output,
        int live,
        std::size_t columns,
        std::size_t peer_blocks,
        unsigned long long *payload_bytes = nullptr,
        unsigned long long *metadata_bytes = nullptr) noexcept
    {
        if (live <= 0)
            return false;
        const auto layout = binding.layout;
        const int P = layout.participants;
        const int r = binding.rank;
        const auto own_slice = computeQwen4ExpSPRowSlice(live, r, P);
        const std::size_t chunk_elems = static_cast<std::size_t>(own_slice.chunk_rows) * columns;
        const std::size_t total_tiles = (chunk_elems + kRowFP32ShardElems - 1u) / kRowFP32ShardElems;
        const std::size_t bid = blockIdx.x;
        if (bid >= peer_blocks || bid >= total_tiles)
            return false;

        populatePeerCache(binding.endpoints, P, smem.cached_inboxes, smem.cached_flags);
        __syncthreads();

        std::size_t own_line = 0u;
        std::uint64_t enter_ep = 0u, base_tile_ep = 0u;
        bool need_enter = false;
        if (mode3Enter(binding, smem.cached_inboxes, smem.cached_flags, smem.shared_aborted,
                       own_line, enter_ep, base_tile_ep, need_enter))
            return true;

        const auto own = binding.endpoints[r];
        std::uint32_t *own_in = reinterpret_cast<std::uint32_t *>(own.inbox);
        const std::size_t pm1 = static_cast<std::size_t>(P - 1);
        const std::size_t blk_stride = peer_blocks;
        auto slotOff = [&](std::size_t slot, int peer_slot) noexcept -> std::size_t {
            return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kRowFP32ShardElems
                   + bid * kRowFP32ShardElems;
        };

        const std::size_t own_start_elem = static_cast<std::size_t>(own_slice.row_start) * columns;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const std::size_t e_thr = static_cast<std::size_t>(threadIdx.x) * 4u;

        std::size_t n_iters = 0u;
        #pragma unroll 1
        for (std::size_t tile = bid; tile < total_tiles; tile += peer_blocks, ++n_iters)
        {
            const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
            const std::size_t slot = n_iters & 1u;
            const std::size_t off_base = tile * kRowFP32ShardElems;

            if (n_iters >= 2u && mode3WaitTile(binding, smem.shared_aborted, tile_ep - 1u))
                return true;

            const std::size_t own_e = off_base + e_thr;
            UInt4Vec own_v{0u, 0u, 0u, 0u};
            if (own_e + 3u < own_elems)
            {
                own_v = loadUInt4Safe(input + own_e);
                for (int s = 1; s < P; ++s)
                {
                    const int dst = (r + s < P) ? (r + s) : (r + s - P);
                    const int r_slot = (r < dst) ? r : (r - 1);
                    auto *dst_ptr = reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, smem.cached_inboxes, dst)) + slotOff(slot, r_slot);
                    storeGlobal<UInt4Vec>(dst_ptr + e_thr, own_v);
                }
            }
            else if (own_e < own_elems)
            {
                for (std::size_t c = 0u; c < 4u && own_e + c < own_elems; ++c)
                {
                    const std::uint32_t val = input[own_e + c];
                    own_v[c] = val;
                    for (int s = 1; s < P; ++s)
                    {
                        const int dst = (r + s < P) ? (r + s) : (r + s - P);
                        const int r_slot = (r < dst) ? r : (r - 1);
                        auto *dst_ptr = reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, smem.cached_inboxes, dst)) + slotOff(slot, r_slot);
                        storeGlobal<std::uint32_t>(dst_ptr + e_thr + c, val);
                    }
                }
            }
            __syncthreads();
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, smem.cached_flags, peer) + own_line + 2u,
                        tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

            if (own_e + 3u < own_elems)
            {
                storeUInt4Safe(output + own_start_elem + own_e, own_v);
            }
            else if (own_e < own_elems)
            {
                for (std::size_t c = 0u; c < 4u && own_e + c < own_elems; ++c)
                    output[own_start_elem + own_e + c] = own_v[c];
            }

            if (mode3WaitTile(binding, smem.shared_aborted, tile_ep))
                return true;

            for (int s = 1; s < P; ++s)
            {
                const int p = (r + s < P) ? (r + s) : (r + s - P);
                const auto p_slice = computeQwen4ExpSPRowSlice(live, p, P);
                const std::size_t p_elems = static_cast<std::size_t>(p_slice.row_count) * columns;
                const std::size_t pe = off_base + e_thr;
                if (pe < p_elems)
                {
                    const int p_slot = (p < r) ? p : (p - 1);
                    const std::uint32_t *src = own_in + slotOff(slot, p_slot) + e_thr;
                    std::uint32_t *dst_out = output + static_cast<std::size_t>(p_slice.row_start) * columns + pe;
                    if (pe + 3u < p_elems)
                    {
                        const UInt4Vec v = *reinterpret_cast<const volatile UInt4Vec *>(src);
                        storeUInt4Safe(dst_out, v);
                    }
                    else
                    {
                        const volatile std::uint32_t *sv = reinterpret_cast<const volatile std::uint32_t *>(src);
                        for (std::size_t c = 0u; c < 4u && pe + c < p_elems; ++c)
                            dst_out[c] = sv[c];
                    }
                }
            }
            __syncthreads();
        }

        if (mode3Exit(binding, smem.cached_flags, smem.shared_aborted, own_line, enter_ep, base_tile_ep, n_iters))
            return true;

        if ((payload_bytes || metadata_bytes) && bid == 0u && threadIdx.x == 0u)
        {
            const std::size_t active_blocks = total_tiles < peer_blocks ? total_tiles : peer_blocks;
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(own_elems * sizeof(float) * pm1));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                    active_blocks * (n_iters + (need_enter ? 2u : 1u)) * sizeof(std::uint64_t) * pm1));
        }
        return false;
    }
} // namespace llaminar2::rocm::peer_push_row_sharded
