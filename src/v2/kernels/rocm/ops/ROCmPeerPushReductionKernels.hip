/**
 * @file ROCmPeerPushReductionKernels.hip
 * @brief Register-resident small FP32/FP16 direct-P2P reductions with device-owned double-buffer progress.
 *
 * Producers write contiguous 16B float4 / 8B half4 vectors into receiver-local
 * `hipDeviceMallocUncached` inboxes, publish per-block system-release epoch flags,
 * and reduce local inbox banks in exact ascending rank order. Optimizations over
 * the baseline implementation:
 *   1. Cache up to 32 peer `{inbox, flags}` pointers in LDS (arbitrary fallback >32)
 *      to eliminate inner-loop global pointer reloads.
 *   2. Collapse `__syncthreads_or`'s three-barrier expansion into a single wave-0
 *      `__ballot` + single `__syncthreads()` when `participants <= warpSize`.
 *   3. Omit redundant `buffer_wbinvl1_vol` acquire fences on `gfx906` where both
 *      inboxes and flags live in `hipDeviceMallocUncached` memory (volatile `glc`
 *      loads bypass L1/L2 directly).
 *   4. Retain own input vector in registers from the send phase (no duplicate read).
 *   5. Batch up to 4 remote peer inbox vector loads in flight simultaneously before
 *      folding in exact ascending rank order, hiding uncached HBM read latency.
 */
#include "collective/PeerPushReduction.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace llaminar2
{
    namespace
    {
        using Vector = float __attribute__((ext_vector_type(4)));
        constexpr int kCachedPeerLimit = 32;

        /**
         * @brief Address-space-1 global memory helpers eliminating generic flat_* aperture overhead on HIP.
         */
        template <typename T>
        __device__ __forceinline__ void storeGlobal(void *ptr, T val) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            *reinterpret_cast<T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
            *reinterpret_cast<T *>(ptr) = val;
#endif
        }

        template <typename T>
        __device__ __forceinline__ T loadGlobal(const void *ptr) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            return *reinterpret_cast<const T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
#else
            return *reinterpret_cast<const T *>(ptr);
#endif
        }

        template <typename T>
        __device__ __forceinline__ T loadGlobalVolatile(const T *ptr) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            return *reinterpret_cast<const volatile T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
#else
            return *reinterpret_cast<const volatile T *>(ptr);
#endif
        }

        template <typename T>
        __device__ __forceinline__ void storeGlobalVolatile(T *ptr, T val) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            *reinterpret_cast<volatile T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
            *reinterpret_cast<volatile T *>(ptr) = val;
#endif
        }

        __device__ __forceinline__ void releaseGlobalEpoch(std::uint64_t *ptr, std::uint64_t epoch) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            auto *gptr = reinterpret_cast<std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            __scoped_atomic_store_n(gptr, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
            __hip_atomic_store(ptr, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
        }

        __device__ __forceinline__ void ldsOnlyBarrier() noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
            __syncthreads();
#endif
        }

        __device__ __forceinline__ void vmBarrier() noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
#else
            __syncthreads();
#endif
        }

        /**
         * @brief Load one vector from a receiver-local uncached peer inbox without serializing sibling loads.
         *
         * On `gfx906`, inboxes are allocated via `hipDeviceMallocUncached` and `__builtin_nontemporal_load`
         * emits `global_load ...` in address space 1 without `volatile`'s per-load `s_waitcnt vmcnt(0)` barrier,
         * allowing all remote peer inbox reads to overlap in flight simultaneously before rank-ordered fold.
         */
        template <typename T>
        __device__ __forceinline__ T loadUncachedInbox(const T *ptr) noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            const auto *gptr = reinterpret_cast<const T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            return __builtin_nontemporal_load(gptr);
#else
            return loadGlobalVolatile(ptr);
#endif
        }

        /**
         * @brief Issue a non-temporal remote PCIe BAR inbox store on `gfx906`.
         *
         * Peer inboxes live in remote `hipDeviceMallocUncached` BAR apertures; emitting
         * `global_store_* slc` avoids polluting local L2 lines with remote peer traffic
         * while preserving exact `vmBarrier()` + system-scope release flag ordering.
         */
        template <typename T>
        __device__ __forceinline__ void storeUncachedRemote(void *ptr, T val) noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            auto *gptr = reinterpret_cast<T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            __builtin_nontemporal_store(val, gptr);
#else
            storeGlobal<T>(ptr, val);
#endif
        }

        /** @brief Preserve all four original bits with a scalar tail for unaligned operands. */
        __device__ __forceinline__ Vector loadVector(const float *p)
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 15) == 0)
                return loadGlobal<Vector>(p);
            return Vector{p[0], p[1], p[2], p[3]};
        }

        __device__ __forceinline__ Vector loadVectorAligned(const float *p, bool base_aligned16) noexcept
        {
            if (__builtin_expect(base_aligned16, 1))
                return loadGlobal<Vector>(p);
            return Vector{p[0], p[1], p[2], p[3]};
        }

        /** @brief Publish a vector without requiring tensor bases to have vector alignment. */
        __device__ __forceinline__ void storeVector(float *p, Vector value)
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 15) == 0)
                storeGlobal<Vector>(p, value);
            else
                for (int i = 0; i < 4; ++i) p[i] = value[i];
        }

        __device__ __forceinline__ void storeVectorAligned(float *p, Vector value, bool base_aligned16) noexcept
        {
            if (__builtin_expect(base_aligned16, 1))
                storeGlobal<Vector>(p, value);
            else
                for (int i = 0; i < 4; ++i) p[i] = value[i];
        }

        /**
         * @brief Spin-wait on a peer epoch flag in uncached memory.
         *
         * On `gfx906`, both flags and inboxes are allocated via `hipDeviceMallocUncached`
         * and inboxes are read directly from uncached HBM2 without needing
         * `buffer_wbinvl1_vol`. Other ROCm targets retain the explicit acquire fence.
         * Abort is polled every 64 spins (never on spin 0) without `s_sleep`, avoiding
         * extra uncached round-trips on the fast arrival path while staying responsive
         * to communicator aborts within microseconds.
         */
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

        /**
         * @brief Adaptive-backoff system-scope epoch wait for rooted broadcasts.
         *
         * Broadcast followers at pipeline boundaries can arrive milliseconds before the
         * root completes its cross-NUMA channel receive. Tight-spinning for the first 64
         * iterations (~2 us) preserves zero-sleep latency when peers arrive together;
         * thereafter each iteration sleeps via `s_sleep(2)` and polls the host-pinned
         * abort word only once per 4,096 spins (~1/ms) so waiting CTAs across multiple
         * GPUs never saturate the NUMA-1 PCIe root complex during cross-NUMA transfers.
         */
        __device__ __forceinline__ bool waitPeerBroadcastEpochSystem(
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
                ++spins;
                if (spins >= 64u)
                {
                    __builtin_amdgcn_s_sleep(2u);
                    if ((spins & 4095u) == 0u &&
                        __scoped_atomic_load_n(gabort, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM))
                        return true;
                }
            }
#else
            while (__hip_atomic_load(flag_addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target)
            {
                ++spins;
                if (spins >= 64u && (spins & 4095u) == 0u && __atomic_load_n(abort_flag, __ATOMIC_RELAXED))
                    return true;
            }
#endif
#if defined(__gfx906__)
            asm volatile("" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
            return false;
        }

        /**
         * @brief Single-barrier block-wide abort join for wait loops bounded to wave 0.
         *
         * When `active_waiters <= warpSize`, only wave 0 executes the wait loop and can
         * set `aborted = true`; a wave `__ballot` + single LDS barrier replaces
         * HIP `__syncthreads_or`'s three-barrier expansion without draining unrelated VMEM.
         */
        __device__ __forceinline__ bool blockJoinAbort(
            bool aborted, int active_waiters, int &shared_aborted) noexcept
        {
            if (active_waiters <= warpSize)
            {
                if (static_cast<int>(threadIdx.x) < warpSize)
                {
                    const bool any = (__ballot(aborted) != 0ull);
                    if (threadIdx.x == 0u)
                        shared_aborted = any ? 1 : 0;
                }
                ldsOnlyBarrier();
                return shared_aborted != 0;
            }
            if (threadIdx.x == 0u)
                shared_aborted = 0;
            ldsOnlyBarrier();
            if (aborted)
                atomicOr(&shared_aborted, 1);
            ldsOnlyBarrier();
            return shared_aborted != 0;
        }

        /** @brief Populate LDS peer endpoint caches before the initial block barrier. */
        __device__ __forceinline__ void populatePeerCache(
            const PeerPushEndpoint *endpoints, int participants,
            float *(&cached_inboxes)[kCachedPeerLimit],
            std::uint64_t *(&cached_flags)[kCachedPeerLimit]) noexcept
        {
            const int limit = participants < kCachedPeerLimit ? participants : kCachedPeerLimit;
            if (static_cast<int>(threadIdx.x) < limit)
            {
                cached_inboxes[threadIdx.x] = endpoints[threadIdx.x].inbox;
                cached_flags[threadIdx.x] = endpoints[threadIdx.x].flags;
            }
        }

        __device__ __forceinline__ float *peerInboxPtr(
            const PeerPushEndpoint *endpoints,
            float *const (&cached_inboxes)[kCachedPeerLimit], int peer) noexcept
        {
            return (peer < kCachedPeerLimit) ? cached_inboxes[peer] : endpoints[peer].inbox;
        }

        __device__ __forceinline__ std::uint64_t *peerFlagsPtr(
            const PeerPushEndpoint *endpoints,
            std::uint64_t *const (&cached_flags)[kCachedPeerLimit], int peer) noexcept
        {
            return (peer < kCachedPeerLimit) ? cached_flags[peer] : endpoints[peer].flags;
        }

        using UInt4 = std::uint32_t __attribute__((ext_vector_type(4)));

        __device__ __forceinline__ UInt4 loadUInt4(const std::uint32_t *p) noexcept
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
                return loadGlobal<UInt4>(p);
            return UInt4{p[0], p[1], p[2], p[3]};
        }

        __device__ __forceinline__ UInt4 loadUInt4Aligned(const std::uint32_t *p, bool base_aligned16) noexcept
        {
            if (__builtin_expect(base_aligned16, 1))
                return loadGlobal<UInt4>(p);
            return UInt4{p[0], p[1], p[2], p[3]};
        }

        __device__ __forceinline__ void storeUInt4(std::uint32_t *p, UInt4 value) noexcept
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
                storeGlobal<UInt4>(p, value);
            else
                for (int i = 0; i < 4; ++i) p[i] = value[i];
        }

        __device__ __forceinline__ void storeUInt4Aligned(std::uint32_t *p, UInt4 value, bool base_aligned16) noexcept
        {
            if (__builtin_expect(base_aligned16, 1))
                storeGlobal<UInt4>(p, value);
            else
                for (int i = 0; i < 4; ++i) p[i] = value[i];
        }

        /** @brief Shared block-local epoch resolution state (populated by thread 0 only). */
        struct PeerPushEpochState
        {
            std::uint64_t epoch;
            std::uint64_t cur_other;
            int did_transition;
        };

        /** @brief Issue the four uncached Mode 1 epoch flag loads on wave-0 lanes 0..3 branchlessly without premature vmcnt(0). */
        __device__ __forceinline__ std::uint64_t prefetchMode1EpochWord(
            const PeerPushBinding &binding, const PeerPushEndpoint &own, std::size_t flag_index) noexcept
        {
            if (threadIdx.x < 4u)
            {
                const std::size_t own_blk0_line =
                    std::size_t(binding.rank) * binding.layout.blocks * binding.layout.flag_stride;
                const std::size_t off = (threadIdx.x < 2u)
                    ? (flag_index + (threadIdx.x == 0u ? 0u : 7u))
                    : (own_blk0_line + (threadIdx.x == 2u ? 1u : 5u));
                return loadUncachedInbox(own.flags + off);
            }
            return 0u;
        }

        /** @brief Finish Mode 1 epoch resolution from a pre-issued `flag_word` (overlapped with input load). */
        template<bool BackoffWait = false>
        __device__ __forceinline__ bool mode1FinishEpoch(
            const PeerPushBinding &binding,
            const PeerPushEndpoint &own,
            std::size_t flag_index,
            std::uint64_t flag_word,
            bool skip_lds_cache,
            float *(&cached_inboxes)[kCachedPeerLimit],
            std::uint64_t *(&cached_flags)[kCachedPeerLimit],
            int &shared_aborted,
            std::uint64_t &data_epoch,
            bool &did_transition_barrier) noexcept
        {
            __shared__ PeerPushEpochState s_ep;
            const auto layout = binding.layout;
            const int P = layout.participants;
            if (!skip_lds_cache)
                populatePeerCache(binding.endpoints, P, cached_inboxes, cached_flags);
            if (threadIdx.x < 4u)
            {
                const std::uint64_t prev_ep = __shfl(flag_word, 0, 4);
                const std::uint64_t last_other = __shfl(flag_word, 1, 4);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 4) + __shfl(flag_word, 3, 4);
                if (threadIdx.x == 0u)
                {
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u)
                        __builtin_trap();
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            ldsOnlyBarrier(); // Publishes s_ep (and LDS cache if populated) without stalling in-flight input loads.
            if (s_ep.did_transition == 0)
            {
                did_transition_barrier = false;
                data_epoch = s_ep.epoch;
                return false;
            }
            const std::uint64_t enter_ep = s_ep.epoch;
            if (skip_lds_cache)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(binding.endpoints[threadIdx.x].flags + flag_index, enter_ep);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index, enter_ep);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index, enter_ep);
            }
            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            {
                if (peer != binding.rank)
                {
                    const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    const bool peer_aborted = BackoffWait
                        ? waitPeerBroadcastEpochSystem(own.flags + index, enter_ep, binding.abort)
                        : waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                    if (peer_aborted)
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            if (blockJoinAbort(aborted, P, shared_aborted))
                return true;
            if (threadIdx.x == 0u)
                storeGlobalVolatile(own.flags + flag_index + 7u, s_ep.cur_other);
            did_transition_barrier = true;
            data_epoch = enter_ep + 1u;
            return false;
        }

        /**
         * @brief Complete a Mode 1 (+0) entry barrier only when another mode ran since last call.
         *
         * Lanes 0..3 of wave 0 issue all four uncached epoch words in one parallel HBM2
         * round-trip overlapped with populating the LDS peer pointer cache, then publish
         * both at one shared block barrier.
         */
        template<bool BackoffWait = false>
        __device__ __forceinline__ bool mode1ResolveEpoch(
            const PeerPushBinding &binding,
            const PeerPushEndpoint &own,
            std::size_t flag_index,
            float *(&cached_inboxes)[kCachedPeerLimit],
            std::uint64_t *(&cached_flags)[kCachedPeerLimit],
            int &shared_aborted,
            std::uint64_t &data_epoch,
            bool &did_transition_barrier) noexcept
        {
            const std::uint64_t flag_word = prefetchMode1EpochWord(binding, own, flag_index);
            return mode1FinishEpoch<BackoffWait>(binding, own, flag_index, flag_word, false,
                cached_inboxes, cached_flags, shared_aborted, data_epoch, did_transition_barrier);
        }

        /** @brief Issue the four uncached Mode 2 epoch flag loads on wave-0 lanes 0..3 branchlessly without premature vmcnt(0). */
        __device__ __forceinline__ std::uint64_t prefetchMode2EpochWord(
            const PeerPushBinding &binding, const PeerPushEndpoint &own, std::size_t flag_index) noexcept
        {
            if (threadIdx.x < 4u)
            {
                const std::size_t own_blk0_line =
                    std::size_t(binding.rank) * binding.layout.blocks * binding.layout.flag_stride;
                const std::size_t off = (threadIdx.x < 2u)
                    ? (flag_index + 5u + threadIdx.x)
                    : (own_blk0_line + (threadIdx.x - 2u));
                return loadUncachedInbox(own.flags + off);
            }
            return 0u;
        }

        /**
         * @brief Complete a Mode 2 (+5) entry barrier from a pre-issued `flag_word`.
         *
         * Overlapped with caller's `input` vector load + conversion; uses an LDS-only barrier
         * on `gfx906` so peer-push stores fire on cycle 1 after epoch publication.
         */
        __device__ __forceinline__ bool mode2FinishEpoch(
            const PeerPushBinding &binding,
            const PeerPushEndpoint &own,
            std::size_t flag_index,
            std::uint64_t flag_word,
            bool skip_lds_cache,
            std::uint64_t *const (&cached_flags)[kCachedPeerLimit],
            int &shared_aborted,
            std::uint64_t &data_epoch,
            bool &did_transition_barrier) noexcept
        {
            __shared__ PeerPushEpochState s_ep;
            const auto layout = binding.layout;
            const int P = layout.participants;
            if (threadIdx.x < 4u)
            {
                const std::uint64_t prev_ep = __shfl(flag_word, 0, 4);
                const std::uint64_t last_other = __shfl(flag_word, 1, 4);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 4) + __shfl(flag_word, 3, 4);
                if (threadIdx.x == 0u)
                {
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u)
                        __builtin_trap();
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            ldsOnlyBarrier();
            if (s_ep.did_transition == 0)
            {
                did_transition_barrier = false;
                data_epoch = s_ep.epoch;
                return false;
            }
            const std::uint64_t enter_ep = s_ep.epoch;
            if (skip_lds_cache)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(binding.endpoints[threadIdx.x].flags + flag_index + 5u, enter_ep);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index + 5u, enter_ep);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index + 5u, enter_ep);
            }
            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            {
                if (peer != binding.rank)
                {
                    const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + index + 5u, enter_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            if (blockJoinAbort(aborted, P, shared_aborted))
                return true;
            if (threadIdx.x == 0u)
                storeGlobalVolatile(own.flags + flag_index + 6u, s_ep.cur_other);
            did_transition_barrier = true;
            data_epoch = enter_ep + 1u;
            return false;
        }

        /**
         * @brief Push one fixed block range, join original peer publications and fold ranks.
         *
         * Mode 1 (256 threads/block, 1,024 floats/block, +0 epoch). Overlaps `input` vector loads
         * with parallel 4-lane epoch resolution, uses direct scalar SGPR peer endpoints for `P <= 4`
         * (zero LDS peer cache, zero `flat_*` stores), and overlaps uncached inbox loads before
         * exact ascending-rank `__fadd_rn` reduction.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushFP32Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap(); // Invalid device state is fatal, never wrapped into a stale epoch.
            }
            const std::size_t first = std::size_t(blockIdx.x) * layout.elements_per_block;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t count = first < live_elements ? min(layout.elements_per_block, live_elements - first) : 0;
            const std::size_t vectors = count / 4;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;

            // Issue epoch flag loads FIRST (longest RTT), overlapped with input load & scalar peer endpoints.
            const std::uint64_t flag_word = prefetchMode1EpochWord(binding, own, flag_index);

            const bool fast_p4 = (P <= 4);
            float *p1_inbox = nullptr, *p2_inbox = nullptr, *p3_inbox = nullptr;
            std::uint64_t *my_release_flag = nullptr;
            if (fast_p4)
            {
                const int p1 = (r + 1 < P) ? (r + 1) : (r + 1 - P);
                p1_inbox = binding.endpoints[p1].inbox;
                if (P > 2)
                {
                    const int p2 = (r + 2 < P) ? (r + 2) : (r + 2 - P);
                    p2_inbox = binding.endpoints[p2].inbox;
                }
                if (P > 3)
                {
                    const int p3 = (r + 3 < P) ? (r + 3) : (r + 3 - P);
                    p3_inbox = binding.endpoints[p3].inbox;
                }
                if (static_cast<int>(threadIdx.x) < P)
                    my_release_flag = binding.endpoints[threadIdx.x].flags;
            }

            Vector own_vec{0.0f, 0.0f, 0.0f, 0.0f};
            float own_scalar = 0.0f;
            if (threadIdx.x < vectors)
                own_vec = loadVectorAligned(input + first + 4 * threadIdx.x, in_aligned16);
            if (4 * vectors + threadIdx.x < count)
                own_scalar = input[first + 4 * vectors + threadIdx.x];

            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1FinishEpoch(binding, own, flag_index, flag_word, fast_p4,
                    cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1) * std::size_t(P) * layout.bank_elements;
            const std::size_t send_offset = slot + std::size_t(r) * layout.bank_elements + first;

            if (threadIdx.x < vectors)
            {
                const std::size_t vec_off = send_offset + 4 * threadIdx.x;
                if (fast_p4)
                {
                    storeGlobal<Vector>(p1_inbox + vec_off, own_vec);
                    if (P > 2) storeGlobal<Vector>(p2_inbox + vec_off, own_vec);
                    if (P > 3) storeGlobal<Vector>(p3_inbox + vec_off, own_vec);
                }
                else if (P <= kCachedPeerLimit)
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Vector>(cached_inboxes[peer] + vec_off, own_vec);
                    }
                }
                else
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Vector>(binding.endpoints[peer].inbox + vec_off, own_vec);
                    }
                }
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = 4 * vectors + threadIdx.x;
                if (fast_p4)
                {
                    storeGlobal<float>(p1_inbox + send_offset + i, own_scalar);
                    if (P > 2) storeGlobal<float>(p2_inbox + send_offset + i, own_scalar);
                    if (P > 3) storeGlobal<float>(p3_inbox + send_offset + i, own_scalar);
                }
                else if (P <= kCachedPeerLimit)
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<float>(cached_inboxes[peer] + send_offset + i, own_scalar);
                    }
                }
                else
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<float>(binding.endpoints[peer].inbox + send_offset + i, own_scalar);
                    }
                }
            }
            // __syncthreads() drains all waves' outgoing PCIe stores (vmcnt(0)) before flag release.
            __syncthreads();
            if (fast_p4)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(my_release_flag + flag_index, epoch);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index, epoch);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index, epoch);
            }
            bool aborted = false;
            if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P && static_cast<int>(threadIdx.x) != r)
                {
                    const auto index = (std::size_t(threadIdx.x) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    aborted = waitPeerEpochSystem(own.flags + index, epoch, binding.abort);
                }
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (threadIdx.x < vectors)
            {
                const auto i = first + 4 * threadIdx.x;
                const float *inbox_slot = own.inbox + slot + i;
                const std::size_t bank = layout.bank_elements;
                auto loadPeer = [&](int p) -> Vector {
                    return (p == r) ? own_vec
                        : loadUncachedInbox(reinterpret_cast<const Vector *>(inbox_slot + std::size_t(p) * bank));
                };
                if (P == 4)
                {
                    const Vector v0 = loadPeer(0);
                    const Vector v1 = loadPeer(1);
                    const Vector v2 = loadPeer(2);
                    const Vector v3 = loadPeer(3);
                    Vector sum;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c)
                        sum[c] = __fadd_rn(__fadd_rn(__fadd_rn(v0[c], v1[c]), v2[c]), v3[c]);
                    storeVectorAligned(output + i, sum, out_aligned16);
                }
                else if (P <= 4)
                {
                    Vector v0 = loadPeer(0);
                    Vector v1 = loadPeer(1);
                    Vector v2 = (P > 2) ? loadPeer(2) : Vector{};
                    Vector sum = v0;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) sum[c] = __fadd_rn(sum[c], v1[c]);
                    if (P > 2)
                    {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) sum[c] = __fadd_rn(sum[c], v2[c]);
                    }
                    storeVectorAligned(output + i, sum, out_aligned16);
                }
                else
                {
                    Vector sum = loadPeer(0);
                    Vector cur = loadPeer(1);
                    for (int peer = 1; peer < P; ++peer)
                    {
                        Vector next{};
                        if (peer + 1 < P) next = loadPeer(peer + 1);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) sum[c] = __fadd_rn(sum[c], cur[c]);
                        cur = next;
                    }
                    storeVectorAligned(output + i, sum, out_aligned16);
                }
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = first + 4 * vectors + threadIdx.x;
                const float *inbox_slot = own.inbox + slot + i;
                float sum = (r == 0) ? own_scalar : loadUncachedInbox(inbox_slot);
                for (int peer = 1; peer < P; ++peer)
                {
                    const float val = (peer == r) ? own_scalar
                        : loadUncachedInbox(inbox_slot + std::size_t(peer) * layout.bank_elements);
                    sum = __fadd_rn(sum, val);
                }
                output[i] = sum;
            }
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                if (payload_bytes) atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * (P - 1)));
                if (metadata_bytes) atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * (P - 1)));
            }
        }

        /**
         * @brief Specialized lean P == 4 Mode 1 (+0) 1-shot FP32 allreduce for small payloads (`M = 1..5`).
         *
         * Eliminates the 1 KB generic `cached_inboxes[32]`/`cached_flags[32]` LDS arrays and multi-tier
         * participant dispatch branches from `peerPushFP32Kernel`, slashing I-cache footprint and LDS
         * usage (`32 B` vs `1,024 B`) across the `97x/tok` M=1 and `14x/step` draft allreduces while
         * preserving exact Mode 1 `1,024`-float block ownership and 0-ULP ascending rank order `((v0+v1)+v2)+v3`.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushP4SmallFP32Kernel(PeerPushBinding binding, const float *__restrict__ input,
            float *__restrict__ output, const std::int32_t *__restrict__ live_rows,
            std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = blockIdx.x;
            const std::size_t flag_index = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();

            const std::size_t first = bid * PeerPushLayout::elements_per_block;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t count = first < live_elements
                ? min(PeerPushLayout::elements_per_block, live_elements - first) : 0u;
            const std::size_t vectors = count / 4u;
            const unsigned tid = threadIdx.x;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ PeerPushEpochState s_ep;
            __shared__ int shared_aborted;

            // Issue all 4 uncached Mode 1 epoch words FIRST, overlapped with scalar peer ptrs + input load.
            const std::uint64_t flag_word = prefetchMode1EpochWord(binding, own, flag_index);

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            float *const p1_inbox = binding.endpoints[p1].inbox;
            float *const p2_inbox = binding.endpoints[p2].inbox;
            float *const p3_inbox = binding.endpoints[p3].inbox;
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;
            const std::size_t bank = layout.bank_elements;

            Vector own_vec{0.0f, 0.0f, 0.0f, 0.0f};
            float own_scalar = 0.0f;
            if (tid < vectors)
                own_vec = loadVectorAligned(input + first + 4u * tid, in_aligned16);
            if (4u * vectors + tid < count)
                own_scalar = input[first + 4u * vectors + tid];

            if (tid < 4u)
            {
                const std::uint64_t prev_ep = __shfl(flag_word, 0, 4);
                const std::uint64_t last_other = __shfl(flag_word, 1, 4);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 4) + __shfl(flag_word, 3, 4);
                if (tid == 0u)
                {
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u) __builtin_trap();
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            ldsOnlyBarrier();

            std::uint64_t epoch = s_ep.epoch;
            const bool did_transition = (s_ep.did_transition != 0);
            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = epoch;
                if (tid < 4u) releaseGlobalEpoch(my_release_flag + flag_index, enter_ep);
                bool tr_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                    tr_aborted = waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                }
                if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
                if (tid == 0u) storeGlobalVolatile(own.flags + flag_index + 7u, s_ep.cur_other);
                epoch = enter_ep + 1u;
            }

            const std::size_t slot = (epoch & 1u) * std::size_t(P) * bank;
            const std::size_t send_offset = slot + std::size_t(r) * bank + first;

            if (tid < vectors)
            {
                const std::size_t vec_off = send_offset + 4u * tid;
                storeUncachedRemote<Vector>(p1_inbox + vec_off, own_vec);
                storeUncachedRemote<Vector>(p2_inbox + vec_off, own_vec);
                storeUncachedRemote<Vector>(p3_inbox + vec_off, own_vec);
            }
            if (4u * vectors + tid < count)
            {
                const std::size_t i = 4u * vectors + tid;
                storeUncachedRemote<float>(p1_inbox + send_offset + i, own_scalar);
                storeUncachedRemote<float>(p2_inbox + send_offset + i, own_scalar);
                storeUncachedRemote<float>(p3_inbox + send_offset + i, own_scalar);
            }
            vmBarrier();
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + flag_index, epoch);

            bool aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                aborted = waitPeerEpochSystem(own.flags + index, epoch, binding.abort);
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (tid < vectors)
            {
                const std::size_t i = first + 4u * tid;
                const float *inbox_slot = own.inbox + slot + i;
                const Vector v0 = (r == 0) ? own_vec : loadUncachedInbox(reinterpret_cast<const Vector *>(inbox_slot + std::size_t(0) * bank));
                const Vector v1 = (r == 1) ? own_vec : loadUncachedInbox(reinterpret_cast<const Vector *>(inbox_slot + std::size_t(1) * bank));
                const Vector v2 = (r == 2) ? own_vec : loadUncachedInbox(reinterpret_cast<const Vector *>(inbox_slot + std::size_t(2) * bank));
                const Vector v3 = (r == 3) ? own_vec : loadUncachedInbox(reinterpret_cast<const Vector *>(inbox_slot + std::size_t(3) * bank));
                const Vector sum{
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
                storeVectorAligned(output + i, sum, out_aligned16);
            }
            if (4u * vectors + tid < count)
            {
                const std::size_t i = first + 4u * vectors + tid;
                const float *inbox_slot = own.inbox + slot + i;
                const float f0 = (r == 0) ? own_scalar : loadGlobalVolatile(inbox_slot + std::size_t(0) * bank);
                const float f1 = (r == 1) ? own_scalar : loadGlobalVolatile(inbox_slot + std::size_t(1) * bank);
                const float f2 = (r == 2) ? own_scalar : loadGlobalVolatile(inbox_slot + std::size_t(2) * bank);
                const float f3 = (r == 3) ? own_scalar : loadGlobalVolatile(inbox_slot + std::size_t(3) * bank);
                output[i] = __fadd_rn(__fadd_rn(__fadd_rn(f0, f1), f2), f3);
            }
            if (bid == 0u && tid == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * 3u));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * 3u));
            }
        }

        /**
         * @brief Zero-barrier Wave64 Mode 1 (+0) 2-phase ReduceScatter + AllGather for P == 4 FP32 allreduce.
         *
         * Preserves exact Mode 1 `PeerPushLayout::elements_per_block` (1,024 floats/block = 4 shards x 256 floats)
         * per-block inbox ownership so any interleaving with `peerPushFP32Kernel` (M < 4) or
         * `peerPushAllGather1ShotFP32Kernel` executes with zero cross-mode transition barriers.
         * Cuts PCIe egress 50% vs 1-shot AllToAll (`120 KB` vs `240 KB` at `M = 8`, `240 KB` vs `480 KB` at `M = 16`),
         * uses 64 threads = 1 wave64 (0 B LDS, 0 barriers, `PRIV = 0` on GFX9; 1 exact `float4` per lane per shard),
         * and preserves 0-ULP bit-exact ascending rank-order FP32 addition `((v0 + v1) + v2) + v3`.
         */
        __global__ __launch_bounds__(64)
        void peerPushWave1RSAGP4FP32Kernel(PeerPushBinding binding, const float *__restrict__ input,
            float *__restrict__ output, const std::int32_t *__restrict__ live_rows,
            std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            constexpr std::size_t kBlockElems = PeerPushLayout::elements_per_block; // 1,024 floats
            constexpr std::size_t kShardElems = kBlockElems / 4u;                   //   256 floats = 64 lanes x float4
            static_assert(kShardElems * 4u == kBlockElems);

            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = blockIdx.x;
            const std::size_t flag_index = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t first = bid * kBlockElems;
            const bool full_block = (first + kBlockElems <= live_elements);
            const bool any_live = (first < live_elements);
            const unsigned tid = threadIdx.x;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            // 1. Issue uncached Mode 1 (+0/+7) epoch words FIRST (overlapped with peer pointers + RS loads).
            std::uint64_t flag_word = 0u;
            if (tid < 4u)
            {
                const std::size_t off = (tid < 2u)
                    ? (flag_index + (tid == 0u ? 0u : 7u))
                    : (own_blk0_line + (tid == 2u ? 1u : 5u));
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            float *const p1_inbox = binding.endpoints[p1].inbox;
            float *const p2_inbox = binding.endpoints[p2].inbox;
            float *const p3_inbox = binding.endpoints[p3].inbox;
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;
            const std::size_t bank = layout.bank_elements;
            const std::size_t e0 = std::size_t(tid) * 4u; // 0..252 (all 64 lanes active)
            const std::size_t own_sh = std::size_t(r) * kShardElems;
            const std::size_t sh1 = std::size_t(p1) * kShardElems;
            const std::size_t sh2 = std::size_t(p2) * kShardElems;
            const std::size_t sh3 = std::size_t(p3) * kShardElems;

            // Overlap all 4 input shard loads with the uncached Mode 1 epoch flag RTT!
            Vector send_v1{}, send_v2{}, send_v3{}, own_v{0.0f, 0.0f, 0.0f, 0.0f};
            if (__builtin_expect(full_block, 1))
            {
                send_v1 = loadVectorAligned(input + first + sh1 + e0, in_aligned16);
                send_v2 = loadVectorAligned(input + first + sh2 + e0, in_aligned16);
                send_v3 = loadVectorAligned(input + first + sh3 + e0, in_aligned16);
                own_v = loadVectorAligned(input + first + own_sh + e0, in_aligned16);
            }

            // 2. Resolve Mode 1 epoch in registers (0 LDS, 0 barriers on GFX9 wave64!).
            std::uint64_t rs_ep = 0u;
            std::uint64_t cur_other_val = 0u;
            int did_transition_i = 0;
#if defined(__GFX9__) && defined(__clang__)
            {
                const std::uint64_t prev_ep =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 0)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 0)) << 32);
                const std::uint64_t last_other =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 1)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 1)) << 32);
                const std::uint64_t other_m3 =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 2)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 2)) << 32);
                const std::uint64_t other_m2 =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 3)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 3)) << 32);
                if (prev_ep + 1u == 0u || prev_ep + 2u == 0u || prev_ep + 3u == 0u)
                    __builtin_trap();
                rs_ep = prev_ep + 1u;
                cur_other_val = other_m3 + other_m2;
                did_transition_i = (cur_other_val != last_other) ? 1 : 0;
            }
#else
            __shared__ PeerPushEpochState s_ep;
            __shared__ int shared_aborted;
            if (tid < 4u)
            {
                const std::uint64_t prev_ep = __shfl(flag_word, 0, 4);
                const std::uint64_t last_other = __shfl(flag_word, 1, 4);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 4) + __shfl(flag_word, 3, 4);
                if (tid == 0u)
                {
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u || prev_ep + 3u == 0u)
                        __builtin_trap();
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            __syncthreads();
            rs_ep = s_ep.epoch;
            cur_other_val = s_ep.cur_other;
            did_transition_i = s_ep.did_transition;
#endif
            const bool did_transition = (did_transition_i != 0);
            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = rs_ep;
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + flag_index, enter_ep);
                bool tr_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                    tr_aborted = waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                }
#if defined(__GFX9__) && defined(__clang__)
                if (__ballot(tr_aborted) != 0ull) return;
#else
                if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
#endif
                if (tid == 0u)
                    storeGlobalVolatile(own.flags + flag_index + 7u, cur_other_val);
                rs_ep = enter_ep + 1u;
            }
            const std::uint64_t ag_ep = rs_ep + 1u;
            const std::size_t slot_rs = (rs_ep & 1u) * std::size_t(P) * bank;
            const std::size_t slot_ag = (ag_ep & 1u) * std::size_t(P) * bank;
            const std::size_t rs_send_base = slot_rs + std::size_t(r) * bank + first;
            const std::size_t ag_send_base = slot_ag + std::size_t(r) * bank + first + own_sh;

            // 3. Phase 1 (ReduceScatter push): send each peer ONLY its 256-float (1,024 B) shard!
            if (__builtin_expect(full_block, 1))
            {
                storeGlobal<Vector>(p1_inbox + rs_send_base + sh1 + e0, send_v1);
                storeGlobal<Vector>(p2_inbox + rs_send_base + sh2 + e0, send_v2);
                storeGlobal<Vector>(p3_inbox + rs_send_base + sh3 + e0, send_v3);
            }
            else if (any_live)
            {
                auto pushRSShardPartial = [&](int dst, float *dst_inbox) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(dst) * kShardElems;
                    const std::size_t g0 = first + sh + e0;
                    if (g0 + 3u < live_elements)
                    {
                        storeGlobal<Vector>(dst_inbox + rs_send_base + sh + e0,
                                            loadVectorAligned(input + g0, in_aligned16));
                    }
                    else if (g0 < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 4u; ++c)
                            if (g0 + c < live_elements)
                                storeGlobal<float>(dst_inbox + rs_send_base + sh + e0 + c, input[g0 + c]);
                    }
                };
                pushRSShardPartial(p1, p1_inbox);
                pushRSShardPartial(p2, p2_inbox);
                pushRSShardPartial(p3, p3_inbox);
            }

#if defined(__GFX9__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __syncthreads();
#endif
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + flag_index, rs_ep);

            // Load partial own-shard while waiting for peer RS flags (full_block already loaded above).
            if (__builtin_expect(!full_block && any_live, 0))
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 3u < live_elements)
                    own_v = loadVectorAligned(input + g0, in_aligned16);
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 4u; ++c)
                        own_v[c] = (g0 + c < live_elements) ? input[g0 + c] : 0.0f;
                }
            }

            bool rs_aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep, binding.abort);
            }
#if defined(__GFX9__) && defined(__clang__)
            if (__ballot(rs_aborted) != 0ull) return;
#else
            if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;
#endif

            // 4. Phase 2 & 3 (Exact ascending-rank FP32 reduce + AllGather push into quiescent `slot_ag`!).
            Vector red{0.0f, 0.0f, 0.0f, 0.0f};
            const float *own_rs_base = own.inbox + slot_rs + first + own_sh;
            auto reduceVec = [&]() __attribute__((always_inline)) -> Vector {
                const Vector v0 = (r == 0) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs_base + std::size_t(0) * bank + e0));
                const Vector v1 = (r == 1) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs_base + std::size_t(1) * bank + e0));
                const Vector v2 = (r == 2) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs_base + std::size_t(2) * bank + e0));
                const Vector v3 = (r == 3) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs_base + std::size_t(3) * bank + e0));
                return Vector{
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
            };
            if (__builtin_expect(full_block, 1))
            {
                red = reduceVec();
                storeGlobal<Vector>(p1_inbox + ag_send_base + e0, red);
                storeGlobal<Vector>(p2_inbox + ag_send_base + e0, red);
                storeGlobal<Vector>(p3_inbox + ag_send_base + e0, red);
            }
            else if (any_live)
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 3u < live_elements)
                {
                    red = reduceVec();
                    storeGlobal<Vector>(p1_inbox + ag_send_base + e0, red);
                    storeGlobal<Vector>(p2_inbox + ag_send_base + e0, red);
                    storeGlobal<Vector>(p3_inbox + ag_send_base + e0, red);
                }
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 4u; ++c)
                    {
                        if (g0 + c < live_elements)
                        {
                            const float f0 = (r == 0) ? own_v[c] : loadGlobalVolatile(own_rs_base + std::size_t(0) * bank + e0 + c);
                            const float f1 = (r == 1) ? own_v[c] : loadGlobalVolatile(own_rs_base + std::size_t(1) * bank + e0 + c);
                            const float f2 = (r == 2) ? own_v[c] : loadGlobalVolatile(own_rs_base + std::size_t(2) * bank + e0 + c);
                            const float f3 = (r == 3) ? own_v[c] : loadGlobalVolatile(own_rs_base + std::size_t(3) * bank + e0 + c);
                            const float s = __fadd_rn(__fadd_rn(__fadd_rn(f0, f1), f2), f3);
                            red[c] = s;
                            storeGlobal<float>(p1_inbox + ag_send_base + e0 + c, s);
                            storeGlobal<float>(p2_inbox + ag_send_base + e0 + c, s);
                            storeGlobal<float>(p3_inbox + ag_send_base + e0 + c, s);
                        }
                    }
                }
            }

#if defined(__GFX9__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __syncthreads();
#endif
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + flag_index, ag_ep);

            // Overlap own-shard FP32 output store with peer AG flag arrival!
            if (__builtin_expect(full_block, 1))
            {
                storeVectorAligned(output + first + own_sh + e0, red, out_aligned16);
            }
            else if (any_live)
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 3u < live_elements)
                    storeVectorAligned(output + g0, red, out_aligned16);
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 4u; ++c)
                        if (g0 + c < live_elements)
                            output[g0 + c] = red[c];
                }
            }

            bool ag_aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep, binding.abort);
            }
#if defined(__GFX9__) && defined(__clang__)
            if (__ballot(ag_aborted) != 0ull) return;
#else
            if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
#endif

            // 5. Phase 4: issue all 3 uncached remote reduced shard reads overlapped, then write output!
            const float *own_ag_base = own.inbox + slot_ag + first;
            if (__builtin_expect(full_block, 1))
            {
                const std::size_t sh1 = std::size_t(p1) * kShardElems;
                const std::size_t sh2 = std::size_t(p2) * kShardElems;
                const std::size_t sh3 = std::size_t(p3) * kShardElems;
                const Vector r1 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag_base + std::size_t(p1) * bank + sh1 + e0));
                const Vector r2 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag_base + std::size_t(p2) * bank + sh2 + e0));
                const Vector r3 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag_base + std::size_t(p3) * bank + sh3 + e0));
                storeVectorAligned(output + first + sh1 + e0, r1, out_aligned16);
                storeVectorAligned(output + first + sh2 + e0, r2, out_aligned16);
                storeVectorAligned(output + first + sh3 + e0, r3, out_aligned16);
            }
            else if (any_live)
            {
                auto recvAGShardPartial = [&](int p) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(p) * kShardElems;
                    const float *sptr = own_ag_base + std::size_t(p) * bank + sh;
                    const std::size_t g0 = first + sh + e0;
                    if (g0 + 3u < live_elements)
                    {
                        storeVectorAligned(output + g0, loadUncachedInbox(reinterpret_cast<const Vector *>(sptr + e0)), out_aligned16);
                    }
                    else if (g0 < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 4u; ++c)
                            if (g0 + c < live_elements)
                                output[g0 + c] = loadGlobalVolatile(sptr + e0 + c);
                    }
                };
                recvAGShardPartial(p1);
                recvAGShardPartial(p2);
                recvAGShardPartial(p3);
            }

            if (bid == 0u && tid == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(
                        (live_elements * sizeof(float) * 2u * std::size_t(P - 1)) / std::size_t(P)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        (did_transition ? 3u : 2u) * gridDim.x * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }


        /**
         * @brief 2-stage software-pipelined Wave64 Mode 1 (+0) ReduceScatter + AllGather for aligned even-block P == 4 FP32 allreduce.
         *
         * Launched only when `P == 4`, `rows * columns >= 20480` (`M >= 8` at `H = 2560`), `(rows * columns) % 2048 == 0`
         * (even count of exact 1,024-float blocks), and both `input` and `output` are 16-byte aligned.
         * Each of the `blocks / 2` Wave64 blocks owns two independent Mode 1 block slots (`bid0 = blockIdx.x`,
         * `bid1 = blockIdx.x + gridDim.x`) and pipelines `RS0 -> RS1 -> Red+AG0 -> Red+AG1 -> Recv0 -> Recv1`
         * so Stage 1 work overlaps Stage 0 PCIe RTTs while preserving 0 B LDS, 0 barriers, `PRIV = 0`, 0 spills,
         * and 0-ULP bit-exact ascending-rank FP32 addition `((v0 + v1) + v2) + v3`.
         */
        __global__ __launch_bounds__(64)
        void peerPushWave1RSAGP4DualFP32Kernel(PeerPushBinding binding, const float *__restrict__ input,
            float *__restrict__ output, const std::int32_t *__restrict__ live_rows,
            std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            constexpr unsigned kBlockElems = static_cast<unsigned>(PeerPushLayout::elements_per_block); // 1,024 floats
            constexpr unsigned kShardElems = kBlockElems / 4u;                                        //   256 floats
            static_assert(kShardElems * 4u == kBlockElems);

            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const unsigned bid0 = blockIdx.x;
            const unsigned bid1 = bid0 + gridDim.x;
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();
            const unsigned tid = threadIdx.x;

            // 1. Issue all 6 uncached Mode 1 epoch words for bid0 and bid1 in ONE parallel RTT,
            //    and hoist peer inbox/flag pointers immediately so all endpoint loads hide behind the RTT.
            std::uint64_t flag_word = 0u;
            if (tid < 6u)
            {
                const std::size_t f0 = (std::size_t(r) * layout.blocks + bid0) * layout.flag_stride;
                const std::size_t f1 = (std::size_t(r) * layout.blocks + bid1) * layout.flag_stride;
                std::size_t off = f0;
                if (tid == 1u) off = f0 + 7u;
                else if (tid == 2u) off = own_blk0_line + 1u;
                else if (tid == 3u) off = own_blk0_line + 5u;
                else if (tid == 4u) off = f1;
                else if (tid == 5u) off = f1 + 7u;
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            float *const p1_inbox = binding.endpoints[p1].inbox;
            float *const p2_inbox = binding.endpoints[p2].inbox;
            float *const p3_inbox = binding.endpoints[p3].inbox;
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;

            const std::size_t bank = layout.bank_elements;
            const unsigned e0 = tid * 4u;
            const unsigned own_sh = static_cast<unsigned>(r) * kShardElems;
            const unsigned sh1 = static_cast<unsigned>(p1) * kShardElems;
            const unsigned sh2 = static_cast<unsigned>(p2) * kShardElems;
            const unsigned sh3 = static_cast<unsigned>(p3) * kShardElems;
            const bool is_full = (static_cast<std::size_t>(live) == rows);

            // Overlap Stage 0 RS send loads with the uncached Mode 1 epoch flag RTT.
            Vector s1_0{}, s2_0{}, s3_0{};
            if (__builtin_expect(is_full, 1))
            {
                const float *in0 = input + std::size_t(bid0) * kBlockElems;
                s1_0 = loadGlobal<Vector>(in0 + sh1 + e0);
                s2_0 = loadGlobal<Vector>(in0 + sh2 + e0);
                s3_0 = loadGlobal<Vector>(in0 + sh3 + e0);
            }

            // 2. Resolve independent Mode 1 epochs for bid0 and bid1 (0 LDS, 0 barriers on GFX9 wave64!).
            std::uint64_t rs_ep0 = 0u, rs_ep1 = 0u, cur_other_val = 0u;
            int did_tr0_i = 0, did_tr1_i = 0;
#if defined(__GFX9__) && defined(__clang__)
            {
                auto rd64 = [&](int lane) __attribute__((always_inline)) -> std::uint64_t {
                    return static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), lane)) |
                           (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), lane)) << 32);
                };
                const std::uint64_t prev0 = rd64(0);
                const std::uint64_t last0 = rd64(1);
                cur_other_val = rd64(2) + rd64(3);
                const std::uint64_t prev1 = rd64(4);
                const std::uint64_t last1 = rd64(5);
                if (prev0 + 1u == 0u || prev0 + 2u == 0u || prev0 + 3u == 0u ||
                    prev1 + 1u == 0u || prev1 + 2u == 0u || prev1 + 3u == 0u) __builtin_trap();
                rs_ep0 = prev0 + 1u;
                rs_ep1 = prev1 + 1u;
                did_tr0_i = (cur_other_val != last0) ? 1 : 0;
                did_tr1_i = (cur_other_val != last1) ? 1 : 0;
            }
#else
            struct DualEpochShared
            {
                std::uint64_t rs_ep0, rs_ep1, cur_other;
                int did_tr0, did_tr1;
            };
            __shared__ DualEpochShared s_ep;
            __shared__ int shared_aborted;
            if (tid < 8u)
            {
                const std::uint64_t prev0 = __shfl(flag_word, 0, 8);
                const std::uint64_t last0 = __shfl(flag_word, 1, 8);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 8) + __shfl(flag_word, 3, 8);
                const std::uint64_t prev1 = __shfl(flag_word, 4, 8);
                const std::uint64_t last1 = __shfl(flag_word, 5, 8);
                if (tid == 0u)
                {
                    if (prev0 + 1u == 0u || prev0 + 2u == 0u || prev0 + 3u == 0u ||
                        prev1 + 1u == 0u || prev1 + 2u == 0u || prev1 + 3u == 0u) __builtin_trap();
                    s_ep.rs_ep0 = prev0 + 1u;
                    s_ep.rs_ep1 = prev1 + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_tr0 = (cur_other != last0) ? 1 : 0;
                    s_ep.did_tr1 = (cur_other != last1) ? 1 : 0;
                }
            }
            __syncthreads();
            rs_ep0 = s_ep.rs_ep0;
            rs_ep1 = s_ep.rs_ep1;
            cur_other_val = s_ep.cur_other;
            did_tr0_i = s_ep.did_tr0;
            did_tr1_i = s_ep.did_tr1;
#endif
            const unsigned tr_blocks = (did_tr0_i ? gridDim.x : 0u) + (did_tr1_i ? gridDim.x : 0u);
            if (__builtin_expect((did_tr0_i | did_tr1_i) != 0, 0))
            {
                #pragma clang loop unroll(disable)
                for (int st = 0; st < 2; ++st)
                {
                    if (((st == 0) ? did_tr0_i : did_tr1_i) == 0) continue;
                    const unsigned bid = (st == 0) ? bid0 : bid1;
                    const std::size_t fidx = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
                    const std::uint64_t enter_ep = (st == 0) ? rs_ep0 : rs_ep1;
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx, enter_ep);
                    bool tr_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                        tr_aborted = waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(tr_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
#endif
                    if (tid == 0u)
                        storeGlobalVolatile(own.flags + fidx + 7u, cur_other_val);
                    if (st == 0) rs_ep0 = enter_ep + 1u;
                    else         rs_ep1 = enter_ep + 1u;
                }
            }

            const std::size_t fidx0 = (std::size_t(r) * layout.blocks + bid0) * layout.flag_stride;
            const std::size_t fidx1 = (std::size_t(r) * layout.blocks + bid1) * layout.flag_stride;
            const std::size_t live_elements = std::size_t(live) * columns;

            if (__builtin_expect(is_full, 1))
            {
                // Phase 1a: Stage 0 RS push + release (s1_0, s2_0, s3_0 die immediately).
                {
                    const std::size_t rs_base0 = (rs_ep0 & 1u) * std::size_t(P) * bank
                        + std::size_t(r) * bank + std::size_t(bid0) * kBlockElems;
                    storeGlobal<Vector>(p1_inbox + rs_base0 + sh1 + e0, s1_0);
                    storeGlobal<Vector>(p2_inbox + rs_base0 + sh2 + e0, s2_0);
                    storeGlobal<Vector>(p3_inbox + rs_base0 + sh3 + e0, s3_0);
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx0, rs_ep0);
                }

                // Phase 1b: Stage 1 RS load + push + release (overlaps Stage 0 RS PCIe RTT).
                {
                    const float *in1 = input + std::size_t(bid1) * kBlockElems;
                    const Vector s1_1 = loadGlobal<Vector>(in1 + sh1 + e0);
                    const Vector s2_1 = loadGlobal<Vector>(in1 + sh2 + e0);
                    const Vector s3_1 = loadGlobal<Vector>(in1 + sh3 + e0);
                    const std::size_t rs_base1 = (rs_ep1 & 1u) * std::size_t(P) * bank
                        + std::size_t(r) * bank + std::size_t(bid1) * kBlockElems;
                    storeGlobal<Vector>(p1_inbox + rs_base1 + sh1 + e0, s1_1);
                    storeGlobal<Vector>(p2_inbox + rs_base1 + sh2 + e0, s2_1);
                    storeGlobal<Vector>(p3_inbox + rs_base1 + sh3 + e0, s3_1);
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx1, rs_ep1);
                }

                // Phase 2a: Stage 0 RS wait + ordered FP32 reduce + AG push + local output write.
                {
                    const std::size_t first0 = std::size_t(bid0) * kBlockElems;
                    const std::uint64_t ag_ep0 = rs_ep0 + 1u;
                    const Vector own_v = loadGlobal<Vector>(input + first0 + own_sh + e0);
                    bool rs_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid0) * layout.flag_stride;
                        rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep0, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(rs_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;
#endif
                    const float *own_rs = own.inbox + (rs_ep0 & 1u) * std::size_t(P) * bank + first0 + own_sh;
                    const Vector v0 = (r == 0) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(0) * bank + e0));
                    const Vector v1 = (r == 1) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(1) * bank + e0));
                    const Vector v2 = (r == 2) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(2) * bank + e0));
                    const Vector v3 = (r == 3) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(3) * bank + e0));
                    const Vector red{
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
                    const std::size_t ag_base0 = (ag_ep0 & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first0 + own_sh;
                    storeGlobal<Vector>(p1_inbox + ag_base0 + e0, red);
                    storeGlobal<Vector>(p2_inbox + ag_base0 + e0, red);
                    storeGlobal<Vector>(p3_inbox + ag_base0 + e0, red);
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx0, ag_ep0);
                    storeGlobal<Vector>(output + first0 + own_sh + e0, red);
                }

                // Phase 2b: Stage 1 RS wait + ordered FP32 reduce + AG push + local output write.
                {
                    const std::size_t first1 = std::size_t(bid1) * kBlockElems;
                    const std::uint64_t ag_ep1 = rs_ep1 + 1u;
                    const Vector own_v = loadGlobal<Vector>(input + first1 + own_sh + e0);
                    bool rs_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid1) * layout.flag_stride;
                        rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep1, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(rs_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;
#endif
                    const float *own_rs = own.inbox + (rs_ep1 & 1u) * std::size_t(P) * bank + first1 + own_sh;
                    const Vector v0 = (r == 0) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(0) * bank + e0));
                    const Vector v1 = (r == 1) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(1) * bank + e0));
                    const Vector v2 = (r == 2) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(2) * bank + e0));
                    const Vector v3 = (r == 3) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(3) * bank + e0));
                    const Vector red{
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
                    const std::size_t ag_base1 = (ag_ep1 & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first1 + own_sh;
                    storeGlobal<Vector>(p1_inbox + ag_base1 + e0, red);
                    storeGlobal<Vector>(p2_inbox + ag_base1 + e0, red);
                    storeGlobal<Vector>(p3_inbox + ag_base1 + e0, red);
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx1, ag_ep1);
                    storeGlobal<Vector>(output + first1 + own_sh + e0, red);
                }

                // Phase 3a: Stage 0 AG wait + overlapped uncached reads + output stores.
                {
                    const std::size_t first0 = std::size_t(bid0) * kBlockElems;
                    const std::uint64_t ag_ep0 = rs_ep0 + 1u;
                    bool ag_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid0) * layout.flag_stride;
                        ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep0, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(ag_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
#endif
                    const float *own_ag = own.inbox + (ag_ep0 & 1u) * std::size_t(P) * bank + first0;
                    const Vector r1 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p1) * bank + sh1 + e0));
                    const Vector r2 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p2) * bank + sh2 + e0));
                    const Vector r3 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p3) * bank + sh3 + e0));
                    storeGlobal<Vector>(output + first0 + sh1 + e0, r1);
                    storeGlobal<Vector>(output + first0 + sh2 + e0, r2);
                    storeGlobal<Vector>(output + first0 + sh3 + e0, r3);
                }

                // Phase 3b: Stage 1 AG wait + overlapped uncached reads + output stores.
                {
                    const std::size_t first1 = std::size_t(bid1) * kBlockElems;
                    const std::uint64_t ag_ep1 = rs_ep1 + 1u;
                    bool ag_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid1) * layout.flag_stride;
                        ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep1, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(ag_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
#endif
                    const float *own_ag = own.inbox + (ag_ep1 & 1u) * std::size_t(P) * bank + first1;
                    const Vector r1 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p1) * bank + sh1 + e0));
                    const Vector r2 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p2) * bank + sh2 + e0));
                    const Vector r3 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p3) * bank + sh3 + e0));
                    storeGlobal<Vector>(output + first1 + sh1 + e0, r1);
                    storeGlobal<Vector>(output + first1 + sh2 + e0, r2);
                    storeGlobal<Vector>(output + first1 + sh3 + e0, r3);
                }
            }
            else
            {
                // COLD PATH: dynamic partial live_rows (< rows) inside a captured graph.
                // Non-unrolled scalar-element loop keeps register & code footprint minimal (`0` spills).
                #pragma clang loop unroll(disable)
                for (int st = 0; st < 2; ++st)
                {
                    const unsigned bid = (st == 0) ? bid0 : bid1;
                    const std::size_t first = std::size_t(bid) * kBlockElems;
                    const std::size_t fidx = (st == 0) ? fidx0 : fidx1;
                    const std::uint64_t rs_ep = (st == 0) ? rs_ep0 : rs_ep1;
                    const std::uint64_t ag_ep = rs_ep + 1u;
                    const std::size_t rs_base = (rs_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first;
                    if (first < live_elements)
                    {
                        #pragma clang loop unroll(disable)
                        for (unsigned c = 0u; c < 4u; ++c)
                        {
                            const unsigned off = e0 + c;
                            if (first + sh1 + off < live_elements)
                                storeGlobal<float>(p1_inbox + rs_base + sh1 + off, input[first + sh1 + off]);
                            if (first + sh2 + off < live_elements)
                                storeGlobal<float>(p2_inbox + rs_base + sh2 + off, input[first + sh2 + off]);
                            if (first + sh3 + off < live_elements)
                                storeGlobal<float>(p3_inbox + rs_base + sh3 + off, input[first + sh3 + off]);
                        }
                    }
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx, rs_ep);

                    bool rs_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                        rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(rs_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;
#endif
                    const float *own_rs = own.inbox + (rs_ep & 1u) * std::size_t(P) * bank + first + own_sh;
                    const std::size_t ag_base = (ag_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first + own_sh;
                    if (first + own_sh + e0 < live_elements)
                    {
                        #pragma clang loop unroll(disable)
                        for (unsigned c = 0u; c < 4u; ++c)
                        {
                            const unsigned off = e0 + c;
                            const std::size_t idx = first + own_sh + off;
                            if (idx < live_elements)
                            {
                                const float ov = input[idx];
                                const float f0 = (r == 0) ? ov : loadGlobalVolatile(own_rs + std::size_t(0) * bank + off);
                                const float f1 = (r == 1) ? ov : loadGlobalVolatile(own_rs + std::size_t(1) * bank + off);
                                const float f2 = (r == 2) ? ov : loadGlobalVolatile(own_rs + std::size_t(2) * bank + off);
                                const float f3 = (r == 3) ? ov : loadGlobalVolatile(own_rs + std::size_t(3) * bank + off);
                                const float s = __fadd_rn(__fadd_rn(__fadd_rn(f0, f1), f2), f3);
                                storeGlobal<float>(p1_inbox + ag_base + off, s);
                                storeGlobal<float>(p2_inbox + ag_base + off, s);
                                storeGlobal<float>(p3_inbox + ag_base + off, s);
                                output[idx] = s;
                            }
                        }
                    }
#if defined(__GFX9__) && defined(__clang__)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (tid < 4u)
                        releaseGlobalEpoch(my_release_flag + fidx, ag_ep);

                    bool ag_aborted = false;
                    if (tid < 4u && static_cast<int>(tid) != r)
                    {
                        const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                        ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep, binding.abort);
                    }
#if defined(__GFX9__) && defined(__clang__)
                    if (__ballot(ag_aborted) != 0ull) return;
#else
                    if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
#endif
                    if (first < live_elements)
                    {
                        const float *own_ag = own.inbox + (ag_ep & 1u) * std::size_t(P) * bank + first;
                        #pragma clang loop unroll(disable)
                        for (unsigned c = 0u; c < 4u; ++c)
                        {
                            const unsigned off = e0 + c;
                            if (first + sh1 + off < live_elements)
                                output[first + sh1 + off] = loadGlobalVolatile(own_ag + std::size_t(p1) * bank + sh1 + off);
                            if (first + sh2 + off < live_elements)
                                output[first + sh2 + off] = loadGlobalVolatile(own_ag + std::size_t(p2) * bank + sh2 + off);
                            if (first + sh3 + off < live_elements)
                                output[first + sh3 + off] = loadGlobalVolatile(own_ag + std::size_t(p3) * bank + sh3 + off);
                        }
                    }
                }
            }

            if (bid0 == 0u && tid == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(
                        (live_elements * sizeof(float) * 2u * std::size_t(P - 1)) / std::size_t(P)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        (2u * std::size_t(gridDim.x) * 2u + tr_blocks) * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }

        /**
         * @brief 4-Wave (256-thread, 4,096-float/CTA) Mode 1 (+0) ReduceScatter + AllGather for P == 4.
         *
         * Coalesces 4 contiguous Mode-1 blocks (`sub0 = bid * 4 .. sub0 + 3`) per CTA so all 4 waves on
         * a CU emit contiguous 4 KB P2P write bursts per peer and slash remote PCIe epoch atomics and
         * uncached polling streams by 4x (`5` CTAs at `M = 8`, `10` CTAs at `M = 16` for `H = 2560`).
         * Uses `ldsOnlyBarrier()` for epoch/abort joins and `vmBarrier()` before flag releases, keeps
         * all 4 sub-block self epochs synchronized on exit for arbitrary interleaved Mode 1/2/3 & M=1
         * launches, and preserves bit-exact ascending rank-order FP32 addition `((v0 + v1) + v2) + v3`.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushFourWaveRSAGP4FP32Kernel(PeerPushBinding binding, const float *__restrict__ input,
            float *__restrict__ output, const std::int32_t *__restrict__ live_rows,
            std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            constexpr unsigned kBlockElems = 4u * static_cast<unsigned>(PeerPushLayout::elements_per_block); // 4,096 floats
            constexpr unsigned kShardElems = kBlockElems / 4u;                                              // 1,024 floats
            static_assert(kShardElems == PeerPushLayout::threads * 4u);

            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const unsigned bid = blockIdx.x;
            const unsigned sub0 = bid * 4u;
            const unsigned tid = threadIdx.x;
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const std::size_t fidx0 = (std::size_t(r) * layout.blocks + sub0) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();
            const std::size_t first = std::size_t(bid) * kBlockElems;
            const std::size_t live_elements = std::size_t(live) * columns;
            if (first >= live_elements) return;
            const unsigned rem_sub =
                (sub0 + 4u <= layout.blocks) ? 4u : static_cast<unsigned>(layout.blocks - sub0);

            __shared__ PeerPushEpochState s_ep;
            __shared__ int shared_aborted;

            // 1. Issue all 10 uncached Mode 1 epoch words (4 sub-block epochs + 4 last_other + Mode 2/3)
            //    in ONE parallel RTT on wave-0 lanes 0..9, overlapped with peer pointers & RS loads.
            std::uint64_t flag_word = 0u;
            if (tid < 10u)
            {
                std::size_t off = fidx0;
                if (tid < 4u)
                    off = (std::size_t(r) * layout.blocks + (sub0 + ((tid < rem_sub) ? tid : 0u))) * layout.flag_stride;
                else if (tid < 8u)
                    off = (std::size_t(r) * layout.blocks +
                           (sub0 + (((tid - 4u) < rem_sub) ? (tid - 4u) : 0u))) * layout.flag_stride + 7u;
                else if (tid == 8u)
                    off = own_blk0_line + 1u;
                else
                    off = own_blk0_line + 5u;
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            float *const p1_inbox = binding.endpoints[p1].inbox;
            float *const p2_inbox = binding.endpoints[p2].inbox;
            float *const p3_inbox = binding.endpoints[p3].inbox;
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;

            const std::size_t bank = layout.bank_elements;
            const unsigned e0 = tid * 4u;
            const unsigned own_sh = static_cast<unsigned>(r) * kShardElems;
            const unsigned sh1 = static_cast<unsigned>(p1) * kShardElems;
            const unsigned sh2 = static_cast<unsigned>(p2) * kShardElems;
            const unsigned sh3 = static_cast<unsigned>(p3) * kShardElems;
            const bool block_full = (first + kBlockElems <= live_elements);

            // Overlap RS input loads with the uncached Mode 1 epoch flag RTT.
            Vector s1{}, s2{}, s3{};
            if (__builtin_expect(block_full, 1))
            {
                const float *in_blk = input + first;
                s1 = loadGlobal<Vector>(in_blk + sh1 + e0);
                s2 = loadGlobal<Vector>(in_blk + sh2 + e0);
                s3 = loadGlobal<Vector>(in_blk + sh3 + e0);
            }

            // 2. Resolve Mode 1 epoch across all 4 owned sub-blocks on wave 0 (width=16 works on wave32 & wave64).
            if (tid < 16u)
            {
                const std::uint64_t p0_ep = __shfl(flag_word, 0, 16);
                const std::uint64_t p1_ep = __shfl(flag_word, 1, 16);
                const std::uint64_t p2_ep = __shfl(flag_word, 2, 16);
                const std::uint64_t p3_ep = __shfl(flag_word, 3, 16);
                const std::uint64_t l0 = __shfl(flag_word, 4, 16);
                const std::uint64_t l1 = __shfl(flag_word, 5, 16);
                const std::uint64_t l2 = __shfl(flag_word, 6, 16);
                const std::uint64_t l3 = __shfl(flag_word, 7, 16);
                const std::uint64_t cur_other = __shfl(flag_word, 8, 16) + __shfl(flag_word, 9, 16);
                if (tid == 0u)
                {
                    const std::uint64_t m01 = (p0_ep >= p1_ep) ? p0_ep : p1_ep;
                    const std::uint64_t m23 = (p2_ep >= p3_ep) ? p2_ep : p3_ep;
                    const std::uint64_t base_ep = (m01 >= m23) ? m01 : m23;
                    if (base_ep + 1u == 0u || base_ep + 2u == 0u || base_ep + 3u == 0u)
                        __builtin_trap();
                    s_ep.epoch = base_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition =
                        (l0 != cur_other || l1 != cur_other || l2 != cur_other || l3 != cur_other) ? 1 : 0;
                }
            }
            ldsOnlyBarrier();

            std::uint64_t rs_ep = s_ep.epoch;
            const bool did_transition = (s_ep.did_transition != 0);
            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = rs_ep;
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + fidx0, enter_ep);
                bool tr_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    tr_aborted = waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                }
                if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
                if (tid < rem_sub)
                    storeGlobalVolatile(
                        own.flags + (std::size_t(r) * layout.blocks + (sub0 + tid)) * layout.flag_stride + 7u,
                        s_ep.cur_other);
                rs_ep = enter_ep + 1u;
            }
            const std::uint64_t ag_ep = rs_ep + 1u;

            if (__builtin_expect(block_full, 1))
            {
                // Phase 1: RS push (4 KB contiguous burst per peer) -> vmBarrier -> peer RS flag release.
                const std::size_t rs_base = (rs_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first;
                storeUncachedRemote<Vector>(p1_inbox + rs_base + sh1 + e0, s1);
                storeUncachedRemote<Vector>(p2_inbox + rs_base + sh2 + e0, s2);
                storeUncachedRemote<Vector>(p3_inbox + rs_base + sh3 + e0, s3);
                vmBarrier();
                if (tid < 4u && static_cast<int>(tid) != r)
                    releaseGlobalEpoch(my_release_flag + fidx0, rs_ep);

                // Overlap own-shard FP32 load with peer RS flag arrival.
                const Vector own_v = loadGlobal<Vector>(input + first + own_sh + e0);
                bool rs_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep, binding.abort);
                }
                if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;

                // Phase 2: Exact ascending-rank FP32 reduce + AG push -> vmBarrier -> AG flag release.
                const float *own_rs = own.inbox + (rs_ep & 1u) * std::size_t(P) * bank + first + own_sh;
                const Vector v0 = (r == 0) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(0) * bank + e0));
                const Vector v1 = (r == 1) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(1) * bank + e0));
                const Vector v2 = (r == 2) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(2) * bank + e0));
                const Vector v3 = (r == 3) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(3) * bank + e0));
                const Vector red{
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                    __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
                const std::size_t ag_base = (ag_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first + own_sh;
                storeUncachedRemote<Vector>(p1_inbox + ag_base + e0, red);
                storeUncachedRemote<Vector>(p2_inbox + ag_base + e0, red);
                storeUncachedRemote<Vector>(p3_inbox + ag_base + e0, red);
                vmBarrier();
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + fidx0, ag_ep);
                storeGlobal<Vector>(output + first + own_sh + e0, red);

                // Phase 3: Wait AG arrival -> sync sub-block 1..3 self epochs -> overlapped AG reads & output writes.
                bool ag_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep, binding.abort);
                }
                if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
                if (tid >= 1u && tid < rem_sub)
                    storeGlobalVolatile(
                        own.flags + (std::size_t(r) * layout.blocks + (sub0 + tid)) * layout.flag_stride, ag_ep);

                const float *own_ag = own.inbox + (ag_ep & 1u) * std::size_t(P) * bank + first;
                const Vector r1 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p1) * bank + sh1 + e0));
                const Vector r2 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p2) * bank + sh2 + e0));
                const Vector r3 = loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p3) * bank + sh3 + e0));
                storeGlobal<Vector>(output + first + sh1 + e0, r1);
                storeGlobal<Vector>(output + first + sh2 + e0, r2);
                storeGlobal<Vector>(output + first + sh3 + e0, r3);
            }
            else if (__builtin_expect((live_elements & 3u) == 0u, 1))
            {
                // Vectorized tail superblock (`live_elements` multiple of 4, e.g. dynamic decode widths
                // `M = 6, 7, 9..15` at `H = 2560`, or aligned partial `live_rows`).
                const std::size_t rs_base = (rs_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first;
                const float *in_blk = input + first;
                if (first + sh1 + e0 < live_elements)
                    storeUncachedRemote<Vector>(p1_inbox + rs_base + sh1 + e0, loadGlobal<Vector>(in_blk + sh1 + e0));
                if (first + sh2 + e0 < live_elements)
                    storeUncachedRemote<Vector>(p2_inbox + rs_base + sh2 + e0, loadGlobal<Vector>(in_blk + sh2 + e0));
                if (first + sh3 + e0 < live_elements)
                    storeUncachedRemote<Vector>(p3_inbox + rs_base + sh3 + e0, loadGlobal<Vector>(in_blk + sh3 + e0));
                vmBarrier();
                if (tid < 4u && static_cast<int>(tid) != r)
                    releaseGlobalEpoch(my_release_flag + fidx0, rs_ep);

                const bool own_active = (first + own_sh + e0 < live_elements);
                Vector own_v{};
                if (own_active)
                    own_v = loadGlobal<Vector>(in_blk + own_sh + e0);
                bool rs_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep, binding.abort);
                }
                if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;

                if (own_active)
                {
                    const float *own_rs = own.inbox + (rs_ep & 1u) * std::size_t(P) * bank + first + own_sh;
                    const Vector v0 = (r == 0) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(0) * bank + e0));
                    const Vector v1 = (r == 1) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(1) * bank + e0));
                    const Vector v2 = (r == 2) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(2) * bank + e0));
                    const Vector v3 = (r == 3) ? own_v : loadUncachedInbox(reinterpret_cast<const Vector *>(own_rs + std::size_t(3) * bank + e0));
                    const Vector red{
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[0], v1[0]), v2[0]), v3[0]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[1], v1[1]), v2[1]), v3[1]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[2], v1[2]), v2[2]), v3[2]),
                        __fadd_rn(__fadd_rn(__fadd_rn(v0[3], v1[3]), v2[3]), v3[3])};
                    const std::size_t ag_base = (ag_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first + own_sh;
                    storeUncachedRemote<Vector>(p1_inbox + ag_base + e0, red);
                    storeUncachedRemote<Vector>(p2_inbox + ag_base + e0, red);
                    storeUncachedRemote<Vector>(p3_inbox + ag_base + e0, red);
                    storeGlobal<Vector>(output + first + own_sh + e0, red);
                }
                vmBarrier();
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + fidx0, ag_ep);

                bool ag_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep, binding.abort);
                }
                if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
                if (tid >= 1u && tid < rem_sub)
                    storeGlobalVolatile(
                        own.flags + (std::size_t(r) * layout.blocks + (sub0 + tid)) * layout.flag_stride, ag_ep);

                const float *own_ag = own.inbox + (ag_ep & 1u) * std::size_t(P) * bank + first;
                if (first + sh1 + e0 < live_elements)
                    storeGlobal<Vector>(output + first + sh1 + e0,
                        loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p1) * bank + sh1 + e0)));
                if (first + sh2 + e0 < live_elements)
                    storeGlobal<Vector>(output + first + sh2 + e0,
                        loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p2) * bank + sh2 + e0)));
                if (first + sh3 + e0 < live_elements)
                    storeGlobal<Vector>(output + first + sh3 + e0,
                        loadUncachedInbox(reinterpret_cast<const Vector *>(own_ag + std::size_t(p3) * bank + sh3 + e0)));
            }
            else
            {
                // COLD PATH: unaligned odd-column partial live_elements inside a captured graph.
                const std::size_t rs_base = (rs_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first;
                if (first < live_elements)
                {
                    #pragma clang loop unroll(disable)
                    for (unsigned c = 0u; c < 4u; ++c)
                    {
                        const unsigned off = e0 + c;
                        if (first + sh1 + off < live_elements)
                            storeGlobal<float>(p1_inbox + rs_base + sh1 + off, input[first + sh1 + off]);
                        if (first + sh2 + off < live_elements)
                            storeGlobal<float>(p2_inbox + rs_base + sh2 + off, input[first + sh2 + off]);
                        if (first + sh3 + off < live_elements)
                            storeGlobal<float>(p3_inbox + rs_base + sh3 + off, input[first + sh3 + off]);
                    }
                }
                vmBarrier();
                if (tid < 4u && static_cast<int>(tid) != r)
                    releaseGlobalEpoch(my_release_flag + fidx0, rs_ep);

                bool rs_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    rs_aborted = waitPeerEpochSystem(own.flags + index, rs_ep, binding.abort);
                }
                if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;

                const float *own_rs = own.inbox + (rs_ep & 1u) * std::size_t(P) * bank + first + own_sh;
                const std::size_t ag_base = (ag_ep & 1u) * std::size_t(P) * bank + std::size_t(r) * bank + first + own_sh;
                if (first + own_sh + e0 < live_elements)
                {
                    #pragma clang loop unroll(disable)
                    for (unsigned c = 0u; c < 4u; ++c)
                    {
                        const unsigned off = e0 + c;
                        const std::size_t idx = first + own_sh + off;
                        if (idx < live_elements)
                        {
                            const float ov = input[idx];
                            const float f0 = (r == 0) ? ov : loadGlobalVolatile(own_rs + std::size_t(0) * bank + off);
                            const float f1 = (r == 1) ? ov : loadGlobalVolatile(own_rs + std::size_t(1) * bank + off);
                            const float f2 = (r == 2) ? ov : loadGlobalVolatile(own_rs + std::size_t(2) * bank + off);
                            const float f3 = (r == 3) ? ov : loadGlobalVolatile(own_rs + std::size_t(3) * bank + off);
                            const float s = __fadd_rn(__fadd_rn(__fadd_rn(f0, f1), f2), f3);
                            storeGlobal<float>(p1_inbox + ag_base + off, s);
                            storeGlobal<float>(p2_inbox + ag_base + off, s);
                            storeGlobal<float>(p3_inbox + ag_base + off, s);
                            output[idx] = s;
                        }
                    }
                }
                vmBarrier();
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + fidx0, ag_ep);

                bool ag_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + sub0) * layout.flag_stride;
                    ag_aborted = waitPeerEpochSystem(own.flags + index, ag_ep, binding.abort);
                }
                if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
                if (tid >= 1u && tid < rem_sub)
                    storeGlobalVolatile(
                        own.flags + (std::size_t(r) * layout.blocks + (sub0 + tid)) * layout.flag_stride, ag_ep);

                if (first < live_elements)
                {
                    const float *own_ag = own.inbox + (ag_ep & 1u) * std::size_t(P) * bank + first;
                    #pragma clang loop unroll(disable)
                    for (unsigned c = 0u; c < 4u; ++c)
                    {
                        const unsigned off = e0 + c;
                        if (first + sh1 + off < live_elements)
                            output[first + sh1 + off] = loadGlobalVolatile(own_ag + std::size_t(p1) * bank + sh1 + off);
                        if (first + sh2 + off < live_elements)
                            output[first + sh2 + off] = loadGlobalVolatile(own_ag + std::size_t(p2) * bank + sh2 + off);
                        if (first + sh3 + off < live_elements)
                            output[first + sh3 + off] = loadGlobalVolatile(own_ag + std::size_t(p3) * bank + sh3 + off);
                    }
                }
            }

            if (bid == 0u && tid == 0u)
            {
                const std::size_t active_blocks = (live_elements + kBlockElems - 1u) / kBlockElems;
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(
                        (live_elements * sizeof(float) * 2u * std::size_t(P - 1)) / std::size_t(P)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        (did_transition ? 3u : 2u) * active_blocks * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }

        /**
         * @brief Direct-push rooted FP32 sum reduction in exact ascending rank order.
         *
         * Mode 1 (+0 epoch). Non-root ranks push their live slice to root's uncached
         * inbox, release their flag, and wait for root's completion ack so every Mode 1
         * op retires symmetrically with zero `epoch - 1` pre-wait on subsequent calls.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushReduceFP32Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t first = std::size_t(blockIdx.x) * layout.elements_per_block;
            const std::size_t count = first < total_elements ? min(layout.elements_per_block, total_elements - first) : 0;
            const std::size_t vectors = count / 4;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1) * std::size_t(layout.participants) * layout.bank_elements;
            bool aborted = false;
            if (binding.rank != root)
            {
                const std::size_t send_offset = slot + std::size_t(binding.rank) * layout.bank_elements + first;
                float *root_inbox = peerInboxPtr(binding.endpoints, cached_inboxes, root);
                if (threadIdx.x < vectors)
                {
                    const Vector value = loadVector(input + first + 4 * threadIdx.x);
                    *reinterpret_cast<Vector *>(root_inbox + send_offset + 4 * threadIdx.x) = value;
                }
                if (4 * vectors + threadIdx.x < count)
                {
                    const auto i = 4 * vectors + threadIdx.x;
                    root_inbox[send_offset + i] = input[first + i];
                }
                __syncthreads();
                if (threadIdx.x == 0)
                    *reinterpret_cast<volatile std::uint64_t *>(own.flags + flag_index) = epoch;
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                    if (peer != binding.rank)
                        __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch,
                            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                // Wait for root's post-reduction ack (symmetric completion invariant).
                if (threadIdx.x == 0)
                {
                    const auto root_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + root_idx, epoch, binding.abort))
                        aborted = true;
                }
                (void)blockJoinAbort(aborted, 1, shared_aborted);
                return;
            }

            // Root participant: acquire every non-root contribution, fold in rank order, and ack.
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != root)
                {
                    const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, layout.participants, shared_aborted)) return;
            if (threadIdx.x < vectors)
            {
                const auto i = first + 4 * threadIdx.x;
                const Vector own_vec = loadVector(input + i);
                const float *inbox_slot = own.inbox + slot + i;
                const auto loadRemote = [inbox_slot, bank = layout.bank_elements](int p) -> Vector {
                    return *reinterpret_cast<const volatile Vector *>(inbox_slot + std::size_t(p) * bank);
                };
                Vector sum = (0 == root) ? own_vec : loadRemote(0);
                Vector cur = (1 == root) ? own_vec : loadRemote(1);
                for (int peer = 1; peer < layout.participants; ++peer)
                {
                    Vector next{};
                    if (peer + 1 < layout.participants)
                        next = ((peer + 1) == root) ? own_vec : loadRemote(peer + 1);
                    sum[0] = __fadd_rn(sum[0], cur[0]);
                    sum[1] = __fadd_rn(sum[1], cur[1]);
                    sum[2] = __fadd_rn(sum[2], cur[2]);
                    sum[3] = __fadd_rn(sum[3], cur[3]);
                    cur = next;
                }
                storeVector(output + i, sum);
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = first + 4 * vectors + threadIdx.x;
                float sum = root == 0 ? input[i] : own.inbox[slot + i];
                for (int peer = 1; peer < layout.participants; ++peer)
                    sum = __fadd_rn(sum, peer == root ? input[i] :
                        own.inbox[slot + std::size_t(peer) * layout.bank_elements + i]);
                output[i] = sum;
            }
            __syncthreads();
            if (threadIdx.x == 0) *reinterpret_cast<volatile std::uint64_t *>(own.flags + flag_index) = epoch;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != root)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch,
                        __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        /**
         * @brief Direct-push bit-exact 32-bit (FP32/INT32) rooted broadcast across an arbitrary P2P clique.
         *
         * Mode 1 (+0 epoch). Copies raw 32-bit words (`UInt4` / `uint32_t`) without FP instructions so
         * both FP32 (including sNaN/-0) and INT32 payloads are preserved bit-for-bit. Reuses each
         * block's existing 4,096 B 2-slot inbox slice across arbitrary chunk counts (0 extra VRAM)
         * with double-buffered pipelining and symmetric Mode 1 completion on exit.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushBroadcastFP32Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t total_chunks =
                (total_elements + PeerPushLayout::elements_per_block - 1u) / PeerPushLayout::elements_per_block;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t inbox_first = std::size_t(blockIdx.x) * layout.elements_per_block;
            const auto *in_u32 = reinterpret_cast<const std::uint32_t *>(input);
            auto *out_u32 = reinterpret_cast<std::uint32_t *>(output);

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch<true>(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const int P = layout.participants;
            const auto root_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
            std::size_t iter = 0u;
            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
            {
                if (iter > 0u)
                {
                    ++epoch;
                    if (epoch == 0u) __builtin_trap();
                }
                const bool is_last = (chunk + std::size_t(gridDim.x) >= total_chunks);
                const std::size_t slot = (epoch & 1u) * std::size_t(P) * layout.bank_elements;
                const std::size_t data_first = chunk * layout.elements_per_block;
                const std::size_t count = min(layout.elements_per_block, total_elements - data_first);
                const std::size_t vectors = count / 4u;
                bool aborted = false;

                if (binding.rank == root)
                {
                    const std::size_t send_offset = slot + std::size_t(root) * layout.bank_elements + inbox_first;
                    if (threadIdx.x < vectors)
                    {
                        const UInt4 value = loadUInt4(in_u32 + data_first + 4u * threadIdx.x);
                        const std::size_t vec_off = send_offset + 4u * threadIdx.x;
                        for (int s = 1; s < P; ++s)
                        {
                            const int peer = (root + s < P) ? (root + s) : (root + s - P);
                            storeGlobal(reinterpret_cast<std::uint32_t *>(
                                    peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + vec_off,
                                value);
                        }
                        if (out_u32 != in_u32) storeUInt4(out_u32 + data_first + 4u * threadIdx.x, value);
                    }
                    if (4u * vectors + threadIdx.x < count)
                    {
                        const auto i = 4u * vectors + threadIdx.x;
                        const std::uint32_t value = in_u32[data_first + i];
                        for (int s = 1; s < P; ++s)
                        {
                            const int peer = (root + s < P) ? (root + s) : (root + s - P);
                            storeGlobal(reinterpret_cast<std::uint32_t *>(
                                    peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + send_offset + i,
                                value);
                        }
                        if (out_u32 != in_u32) out_u32[data_first + i] = value;
                    }
                    __syncthreads();
                    for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                        if (peer != root)
                            releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
                    // Wait on chunk 0 (drains prior op & slot 0) and on final chunk (symmetric exit);
                    // pipeline intermediate chunks against (epoch - 1) for full 2-slot overlap.
                    if (iter == 0u || is_last || iter >= 2u)
                    {
                        const std::uint64_t wait_ep = (iter == 0u || is_last) ? epoch : (epoch - 1u);
                        for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                            if (peer != root)
                            {
                                const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                                if (waitPeerBroadcastEpochSystem(own.flags + index, wait_ep, binding.abort))
                                {
                                    aborted = true;
                                    break;
                                }
                            }
                        if (blockJoinAbort(aborted, P, shared_aborted)) return;
                    }
                }
                else
                {
                    if (threadIdx.x == 0u)
                    {
                        if (waitPeerBroadcastEpochSystem(own.flags + root_idx, epoch, binding.abort))
                            aborted = true;
                    }
                    if (blockJoinAbort(aborted, 1, shared_aborted)) return;
                    const std::size_t recv_offset = slot + std::size_t(root) * layout.bank_elements + inbox_first;
                    const auto *own_u32 = reinterpret_cast<const std::uint32_t *>(own.inbox) + recv_offset;
                    if (threadIdx.x < vectors)
                    {
                        const UInt4 value = loadUncachedInbox(reinterpret_cast<const UInt4 *>(own_u32 + 4u * threadIdx.x));
                        storeUInt4(out_u32 + data_first + 4u * threadIdx.x, value);
                    }
                    if (4u * vectors + threadIdx.x < count)
                    {
                        const auto i = 4u * vectors + threadIdx.x;
                        out_u32[data_first + i] = loadUncachedInbox(own_u32 + i);
                    }
                    __syncthreads();
                    if (!is_last)
                    {
                        if (threadIdx.x == 0u)
                            releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, root) + flag_index, epoch);
                    }
                    else
                    {
                        for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                            if (peer != binding.rank)
                                releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
                    }
                }
            }
            if (threadIdx.x == 0u)
                storeGlobalVolatile(own.flags + flag_index, epoch);
        }

        /**
         * @brief Direct-push bit-exact packed multi-field 32-bit broadcast in one Mode 1 CTA.
         *
         * Collapses up to 8 small non-contiguous INT32/FP32 buffers (total <= 512 words)
         * into one Mode 1 Block-0 epoch across an arbitrary P2P clique.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushBroadcastPackedKernel(PeerPushBinding binding,
            PeerPushPackedBroadcastPacket packet, int root)
        {
            const auto layout = binding.layout;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks) * layout.flag_stride;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch<true>(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1) * std::size_t(layout.participants) * layout.bank_elements;
            bool aborted = false;
            if (binding.rank == root)
            {
                const std::size_t send_offset = slot + std::size_t(root) * layout.bank_elements;
                for (std::uint32_t f = 0u; f < packet.field_count; ++f)
                {
                    const auto &field = packet.fields[f];
                    const auto *src_u32 = static_cast<const std::uint32_t *>(field.send_ptr);
                    auto *dst_u32 = static_cast<std::uint32_t *>(field.recv_ptr);
                    for (std::uint32_t w = threadIdx.x; w < field.words; w += blockDim.x)
                    {
                        const std::uint32_t value = src_u32[w];
                        const std::size_t off = send_offset + std::size_t(field.offset_words) + w;
                        for (int s = 1; s < layout.participants; ++s)
                        {
                            const int peer = (root + s < layout.participants)
                                ? (root + s) : (root + s - layout.participants);
                            storeGlobal(reinterpret_cast<std::uint32_t *>(
                                    peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + off,
                                value);
                        }
                        if (dst_u32 != src_u32) dst_u32[w] = value;
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0) storeGlobalVolatile(own.flags + flag_index, epoch);
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                    if (peer != root)
                        releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                    if (peer != root)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks) * layout.flag_stride;
                        if (waitPeerBroadcastEpochSystem(own.flags + index, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                (void)blockJoinAbort(aborted, layout.participants, shared_aborted);
                return;
            }

            if (threadIdx.x == 0)
            {
                const auto root_idx = (std::size_t(root) * layout.blocks) * layout.flag_stride;
                if (waitPeerBroadcastEpochSystem(own.flags + root_idx, epoch, binding.abort))
                    aborted = true;
            }
            if (blockJoinAbort(aborted, 1, shared_aborted)) return;
            const auto *own_u32 = reinterpret_cast<const std::uint32_t *>(own.inbox) +
                slot + std::size_t(root) * layout.bank_elements;
            for (std::uint32_t f = 0u; f < packet.field_count; ++f)
            {
                const auto &field = packet.fields[f];
                auto *dst_u32 = static_cast<std::uint32_t *>(field.recv_ptr);
                for (std::uint32_t w = threadIdx.x; w < field.words; w += blockDim.x)
                    dst_u32[w] = loadUncachedInbox(own_u32 + std::size_t(field.offset_words) + w);
            }
            __syncthreads();
            if (threadIdx.x == 0)
                storeGlobalVolatile(own.flags + flag_index, epoch);
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != binding.rank)
                    releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
        }

        using Half4Bits = std::uint32_t __attribute__((ext_vector_type(2)));

        union Half4Pack
        {
            __half h[4];
            Half4Bits u;
        };

        /** @brief Load four contiguous FP16 values with scalar fallback for unaligned bases. */
        __device__ __forceinline__ Half4Pack loadHalf4(const __half *p)
        {
            Half4Pack out;
            if ((reinterpret_cast<std::uintptr_t>(p) & 7) == 0)
                out.u = *reinterpret_cast<const Half4Bits *>(p);
            else
                for (int i = 0; i < 4; ++i) out.h[i] = p[i];
            return out;
        }

        /** @brief Store four contiguous FP16 values with scalar fallback for unaligned bases. */
        __device__ __forceinline__ void storeHalf4(__half *p, Half4Pack v)
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 7) == 0)
                *reinterpret_cast<Half4Bits *>(p) = v.u;
            else
                for (int i = 0; i < 4; ++i) p[i] = v.h[i];
        }

        /**
         * @brief Direct-push FP16 allreduce sum in exact ascending rank order.
         *
         * Uses the same fixed block ranges and double-buffered uncached inbox as
         * peerPushFP32Kernel (8-byte uint2 = 4 halfs per thread, halving PCIe bytes).
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushFP16Kernel(PeerPushBinding binding, const __half *input, __half *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t first = std::size_t(blockIdx.x) * layout.elements_per_block;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t count = first < live_elements ? min(layout.elements_per_block, live_elements - first) : 0;
            const std::size_t vectors = count / 4;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1) * std::size_t(layout.participants) * layout.bank_elements;
            const std::size_t send_offset = slot + std::size_t(binding.rank) * layout.bank_elements + first;

            Half4Pack own_vec{};
            __half own_scalar{};
            if (threadIdx.x < vectors)
            {
                own_vec = loadHalf4(input + first + 4 * threadIdx.x);
                const std::size_t vec_off = send_offset + 4 * threadIdx.x;
                for (int s = 1; s < layout.participants; ++s)
                {
                    const int peer = (binding.rank + s < layout.participants)
                        ? (binding.rank + s) : (binding.rank + s - layout.participants);
                    *reinterpret_cast<Half4Bits *>(reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + vec_off) = own_vec.u;
                }
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = 4 * vectors + threadIdx.x;
                own_scalar = input[first + i];
                for (int s = 1; s < layout.participants; ++s)
                {
                    const int peer = (binding.rank + s < layout.participants)
                        ? (binding.rank + s) : (binding.rank + s - layout.participants);
                    reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer))[send_offset + i] = own_scalar;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) *reinterpret_cast<volatile std::uint64_t *>(own.flags + flag_index) = epoch;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != binding.rank)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch,
                        __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            bool aborted = false;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != binding.rank)
                {
                    const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, layout.participants, shared_aborted)) return;

            if (threadIdx.x < vectors)
            {
                const auto i = first + 4 * threadIdx.x;
                const auto *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + i;
                auto loadPeer = [&](int p) -> Half4Pack {
                    if (p == binding.rank) return own_vec;
                    Half4Pack v;
                    v.u = *reinterpret_cast<const volatile Half4Bits *>(own_h + std::size_t(p) * layout.bank_elements);
                    return v;
                };
                Half4Pack sum = loadPeer(0);
                Half4Pack cur = loadPeer(1);
                for (int peer = 1; peer < layout.participants; ++peer)
                {
                    Half4Pack next{};
                    if (peer + 1 < layout.participants)
                        next = loadPeer(peer + 1);
                    #pragma unroll
                    for (int component = 0; component < 4; ++component)
                        sum.h[component] = __hadd(sum.h[component], cur.h[component]);
                    cur = next;
                }
                storeHalf4(output + i, sum);
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = first + 4 * vectors + threadIdx.x;
                const volatile __half *own_h = reinterpret_cast<const volatile __half *>(own.inbox);
                __half sum = binding.rank == 0 ? own_scalar : static_cast<__half>(own_h[slot + i]);
                for (int peer = 1; peer < layout.participants; ++peer)
                {
                    const __half value = peer == binding.rank ? own_scalar
                        : static_cast<__half>(own_h[slot + std::size_t(peer) * layout.bank_elements + i]);
                    sum = __hadd(sum, value);
                }
                output[i] = sum;
            }
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                if (payload_bytes) atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                if (metadata_bytes) atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * (layout.participants - 1)));
            }
        }

        /**
         * @brief Fused FP32->FP16->rank-ordered-sum->FP32 direct-push allreduce.
         *
         * Preserves bit-exact FP16 transport arithmetic (__float2half -> __hadd
         * in ascending rank order -> __half2float) while eliminating two separate
         * cast kernel launches and FP16 scratch reads/writes.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushFP32ViaFP16Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t first = std::size_t(blockIdx.x) * layout.elements_per_block;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t count = first < live_elements ? min(layout.elements_per_block, live_elements - first) : 0;
            const std::size_t vectors = count / 4;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1) * std::size_t(layout.participants) * layout.bank_elements;
            const std::size_t send_offset = slot + std::size_t(binding.rank) * layout.bank_elements + first;

            Half4Pack own_vec{};
            __half own_scalar{};
            if (threadIdx.x < vectors)
            {
                const Vector vf = loadVector(input + first + 4 * threadIdx.x);
                #pragma unroll
                for (int component = 0; component < 4; ++component)
                    own_vec.h[component] = __float2half(vf[component]);
                const std::size_t vec_off = send_offset + 4 * threadIdx.x;
                for (int s = 1; s < layout.participants; ++s)
                {
                    const int peer = (binding.rank + s < layout.participants)
                        ? (binding.rank + s) : (binding.rank + s - layout.participants);
                    *reinterpret_cast<Half4Bits *>(reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + vec_off) = own_vec.u;
                }
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = 4 * vectors + threadIdx.x;
                own_scalar = __float2half(input[first + i]);
                for (int s = 1; s < layout.participants; ++s)
                {
                    const int peer = (binding.rank + s < layout.participants)
                        ? (binding.rank + s) : (binding.rank + s - layout.participants);
                    reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer))[send_offset + i] = own_scalar;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) *reinterpret_cast<volatile std::uint64_t *>(own.flags + flag_index) = epoch;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != binding.rank)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch,
                        __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            bool aborted = false;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                if (peer != binding.rank)
                {
                    const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, layout.participants, shared_aborted)) return;

            if (threadIdx.x < vectors)
            {
                const auto i = first + 4 * threadIdx.x;
                const auto *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + i;
                auto loadPeer = [&](int p) -> Half4Pack {
                    if (p == binding.rank) return own_vec;
                    Half4Pack v;
                    v.u = *reinterpret_cast<const volatile Half4Bits *>(own_h + std::size_t(p) * layout.bank_elements);
                    return v;
                };
                Half4Pack sum = loadPeer(0);
                Half4Pack cur = loadPeer(1);
                for (int peer = 1; peer < layout.participants; ++peer)
                {
                    Half4Pack next{};
                    if (peer + 1 < layout.participants)
                        next = loadPeer(peer + 1);
                    #pragma unroll
                    for (int component = 0; component < 4; ++component)
                        sum.h[component] = __hadd(sum.h[component], cur.h[component]);
                    cur = next;
                }
                Vector out_f;
                #pragma unroll
                for (int component = 0; component < 4; ++component)
                    out_f[component] = __half2float(sum.h[component]);
                storeVector(output + i, out_f);
            }
            if (4 * vectors + threadIdx.x < count)
            {
                const auto i = first + 4 * vectors + threadIdx.x;
                const volatile __half *own_h = reinterpret_cast<const volatile __half *>(own.inbox);
                __half sum = binding.rank == 0 ? own_scalar : static_cast<__half>(own_h[slot + i]);
                for (int peer = 1; peer < layout.participants; ++peer)
                {
                    const __half value = peer == binding.rank ? own_scalar
                        : static_cast<__half>(own_h[slot + std::size_t(peer) * layout.bank_elements + i]);
                    sum = __hadd(sum, value);
                }
                output[i] = __half2float(sum);
            }
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                if (payload_bytes) atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                if (metadata_bytes) atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * (layout.participants - 1)));
            }
        }

        using Half8Bits = std::uint32_t __attribute__((ext_vector_type(4)));

        union Half8Pack
        {
            __half h[8];
            Half8Bits u;
        };

        /// 256 threads x 8 halfs x 1 = 2048 halfs (4 KB/shard) -> 16B PCIe bursts with high CU parallelism.
        constexpr std::size_t kStreamingShardMult = 1u;
        constexpr std::size_t kStreamingShardElems = PeerPushLayout::threads * 8u * kStreamingShardMult;
        /// Fits 2 slots x 2 phases (RS+AG) x (P-1) remote peers x B x 2048 halfs <= 4 * P * bank_elements.
        /// For P=4, bank_elements=256K -> max_blocks_by_inbox = 170; B=80 saturates PCIe Gen4 on 60+ CUs.
        constexpr std::size_t kStreamingMaxBlocks = 80u;
        /// Below 32K elements (e.g. decode M=1..8), single-barrier AllToAll PeerPush has lower latency.
        constexpr std::size_t kStreamingMinElements = 32768u;

        __device__ __forceinline__ Half8Pack convertFloat8ToHalf8(const float *p) noexcept
        {
            const Vector f0 = loadVector(p);
            const Vector f1 = loadVector(p + 4u);
            Half8Pack h;
            h.h[0] = __float2half(f0[0]); h.h[1] = __float2half(f0[1]);
            h.h[2] = __float2half(f0[2]); h.h[3] = __float2half(f0[3]);
            h.h[4] = __float2half(f1[0]); h.h[5] = __float2half(f1[1]);
            h.h[6] = __float2half(f1[2]); h.h[7] = __float2half(f1[3]);
            return h;
        }

        __device__ __forceinline__ Half8Pack convertFloat8ToHalf8Aligned(const float *p, bool base_aligned16) noexcept
        {
            const Vector f0 = loadVectorAligned(p, base_aligned16);
            const Vector f1 = loadVectorAligned(p + 4u, base_aligned16);
            Half8Pack h;
            h.h[0] = __float2half(f0[0]); h.h[1] = __float2half(f0[1]);
            h.h[2] = __float2half(f0[2]); h.h[3] = __float2half(f0[3]);
            h.h[4] = __float2half(f1[0]); h.h[5] = __float2half(f1[1]);
            h.h[6] = __float2half(f1[2]); h.h[7] = __float2half(f1[3]);
            return h;
        }

        __device__ __forceinline__ void storeHalf8AsFloat8(float *p, const Half8Pack &v) noexcept
        {
            storeVector(p, Vector{
                __half2float(v.h[0]), __half2float(v.h[1]),
                __half2float(v.h[2]), __half2float(v.h[3])});
            storeVector(p + 4u, Vector{
                __half2float(v.h[4]), __half2float(v.h[5]),
                __half2float(v.h[6]), __half2float(v.h[7])});
        }

        __device__ __forceinline__ void storeHalf8AsFloat8Aligned(float *p, const Half8Pack &v, bool base_aligned16) noexcept
        {
            storeVectorAligned(p, Vector{
                __half2float(v.h[0]), __half2float(v.h[1]),
                __half2float(v.h[2]), __half2float(v.h[3])}, base_aligned16);
            storeVectorAligned(p + 4u, Vector{
                __half2float(v.h[4]), __half2float(v.h[5]),
                __half2float(v.h[6]), __half2float(v.h[7])}, base_aligned16);
        }

        constexpr std::size_t kBroadcastFP16ChunkElems = 2u * PeerPushLayout::elements_per_block; // 2,048 FP16 = 4,096 B/block

        /**
         * @brief Fused FP32->FP16->FP32 rooted broadcast (Mode 1, 2-slot pipelined star / P == 2 point-to-point).
         *
         * Streams 2,048 FP16 elements (4,096 B = 100% of each block's Mode 1 inbox slice) per chunk
         * across arbitrary element counts with zero extra VRAM. Both root (even in-place) and non-root
         * participants write the identical widened `FP32(FP16(x))` bit pattern to `output`.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushBroadcastFP32ViaFP16Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t total_chunks =
                (total_elements + kBroadcastFP16ChunkElems - 1u) / kBroadcastFP16ChunkElems;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t bank_half = 2u * layout.bank_elements;
            const std::size_t inbox_half_first = std::size_t(blockIdx.x) * kBroadcastFP16ChunkElems;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch<true>(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const int P = layout.participants;
            const auto root_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
            std::size_t iter = 0u;
            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
            {
                if (iter > 0u)
                {
                    ++epoch;
                    if (epoch == 0u) __builtin_trap();
                }
                const bool is_last = (chunk + std::size_t(gridDim.x) >= total_chunks);
                const std::size_t slot_half = (epoch & 1u) * std::size_t(P) * bank_half;
                const std::size_t data_first = chunk * kBroadcastFP16ChunkElems;
                const std::size_t count = min(kBroadcastFP16ChunkElems, total_elements - data_first);
                const std::size_t vectors = count / 8u;
                bool aborted = false;

                if (binding.rank == root)
                {
                    const std::size_t send_half_off = slot_half + std::size_t(root) * bank_half + inbox_half_first;
                    if (threadIdx.x < vectors)
                    {
                        const Half8Pack packed =
                            convertFloat8ToHalf8Aligned(input + data_first + 8u * threadIdx.x, in_aligned16);
                        const std::size_t vec_off = send_half_off + 8u * threadIdx.x;
                        for (int s = 1; s < P; ++s)
                        {
                            const int peer = (root + s < P) ? (root + s) : (root + s - P);
                            storeGlobal<Half8Bits>(
                                reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer)) + vec_off,
                                packed.u);
                        }
                        storeHalf8AsFloat8Aligned(output + data_first + 8u * threadIdx.x, packed, out_aligned16);
                    }
                    if (8u * vectors + threadIdx.x < count)
                    {
                        const std::size_t i = 8u * vectors + threadIdx.x;
                        const __half hv = __float2half(input[data_first + i]);
                        for (int s = 1; s < P; ++s)
                        {
                            const int peer = (root + s < P) ? (root + s) : (root + s - P);
                            storeGlobal<__half>(
                                reinterpret_cast<__half *>(peerInboxPtr(binding.endpoints, cached_inboxes, peer)) +
                                    send_half_off + i,
                                hv);
                        }
                        output[data_first + i] = __half2float(hv);
                    }
                    __syncthreads();
                    for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                        if (peer != root)
                            releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
                    if (iter == 0u || is_last || iter >= 2u)
                    {
                        const std::uint64_t wait_ep = (iter == 0u || is_last) ? epoch : (epoch - 1u);
                        for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                            if (peer != root)
                            {
                                const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                                if (waitPeerBroadcastEpochSystem(own.flags + index, wait_ep, binding.abort))
                                {
                                    aborted = true;
                                    break;
                                }
                            }
                        if (blockJoinAbort(aborted, P, shared_aborted)) return;
                    }
                }
                else
                {
                    if (threadIdx.x == 0u)
                    {
                        if (waitPeerBroadcastEpochSystem(own.flags + root_idx, epoch, binding.abort))
                            aborted = true;
                    }
                    if (blockJoinAbort(aborted, 1, shared_aborted)) return;
                    const std::size_t recv_half_off = slot_half + std::size_t(root) * bank_half + inbox_half_first;
                    const __half *own_h = reinterpret_cast<const __half *>(own.inbox) + recv_half_off;
                    if (threadIdx.x < vectors)
                    {
                        Half8Pack packed;
                        packed.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_h + 8u * threadIdx.x));
                        storeHalf8AsFloat8Aligned(output + data_first + 8u * threadIdx.x, packed, out_aligned16);
                    }
                    if (8u * vectors + threadIdx.x < count)
                    {
                        const std::size_t i = 8u * vectors + threadIdx.x;
                        const std::uint16_t hbits =
                            loadUncachedInbox(reinterpret_cast<const std::uint16_t *>(own_h + i));
                        output[data_first + i] = __half2float(*reinterpret_cast<const __half *>(&hbits));
                    }
                    __syncthreads();
                    if (!is_last)
                    {
                        if (threadIdx.x == 0u)
                            releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, root) + flag_index, epoch);
                    }
                    else
                    {
                        for (int peer = threadIdx.x; peer < P; peer += blockDim.x)
                            if (peer != binding.rank)
                                releaseGlobalEpoch(peerFlagsPtr(binding.endpoints, cached_flags, peer) + flag_index, epoch);
                    }
                }
            }
            if (threadIdx.x == 0u)
                storeGlobalVolatile(own.flags + flag_index, epoch);
        }

        /**
         * @brief Fused FP32->FP16->FP32 rooted broadcast via 2-slot pipelined chain for P > 2 large payloads.
         *
         * Preserves 1x per-link FP16 egress bandwidth (2 B/elem) instead of (P - 1)x star fanout
         * while keeping Mode 1 epoch compatibility and bit-exact root == peer FP32(FP16(x)) outputs.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushBroadcastChainFP32ViaFP16Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t total_chunks =
                (total_elements + kBroadcastFP16ChunkElems - 1u) / kBroadcastFP16ChunkElems;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t bank_half = 2u * layout.bank_elements;
            const std::size_t inbox_half_first = std::size_t(blockIdx.x) * kBroadcastFP16ChunkElems;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode1ResolveEpoch<true>(binding, own, flag_index, cached_inboxes, cached_flags, shared_aborted, epoch, did_transition))
                return;

            const int s = (r - root + P) % P;
            const int prev_peer = (r + P - 1) % P;
            const int next_peer = (r + 1) % P;
            const auto prev_flag_idx = (std::size_t(prev_peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const auto next_flag_idx = (std::size_t(next_peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
            __half *const next_inbox_h = reinterpret_cast<__half *>(binding.endpoints[next_peer].inbox);
            std::uint64_t *const next_flags = binding.endpoints[next_peer].flags;
            std::uint64_t *const prev_flags = binding.endpoints[prev_peer].flags;

            std::size_t iter = 0u;
            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
            {
                if (iter > 0u)
                {
                    ++epoch;
                    if (epoch == 0u) __builtin_trap();
                }
                const bool is_last = (chunk + std::size_t(gridDim.x) >= total_chunks);
                const std::size_t slot_half = (epoch & 1u) * std::size_t(P) * bank_half;
                const std::size_t data_first = chunk * kBroadcastFP16ChunkElems;
                const std::size_t count = min(kBroadcastFP16ChunkElems, total_elements - data_first);
                const std::size_t vectors = count / 8u;
                bool aborted = false;

                if (s == 0)
                {
                    const std::size_t send_off = slot_half + std::size_t(r) * bank_half + inbox_half_first;
                    if (threadIdx.x < vectors)
                    {
                        const Half8Pack packed =
                            convertFloat8ToHalf8Aligned(input + data_first + 8u * threadIdx.x, in_aligned16);
                        storeGlobal<Half8Bits>(next_inbox_h + send_off + 8u * threadIdx.x, packed.u);
                        storeHalf8AsFloat8Aligned(output + data_first + 8u * threadIdx.x, packed, out_aligned16);
                    }
                    if (8u * vectors + threadIdx.x < count)
                    {
                        const std::size_t i = 8u * vectors + threadIdx.x;
                        const __half hv = __float2half(input[data_first + i]);
                        storeGlobal<__half>(next_inbox_h + send_off + i, hv);
                        output[data_first + i] = __half2float(hv);
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        releaseGlobalEpoch(next_flags + flag_index, epoch);
                        if (iter == 0u || is_last)
                            aborted = waitPeerBroadcastEpochSystem(own.flags + next_flag_idx, epoch, binding.abort);
                        else if (iter >= 2u)
                            aborted = waitPeerBroadcastEpochSystem(own.flags + next_flag_idx, epoch - 1u, binding.abort);
                    }
                    if (blockJoinAbort(aborted, 1, shared_aborted)) return;
                }
                else
                {
                    if (threadIdx.x == 0u)
                        aborted = waitPeerBroadcastEpochSystem(own.flags + prev_flag_idx, epoch, binding.abort);
                    if (blockJoinAbort(aborted, 1, shared_aborted)) return;

                    const std::size_t recv_off = slot_half + std::size_t(prev_peer) * bank_half + inbox_half_first;
                    const __half *own_h = reinterpret_cast<const __half *>(own.inbox) + recv_off;
                    const std::size_t send_off = slot_half + std::size_t(r) * bank_half + inbox_half_first;
                    if (threadIdx.x < vectors)
                    {
                        Half8Pack packed;
                        packed.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_h + 8u * threadIdx.x));
                        if (s < P - 1)
                            storeGlobal<Half8Bits>(next_inbox_h + send_off + 8u * threadIdx.x, packed.u);
                        storeHalf8AsFloat8Aligned(output + data_first + 8u * threadIdx.x, packed, out_aligned16);
                    }
                    if (8u * vectors + threadIdx.x < count)
                    {
                        const std::size_t i = 8u * vectors + threadIdx.x;
                        const std::uint16_t hbits =
                            loadUncachedInbox(reinterpret_cast<const std::uint16_t *>(own_h + i));
                        const __half hv = *reinterpret_cast<const __half *>(&hbits);
                        if (s < P - 1)
                            storeGlobal<std::uint16_t>(reinterpret_cast<std::uint16_t *>(next_inbox_h + send_off + i), hbits);
                        output[data_first + i] = __half2float(hv);
                    }
                    __syncthreads();
                    if (s < P - 1)
                    {
                        if (threadIdx.x == 0u)
                        {
                            releaseGlobalEpoch(next_flags + flag_index, epoch);
                            if (iter == 0u || is_last)
                            {
                                aborted = waitPeerBroadcastEpochSystem(own.flags + next_flag_idx, epoch, binding.abort);
                                if (!aborted)
                                    releaseGlobalEpoch(prev_flags + flag_index, epoch);
                            }
                            else
                            {
                                releaseGlobalEpoch(prev_flags + flag_index, epoch);
                                if (iter >= 2u)
                                    aborted = waitPeerBroadcastEpochSystem(own.flags + next_flag_idx, epoch - 1u, binding.abort);
                            }
                        }
                        if (blockJoinAbort(aborted, 1, shared_aborted)) return;
                    }
                    else
                    {
                        if (threadIdx.x == 0u)
                            releaseGlobalEpoch(prev_flags + flag_index, epoch);
                    }
                }
            }
            if (threadIdx.x == 0u)
                storeGlobalVolatile(own.flags + flag_index, epoch);
        }

        /**
         * @brief Streaming P2P direct-store ReduceScatter + AllGather FP32->FP16->FP32 allreduce.
         *
         * Works for any participant count P >= 2 and any element count > 0 while reusing
         * the existing PMA-owned PeerPushResources uncached inbox and per-peer cache-line
         * flags (offsets +1 enter/exit, +2 RS, +3 AG, +4 last_small_ep). Packs only the
         * (P - 1) remote peer shards contiguously across blocks (`bid`-major per peer)
         * so all active CTAs stream contiguous 16B PCIe bursts via global stores, overlaps
         * own-shard FP32->FP16 conversion with peer RS arrival, and defers own-shard FP32
         * output write into the AG wait. Reduces every shard in exact ascending rank order
         * 0..P-1 using __hadd, matching peerPushFP32ViaFP16Kernel bit-for-bit.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushStreamingRSAGFP32ViaFP16Kernel(PeerPushBinding binding,
            const float *__restrict__ input, float *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t tile_elems = std::size_t(P) * kStreamingShardElems;
            const std::size_t total_tiles = (live_elements + tile_elems - 1u) / tile_elems;
            const std::size_t bid = blockIdx.x;
            if (bid >= total_tiles)
            {
                return; // All peers agree on live_rows/total_tiles; wholly inactive blocks do zero work.
            }

            const std::size_t own_line = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = (std::size_t(r) * layout.blocks) * layout.flag_stride;
            const std::uint64_t prev_exit_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u);
            const std::uint64_t small_ep =
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line) +
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line + 5u);
            const std::uint64_t last_small_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u);
            const std::uint64_t enter_ep = prev_exit_ep + 1u;
            const std::uint64_t base_rs = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u);
            const std::uint64_t base_ag = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 3u);
            if (!enter_ep || enter_ep + 1u == 0u)
            {
                __builtin_trap();
            }

            __shared__ int shared_aborted;
            bool aborted = false;

            // Entry handshake: skipped when this block already completed exit_ep on its previous
            // streaming call and block 0's small-PeerPush epoch has not advanced since then
            // (all peers retired Phase 4 before releasing exit_ep, so every inbox is quiescent).
            const bool need_enter_handshake = (prev_exit_ep == 0u) || (small_ep != last_small_ep);
            if (need_enter_handshake)
            {
                if (threadIdx.x == 0u)
                {
                    *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = enter_ep;
                    *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u) = small_ep;
                }
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                        __hip_atomic_store(binding.endpoints[peer].flags + own_line + 1u,
                            enter_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                    {
                        const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 1u, enter_ep, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (blockJoinAbort(aborted, P, shared_aborted)) return;
            }

            __half *own_in = reinterpret_cast<__half *>(own.inbox);
            const std::size_t pm1 = static_cast<std::size_t>(P - 1);
            const std::size_t blk_stride = static_cast<std::size_t>(gridDim.x);
            auto inboxOff = [&](std::size_t slot, std::size_t phase, int peer_slot) noexcept -> std::size_t {
                return ((slot * 2u + phase) * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kStreamingShardElems
                       + bid * kStreamingShardElems;
            };
            std::size_t n_iters = 0u;

            for (std::size_t tile = bid; tile < total_tiles; tile += gridDim.x, ++n_iters)
            {
                const std::uint64_t rs_ep = base_rs + n_iters + 1u;
                const std::uint64_t ag_ep = base_ag + n_iters + 1u;
                const std::size_t slot = n_iters & 1u;
                const std::size_t tile_off = tile * tile_elems;
                const bool tile_full = (tile_off + tile_elems <= live_elements);

                // Before reusing slot (n_iters - 2) & 1, wait until every peer has published
                // RS of iteration (n_iters - 1), which strictly follows that peer's Phase 4
                // AG reads of iteration (n_iters - 2).
                if (n_iters >= 2u)
                {
                    for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    {
                        if (peer != r)
                        {
                            const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                            if (waitPeerEpochSystem(own.flags + peer_line + 2u, rs_ep - 1u, binding.abort))
                            {
                                aborted = true;
                                break;
                            }
                        }
                    }
                    if (blockJoinAbort(aborted, P, shared_aborted)) return;
                }

                // Phase 1 (ReduceScatter push): push all (P-1) remote shards first via contiguous 16B
                // global stores, release RS flags immediately, and overlap own-shard conversion with wait.
                for (int s = 1; s < P; ++s)
                {
                    const int dst = (r + s < P) ? (r + s) : (r + s - P);
                    const int r_slot = (r < dst) ? r : (r - 1);
                    __half *dst_ptr = reinterpret_cast<__half *>(binding.endpoints[dst].inbox) + inboxOff(slot, 0u, r_slot);
                    if (tile_full)
                    {
                        #pragma unroll
                        for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                        {
                            const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                            const std::size_t off = tile_off + std::size_t(dst) * kStreamingShardElems + e_in_shard;
                            *reinterpret_cast<Half8Bits *>(dst_ptr + e_in_shard) = convertFloat8ToHalf8(input + off).u;
                        }
                    }
                    else
                    {
                        #pragma unroll
                        for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                        {
                            const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                            const std::size_t off = tile_off + std::size_t(dst) * kStreamingShardElems + e_in_shard;
                            if (off + 7u < live_elements)
                            {
                                *reinterpret_cast<Half8Bits *>(dst_ptr + e_in_shard) = convertFloat8ToHalf8(input + off).u;
                            }
                            else if (off < live_elements)
                            {
                                Half8Pack h{};
                                #pragma unroll
                                for (std::size_t c = 0u; c < 8u; ++c)
                                    h.h[c] = (off + c < live_elements) ? __float2half(input[off + c]) : __float2half(0.0f);
                                *reinterpret_cast<Half8Bits *>(dst_ptr + e_in_shard) = h.u;
                            }
                        }
                    }
                }
                __syncthreads();
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                        __hip_atomic_store(binding.endpoints[peer].flags + own_line + 2u,
                            rs_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }

                // Overlap own-shard FP32->FP16 load with peer RS arrival!
                Half8Pack own_s[kStreamingShardMult];
                #pragma unroll
                for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                {
                    const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                    const std::size_t off = tile_off + std::size_t(r) * kStreamingShardElems + e_in_shard;
                    if (tile_full || off + 7u < live_elements)
                    {
                        own_s[m] = convertFloat8ToHalf8(input + off);
                    }
                    else
                    {
                        Half8Pack h{};
                        if (off < live_elements)
                        {
                            #pragma unroll
                            for (std::size_t c = 0u; c < 8u; ++c)
                                h.h[c] = (off + c < live_elements) ? __float2half(input[off + c]) : __float2half(0.0f);
                        }
                        own_s[m] = h;
                    }
                }

                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                    {
                        const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 2u, rs_ep, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (blockJoinAbort(aborted, P, shared_aborted)) return;

                // Phase 2 & 3 (Rank-ordered FP16 reduce + AllGather push; defer own FP32 write into AG wait).
                Half8Pack reduced_s[kStreamingShardMult];
                #pragma unroll
                for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                {
                    const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                    const std::size_t off = tile_off + std::size_t(r) * kStreamingShardElems + e_in_shard;
                    if (tile_full || off < live_elements)
                    {
                        auto loadRS = [&](int p) -> Half8Pack {
                            if (p == r) return own_s[m];
                            const int p_slot = (p < r) ? p : (p - 1);
                            Half8Pack v;
                            v.u = *reinterpret_cast<const volatile Half8Bits *>(
                                own_in + inboxOff(slot, 0u, p_slot) + e_in_shard);
                            return v;
                        };
                        Half8Pack sum = loadRS(0);
                        Half8Pack cur = loadRS(1);
                        for (int p = 1; p < P; ++p)
                        {
                            Half8Pack next{};
                            if (p + 1 < P) next = loadRS(p + 1);
                            #pragma unroll
                            for (int c = 0; c < 8; ++c)
                                sum.h[c] = __hadd(sum.h[c], cur.h[c]);
                            cur = next;
                        }
                        for (int k = 1; k < P; ++k)
                        {
                            const int dst = (r + k < P) ? (r + k) : (r + k - P);
                            const int r_slot = (r < dst) ? r : (r - 1);
                            __half *dst_ptr = reinterpret_cast<__half *>(binding.endpoints[dst].inbox) + inboxOff(slot, 1u, r_slot);
                            *reinterpret_cast<Half8Bits *>(dst_ptr + e_in_shard) = sum.u;
                        }
                        reduced_s[m] = sum;
                    }
                }
                __syncthreads();
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                        __hip_atomic_store(binding.endpoints[peer].flags + own_line + 3u,
                            ag_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }

                // Overlap own-shard FP32 output write with peer AG arrival!
                #pragma unroll
                for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                {
                    const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                    const std::size_t off = tile_off + std::size_t(r) * kStreamingShardElems + e_in_shard;
                    if (tile_full || off + 7u < live_elements)
                    {
                        storeHalf8AsFloat8(output + off, reduced_s[m]);
                    }
                    else if (off < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 8u; ++c)
                            if (off + c < live_elements) output[off + c] = __half2float(reduced_s[m].h[c]);
                    }
                }

                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                    {
                        const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 3u, ag_ep, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (blockJoinAbort(aborted, P, shared_aborted)) return;

                // Phase 4 (AllGather receive): read reduced FP16 shards from own inbox and write FP32 output.
                for (int k = 1; k < P; ++k)
                {
                    const int p = (r + k < P) ? (r + k) : (r + k - P);
                    const int p_slot = (p < r) ? p : (p - 1);
                    const __half *src_ag = own_in + inboxOff(slot, 1u, p_slot);
                    if (tile_full)
                    {
                        #pragma unroll
                        for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                        {
                            const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                            const std::size_t off = tile_off + std::size_t(p) * kStreamingShardElems + e_in_shard;
                            Half8Pack v;
                            v.u = *reinterpret_cast<const volatile Half8Bits *>(src_ag + e_in_shard);
                            storeHalf8AsFloat8(output + off, v);
                        }
                    }
                    else
                    {
                        #pragma unroll
                        for (std::size_t m = 0u; m < kStreamingShardMult; ++m)
                        {
                            const std::size_t e_in_shard = (m * PeerPushLayout::threads + threadIdx.x) * 8u;
                            const std::size_t off = tile_off + std::size_t(p) * kStreamingShardElems + e_in_shard;
                            if (off + 7u < live_elements)
                            {
                                Half8Pack v;
                                v.u = *reinterpret_cast<const volatile Half8Bits *>(src_ag + e_in_shard);
                                storeHalf8AsFloat8(output + off, v);
                            }
                            else if (off < live_elements)
                            {
                                Half8Pack v;
                                v.u = *reinterpret_cast<const volatile Half8Bits *>(src_ag + e_in_shard);
                                #pragma unroll
                                for (std::size_t c = 0u; c < 8u; ++c)
                                    if (off + c < live_elements) output[off + c] = __half2float(v.h[c]);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Persist block progress and complete exit handshake so every peer's inbox is
            // 100% quiescent before any subsequent small PeerPush or streaming collective.
            const std::uint64_t exit_ep = enter_ep + 1u;
            if (threadIdx.x == 0u)
            {
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u) = base_rs + n_iters;
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 3u) = base_ag + n_iters;
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = exit_ep;
            }
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            {
                if (peer != r)
                    __hip_atomic_store(binding.endpoints[peer].flags + own_line + 1u,
                        exit_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
            {
                if (peer != r)
                {
                    const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + peer_line + 1u, exit_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (bid == 0u && threadIdx.x == 0u)
            {
                const std::size_t active_blocks = total_tiles < gridDim.x ? total_tiles : std::size_t(gridDim.x);
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(
                        (live_elements * sizeof(__half) * 2u * std::size_t(P - 1)) / std::size_t(P)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        active_blocks * (2u * n_iters + (need_enter_handshake ? 2u : 1u)) * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }

        __device__ __forceinline__ Half8Pack loadHalf8(const __half *p) noexcept
        {
            Half8Pack out;
            if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
                out.u = loadGlobal<Half8Bits>(p);
            else
                #pragma unroll
                for (int c = 0; c < 8; ++c) out.h[c] = p[c];
            return out;
        }

        __device__ __forceinline__ Half8Pack loadHalf8Aligned(const __half *p, bool base_aligned16) noexcept
        {
            Half8Pack out;
            if (__builtin_expect(base_aligned16, 1))
                out.u = loadGlobal<Half8Bits>(p);
            else
                #pragma unroll
                for (int c = 0; c < 8; ++c) out.h[c] = p[c];
            return out;
        }

        __device__ __forceinline__ void storeHalf8(__half *p, const Half8Pack &v) noexcept
        {
            if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u)
                storeGlobal<Half8Bits>(p, v.u);
            else
                #pragma unroll
                for (int c = 0; c < 8; ++c) p[c] = v.h[c];
        }

        __device__ __forceinline__ void storeHalf8Aligned(__half *p, const Half8Pack &v, bool base_aligned16) noexcept
        {
            if (__builtin_expect(base_aligned16, 1))
                storeGlobal<Half8Bits>(p, v.u);
            else
                #pragma unroll
                for (int c = 0; c < 8; ++c) p[c] = v.h[c];
        }

        /** @brief Mode 2 (320-thread, 2,560 elements/block) rank-ordered 16B Half8 FP16 allreduce. */
        __global__ __launch_bounds__(rocmPeerPushSmallThreads)
        void peerPushSmallFP16Kernel(PeerPushBinding binding, const __half *input, __half *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t first = std::size_t(blockIdx.x) * rocmPeerPushSmallElementsPerBlock;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t elem_off = first + std::size_t(threadIdx.x) * 8u;
            const bool full_vec = (elem_off + 7u < live_elements);
            const bool has_tail = (!full_vec && elem_off < live_elements);
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;

            // Issue uncached epoch flag loads FIRST, overlapped with input load & scalar peer endpoints.
            const std::uint64_t flag_word = prefetchMode2EpochWord(binding, own, flag_index);

            const bool fast_p4 = (P <= 4);
            __half *p1_inbox = nullptr, *p2_inbox = nullptr, *p3_inbox = nullptr;
            std::uint64_t *my_release_flag = nullptr;
            if (fast_p4)
            {
                const int p1 = (r + 1 < P) ? (r + 1) : (r + 1 - P);
                p1_inbox = reinterpret_cast<__half *>(binding.endpoints[p1].inbox);
                if (P > 2)
                {
                    const int p2 = (r + 2 < P) ? (r + 2) : (r + 2 - P);
                    p2_inbox = reinterpret_cast<__half *>(binding.endpoints[p2].inbox);
                }
                if (P > 3)
                {
                    const int p3 = (r + 3 < P) ? (r + 3) : (r + 3 - P);
                    p3_inbox = reinterpret_cast<__half *>(binding.endpoints[p3].inbox);
                }
                if (static_cast<int>(threadIdx.x) < P)
                    my_release_flag = binding.endpoints[threadIdx.x].flags;
            }
            else
            {
                populatePeerCache(binding.endpoints, P, cached_inboxes, cached_flags);
            }

            Half8Pack own_vec{};
            if (full_vec)
                own_vec = loadHalf8Aligned(input + elem_off, in_aligned16);

            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode2FinishEpoch(binding, own, flag_index, flag_word, fast_p4,
                    cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1u) * std::size_t(P) * layout.bank_elements;
            const std::size_t send_off = slot + std::size_t(r) * layout.bank_elements + elem_off;

            if (full_vec)
            {
                if (fast_p4)
                {
                    storeGlobal<Half8Bits>(p1_inbox + send_off, own_vec.u);
                    if (P > 2) storeGlobal<Half8Bits>(p2_inbox + send_off, own_vec.u);
                    if (P > 3) storeGlobal<Half8Bits>(p3_inbox + send_off, own_vec.u);
                }
                else if (P <= kCachedPeerLimit)
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Half8Bits>(reinterpret_cast<__half *>(cached_inboxes[peer]) + send_off, own_vec.u);
                    }
                }
                else
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Half8Bits>(reinterpret_cast<__half *>(binding.endpoints[peer].inbox) + send_off, own_vec.u);
                    }
                }
            }
            else if (has_tail)
            {
                __half *own_dst = reinterpret_cast<__half *>(own.inbox) + send_off;
                for (std::size_t c = 0u; c < 8u && elem_off + c < live_elements; ++c)
                {
                    const __half val = input[elem_off + c];
                    storeGlobal<__half>(own_dst + c, val);
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<__half>(reinterpret_cast<__half *>(binding.endpoints[peer].inbox) + send_off + c, val);
                    }
                }
            }
            __syncthreads();
            if (fast_p4)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(my_release_flag + flag_index + 5u, epoch);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index + 5u, epoch);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index + 5u, epoch);
            }
            bool aborted = false;
            if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P && static_cast<int>(threadIdx.x) != r)
                {
                    const auto index = (std::size_t(threadIdx.x) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    aborted = waitPeerEpochSystem(own.flags + index + 5u, epoch, binding.abort);
                }
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + index + 5u, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (full_vec)
            {
                const auto *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + elem_off;
                const std::size_t bank = layout.bank_elements;
                auto loadPeer = [&](int p) -> Half8Pack {
                    if (p == r) return own_vec;
                    Half8Pack v;
                    v.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_h + std::size_t(p) * bank));
                    return v;
                };
                if (P == 4)
                {
                    const Half8Pack v0 = loadPeer(0);
                    const Half8Pack v1 = loadPeer(1);
                    const Half8Pack v2 = loadPeer(2);
                    const Half8Pack v3 = loadPeer(3);
                    Half8Pack sum;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        sum.h[c] = __hadd(__hadd(__hadd(v0.h[c], v1.h[c]), v2.h[c]), v3.h[c]);
                    storeHalf8Aligned(output + elem_off, sum, out_aligned16);
                }
                else if (P <= 4)
                {
                    Half8Pack v0 = loadPeer(0), v1 = loadPeer(1), v2{};
                    if (P > 2) v2 = loadPeer(2);
                    Half8Pack sum = v0;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], v1.h[c]);
                    if (P > 2) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], v2.h[c]);
                    }
                    storeHalf8Aligned(output + elem_off, sum, out_aligned16);
                }
                else
                {
                    Half8Pack sum = loadPeer(0), cur = loadPeer(1);
                    for (int peer = 1; peer < P; ++peer)
                    {
                        Half8Pack next{};
                        if (peer + 1 < P) next = loadPeer(peer + 1);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], cur.h[c]);
                        cur = next;
                    }
                    storeHalf8Aligned(output + elem_off, sum, out_aligned16);
                }
            }
            else if (has_tail)
            {
                const __half *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + elem_off;
                for (std::size_t c = 0u; c < 8u && elem_off + c < live_elements; ++c)
                {
                    __half sum = loadGlobalVolatile(own_h + c);
                    for (int peer = 1; peer < P; ++peer)
                        sum = __hadd(sum, loadGlobalVolatile(own_h + std::size_t(peer) * layout.bank_elements + c));
                    output[elem_off + c] = sum;
                }
            }
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes) atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (P - 1)));
                if (metadata_bytes) atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * (P - 1)));
            }
        }

        /** @brief Mode 2 (320-thread, 2,560 elements/block) 16B Half8 fused FP32->FP16->FP32 allreduce. */
        __global__ __launch_bounds__(rocmPeerPushSmallThreads)
        void peerPushSmallFP32ViaFP16Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t first = std::size_t(blockIdx.x) * rocmPeerPushSmallElementsPerBlock;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t elem_off = first + std::size_t(threadIdx.x) * 8u;
            const bool full_vec = (elem_off + 7u < live_elements);
            const bool has_tail = (!full_vec && elem_off < live_elements);
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;

            // Issue uncached epoch flag loads FIRST (longest RTT), overlapped with input load/FP16 conversion
            // and scalar SGPR peer endpoint fetches so peer-push stores fire on cycle 1 after the barrier.
            const std::uint64_t flag_word = prefetchMode2EpochWord(binding, own, flag_index);

            const bool fast_p4 = (P <= 4);
            __half *p1_inbox = nullptr, *p2_inbox = nullptr, *p3_inbox = nullptr;
            std::uint64_t *my_release_flag = nullptr;
            if (fast_p4)
            {
                const int p1 = (r + 1 < P) ? (r + 1) : (r + 1 - P);
                p1_inbox = reinterpret_cast<__half *>(binding.endpoints[p1].inbox);
                if (P > 2)
                {
                    const int p2 = (r + 2 < P) ? (r + 2) : (r + 2 - P);
                    p2_inbox = reinterpret_cast<__half *>(binding.endpoints[p2].inbox);
                }
                if (P > 3)
                {
                    const int p3 = (r + 3 < P) ? (r + 3) : (r + 3 - P);
                    p3_inbox = reinterpret_cast<__half *>(binding.endpoints[p3].inbox);
                }
                if (static_cast<int>(threadIdx.x) < P)
                    my_release_flag = binding.endpoints[threadIdx.x].flags;
            }
            else
            {
                populatePeerCache(binding.endpoints, P, cached_inboxes, cached_flags);
            }

            Half8Pack own_vec{};
            if (full_vec)
                own_vec = convertFloat8ToHalf8Aligned(input + elem_off, in_aligned16);

            std::uint64_t epoch = 0u;
            bool did_transition = false;
            if (mode2FinishEpoch(binding, own, flag_index, flag_word, fast_p4,
                    cached_flags, shared_aborted, epoch, did_transition))
                return;

            const std::size_t slot = (epoch & 1u) * std::size_t(P) * layout.bank_elements;
            const std::size_t send_off = slot + std::size_t(r) * layout.bank_elements + elem_off;

            if (full_vec)
            {
                if (fast_p4)
                {
                    storeGlobal<Half8Bits>(p1_inbox + send_off, own_vec.u);
                    if (P > 2) storeGlobal<Half8Bits>(p2_inbox + send_off, own_vec.u);
                    if (P > 3) storeGlobal<Half8Bits>(p3_inbox + send_off, own_vec.u);
                }
                else if (P <= kCachedPeerLimit)
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Half8Bits>(reinterpret_cast<__half *>(cached_inboxes[peer]) + send_off, own_vec.u);
                    }
                }
                else
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<Half8Bits>(reinterpret_cast<__half *>(binding.endpoints[peer].inbox) + send_off, own_vec.u);
                    }
                }
            }
            else if (has_tail)
            {
                __half *own_dst = reinterpret_cast<__half *>(own.inbox) + send_off;
                for (std::size_t c = 0u; c < 8u && elem_off + c < live_elements; ++c)
                {
                    const __half val = __float2half(input[elem_off + c]);
                    storeGlobal<__half>(own_dst + c, val);
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<__half>(reinterpret_cast<__half *>(binding.endpoints[peer].inbox) + send_off + c, val);
                    }
                }
            }
            __syncthreads();
            if (fast_p4)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(my_release_flag + flag_index + 5u, epoch);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index + 5u, epoch);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index + 5u, epoch);
            }
            bool aborted = false;
            if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P && static_cast<int>(threadIdx.x) != r)
                {
                    const auto index = (std::size_t(threadIdx.x) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    aborted = waitPeerEpochSystem(own.flags + index + 5u, epoch, binding.abort);
                }
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + index + 5u, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (full_vec)
            {
                const auto *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + elem_off;
                const std::size_t bank = layout.bank_elements;
                auto loadPeer = [&](int p) -> Half8Pack {
                    if (p == r) return own_vec;
                    Half8Pack v;
                    v.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_h + std::size_t(p) * bank));
                    return v;
                };
                if (P == 4)
                {
                    const Half8Pack v0 = loadPeer(0);
                    const Half8Pack v1 = loadPeer(1);
                    const Half8Pack v2 = loadPeer(2);
                    const Half8Pack v3 = loadPeer(3);
                    Half8Pack sum;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        sum.h[c] = __hadd(__hadd(__hadd(v0.h[c], v1.h[c]), v2.h[c]), v3.h[c]);
                    storeHalf8AsFloat8Aligned(output + elem_off, sum, out_aligned16);
                }
                else if (P <= 4)
                {
                    Half8Pack v0 = loadPeer(0), v1 = loadPeer(1), v2{};
                    if (P > 2) v2 = loadPeer(2);
                    Half8Pack sum = v0;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], v1.h[c]);
                    if (P > 2) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], v2.h[c]);
                    }
                    storeHalf8AsFloat8Aligned(output + elem_off, sum, out_aligned16);
                }
                else
                {
                    Half8Pack sum = loadPeer(0), cur = loadPeer(1);
                    for (int peer = 1; peer < P; ++peer)
                    {
                        Half8Pack next{};
                        if (peer + 1 < P) next = loadPeer(peer + 1);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) sum.h[c] = __hadd(sum.h[c], cur.h[c]);
                        cur = next;
                    }
                    storeHalf8AsFloat8Aligned(output + elem_off, sum, out_aligned16);
                }
            }
            else if (has_tail)
            {
                const __half *own_h = reinterpret_cast<const __half *>(own.inbox) + slot + elem_off;
                for (std::size_t c = 0u; c < 8u && elem_off + c < live_elements; ++c)
                {
                    __half sum = loadGlobalVolatile(own_h + c);
                    for (int peer = 1; peer < P; ++peer)
                        sum = __hadd(sum, loadGlobalVolatile(own_h + std::size_t(peer) * layout.bank_elements + c));
                    output[elem_off + c] = __half2float(sum);
                }
            }
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes) atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (P - 1)));
                if (metadata_bytes) atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * gridDim.x * sizeof(std::uint64_t) * (P - 1)));
            }
        }

        /**
         * @brief Zero-barrier Wave64 1-shot Mode 2 (+5) ReduceScatter + AllGather for P == 4 (M = 4..16).
         *
         * Preserves exact 2,560-element per-block disjoint Mode 2 ownership (`[bid*2560, (bid+1)*2560)`),
         * cuts P2P PCIe egress in HALF vs AllToAll (`60 KB` vs `120 KB` at `M = 8`, `120 KB` vs `240 KB`
         * at `M = 16`), uses TWO consecutive Mode-2 2-slot epochs (`rs_ep = epoch`, `ag_ep = epoch + 1`)
         * with ZERO enter/exit handshakes and ZERO `__syncthreads()` on GFX9, and preserves bit-exact
         * ascending rank-order FP16 addition `((v0 + v1) + v2) + v3`.
         */
        __global__ __launch_bounds__(64)
        void peerPushWave1RSAGP4FP32ViaFP16Kernel(PeerPushBinding binding, const float *__restrict__ input,
            float *__restrict__ output, const std::int32_t *__restrict__ live_rows,
            std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            constexpr unsigned kWaveThreads = 64u;
            constexpr std::size_t kShardElems = rocmPeerPushSmallElementsPerBlock / 4u; // 640 elems = 80 Half8s = 1,280 B
            static_assert(kShardElems * 4u == rocmPeerPushSmallElementsPerBlock);

            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = blockIdx.x;
            const std::size_t flag_index = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t first = bid * rocmPeerPushSmallElementsPerBlock;
            const bool full_block = (first + rocmPeerPushSmallElementsPerBlock <= live_elements);
            const bool any_live = (first < live_elements);
            const unsigned tid = threadIdx.x;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

            // 1. Issue Mode 2 (+5/+6) epoch words FIRST (overlapped with peer pointers + RS conversion).
            std::uint64_t flag_word = 0u;
            if (tid < 4u)
            {
                const std::size_t off = (tid < 2u)
                    ? (flag_index + 5u + tid)
                    : (own_blk0_line + (tid - 2u));
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            __half *const p1_inbox = reinterpret_cast<__half *>(binding.endpoints[p1].inbox);
            __half *const p2_inbox = reinterpret_cast<__half *>(binding.endpoints[p2].inbox);
            __half *const p3_inbox = reinterpret_cast<__half *>(binding.endpoints[p3].inbox);
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;
            const std::size_t bank = layout.bank_elements;
            const std::size_t e0 = std::size_t(tid) * 8u;        // 0..504 (all 64 lanes)
            const std::size_t e1 = 512u + std::size_t(tid) * 8u; // 512..632 (lanes 0..15)

            // 2. Resolve Mode 2 epoch in registers (0 LDS, 0 barriers on GFX9 wave64!).
            std::uint64_t rs_ep = 0u;
            std::uint64_t cur_other_val = 0u;
            int did_transition_i = 0;
#if defined(__GFX9__) && defined(__clang__)
            {
                const std::uint64_t prev_ep =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 0)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 0)) << 32);
                const std::uint64_t last_other =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 1)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 1)) << 32);
                const std::uint64_t other_m1 =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 2)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 2)) << 32);
                const std::uint64_t other_m3 =
                    static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), 3)) |
                    (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), 3)) << 32);
                if (prev_ep + 1u == 0u || prev_ep + 2u == 0u || prev_ep + 3u == 0u)
                    __builtin_trap();
                rs_ep = prev_ep + 1u;
                cur_other_val = other_m1 + other_m3;
                did_transition_i = (cur_other_val != last_other) ? 1 : 0;
            }
#else
            __shared__ PeerPushEpochState s_ep;
            __shared__ int shared_aborted;
            if (tid < 4u)
            {
                const std::uint64_t prev_ep = __shfl(flag_word, 0, 4);
                const std::uint64_t last_other = __shfl(flag_word, 1, 4);
                const std::uint64_t cur_other = __shfl(flag_word, 2, 4) + __shfl(flag_word, 3, 4);
                if (tid == 0u)
                {
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u || prev_ep + 3u == 0u)
                        __builtin_trap();
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            __syncthreads();
            rs_ep = s_ep.epoch;
            cur_other_val = s_ep.cur_other;
            did_transition_i = s_ep.did_transition;
#endif
            const bool did_transition = (did_transition_i != 0);
            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = rs_ep;
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + flag_index + 5u, enter_ep);
                bool tr_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                    tr_aborted = waitPeerEpochSystem(own.flags + index + 5u, enter_ep, binding.abort);
                }
#if defined(__GFX9__) && defined(__clang__)
                if (__ballot(tr_aborted) != 0ull) return;
#else
                if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
#endif
                if (tid == 0u)
                    storeGlobalVolatile(own.flags + flag_index + 6u, cur_other_val);
                rs_ep = enter_ep + 1u;
            }
            const std::uint64_t ag_ep = rs_ep + 1u;
            const std::size_t slot_rs = (rs_ep & 1u) * std::size_t(P) * bank;
            const std::size_t slot_ag = (ag_ep & 1u) * std::size_t(P) * bank;
            const std::size_t rs_send_base = slot_rs + std::size_t(r) * bank + first;
            const std::size_t ag_send_base = slot_ag + std::size_t(r) * bank + first + std::size_t(r) * kShardElems;

            // 3. Phase 1 (ReduceScatter push): send each peer ONLY its 640-elem (1,280 B) shard!
            if (__builtin_expect(full_block, 1))
            {
                auto pushRSShard = [&](int dst, __half *dst_inbox) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(dst) * kShardElems;
                    const float *src = input + first + sh;
                    __half *dptr = dst_inbox + rs_send_base + sh;
                    storeGlobal<Half8Bits>(dptr + e0, convertFloat8ToHalf8Aligned(src + e0, in_aligned16).u);
                    if (tid < 16u)
                        storeGlobal<Half8Bits>(dptr + e1, convertFloat8ToHalf8Aligned(src + e1, in_aligned16).u);
                };
                pushRSShard(p1, p1_inbox);
                pushRSShard(p2, p2_inbox);
                pushRSShard(p3, p3_inbox);
            }
            else if (any_live)
            {
                auto pushRSShardPartial = [&](int dst, __half *dst_inbox) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(dst) * kShardElems;
                    const std::size_t g0 = first + sh + e0;
                    __half *dptr = dst_inbox + rs_send_base + sh;
                    if (g0 + 7u < live_elements)
                    {
                        storeGlobal<Half8Bits>(dptr + e0, convertFloat8ToHalf8Aligned(input + g0, in_aligned16).u);
                    }
                    else if (g0 < live_elements)
                    {
                        for (std::size_t c = 0u; c < 8u && g0 + c < live_elements; ++c)
                            storeGlobal<__half>(dptr + e0 + c, __float2half(input[g0 + c]));
                    }
                    if (tid < 16u)
                    {
                        const std::size_t g1 = first + sh + e1;
                        if (g1 + 7u < live_elements)
                        {
                            storeGlobal<Half8Bits>(dptr + e1, convertFloat8ToHalf8Aligned(input + g1, in_aligned16).u);
                        }
                        else if (g1 < live_elements)
                        {
                            for (std::size_t c = 0u; c < 8u && g1 + c < live_elements; ++c)
                                storeGlobal<__half>(dptr + e1 + c, __float2half(input[g1 + c]));
                        }
                    }
                };
                pushRSShardPartial(p1, p1_inbox);
                pushRSShardPartial(p2, p2_inbox);
                pushRSShardPartial(p3, p3_inbox);
            }

#if defined(__GFX9__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __syncthreads();
#endif
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + flag_index + 5u, rs_ep);

            // Overlap own-shard FP32->FP16 conversion with peer RS flag arrival!
            Half8Pack own_v0{}, own_v1{};
            const std::size_t own_sh = std::size_t(r) * kShardElems;
            if (__builtin_expect(full_block, 1))
            {
                own_v0 = convertFloat8ToHalf8Aligned(input + first + own_sh + e0, in_aligned16);
                if (tid < 16u)
                    own_v1 = convertFloat8ToHalf8Aligned(input + first + own_sh + e1, in_aligned16);
            }
            else if (any_live)
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 7u < live_elements)
                    own_v0 = convertFloat8ToHalf8Aligned(input + g0, in_aligned16);
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 8u; ++c)
                        own_v0.h[c] = (g0 + c < live_elements) ? __float2half(input[g0 + c]) : __float2half(0.0f);
                }
                if (tid < 16u)
                {
                    const std::size_t g1 = first + own_sh + e1;
                    if (g1 + 7u < live_elements)
                        own_v1 = convertFloat8ToHalf8Aligned(input + g1, in_aligned16);
                    else if (g1 < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 8u; ++c)
                            own_v1.h[c] = (g1 + c < live_elements) ? __float2half(input[g1 + c]) : __float2half(0.0f);
                    }
                }
            }

            bool rs_aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                rs_aborted = waitPeerEpochSystem(own.flags + index + 5u, rs_ep, binding.abort);
            }
#if defined(__GFX9__) && defined(__clang__)
            if (__ballot(rs_aborted) != 0ull) return;
#else
            if (blockJoinAbort(rs_aborted, P, shared_aborted)) return;
#endif

            // 4. Phase 2 & 3 (Exact ascending-rank FP16 reduce + AllGather push into quiescent `slot_ag`!).
            Half8Pack red0{}, red1{};
            const __half *own_rs_base = reinterpret_cast<const __half *>(own.inbox) + slot_rs + first + own_sh;
            auto reduceVec = [&](std::size_t eo, const Half8Pack &own_v) __attribute__((always_inline)) -> Half8Pack {
                Half8Pack v0, v1, v2, v3;
                v0.u = (r == 0) ? own_v.u : loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_rs_base + std::size_t(0) * bank + eo));
                v1.u = (r == 1) ? own_v.u : loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_rs_base + std::size_t(1) * bank + eo));
                v2.u = (r == 2) ? own_v.u : loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_rs_base + std::size_t(2) * bank + eo));
                v3.u = (r == 3) ? own_v.u : loadUncachedInbox(reinterpret_cast<const Half8Bits *>(own_rs_base + std::size_t(3) * bank + eo));
                Half8Pack sum;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                    sum.h[c] = __hadd(__hadd(__hadd(v0.h[c], v1.h[c]), v2.h[c]), v3.h[c]);
                return sum;
            };
            if (__builtin_expect(full_block, 1))
            {
                red0 = reduceVec(e0, own_v0);
                storeGlobal<Half8Bits>(p1_inbox + ag_send_base + e0, red0.u);
                storeGlobal<Half8Bits>(p2_inbox + ag_send_base + e0, red0.u);
                storeGlobal<Half8Bits>(p3_inbox + ag_send_base + e0, red0.u);
                if (tid < 16u)
                {
                    red1 = reduceVec(e1, own_v1);
                    storeGlobal<Half8Bits>(p1_inbox + ag_send_base + e1, red1.u);
                    storeGlobal<Half8Bits>(p2_inbox + ag_send_base + e1, red1.u);
                    storeGlobal<Half8Bits>(p3_inbox + ag_send_base + e1, red1.u);
                }
            }
            else if (any_live)
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 7u < live_elements)
                {
                    red0 = reduceVec(e0, own_v0);
                    storeGlobal<Half8Bits>(p1_inbox + ag_send_base + e0, red0.u);
                    storeGlobal<Half8Bits>(p2_inbox + ag_send_base + e0, red0.u);
                    storeGlobal<Half8Bits>(p3_inbox + ag_send_base + e0, red0.u);
                }
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 8u; ++c)
                    {
                        if (g0 + c < live_elements)
                        {
                            const __half h0 = (r == 0) ? own_v0.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(0) * bank + e0 + c);
                            const __half h1 = (r == 1) ? own_v0.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(1) * bank + e0 + c);
                            const __half h2 = (r == 2) ? own_v0.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(2) * bank + e0 + c);
                            const __half h3 = (r == 3) ? own_v0.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(3) * bank + e0 + c);
                            const __half s = __hadd(__hadd(__hadd(h0, h1), h2), h3);
                            red0.h[c] = s;
                            storeGlobal<__half>(p1_inbox + ag_send_base + e0 + c, s);
                            storeGlobal<__half>(p2_inbox + ag_send_base + e0 + c, s);
                            storeGlobal<__half>(p3_inbox + ag_send_base + e0 + c, s);
                        }
                    }
                }
                if (tid < 16u)
                {
                    const std::size_t g1 = first + own_sh + e1;
                    if (g1 + 7u < live_elements)
                    {
                        red1 = reduceVec(e1, own_v1);
                        storeGlobal<Half8Bits>(p1_inbox + ag_send_base + e1, red1.u);
                        storeGlobal<Half8Bits>(p2_inbox + ag_send_base + e1, red1.u);
                        storeGlobal<Half8Bits>(p3_inbox + ag_send_base + e1, red1.u);
                    }
                    else if (g1 < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 8u; ++c)
                        {
                            if (g1 + c < live_elements)
                            {
                                const __half h0 = (r == 0) ? own_v1.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(0) * bank + e1 + c);
                                const __half h1 = (r == 1) ? own_v1.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(1) * bank + e1 + c);
                                const __half h2 = (r == 2) ? own_v1.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(2) * bank + e1 + c);
                                const __half h3 = (r == 3) ? own_v1.h[c] : loadGlobalVolatile(own_rs_base + std::size_t(3) * bank + e1 + c);
                                const __half s = __hadd(__hadd(__hadd(h0, h1), h2), h3);
                                red1.h[c] = s;
                                storeGlobal<__half>(p1_inbox + ag_send_base + e1 + c, s);
                                storeGlobal<__half>(p2_inbox + ag_send_base + e1 + c, s);
                                storeGlobal<__half>(p3_inbox + ag_send_base + e1 + c, s);
                            }
                        }
                    }
                }
            }

#if defined(__GFX9__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __syncthreads();
#endif
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + flag_index + 5u, ag_ep);

            // Overlap own-shard FP32 output write with peer AG flag arrival!
            if (__builtin_expect(full_block, 1))
            {
                storeHalf8AsFloat8Aligned(output + first + own_sh + e0, red0, out_aligned16);
                if (tid < 16u)
                    storeHalf8AsFloat8Aligned(output + first + own_sh + e1, red1, out_aligned16);
            }
            else if (any_live)
            {
                const std::size_t g0 = first + own_sh + e0;
                if (g0 + 7u < live_elements)
                    storeHalf8AsFloat8Aligned(output + g0, red0, out_aligned16);
                else if (g0 < live_elements)
                {
                    #pragma unroll
                    for (std::size_t c = 0u; c < 8u; ++c)
                        if (g0 + c < live_elements)
                            output[g0 + c] = __half2float(red0.h[c]);
                }
                if (tid < 16u)
                {
                    const std::size_t g1 = first + own_sh + e1;
                    if (g1 + 7u < live_elements)
                        storeHalf8AsFloat8Aligned(output + g1, red1, out_aligned16);
                    else if (g1 < live_elements)
                    {
                        #pragma unroll
                        for (std::size_t c = 0u; c < 8u; ++c)
                            if (g1 + c < live_elements)
                                output[g1 + c] = __half2float(red1.h[c]);
                    }
                }
            }

            bool ag_aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = (std::size_t(tid) * layout.blocks + bid) * layout.flag_stride;
                ag_aborted = waitPeerEpochSystem(own.flags + index + 5u, ag_ep, binding.abort);
            }
#if defined(__GFX9__) && defined(__clang__)
            if (__ballot(ag_aborted) != 0ull) return;
#else
            if (blockJoinAbort(ag_aborted, P, shared_aborted)) return;
#endif

            // 5. Phase 4 (Receive remote reduced shards from `slot_ag` and write FP32 output!).
            const __half *own_ag_base = reinterpret_cast<const __half *>(own.inbox) + slot_ag + first;
            if (__builtin_expect(full_block, 1))
            {
                auto recvAGShard = [&](int p) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(p) * kShardElems;
                    const __half *sptr = own_ag_base + std::size_t(p) * bank + sh;
                    Half8Pack v0;
                    v0.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(sptr + e0));
                    storeHalf8AsFloat8Aligned(output + first + sh + e0, v0, out_aligned16);
                    if (tid < 16u)
                    {
                        Half8Pack v1;
                        v1.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(sptr + e1));
                        storeHalf8AsFloat8Aligned(output + first + sh + e1, v1, out_aligned16);
                    }
                };
                recvAGShard(p1);
                recvAGShard(p2);
                recvAGShard(p3);
            }
            else if (any_live)
            {
                auto recvAGShardPartial = [&](int p) __attribute__((always_inline)) {
                    const std::size_t sh = std::size_t(p) * kShardElems;
                    const __half *sptr = own_ag_base + std::size_t(p) * bank + sh;
                    const std::size_t g0 = first + sh + e0;
                    if (g0 + 7u < live_elements)
                    {
                        Half8Pack v0;
                        v0.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(sptr + e0));
                        storeHalf8AsFloat8Aligned(output + g0, v0, out_aligned16);
                    }
                    else if (g0 < live_elements)
                    {
                        for (std::size_t c = 0u; c < 8u && g0 + c < live_elements; ++c)
                            output[g0 + c] = __half2float(loadGlobalVolatile(sptr + e0 + c));
                    }
                    if (tid < 16u)
                    {
                        const std::size_t g1 = first + sh + e1;
                        if (g1 + 7u < live_elements)
                        {
                            Half8Pack v1;
                            v1.u = loadUncachedInbox(reinterpret_cast<const Half8Bits *>(sptr + e1));
                            storeHalf8AsFloat8Aligned(output + g1, v1, out_aligned16);
                        }
                        else if (g1 < live_elements)
                        {
                            for (std::size_t c = 0u; c < 8u && g1 + c < live_elements; ++c)
                                output[g1 + c] = __half2float(loadGlobalVolatile(sptr + e1 + c));
                        }
                    }
                };
                recvAGShardPartial(p1);
                recvAGShardPartial(p2);
                recvAGShardPartial(p3);
            }

            if (bid == 0u && tid == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(
                        (live_elements * sizeof(__half) * 2u * std::size_t(P - 1)) / std::size_t(P)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        (did_transition ? 3u : 2u) * gridDim.x * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }

        /**
         * @brief Zero-barrier Wave64 adaptive Mode 1 (+0) / Mode 2 (+5) 1-shot FP32 allgather for tiny P == 4 payloads (`<= 64` words).
         *
         * Accelerates compact shard-argmax allgathers (`2` words for M=1 draft, `16` words for M=8 verify)
         * using 1 block x 1 wave64 (`0 B` LDS, `0` barriers, `PRIV = 0` on GFX9): reads all 5 adaptive
         * Mode 1/2 epoch words from ONE single 64-byte cacheline (`own_blk0_line + {0,7,1,5,6}`), overlaps
         * input load, pushes one `uint32_t` per active lane, and issues all 3 remote uncached reads in parallel.
         */
        __global__ __launch_bounds__(64)
        void peerPushWave1AllGatherP4FP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ input, std::uint32_t *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            constexpr int P = 4;
            const auto layout = binding.layout;
            if (layout.participants != P) __builtin_trap();
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows) __builtin_trap();

            const std::size_t capacity_elements = rows * columns;
            const std::size_t live_elements = std::size_t(live) * columns;
            const unsigned tid = threadIdx.x;

            // Read all 5 adaptive Mode 1/2 words from ONE 64-byte cacheline in parallel on lanes 0..4.
            std::uint64_t flag_word = 0u;
            if (tid < 5u)
            {
                std::size_t off = own_blk0_line;
                if (tid == 1u) off = own_blk0_line + 7u;
                else if (tid == 2u) off = own_blk0_line + 1u;
                else if (tid == 3u) off = own_blk0_line + 5u;
                else if (tid == 4u) off = own_blk0_line + 6u;
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const int p1 = (r + 1) & 3;
            const int p2 = (r + 2) & 3;
            const int p3 = (r + 3) & 3;
            std::uint32_t *const p1_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p1].inbox);
            std::uint32_t *const p2_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p2].inbox);
            std::uint32_t *const p3_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p3].inbox);
            std::uint64_t *const my_release_flag = (tid < 4u) ? binding.endpoints[tid].flags : nullptr;
            const std::size_t bank = layout.bank_elements;

            const bool active = (tid < live_elements);
            const std::uint32_t own_val = active ? loadGlobal<std::uint32_t>(input + tid) : 0u;

            std::uint64_t epoch = 0u;
            std::uint64_t cur_other_val = 0u;
            int use_mode1_i = 1;
            int did_transition_i = 0;
#if defined(__GFX9__) && defined(__clang__)
            {
                auto rd64 = [&](int lane) __attribute__((always_inline)) -> std::uint64_t {
                    return static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), lane)) |
                           (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), lane)) << 32);
                };
                const std::uint64_t m1_ep = rd64(0);
                const std::uint64_t m1_last = rd64(1);
                const std::uint64_t m3_ep = rd64(2);
                const std::uint64_t m2_ep = rd64(3);
                const std::uint64_t m2_last = rd64(4);
                const bool m1_active = (m1_ep >= m2_ep);
                const std::uint64_t prev_ep = m1_active ? m1_ep : m2_ep;
                const std::uint64_t last_other = m1_active ? m1_last : m2_last;
                cur_other_val = m1_active ? (m3_ep + m2_ep) : (m3_ep + m1_ep);
                if (prev_ep + 1u == 0u || prev_ep + 2u == 0u) __builtin_trap();
                use_mode1_i = m1_active ? 1 : 0;
                epoch = prev_ep + 1u;
                did_transition_i = (cur_other_val != last_other) ? 1 : 0;
            }
#else
            __shared__ PeerPushEpochState s_ep;
            __shared__ int s_use_mode1;
            __shared__ int shared_aborted;
            if (tid < 8u)
            {
                const std::uint64_t m1_ep = __shfl(flag_word, 0, 8);
                const std::uint64_t m1_last = __shfl(flag_word, 1, 8);
                const std::uint64_t m3_ep = __shfl(flag_word, 2, 8);
                const std::uint64_t m2_ep = __shfl(flag_word, 3, 8);
                const std::uint64_t m2_last = __shfl(flag_word, 4, 8);
                if (tid == 0u)
                {
                    const bool m1_active = (m1_ep >= m2_ep);
                    const std::uint64_t prev_ep = m1_active ? m1_ep : m2_ep;
                    const std::uint64_t last_other = m1_active ? m1_last : m2_last;
                    const std::uint64_t cur_other = m1_active ? (m3_ep + m2_ep) : (m3_ep + m1_ep);
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u) __builtin_trap();
                    s_use_mode1 = m1_active ? 1 : 0;
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            __syncthreads();
            use_mode1_i = s_use_mode1;
            epoch = s_ep.epoch;
            cur_other_val = s_ep.cur_other;
            did_transition_i = s_ep.did_transition;
#endif
            const bool use_mode1 = (use_mode1_i != 0);
            const std::size_t ep_off = use_mode1 ? 0u : 5u;
            const std::size_t last_other_off = use_mode1 ? 7u : 6u;
            const bool did_transition = (did_transition_i != 0);

            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = epoch;
                if (tid < 4u)
                    releaseGlobalEpoch(my_release_flag + own_blk0_line + ep_off, enter_ep);
                bool tr_aborted = false;
                if (tid < 4u && static_cast<int>(tid) != r)
                {
                    const auto index = std::size_t(tid) * layout.blocks * layout.flag_stride + ep_off;
                    tr_aborted = waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort);
                }
#if defined(__GFX9__) && defined(__clang__)
                if (__ballot(tr_aborted) != 0ull) return;
#else
                if (blockJoinAbort(tr_aborted, P, shared_aborted)) return;
#endif
                if (tid == 0u)
                    storeGlobalVolatile(own.flags + own_blk0_line + last_other_off, cur_other_val);
                epoch = enter_ep + 1u;
            }

            const std::size_t slot = (epoch & 1u) * std::size_t(P) * bank;
            const std::size_t send_off = slot + std::size_t(r) * bank;
            if (active)
            {
                storeGlobal<std::uint32_t>(p1_inbox + send_off + tid, own_val);
                storeGlobal<std::uint32_t>(p2_inbox + send_off + tid, own_val);
                storeGlobal<std::uint32_t>(p3_inbox + send_off + tid, own_val);
            }
#if defined(__GFX9__) && defined(__clang__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __syncthreads();
#endif
            if (tid < 4u)
                releaseGlobalEpoch(my_release_flag + own_blk0_line + ep_off, epoch);
            if (active)
                storeGlobal<std::uint32_t>(output + std::size_t(r) * capacity_elements + tid, own_val);

            bool aborted = false;
            if (tid < 4u && static_cast<int>(tid) != r)
            {
                const auto index = std::size_t(tid) * layout.blocks * layout.flag_stride + ep_off;
                aborted = waitPeerEpochSystem(own.flags + index, epoch, binding.abort);
            }
#if defined(__GFX9__) && defined(__clang__)
            if (__ballot(aborted) != 0ull) return;
#else
            if (blockJoinAbort(aborted, P, shared_aborted)) return;
#endif
            if (active)
            {
                const auto *own_in = reinterpret_cast<const std::uint32_t *>(own.inbox) + slot;
                const std::uint32_t v1 = loadUncachedInbox(own_in + std::size_t(p1) * bank + tid);
                const std::uint32_t v2 = loadUncachedInbox(own_in + std::size_t(p2) * bank + tid);
                const std::uint32_t v3 = loadUncachedInbox(own_in + std::size_t(p3) * bank + tid);
                storeGlobal<std::uint32_t>(output + std::size_t(p1) * capacity_elements + tid, v1);
                storeGlobal<std::uint32_t>(output + std::size_t(p2) * capacity_elements + tid, v2);
                storeGlobal<std::uint32_t>(output + std::size_t(p3) * capacity_elements + tid, v3);
            }
            if (tid == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * 3u));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * sizeof(std::uint64_t) * 3u));
            }
        }

        /**
         * @brief Mode 1 (256-thread, 1,024 floats/block) single-pass bit-exact FP32 direct-push allgather.
         *
         * Keeps full 60-CU saturation on large single-shot payloads (e.g. 62,080 vocabulary logits
         * across 61 CTAs x 256t) with overlapped input loads, direct scalar SGPR peer endpoints for
         * `P <= 4` (zero `flat_*` stores), and overlapped uncached inbox reads.
         */
        /**
         * @brief Adaptive Mode 1 (+0) / Mode 2 (+5) 1-shot bit-exact FP32 allgather into rank-major output.
         *
         * Dynamically selects the active decode collective mode on device in one uncached RTT
         * (`m1_blk0_ep >= m2_blk0_ep` -> Mode 1 1,024 floats/block; else Mode 2 1,280 floats/block).
         * Because whichever mode wins only increments its own block-0 epoch, the selection predicate
         * is monotonically self-reinforcing across all blocks and ranks with zero inter-block race.
         * Eliminates BOTH cross-GPU Mode 1 <-> Mode 2 transition barriers on every decode token for
         * BOTH lossless FP32 decode (Mode 1) and FP16 / FP32ViaFP16 decode (Mode 2).
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushAllGather1ShotFP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ input, std::uint32_t *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t capacity_elements = rows * columns;
            const std::size_t live_elements = std::size_t(live) * columns;
            const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
            const bool out_aligned16 = ((reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u) &&
                                       ((capacity_elements & 3u) == 0u);

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ PeerPushEpochState s_ep;
            __shared__ int s_use_mode1;
            __shared__ int shared_aborted;

            // Issue all 7 uncached Mode 1 + Mode 2 epoch words in parallel on wave-0 lanes 0..6 FIRST.
            std::uint64_t flag_word = 0u;
            if (threadIdx.x < 7u)
            {
                std::size_t off = 0u;
                if (threadIdx.x == 0u) off = flag_index + 0u;
                else if (threadIdx.x == 1u) off = flag_index + 7u;
                else if (threadIdx.x == 2u) off = own_blk0_line + 1u;
                else if (threadIdx.x == 3u) off = own_blk0_line + 5u;
                else if (threadIdx.x == 4u) off = own_blk0_line + 0u;
                else if (threadIdx.x == 5u) off = flag_index + 5u;
                else off = flag_index + 6u;
                flag_word = loadUncachedInbox(own.flags + off);
            }

            const bool fast_p4 = (P <= 4);
            std::uint32_t *p1_inbox = nullptr, *p2_inbox = nullptr, *p3_inbox = nullptr;
            std::uint64_t *my_release_flag = nullptr;
            if (fast_p4)
            {
                const int p1 = (r + 1 < P) ? (r + 1) : (r + 1 - P);
                p1_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p1].inbox);
                if (P > 2)
                {
                    const int p2 = (r + 2 < P) ? (r + 2) : (r + 2 - P);
                    p2_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p2].inbox);
                }
                if (P > 3)
                {
                    const int p3 = (r + 3 < P) ? (r + 3) : (r + 3 - P);
                    p3_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p3].inbox);
                }
                if (static_cast<int>(threadIdx.x) < P)
                    my_release_flag = binding.endpoints[threadIdx.x].flags;
            }
            else
            {
                populatePeerCache(binding.endpoints, P, cached_inboxes, cached_flags);
            }

            // Overlapped speculative Mode-1 input prefetch (always in-bounds, reused directly on Mode 1).
            const std::size_t first_m1 = std::size_t(blockIdx.x) * PeerPushLayout::elements_per_block;
            const std::size_t count_m1 = first_m1 < live_elements
                ? min(PeerPushLayout::elements_per_block, live_elements - first_m1) : 0u;
            const std::size_t vectors_m1 = count_m1 / 4u;
            UInt4 own_vec{0u, 0u, 0u, 0u};
            UInt4 own_vec1{0u, 0u, 0u, 0u};
            std::uint32_t own_scalar = 0u;
            if (threadIdx.x < vectors_m1)
                own_vec = loadUInt4Aligned(input + first_m1 + 4u * threadIdx.x, in_aligned16);
            if (4u * vectors_m1 + threadIdx.x < count_m1)
                own_scalar = input[first_m1 + 4u * vectors_m1 + threadIdx.x];

            if (threadIdx.x < 8u)
            {
                const std::uint64_t m1_prev = __shfl(flag_word, 0, 8);
                const std::uint64_t m1_last = __shfl(flag_word, 1, 8);
                const std::uint64_t m3_ep = __shfl(flag_word, 2, 8);
                const std::uint64_t m2_blk0 = __shfl(flag_word, 3, 8);
                const std::uint64_t m1_blk0 = __shfl(flag_word, 4, 8);
                const std::uint64_t m2_prev = __shfl(flag_word, 5, 8);
                const std::uint64_t m2_last = __shfl(flag_word, 6, 8);
                if (threadIdx.x == 0u)
                {
                    const bool m1_active = (m1_blk0 >= m2_blk0);
                    const std::uint64_t prev_ep = m1_active ? m1_prev : m2_prev;
                    const std::uint64_t last_other = m1_active ? m1_last : m2_last;
                    const std::uint64_t cur_other = m1_active ? (m3_ep + m2_blk0) : (m3_ep + m1_blk0);
                    if (prev_ep + 1u == 0u || prev_ep + 2u == 0u)
                        __builtin_trap();
                    s_use_mode1 = m1_active ? 1 : 0;
                    s_ep.epoch = prev_ep + 1u;
                    s_ep.cur_other = cur_other;
                    s_ep.did_transition = (cur_other != last_other) ? 1 : 0;
                }
            }
            ldsOnlyBarrier();

            const bool use_mode1 = (s_use_mode1 != 0);
            const std::size_t ag_mode2_blocks = rocmPeerPushAllGather1ShotBlocksFor(capacity_elements);
            if (!use_mode1 && blockIdx.x >= ag_mode2_blocks)
                return;

            const std::size_t ep_off = use_mode1 ? 0u : 5u;
            const std::size_t last_other_off = use_mode1 ? 7u : 6u;
            const std::size_t active_blocks = use_mode1 ? std::size_t(gridDim.x) : ag_mode2_blocks;
            const std::size_t first = use_mode1
                ? first_m1
                : (std::size_t(blockIdx.x) * rocmPeerPushAllGatherMode2ElementsPerBlock);
            const std::size_t count = use_mode1
                ? count_m1
                : (first < live_elements ? min(rocmPeerPushAllGatherMode2ElementsPerBlock, live_elements - first) : 0u);
            const std::size_t vectors = count / 4u;

            if (!use_mode1)
            {
                if (threadIdx.x < vectors)
                    own_vec = loadUInt4Aligned(input + first + 4u * threadIdx.x, in_aligned16);
                if (threadIdx.x + PeerPushLayout::threads < vectors)
                    own_vec1 = loadUInt4Aligned(input + first + 4u * (threadIdx.x + PeerPushLayout::threads), in_aligned16);
                if (4u * vectors + threadIdx.x < count)
                    own_scalar = input[first + 4u * vectors + threadIdx.x];
            }

            std::uint64_t epoch = s_ep.epoch;
            const bool did_transition = (s_ep.did_transition != 0);
            if (__builtin_expect(did_transition, 0))
            {
                const std::uint64_t enter_ep = epoch;
                if (fast_p4)
                {
                    if (static_cast<int>(threadIdx.x) < P)
                        releaseGlobalEpoch(my_release_flag + flag_index + ep_off, enter_ep);
                }
                else if (P <= kCachedPeerLimit)
                {
                    if (static_cast<int>(threadIdx.x) < P)
                        releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index + ep_off, enter_ep);
                }
                else
                {
                    for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                        releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index + ep_off, enter_ep);
                }
                bool tr_aborted = false;
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride + ep_off;
                        if (waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort))
                        {
                            tr_aborted = true;
                            break;
                        }
                    }
                }
                if (blockJoinAbort(tr_aborted, P, shared_aborted))
                    return;
                if (threadIdx.x == 0u)
                    storeGlobalVolatile(own.flags + flag_index + last_other_off, s_ep.cur_other);
                epoch = enter_ep + 1u;
            }

            const std::size_t slot = (epoch & 1u) * std::size_t(P) * layout.bank_elements;
            const std::size_t send_offset = slot + std::size_t(r) * layout.bank_elements + first;

            auto pushVec = [&](std::size_t vec_idx, const UInt4 &v) __attribute__((always_inline)) {
                const std::size_t vec_off = send_offset + 4u * vec_idx;
                if (fast_p4)
                {
                    storeGlobal<UInt4>(p1_inbox + vec_off, v);
                    if (P > 2) storeGlobal<UInt4>(p2_inbox + vec_off, v);
                    if (P > 3) storeGlobal<UInt4>(p3_inbox + vec_off, v);
                }
                else if (P <= kCachedPeerLimit)
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<UInt4>(reinterpret_cast<std::uint32_t *>(cached_inboxes[peer]) + vec_off, v);
                    }
                }
                else
                {
                    #pragma clang loop unroll(disable)
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<UInt4>(reinterpret_cast<std::uint32_t *>(binding.endpoints[peer].inbox) + vec_off, v);
                    }
                }
            };

            if (threadIdx.x < vectors)
                pushVec(threadIdx.x, own_vec);
            if (!use_mode1 && threadIdx.x + PeerPushLayout::threads < vectors)
                pushVec(threadIdx.x + PeerPushLayout::threads, own_vec1);
            if (4u * vectors + threadIdx.x < count)
            {
                const auto i = 4u * vectors + threadIdx.x;
                if (fast_p4)
                {
                    storeGlobal<std::uint32_t>(p1_inbox + send_offset + i, own_scalar);
                    if (P > 2) storeGlobal<std::uint32_t>(p2_inbox + send_offset + i, own_scalar);
                    if (P > 3) storeGlobal<std::uint32_t>(p3_inbox + send_offset + i, own_scalar);
                }
                else
                {
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        storeGlobal<std::uint32_t>(reinterpret_cast<std::uint32_t *>(binding.endpoints[peer].inbox) + send_offset + i, own_scalar);
                    }
                }
            }
            __syncthreads();
            if (fast_p4)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(my_release_flag + flag_index + ep_off, epoch);
            }
            else if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P)
                    releaseGlobalEpoch(cached_flags[threadIdx.x] + flag_index + ep_off, epoch);
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    releaseGlobalEpoch(binding.endpoints[peer].flags + flag_index + ep_off, epoch);
            }

            // Overlap own-shard write to rank-major output with peer flag arrival.
            const std::size_t own_out_base = std::size_t(r) * capacity_elements + first;
            if (threadIdx.x < vectors)
                storeUInt4Aligned(output + own_out_base + 4u * threadIdx.x, own_vec, out_aligned16);
            if (!use_mode1 && threadIdx.x + PeerPushLayout::threads < vectors)
                storeUInt4Aligned(output + own_out_base + 4u * (threadIdx.x + PeerPushLayout::threads), own_vec1, out_aligned16);
            if (4u * vectors + threadIdx.x < count)
            {
                const auto i = 4u * vectors + threadIdx.x;
                output[own_out_base + i] = own_scalar;
            }

            bool aborted = false;
            if (P <= kCachedPeerLimit)
            {
                if (static_cast<int>(threadIdx.x) < P && static_cast<int>(threadIdx.x) != r)
                {
                    const auto index = (std::size_t(threadIdx.x) * layout.blocks + blockIdx.x) * layout.flag_stride + ep_off;
                    aborted = waitPeerEpochSystem(own.flags + index, epoch, binding.abort);
                }
            }
            else
            {
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const auto index = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride + ep_off;
                        if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
            }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            const auto *own_in = reinterpret_cast<const std::uint32_t *>(own.inbox) + slot + first;
            auto recvVec = [&](std::size_t vec_idx) __attribute__((always_inline)) {
                const std::size_t off4 = 4u * vec_idx;
                if (P <= 4)
                {
                    const int p1 = (r + 1 < P) ? (r + 1) : (r + 1 - P);
                    const int p2 = (P > 2) ? ((r + 2 < P) ? (r + 2) : (r + 2 - P)) : 0;
                    const int p3 = (P > 3) ? ((r + 3 < P) ? (r + 3) : (r + 3 - P)) : 0;
                    const UInt4 v1 = loadUncachedInbox(
                        reinterpret_cast<const UInt4 *>(own_in + std::size_t(p1) * layout.bank_elements + off4));
                    const UInt4 v2 = (P > 2) ? loadUncachedInbox(
                        reinterpret_cast<const UInt4 *>(own_in + std::size_t(p2) * layout.bank_elements + off4)) : UInt4{};
                    const UInt4 v3 = (P > 3) ? loadUncachedInbox(
                        reinterpret_cast<const UInt4 *>(own_in + std::size_t(p3) * layout.bank_elements + off4)) : UInt4{};
                    storeUInt4Aligned(output + std::size_t(p1) * capacity_elements + first + off4, v1, out_aligned16);
                    if (P > 2) storeUInt4Aligned(output + std::size_t(p2) * capacity_elements + first + off4, v2, out_aligned16);
                    if (P > 3) storeUInt4Aligned(output + std::size_t(p3) * capacity_elements + first + off4, v3, out_aligned16);
                }
                else
                {
                    for (int s = 1; s < P; ++s)
                    {
                        const int p = (r + s < P) ? (r + s) : (r + s - P);
                        const UInt4 val = loadUncachedInbox(
                            reinterpret_cast<const UInt4 *>(own_in + std::size_t(p) * layout.bank_elements + off4));
                        storeUInt4Aligned(output + std::size_t(p) * capacity_elements + first + off4, val, out_aligned16);
                    }
                }
            };
            if (threadIdx.x < vectors)
                recvVec(threadIdx.x);
            if (!use_mode1 && threadIdx.x + PeerPushLayout::threads < vectors)
                recvVec(threadIdx.x + PeerPushLayout::threads);
            if (4u * vectors + threadIdx.x < count)
            {
                const auto i = 4u * vectors + threadIdx.x;
                for (int s = 1; s < P; ++s)
                {
                    const int p = (r + s < P) ? (r + s) : (r + s - P);
                    output[std::size_t(p) * capacity_elements + first + i] =
                        loadGlobalVolatile(own_in + std::size_t(p) * layout.bank_elements + i);
                }
            }
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * std::size_t(P - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>((did_transition ? 2u : 1u) * active_blocks * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }

        /// 256 threads x 8 floats = 2048 floats (8 KB/tile/peer); 60 CTAs saturate PCIe Gen4 on MI50.
        constexpr std::size_t kAGStreamingShardElems = PeerPushLayout::threads * 8u;
        constexpr std::size_t kAGStreamingMaxBlocks = 60u;

        /**
         * @brief Mode 3 streaming 2-slot bit-exact FP32 allgather for payloads exceeding `bank_elements`.
         *
         * Shares the Mode 3 (+1 enter/exit, +2 tile epoch, +4 last non-streaming gen) protocol
         * with `peerPushStreamingRSAGFP32ViaFP16Kernel` and leaves inactive capacity tails untouched.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void peerPushStreamingAllGatherFP32Kernel(PeerPushBinding binding,
            const std::uint32_t *__restrict__ input, std::uint32_t *__restrict__ output,
            const std::int32_t *__restrict__ live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
            {
                __builtin_trap();
            }
            const std::size_t capacity_elements = rows * columns;
            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t total_tiles = (live_elements + kAGStreamingShardElems - 1u) / kAGStreamingShardElems;
            const std::size_t bid = blockIdx.x;
            if (bid >= total_tiles)
            {
                return; // Equal-prefix live_rows guarantees every peer skips identical inactive blocks.
            }

            const std::size_t own_line = (std::size_t(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = (std::size_t(r) * layout.blocks) * layout.flag_stride;
            const std::uint64_t prev_exit_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u);
            const std::uint64_t small_ep =
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line) +
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line + 5u);
            const std::uint64_t last_small_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u);
            const std::uint64_t enter_ep = prev_exit_ep + 1u;
            const std::uint64_t base_tile_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u);
            if (!enter_ep || enter_ep + 1u == 0u)
            {
                __builtin_trap();
            }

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
                        const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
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
                return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kAGStreamingShardElems
                       + bid * kAGStreamingShardElems;
            };

            std::size_t n_iters = 0u;
            for (std::size_t tile = bid; tile < total_tiles; tile += gridDim.x, ++n_iters)
            {
                const std::uint64_t tile_ep = base_tile_ep + n_iters + 1u;
                const std::size_t slot = n_iters & 1u;
                const std::size_t off_base = tile * kAGStreamingShardElems;
                const bool tile_full = (off_base + kAGStreamingShardElems <= live_elements);

                if (n_iters >= 2u)
                {
                    for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                        if (peer != r)
                        {
                            const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                            if (waitPeerEpochSystem(own.flags + peer_line + 2u, tile_ep - 1u, binding.abort))
                            {
                                aborted = true;
                                break;
                            }
                        }
                    if (blockJoinAbort(aborted, P, shared_aborted)) return;
                }

                UInt4 own_v[2];
                const std::size_t own_out_base = std::size_t(r) * capacity_elements + off_base;
                if (tile_full)
                {
                    #pragma unroll
                    for (std::size_t v = 0u; v < 2u; ++v)
                    {
                        const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                        own_v[v] = loadUInt4(input + off_base + e);
                        for (int s = 1; s < P; ++s)
                        {
                            const int dst = (r + s < P) ? (r + s) : (r + s - P);
                            const int r_slot = (r < dst) ? r : (r - 1);
                            auto *dst_ptr = reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, cached_inboxes, dst)) + slotOff(slot, r_slot);
                            *reinterpret_cast<UInt4 *>(dst_ptr + e) = own_v[v];
                        }
                    }
                }
                else
                {
                    #pragma unroll
                    for (std::size_t v = 0u; v < 2u; ++v)
                    {
                        const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                        if (off_base + e + 3u < live_elements)
                        {
                            own_v[v] = loadUInt4(input + off_base + e);
                            for (int s = 1; s < P; ++s)
                            {
                                const int dst = (r + s < P) ? (r + s) : (r + s - P);
                                const int r_slot = (r < dst) ? r : (r - 1);
                                auto *dst_ptr = reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, cached_inboxes, dst)) + slotOff(slot, r_slot);
                                *reinterpret_cast<UInt4 *>(dst_ptr + e) = own_v[v];
                            }
                        }
                        else if (off_base + e < live_elements)
                        {
                            for (std::size_t c = 0u; c < 4u && off_base + e + c < live_elements; ++c)
                            {
                                const std::uint32_t val = input[off_base + e + c];
                                for (int s = 1; s < P; ++s)
                                {
                                    const int dst = (r + s < P) ? (r + s) : (r + s - P);
                                    const int r_slot = (r < dst) ? r : (r - 1);
                                    reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, cached_inboxes, dst))[slotOff(slot, r_slot) + e + c] = val;
                                }
                                output[own_out_base + e + c] = val;
                            }
                        }
                    }
                }
                __syncthreads();
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                        __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 2u,
                            tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

                // Overlap own-shard output store with remote peer arrival.
                if (tile_full)
                {
                    #pragma unroll
                    for (std::size_t v = 0u; v < 2u; ++v)
                    {
                        const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                        storeUInt4(output + own_out_base + e, own_v[v]);
                    }
                }
                else
                {
                    #pragma unroll
                    for (std::size_t v = 0u; v < 2u; ++v)
                    {
                        const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                        if (off_base + e + 3u < live_elements)
                            storeUInt4(output + own_out_base + e, own_v[v]);
                    }
                }

                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                    if (peer != r)
                    {
                        const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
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
                    std::uint32_t *dst_out = output + std::size_t(p) * capacity_elements + off_base;
                    if (tile_full)
                    {
                        #pragma unroll
                        for (std::size_t v = 0u; v < 2u; ++v)
                        {
                            const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                            const UInt4 val = *reinterpret_cast<const volatile UInt4 *>(src + e);
                            storeUInt4(dst_out + e, val);
                        }
                    }
                    else
                    {
                        #pragma unroll
                        for (std::size_t v = 0u; v < 2u; ++v)
                        {
                            const std::size_t e = (v * PeerPushLayout::threads + threadIdx.x) * 4u;
                            if (off_base + e + 3u < live_elements)
                            {
                                const UInt4 val = *reinterpret_cast<const volatile UInt4 *>(src + e);
                                storeUInt4(dst_out + e, val);
                            }
                            else if (off_base + e < live_elements)
                            {
                                const volatile std::uint32_t *src_v = reinterpret_cast<const volatile std::uint32_t *>(src);
                                for (std::size_t c = 0u; c < 4u && off_base + e + c < live_elements; ++c)
                                    dst_out[e + c] = src_v[e + c];
                            }
                        }
                    }
                }
                __syncthreads();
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
                    const auto peer_line = (std::size_t(peer) * layout.blocks + bid) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + peer_line + 1u, exit_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, P, shared_aborted)) return;

            if (bid == 0u && threadIdx.x == 0u)
            {
                const std::size_t active_blocks = total_tiles < gridDim.x ? total_tiles : std::size_t(gridDim.x);
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * std::size_t(P - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(
                        active_blocks * (n_iters + (need_enter_handshake ? 2u : 1u)) * sizeof(std::uint64_t) * std::size_t(P - 1)));
            }
        }
    }

    bool rocmPeerPushResidentCapacity(std::size_t &capacity)
    {
        capacity = 0;
        int per_cu = 0, per_cu_p4_small = 0, per_cu_fp32_rsag4 = 0, per_cu_fp32_rsag4_dual = 0, per_cu_fp32_rsag4_4w = 0, per_cu_fp16 = 0, per_cu_fused = 0, per_cu_stream = 0;
        int per_cu_ag1 = 0, per_cu_ag_wave1 = 0, per_cu_ag_stream = 0;
        int per_cu_small_fp16 = 0, per_cu_small_fused = 0, per_cu_wave1_rsag4 = 0;
        int per_cu_bcast = 0, per_cu_bcast_fp16 = 0, per_cu_bcast_chain_fp16 = 0, per_cu_bcast_packed = 0;
        int device = -1;
        if (hipGetDevice(&device) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, peerPushFP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_p4_small, peerPushP4SmallFP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_fp32_rsag4, peerPushWave1RSAGP4FP32Kernel, 64u, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_fp32_rsag4_dual, peerPushWave1RSAGP4DualFP32Kernel, 64u, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_fp32_rsag4_4w, peerPushFourWaveRSAGP4FP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_fp16, peerPushFP16Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_fused, peerPushFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_stream, peerPushStreamingRSAGFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_ag1, peerPushAllGather1ShotFP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_ag_wave1, peerPushWave1AllGatherP4FP32Kernel, 64u, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_ag_stream, peerPushStreamingAllGatherFP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_small_fp16, peerPushSmallFP16Kernel, rocmPeerPushSmallThreads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_small_fused, peerPushSmallFP32ViaFP16Kernel, rocmPeerPushSmallThreads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_wave1_rsag4, peerPushWave1RSAGP4FP32ViaFP16Kernel, 64u, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_bcast, peerPushBroadcastFP32Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_bcast_fp16, peerPushBroadcastFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_bcast_chain_fp16, peerPushBroadcastChainFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_bcast_packed, peerPushBroadcastPackedKernel, PeerPushLayout::threads, 0) != hipSuccess ||
            per_cu <= 0 || per_cu_p4_small <= 0 || per_cu_fp32_rsag4 <= 0 || per_cu_fp32_rsag4_dual <= 0 || per_cu_fp32_rsag4_4w <= 0 || per_cu_fp16 <= 0 || per_cu_fused <= 0 || per_cu_stream <= 0 ||
            per_cu_ag1 <= 0 || per_cu_ag_wave1 <= 0 || per_cu_ag_stream <= 0 ||
            per_cu_small_fp16 <= 0 || per_cu_small_fused <= 0 || per_cu_wave1_rsag4 <= 0 ||
            per_cu_bcast <= 0 || per_cu_bcast_fp16 <= 0 || per_cu_bcast_chain_fp16 <= 0 || per_cu_bcast_packed <= 0) return false;
        const std::size_t cus = rocmHardwareMetadata().at(device).compute_units;
        // Verify full co-residency of bounded streaming and Mode 2 small FP16 grids.
        if (std::size_t(per_cu_stream) * cus < kStreamingMaxBlocks) return false;
        if (std::size_t(per_cu_ag_stream) * cus < kAGStreamingMaxBlocks) return false;
        const int min_small = per_cu_small_fp16 < per_cu_small_fused ? per_cu_small_fp16 : per_cu_small_fused;
        constexpr std::size_t kMaxSmallBlocks =
            (rocmPeerPushSmallMaxElements + rocmPeerPushSmallElementsPerBlock - 1u) / rocmPeerPushSmallElementsPerBlock;
        if (std::size_t(min_small) * cus < kMaxSmallBlocks) return false;
        int effective_per_cu = per_cu;
        if (per_cu_p4_small < effective_per_cu) effective_per_cu = per_cu_p4_small;
        if (per_cu_fp32_rsag4 < effective_per_cu) effective_per_cu = per_cu_fp32_rsag4;
        if (per_cu_fp32_rsag4_dual < effective_per_cu) effective_per_cu = per_cu_fp32_rsag4_dual;
        if (per_cu_fp32_rsag4_4w < effective_per_cu) effective_per_cu = per_cu_fp32_rsag4_4w;
        if (per_cu_fp16 < effective_per_cu) effective_per_cu = per_cu_fp16;
        if (per_cu_fused < effective_per_cu) effective_per_cu = per_cu_fused;
        if (per_cu_ag1 < effective_per_cu) effective_per_cu = per_cu_ag1;
        if (per_cu_ag_wave1 < effective_per_cu) effective_per_cu = per_cu_ag_wave1;
        if (per_cu_bcast < effective_per_cu) effective_per_cu = per_cu_bcast;
        if (per_cu_bcast_fp16 < effective_per_cu) effective_per_cu = per_cu_bcast_fp16;
        if (per_cu_bcast_chain_fp16 < effective_per_cu) effective_per_cu = per_cu_bcast_chain_fp16;
        capacity = std::size_t(effective_per_cu) * cus;
        return true;
    }

    bool launchROCmPeerPushFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > binding.layout.bank_elements / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t)) return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - elements * sizeof(float) || b > UINTPTR_MAX - elements * sizeof(float) ||
            (a != b && a < b + elements * sizeof(float) && b < a + elements * sizeof(float))) return false;
        const std::size_t blocks = PeerPushLayout::blocksFor(elements);
        // For P == 4 decode ranges in [60 KB, 256 KB] (all exact-row MTP widths M = 6..16 at H = 2560),
        // 4-Wave (256T) Mode 1 RS+AG emits 4 KB contiguous peer write bursts (with vectorized float4 tail
        // handling for non-4-block multiples) and cuts remote PCIe flag atomics 4x without touching
        // prefill buckets (e.g. M = 128) or tiny 1-shot payloads (< 60 KB).
        constexpr std::size_t kFP32RSAGP4FourWaveMinElements = 15360u;
        constexpr std::size_t kFP32RSAGP4FourWaveMaxElements = 65536u;
        constexpr std::size_t kFP32RSAGP4DualMinElements = 20480u;
        constexpr std::size_t kFP32RSAGP4MinElements = 15360u;
        if (binding.layout.participants == 4 && elements >= kFP32RSAGP4FourWaveMinElements &&
            elements <= kFP32RSAGP4FourWaveMaxElements &&
            ((a & 15u) == 0u) && ((b & 15u) == 0u))
        {
            const std::size_t four_wave_blocks = (blocks + 3u) / 4u;
            hipLaunchKernelGGL(peerPushFourWaveRSAGP4FP32Kernel, dim3(four_wave_blocks),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (binding.layout.participants == 4 && elements >= kFP32RSAGP4DualMinElements &&
            (elements % (2u * PeerPushLayout::elements_per_block)) == 0u &&
            ((a & 15u) == 0u) && ((b & 15u) == 0u))
        {
            hipLaunchKernelGGL(peerPushWave1RSAGP4DualFP32Kernel, dim3(blocks / 2u),
                dim3(64u), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (binding.layout.participants == 4 && elements >= kFP32RSAGP4MinElements)
        {
            hipLaunchKernelGGL(peerPushWave1RSAGP4FP32Kernel, dim3(blocks),
                dim3(64u), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (binding.layout.participants == 4)
        {
            hipLaunchKernelGGL(peerPushP4SmallFP32Kernel, dim3(blocks),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        hipLaunchKernelGGL(peerPushFP32Kernel, dim3(blocks),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushReduceFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !count || count > binding.layout.bank_elements ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float)) return false;
        hipLaunchKernelGGL(peerPushReduceFP32Kernel, dim3(PeerPushLayout::blocksFor(count)),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, input, output, root, count);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushBroadcastFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !count || count > (std::numeric_limits<std::size_t>::max() / sizeof(float)) ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(std::uint32_t) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(std::uint32_t)) return false;
        const std::size_t total_chunks = PeerPushLayout::blocksFor(count);
        const std::size_t grid = (total_chunks < binding.layout.blocks) ? total_chunks : binding.layout.blocks;
        hipLaunchKernelGGL(peerPushBroadcastFP32Kernel, dim3(grid),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, input, output, root, count);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushBroadcastFP32ViaFP16(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !count || count > (std::numeric_limits<std::size_t>::max() / sizeof(float)) ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float)) return false;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - count * sizeof(float) || b > UINTPTR_MAX - count * sizeof(float) ||
            (a != b && a < b + count * sizeof(float) && b < a + count * sizeof(float))) return false;
        const std::size_t total_chunks =
            (count + kBroadcastFP16ChunkElems - 1u) / kBroadcastFP16ChunkElems;
        const std::size_t grid = (total_chunks < binding.layout.blocks) ? total_chunks : binding.layout.blocks;
        const bool use_chain = (binding.layout.participants > 2) && (total_chunks > 16u);
        if (use_chain)
        {
            hipLaunchKernelGGL(peerPushBroadcastChainFP32ViaFP16Kernel, dim3(grid),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, input, output, root, count);
        }
        else
        {
            hipLaunchKernelGGL(peerPushBroadcastFP32ViaFP16Kernel, dim3(grid),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, input, output, root, count);
        }
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushBroadcastPacked(const PeerPushBinding &binding,
        const PeerPushPackedBroadcastPacket &packet, int root, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            packet.field_count == 0u || packet.field_count > PeerPushPackedBroadcastPacket::kMaxFields ||
            packet.total_words == 0u || packet.total_words > PeerPushPackedBroadcastPacket::kMaxTotalWords ||
            packet.total_words > binding.layout.bank_elements) return false;
        std::uint32_t expected_offset = 0u;
        for (std::uint32_t f = 0u; f < packet.field_count; ++f)
        {
            const auto &field = packet.fields[f];
            if (!field.send_ptr || !field.recv_ptr || field.words == 0u ||
                field.offset_words != expected_offset ||
                reinterpret_cast<std::uintptr_t>(field.send_ptr) % alignof(std::uint32_t) ||
                reinterpret_cast<std::uintptr_t>(field.recv_ptr) % alignof(std::uint32_t)) return false;
            expected_offset += field.words;
        }
        if (expected_offset != packet.total_words) return false;
        hipLaunchKernelGGL(peerPushBroadcastPackedKernel, dim3(1u),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, packet, root);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushFP16(const PeerPushBinding &binding, const void *input, void *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > binding.layout.bank_elements / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(__half) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(__half) ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t)) return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - elements * sizeof(__half) || b > UINTPTR_MAX - elements * sizeof(__half) ||
            (a != b && a < b + elements * sizeof(__half) && b < a + elements * sizeof(__half))) return false;
        if (rocmPeerPushFP16UsesSmallDirect(binding.layout, elements))
        {
            hipLaunchKernelGGL(peerPushSmallFP16Kernel, dim3(rocmPeerPushFP16BlocksFor(binding.layout, elements)),
                dim3(rocmPeerPushSmallThreads), 0, static_cast<hipStream_t>(stream),
                binding, static_cast<const __half *>(input), static_cast<__half *>(output),
                live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        hipLaunchKernelGGL(peerPushFP16Kernel, dim3(PeerPushLayout::blocksFor(elements)),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, static_cast<const __half *>(input), static_cast<__half *>(output),
            live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > std::numeric_limits<std::size_t>::max() / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t)) return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
            a > UINTPTR_MAX - elements * sizeof(float) || b > UINTPTR_MAX - elements * sizeof(float) ||
            (a != b && a < b + elements * sizeof(float) && b < a + elements * sizeof(float))) return false;
        const std::size_t pm1 = static_cast<std::size_t>(binding.layout.participants - 1);
        const std::size_t max_blocks_by_inbox =
            (static_cast<std::size_t>(binding.layout.participants) * binding.layout.bank_elements) /
            (pm1 * kStreamingShardElems);
        const bool can_stream = (max_blocks_by_inbox >= 1u) && (binding.layout.blocks >= 1u);
        constexpr std::size_t kWave1RSAGP4MinElements = rocmPeerPushSmallMaxElements + 1u;
        constexpr std::size_t kWave1RSAGP4MaxElements = 65536u;
        const std::size_t rsag4_blocks =
            (elements + rocmPeerPushSmallElementsPerBlock - 1u) / rocmPeerPushSmallElementsPerBlock;
        if (binding.layout.participants == 4 &&
            elements >= kWave1RSAGP4MinElements &&
            elements <= kWave1RSAGP4MaxElements &&
            elements <= binding.layout.bank_elements &&
            rsag4_blocks <= binding.layout.blocks)
        {
            hipLaunchKernelGGL(peerPushWave1RSAGP4FP32ViaFP16Kernel, dim3(rsag4_blocks),
                dim3(64u), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (elements <= binding.layout.bank_elements && (elements <= kStreamingMinElements || !can_stream))
        {
            if (rocmPeerPushFP16UsesSmallDirect(binding.layout, elements))
            {
                hipLaunchKernelGGL(peerPushSmallFP32ViaFP16Kernel, dim3(rocmPeerPushFP16BlocksFor(binding.layout, elements)),
                    dim3(rocmPeerPushSmallThreads), 0, static_cast<hipStream_t>(stream),
                    binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
                return hipGetLastError() == hipSuccess;
            }
            hipLaunchKernelGGL(peerPushFP32ViaFP16Kernel, dim3(PeerPushLayout::blocksFor(elements)),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (!can_stream) return false;
        std::size_t max_blocks = kStreamingMaxBlocks < max_blocks_by_inbox ? kStreamingMaxBlocks : max_blocks_by_inbox;
        if (binding.layout.blocks < max_blocks) max_blocks = binding.layout.blocks;
        const std::size_t tile_elems = std::size_t(binding.layout.participants) * kStreamingShardElems;
        const std::size_t max_tiles = (elements + tile_elems - 1u) / tile_elems;
        const std::size_t launch_blocks = max_tiles < max_blocks ? max_tiles : max_blocks;
        hipLaunchKernelGGL(peerPushStreamingRSAGFP32ViaFP16Kernel, dim3(launch_blocks),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmPeerPushAllGatherFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > std::numeric_limits<std::size_t>::max() / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t)) return false;
        const std::size_t capacity_elements = rows * columns;
        const std::size_t participants = static_cast<std::size_t>(binding.layout.participants);
        if (capacity_elements > std::numeric_limits<std::size_t>::max() / sizeof(float) / participants)
            return false;
        const std::size_t send_bytes = capacity_elements * sizeof(float);
        const std::size_t recv_bytes = send_bytes * participants;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - send_bytes || b > UINTPTR_MAX - recv_bytes ||
            (a < b + recv_bytes && b < a + send_bytes)) return false;

        const std::size_t ag_blocks_m1 = PeerPushLayout::blocksFor(capacity_elements);
        if (binding.layout.participants == 4 && capacity_elements <= 64u &&
            capacity_elements <= binding.layout.bank_elements && ag_blocks_m1 <= binding.layout.blocks)
        {
            hipLaunchKernelGGL(peerPushWave1AllGatherP4FP32Kernel, dim3(1u),
                dim3(64u), 0, static_cast<hipStream_t>(stream),
                binding, reinterpret_cast<const std::uint32_t *>(input), reinterpret_cast<std::uint32_t *>(output),
                live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        if (capacity_elements <= binding.layout.bank_elements && ag_blocks_m1 <= binding.layout.blocks)
        {
            hipLaunchKernelGGL(peerPushAllGather1ShotFP32Kernel, dim3(ag_blocks_m1),
                dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
                binding, reinterpret_cast<const std::uint32_t *>(input), reinterpret_cast<std::uint32_t *>(output),
                live_rows, rows, columns, payload_bytes, metadata_bytes);
            return hipGetLastError() == hipSuccess;
        }
        const std::size_t pm1 = participants - 1u;
        const std::size_t max_blocks_by_inbox =
            (participants * binding.layout.bank_elements) / (pm1 * kAGStreamingShardElems);
        if (max_blocks_by_inbox < 1u || binding.layout.blocks < 1u) return false;
        std::size_t max_blocks = kAGStreamingMaxBlocks < max_blocks_by_inbox ? kAGStreamingMaxBlocks : max_blocks_by_inbox;
        if (binding.layout.blocks < max_blocks) max_blocks = binding.layout.blocks;
        const std::size_t max_tiles = (capacity_elements + kAGStreamingShardElems - 1u) / kAGStreamingShardElems;
        const std::size_t launch_blocks = max_tiles < max_blocks ? max_tiles : max_blocks;
        hipLaunchKernelGGL(peerPushStreamingAllGatherFP32Kernel, dim3(launch_blocks),
            dim3(PeerPushLayout::threads), 0, static_cast<hipStream_t>(stream),
            binding, reinterpret_cast<const std::uint32_t *>(input), reinterpret_cast<std::uint32_t *>(output),
            live_rows, rows, columns, payload_bytes, metadata_bytes);
        return hipGetLastError() == hipSuccess;
    }
}
