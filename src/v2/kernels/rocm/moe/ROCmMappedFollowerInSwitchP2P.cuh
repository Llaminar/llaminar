/**
 * @file ROCmMappedFollowerInSwitchP2P.cuh
 * @brief Device-side Switch-fabric Gen4 P2P broadcast (P0b) and associative int32 return pre-fold (P2b)
 *        for resident ROCm mapped-overlay follower megakernels (M=2..16 Grouped & M=17..512 Prefill).
 *
 * Design invariants (strictly 0-ULP, 0B spills on gfx906 & gfx1100, arbitrary P >= 2 mutual-P2P peers):
 *   - All cross-GPU payload traffic uses POSTED P2P writes (`address_space(1)`) into recipients'
 *     `peer_coherent` (`hipDeviceMallocUncached`) exchange slabs, followed by local HBM2 reads.
 *     Zero non-posted cross-PCIe reads and zero cross-PCIe atomics.
 *   - Per-peer-pair monotonic epoch counters (`local_epochs`) keyed by permanent clique slot
 *     (`peer_clique_ids`) guarantee lockstep synchronization even when distinct layers activate
 *     different subsets of the clique, with zero host synchronization or per-request reset.
 *   - Phase 0a exchanges 64-byte active-row bitmasks + eligibility modes across all peers in the
 *     active group (including valid-empty `live_entries == 0` lanes) so all peers agree identically
 *     on `do_p0b`, `do_p2b`, `union_rows`, striped `1/K` host-uplink readers, and cyclic load-balanced
 *     return owners `owner(rid)`.
 *   - Phase 2b non-owner active rows push adaptive `int16`/`int32` fixed-point rows to `owner(rid)`
 *     over switch P2P and emit `row_wide_flags[row] = kMoEOverlayRowWideFlagFoldedIntoPeer (2)` with
 *     zero host-mapped payload bytes; `owner(rid)` sums all active peers associatively in `int32_t`
 *     (`0-ULP`, `memcmp == 0`) and writes one adaptive `int16`/`int32` row to host-mapped `orig0`.
 */
#pragma once

#include "ROCmMappedFollowerMoEGrouped.h"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include "kernels/rocm/common/ROCmSignedDot4.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::mapped_follower_p2p
{
    using UInt4Vec = std::uint32_t __attribute__((ext_vector_type(4)));
    using Int4Vec = std::int32_t __attribute__((ext_vector_type(4)));

    inline constexpr std::uint32_t kP2PModeP0bEligible = 1u << 0u;
    inline constexpr std::uint32_t kP2PModeP2bEligible = 1u << 1u;
    inline constexpr std::uint32_t kP2PModeAborted = 1u << 2u;

    inline constexpr std::uint32_t kP2PActiveP0b = 1u << 0u;
    inline constexpr std::uint32_t kP2PActiveP2b = 1u << 1u;
    inline constexpr std::uint32_t kP2PActiveParticipating = 1u << 2u;
    inline constexpr std::uint32_t kP2PActiveValidEmpty = 1u << 3u;

    template <typename T>
    __device__ __forceinline__ void p2pStoreGlobal(void *ptr, T val) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        *reinterpret_cast<T __attribute__((address_space(1))) *>(reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
        *reinterpret_cast<T *>(ptr) = val;
#endif
    }

    __device__ __forceinline__ MappedFollowerP2PControl *p2pControlPtr(std::uint8_t *slab) noexcept
    {
        return reinterpret_cast<MappedFollowerP2PControl *>(slab + MappedFollowerP2PSlabLayout::kControlOffset);
    }

    __device__ __forceinline__ std::uint8_t *p2pHiddenRowPtr(
        std::uint8_t *slab, unsigned H, unsigned rid) noexcept
    {
        return slab + MappedFollowerP2PSlabLayout::hiddenInboxOffset() +
               static_cast<std::size_t>(rid) * MappedFollowerP2PSlabLayout::hiddenRowBytes(static_cast<int>(H));
    }

    __device__ __forceinline__ unsigned p2pPeerSlot(unsigned src_cid, unsigned dst_cid) noexcept
    {
        return (src_cid < dst_cid) ? src_cid : (src_cid - 1u);
    }

    __device__ __forceinline__ std::uint8_t *p2pReturnRowPtr(
        std::uint8_t *slab, unsigned max_rows, unsigned H, unsigned pslot, unsigned rid) noexcept
    {
        return slab + MappedFollowerP2PSlabLayout::returnInboxOffset(static_cast<int>(max_rows), static_cast<int>(H)) +
               (static_cast<std::size_t>(pslot) * static_cast<std::size_t>(max_rows) + static_cast<std::size_t>(rid)) *
                   MappedFollowerP2PSlabLayout::returnRowBytes(static_cast<int>(H));
    }

    __device__ __forceinline__ bool p2pWaitEpochNoFence(
        const std::uint64_t *flag_addr,
        std::uint64_t target,
        const MoEOverlayActivationEpochControl *control) noexcept
    {
        unsigned spins = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        const auto *gflag = reinterpret_cast<const std::uint64_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(flag_addr));
        while (__scoped_atomic_load_n(gflag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < target)
        {
            if ((spins & 1023u) == 1023u && control != nullptr)
            {
                const std::uint32_t st = moe_activation_packet_device::loadPeerPublished(&control->follower_status.state);
                if (st == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted))
                    return true;
            }
            __builtin_amdgcn_s_sleep(1u);
            ++spins;
        }
#else
        while (__hip_atomic_load(flag_addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target)
        {
            if ((spins & 1023u) == 1023u && control != nullptr)
            {
                const std::uint32_t st = moe_activation_packet_device::loadPeerPublished(&control->follower_status.state);
                if (st == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted))
                    return true;
            }
            __builtin_amdgcn_s_sleep(1u);
            ++spins;
        }
#endif
        return false;
    }

    __device__ __forceinline__ void p2pAcquireFence() noexcept
    {
#if defined(__gfx906__)
        asm volatile("" ::: "memory");
#else
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
    }

    /**
     * @brief Block-0 system-wide P2P peer barrier on uncached pair-epoch lines.
     *
     * BarrierKind: 0 = p0b_push_epoch, 1 = p2b_push_epoch.
     * Issues ONE single `__threadfence_system()` followed by K-1 relaxed system posted stores
     * (PCIe write-ordered after prior payload stores) and ONE acquire fence after all peers arrive,
     * eliminating redundant per-peer L2 cache flushes on gfx906.
     */
    template <unsigned BarrierKind>
    __device__ __forceinline__ void p2pBlock0SyncPeers(
        const MappedFollowerInSwitchP2PBinding &p2p,
        const MoEOverlayActivationEpochControl *control) noexcept
    {
        if (blockIdx.x != 0u)
            return;
        const unsigned tid = threadIdx.x;
        const unsigned K = p2p.peer_count;
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        auto *own_ctrl = p2pControlPtr(p2p.peer_slabs[my_peer]);

        if (tid < 64u)
            __threadfence_system();
        if (tid < K && tid != my_peer)
        {
            const unsigned q = tid;
            const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
            auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[q]);
            std::uint64_t *local_ep_ptr = nullptr;
            std::uint64_t *remote_flag_ptr = nullptr;
            if constexpr (BarrierKind == 0u)
            {
                local_ep_ptr = &own_ctrl->local_epochs.p0b_push_epoch[q_cid];
                remote_flag_ptr = &peer_ctrl->peer_flags[my_cid].p0b_push_epoch;
            }
            else
            {
                local_ep_ptr = &own_ctrl->local_epochs.p2b_push_epoch[q_cid];
                remote_flag_ptr = &peer_ctrl->peer_flags[my_cid].p2b_push_epoch;
            }
            const std::uint64_t ep = *reinterpret_cast<volatile std::uint64_t *>(local_ep_ptr) + 1u;
            *reinterpret_cast<volatile std::uint64_t *>(local_ep_ptr) = ep;
            __hip_atomic_store(remote_flag_ptr, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (tid == 0u)
        {
            #pragma unroll 1
            for (unsigned q = 0u; q < K; ++q)
            {
                if (q == my_peer)
                    continue;
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const std::uint64_t *local_ep_ptr = nullptr;
                const std::uint64_t *own_flag_ptr = nullptr;
                if constexpr (BarrierKind == 0u)
                {
                    local_ep_ptr = &own_ctrl->local_epochs.p0b_push_epoch[q_cid];
                    own_flag_ptr = &own_ctrl->peer_flags[q_cid].p0b_push_epoch;
                }
                else
                {
                    local_ep_ptr = &own_ctrl->local_epochs.p2b_push_epoch[q_cid];
                    own_flag_ptr = &own_ctrl->peer_flags[q_cid].p2b_push_epoch;
                }
                const std::uint64_t target_ep = *reinterpret_cast<const volatile std::uint64_t *>(local_ep_ptr);
                if (p2pWaitEpochNoFence(own_flag_ptr, target_ep, control))
                    break;
            }
            p2pAcquireFence();
        }
        __syncthreads();
    }

    /**
     * @brief Block-0 copy of local L2 `my_wide_mask[0..7]` to every peer's uncached `p2b_wide_mask[my_cid]`,
     *        followed by the P2b-push system-release barrier (`BarrierKind == 1`).
     */
    __device__ __forceinline__ void p2pBlock0PublishWideMaskAndSync(
        const MappedFollowerInSwitchP2PBinding &p2p,
        const MoEOverlayActivationEpochControl *control,
        const std::uint64_t *my_wide_mask) noexcept
    {
        if (blockIdx.x != 0u)
            return;
        const unsigned tid = threadIdx.x;
        const unsigned K = p2p.peer_count;
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        if (tid < 8u)
        {
            const std::uint64_t word = my_wide_mask[tid];
            #pragma unroll 1
            for (unsigned q = 0u; q < K; ++q)
            {
                if (q == my_peer)
                    continue;
                auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[q]);
                p2pStoreGlobal<std::uint64_t>(&peer_ctrl->p2b_wide_mask[my_cid].wide_mask[tid], word);
            }
        }
        __syncthreads();
        p2pBlock0SyncPeers<1u>(p2p, control);
    }

    /**
     * @brief Block-0 Phase-0a 64-byte active-row mask & mode exchange + deterministic P2P routing tables.
     *
     * Must be executed by ALL threads of Block 0 whenever `p2p.active()` is true (including on
     * valid-empty `live_entries == 0` and aborted lanes so no peer ever waits on a missing lane).
     */
    template <unsigned MaxRows, unsigned BlockDim, typename HeaderT>
    __device__ __forceinline__ void p2pBlock0Phase0aExchange(
        const MappedFollowerInSwitchP2PBinding &p2p,
        const MoEOverlayActivationEpochControl *control,
        HeaderT *gh,
        unsigned phys_rows,
        unsigned lr,
        const std::int32_t *row_ids,
        const std::int32_t *entry_offsets,
        bool p0b_want,
        bool p2b_want,
        bool valid_empty,
        bool aborted) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned K = p2p.peer_count;
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        const unsigned clamped_phys = min(phys_rows, MaxRows);
        const unsigned max_words = (clamped_phys + 63u) >> 6u;
        const std::uint8_t my_bit = static_cast<std::uint8_t>(1u << my_peer);

        // 1) Parallel zero of local masks & rid routing tables (0B private stack!).
        if (tid < 8u)
        {
            gh->p2p_my_mask[tid] = 0ULL;
            gh->p2p_my_pushed_wide_mask[tid] = 0ULL;
        }
        for (unsigned r = tid; r < clamped_phys; r += BlockDim)
        {
            gh->p2p_rid_to_local_row[r] = -1;
            gh->p2p_rid_peer_mask[r] = 0u;
            gh->p2p_rid_reader[r] = -1;
            gh->p2p_rid_owner[r] = -1;
        }
        __syncthreads();

        // 2) Parallel local active-row mask & local_row map build.
        if (!aborted && !valid_empty)
        {
            for (unsigned r = tid; r < lr; r += BlockDim)
            {
                if (entry_offsets[r + 1u] > entry_offsets[r])
                {
                    const unsigned rid = static_cast<unsigned>(row_ids[r]);
                    if (rid < clamped_phys)
                    {
                        atomicOr(
                            reinterpret_cast<unsigned long long *>(&gh->p2p_my_mask[rid >> 6u]),
                            1ULL << (rid & 63u));
                        gh->p2p_rid_to_local_row[rid] = static_cast<std::int16_t>(r);
                        gh->p2p_rid_peer_mask[rid] = my_bit;
                    }
                }
            }
        }
        __syncthreads();

        auto *own_ctrl = p2pControlPtr(p2p.peer_slabs[my_peer]);

        // 3) Parallel posted P2P mailbox write + single Wave-0 system fence + parallel relaxed flag post!
        std::uint64_t my_posted_ep = 0u;
        if (tid < K && tid != my_peer)
        {
            const unsigned q = tid;
            const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
            auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[q]);
            my_posted_ep =
                *reinterpret_cast<volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]) + 1u;
            *reinterpret_cast<volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]) = my_posted_ep;

            const std::uint32_t my_mode = aborted
                ? kP2PModeAborted
                : ((p0b_want ? kP2PModeP0bEligible : 0u) | (p2b_want ? kP2PModeP2bEligible : 0u));

            auto *dst_mb = &peer_ctrl->mailbox[my_posted_ep & 1u][my_cid];
            #pragma unroll 1
            for (unsigned w = 0u; w < max_words; ++w)
                p2pStoreGlobal<std::uint64_t>(&dst_mb->active_mask[w], gh->p2p_my_mask[w]);
            p2pStoreGlobal<std::uint32_t>(&dst_mb->mode_flags, my_mode);
        }
        if (tid < 64u)
            __threadfence_system();
        if (tid < K && tid != my_peer)
        {
            auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[tid]);
            __hip_atomic_store(
                &peer_ctrl->peer_flags[my_cid].p0a_epoch,
                my_posted_ep,
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();

        // 4) Wait all peers + single acquire fence + check eligibility modes.
        if (tid == 0u)
        {
            bool any_aborted = aborted;
            #pragma unroll 1
            for (unsigned q = 0u; q < K; ++q)
            {
                if (q == my_peer)
                    continue;
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const std::uint64_t target_ep =
                    *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                if (p2pWaitEpochNoFence(&own_ctrl->peer_flags[q_cid].p0a_epoch, target_ep, control))
                {
                    any_aborted = true;
                    break;
                }
            }
            p2pAcquireFence();

            bool all_p0b = p0b_want && !any_aborted;
            bool all_p2b = p2b_want && !any_aborted;
            if (!any_aborted)
            {
                #pragma unroll 1
                for (unsigned q = 0u; q < K; ++q)
                {
                    if (q == my_peer)
                        continue;
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const std::uint64_t target_ep =
                        *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                    const auto *src_mb = &own_ctrl->mailbox[target_ep & 1u][q_cid];
                    const std::uint32_t q_mode = *reinterpret_cast<const volatile std::uint32_t *>(&src_mb->mode_flags);
                    if ((q_mode & kP2PModeAborted) != 0u)
                    {
                        any_aborted = true;
                        all_p0b = false;
                        all_p2b = false;
                        break;
                    }
                    if ((q_mode & kP2PModeP0bEligible) == 0u)
                        all_p0b = false;
                    if ((q_mode & kP2PModeP2bEligible) == 0u)
                        all_p2b = false;
                }
            }
            std::uint32_t pre_flags = 0u;
            if (all_p0b) pre_flags |= kP2PActiveP0b;
            if (all_p2b) pre_flags |= kP2PActiveP2b;
            if (valid_empty && !any_aborted) pre_flags |= kP2PActiveValidEmpty;
            gh->p2p_active_flags = pre_flags;
            gh->p2p_union_count = 0u;
        }
        __syncthreads();

        // 5) Parallel per-64-row-word peer mask scatter + union word reduction (up to 8x parallel!).
        const std::uint32_t pre_flags = gh->p2p_active_flags;
        if ((pre_flags & (kP2PActiveP0b | kP2PActiveP2b)) != 0u)
        {
            if (tid < max_words)
            {
                const unsigned w = tid;
                std::uint64_t union_w = gh->p2p_my_mask[w];
                #pragma unroll 1
                for (unsigned q = 0u; q < K; ++q)
                {
                    if (q == my_peer)
                        continue;
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const std::uint64_t target_ep =
                        *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                    const auto *src_mb = &own_ctrl->mailbox[target_ep & 1u][q_cid];
                    std::uint64_t mw = *reinterpret_cast<const volatile std::uint64_t *>(&src_mb->active_mask[w]);
                    union_w |= mw;
                    const std::uint8_t q_bit = static_cast<std::uint8_t>(1u << q);
                    while (mw != 0ULL)
                    {
                        const unsigned b = static_cast<unsigned>(__ffsll(static_cast<long long>(mw)) - 1);
                        mw &= (mw - 1ULL);
                        const unsigned rid = (w << 6u) + b;
                        if (rid < clamped_phys)
                            gh->p2p_rid_peer_mask[rid] |= q_bit;
                    }
                }
                // Reuse gh->p2p_my_mask[w] to hold union_w for parallel prefix-sum below!
                gh->p2p_my_mask[w] = union_w;
            }
            __syncthreads();

            if (tid < max_words)
            {
                const unsigned w = tid;
                unsigned u_base = 0u;
                #pragma unroll 1
                for (unsigned prev = 0u; prev < w; ++prev)
                    u_base += static_cast<unsigned>(__popcll(gh->p2p_my_mask[prev]));
                std::uint64_t uw = gh->p2p_my_mask[w];
                unsigned u = u_base;
                while (uw != 0ULL)
                {
                    const unsigned b = static_cast<unsigned>(__ffsll(static_cast<long long>(uw)) - 1);
                    uw &= (uw - 1ULL);
                    const unsigned rid = (w << 6u) + b;
                    if (rid < clamped_phys)
                    {
                        gh->p2p_union_rows[u] = static_cast<std::uint16_t>(rid);
                        gh->p2p_rid_reader[rid] = static_cast<std::int8_t>(u % K);
                        const std::uint8_t pmask = gh->p2p_rid_peer_mask[rid];
                        const unsigned start = rid % K;
                        std::int8_t owner = -1;
                        #pragma unroll 1
                        for (unsigned s = 0u; s < K; ++s)
                        {
                            const unsigned cand = (start + s < K) ? (start + s) : (start + s - K);
                            if ((pmask & (1u << cand)) != 0u)
                            {
                                owner = static_cast<std::int8_t>(cand);
                                break;
                            }
                        }
                        gh->p2p_rid_owner[rid] = owner;
                        ++u;
                    }
                }
                if (w + 1u == max_words)
                {
                    gh->p2p_union_count = u;
                    std::uint32_t final_flags = (pre_flags & kP2PActiveValidEmpty);
                    if (u > 0u)
                    {
                        final_flags |= (pre_flags & (kP2PActiveP0b | kP2PActiveP2b)) | kP2PActiveParticipating;
                    }
                    gh->p2p_active_flags = final_flags;
                }
            }
        }
        __syncthreads();
    }

    /** @brief Compute 32-element Q8 block sum (`v_dot4_i32_i8`) from two contiguous `uint4` chunks. */
    __device__ __forceinline__ std::int32_t p2pQ8BlockSum(uint4 q0, uint4 q1) noexcept
    {
        std::int32_t sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.x), 0x01010101, 0);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.y), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.z), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q0.w), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.x), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.y), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.z), 0x01010101, sm);
        sm = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(q1.w), 0x01010101, sm);
        return sm;
    }

    /**
     * @brief 100%-coalesced direct `ExactQ8` row ingestion (Host RAM -> local SoA `(hq8, hsc, hsm)`).
     *
     * Eliminates strided `b*2`/`b*2+1` PCIe reads by loading contiguous `uint4` cache lines into
     * 4 KB LDS (`smem_q8_u4[256]`) and computing `sm` from 1-cycle LDS (with L2 fallback for `H > 4096`).
     */
    template <unsigned BlockDim>
    __device__ __forceinline__ void p2pCoalescedExactQ8DirectRow(
        const float *src_row,
        std::int8_t *dst_hq8_row,
        float *dst_hsc_row,
        std::int32_t *dst_hsm_row,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const bool stage_lds = (u4_q8 <= 256u);
        const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_row);
        const auto *src_scales = reinterpret_cast<const float *>(
            reinterpret_cast<const std::uint8_t *>(src_row) + H);
        auto *out_q8_u4 = reinterpret_cast<uint4 *>(dst_hq8_row);

        for (unsigned i = tid; i < u4_q8; i += BlockDim)
        {
            const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + i);
            out_q8_u4[i] = v;
            if (stage_lds)
                smem_q8_u4[i] = v;
        }
        if ((blocks & 3u) == 0u)
        {
            const unsigned u4_sc = blocks >> 2u;
            const auto *src_sc_u4 = reinterpret_cast<const uint4 *>(src_scales);
            auto *out_sc_u4 = reinterpret_cast<uint4 *>(dst_hsc_row);
            for (unsigned i = tid; i < u4_sc; i += BlockDim)
                out_sc_u4[i] = moe_activation_packet_device::loadPeerPublishedUint4(src_sc_u4 + i);
        }
        else
        {
            for (unsigned b = tid; b < blocks; b += BlockDim)
                dst_hsc_row[b] = moe_activation_packet_device::loadPeerPublished(src_scales + b);
        }
        __syncthreads();
        const uint4 *q_src = stage_lds ? smem_q8_u4 : out_q8_u4;
        for (unsigned b = tid; b < blocks; b += BlockDim)
            dst_hsm_row[b] = p2pQ8BlockSum(q_src[b * 2u], q_src[b * 2u + 1u]);
        __syncthreads();
    }

    /**
     * @brief P0b In-Switch Push: 100%-coalesced Host RAM read of one striped `ExactQ8` row,
     *        posted-P2P broadcast to every active peer `q != my_peer`, and simultaneous local SoA write
     *        when `my_local_row >= 0`.
     */
    template <unsigned BlockDim>
    __device__ __forceinline__ void p2pExactQ8PushRow(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned other_peers_mask,
        int my_local_row,
        unsigned rid,
        const float *src_row,
        std::int8_t *dst_hq8_base,
        float *dst_hsc_base,
        std::int32_t *dst_hsm_base,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const bool need_own = (my_local_row >= 0);
        const bool stage_lds = need_own && (u4_q8 <= 256u);

        const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_row);
        const auto *src_scales = reinterpret_cast<const float *>(
            reinterpret_cast<const std::uint8_t *>(src_row) + H);

        uint4 *out_q8_u4 = need_own
            ? reinterpret_cast<uint4 *>(dst_hq8_base + static_cast<std::size_t>(my_local_row) * H)
            : nullptr;
        float *out_sc = need_own
            ? (dst_hsc_base + static_cast<std::size_t>(my_local_row) * blocks)
            : nullptr;
        std::int32_t *out_sm = need_own
            ? (dst_hsm_base + static_cast<std::size_t>(my_local_row) * blocks)
            : nullptr;

        for (unsigned i = tid; i < u4_q8; i += BlockDim)
        {
            const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + i);
            const UInt4Vec pv{v.x, v.y, v.z, v.w};
            unsigned m = other_peers_mask;
            while (m != 0u)
            {
                const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                m &= (m - 1u);
                auto *dst_peer = reinterpret_cast<UInt4Vec *>(p2pHiddenRowPtr(p2p.peer_slabs[q], H, rid));
                p2pStoreGlobal<UInt4Vec>(dst_peer + i, pv);
            }
            if (need_own)
            {
                out_q8_u4[i] = v;
                if (stage_lds)
                    smem_q8_u4[i] = v;
            }
        }

        if ((blocks & 3u) == 0u)
        {
            const unsigned u4_sc = blocks >> 2u;
            const auto *src_sc_u4 = reinterpret_cast<const uint4 *>(src_scales);
            auto *out_sc_u4 = need_own ? reinterpret_cast<uint4 *>(out_sc) : nullptr;
            for (unsigned i = tid; i < u4_sc; i += BlockDim)
            {
                const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_sc_u4 + i);
                const UInt4Vec pv{v.x, v.y, v.z, v.w};
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    auto *dst_peer_sc = reinterpret_cast<UInt4Vec *>(p2pHiddenRowPtr(p2p.peer_slabs[q], H, rid) + H);
                    p2pStoreGlobal<UInt4Vec>(dst_peer_sc + i, pv);
                }
                if (need_own)
                    out_sc_u4[i] = v;
            }
        }
        else
        {
            for (unsigned b = tid; b < blocks; b += BlockDim)
            {
                const float sc = moe_activation_packet_device::loadPeerPublished(src_scales + b);
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    auto *dst_peer_sc = reinterpret_cast<float *>(p2pHiddenRowPtr(p2p.peer_slabs[q], H, rid) + H);
                    p2pStoreGlobal<float>(dst_peer_sc + b, sc);
                }
                if (need_own)
                    out_sc[b] = sc;
            }
        }

        if (need_own)
        {
            __syncthreads();
            const uint4 *q_src = stage_lds ? smem_q8_u4 : out_q8_u4;
            for (unsigned b = tid; b < blocks; b += BlockDim)
                out_sm[b] = p2pQ8BlockSum(q_src[b * 2u], q_src[b * 2u + 1u]);
            __syncthreads();
        }
    }

    /**
     * @brief P0b In-Switch Consume: local HBM2 read of one peer-posted `ExactQ8` row from
     *        our own uncached `hidden_inbox[rid]` -> local L2-cached SoA `(hq8, hsc, hsm)`.
     */
    template <unsigned BlockDim>
    __device__ __forceinline__ void p2pExactQ8ConsumeRow(
        std::uint8_t *own_slab,
        unsigned rid,
        std::int8_t *dst_hq8_row,
        float *dst_hsc_row,
        std::int32_t *dst_hsm_row,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const bool stage_lds = (u4_q8 <= 256u);
        const std::uint8_t *src_bytes = p2pHiddenRowPtr(own_slab, H, rid);
        const auto *src_qs_u4 = reinterpret_cast<const volatile UInt4Vec *>(src_bytes);
        auto *out_q8_u4 = reinterpret_cast<uint4 *>(dst_hq8_row);

        for (unsigned i = tid; i < u4_q8; i += BlockDim)
        {
            const UInt4Vec pv = src_qs_u4[i];
            const uint4 v = make_uint4(pv[0], pv[1], pv[2], pv[3]);
            out_q8_u4[i] = v;
            if (stage_lds)
                smem_q8_u4[i] = v;
        }
        if ((blocks & 3u) == 0u)
        {
            const unsigned u4_sc = blocks >> 2u;
            const auto *src_sc_u4 = reinterpret_cast<const volatile UInt4Vec *>(src_bytes + H);
            auto *out_sc_u4 = reinterpret_cast<uint4 *>(dst_hsc_row);
            for (unsigned i = tid; i < u4_sc; i += BlockDim)
            {
                const UInt4Vec pv = src_sc_u4[i];
                out_sc_u4[i] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
            }
        }
        else
        {
            const auto *src_sc = reinterpret_cast<const volatile float *>(src_bytes + H);
            for (unsigned b = tid; b < blocks; b += BlockDim)
                dst_hsc_row[b] = src_sc[b];
        }
        __syncthreads();
        const uint4 *q_src = stage_lds ? smem_q8_u4 : out_q8_u4;
        for (unsigned b = tid; b < blocks; b += BlockDim)
            dst_hsm_row[b] = p2pQ8BlockSum(q_src[b * 2u], q_src[b * 2u + 1u]);
        __syncthreads();
    }

    /** @brief Pack 8 int32 values known to fit in int16 into one 16-byte UInt4Vec. */
    __device__ __forceinline__ UInt4Vec p2pPack8Int16(int4 v0, int4 v1) noexcept
    {
        const std::uint32_t p0 = static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0.x)) |
                                 (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0.y)) << 16u);
        const std::uint32_t p1 = static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0.z)) |
                                 (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v0.w)) << 16u);
        const std::uint32_t p2 = static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1.x)) |
                                 (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1.y)) << 16u);
        const std::uint32_t p3 = static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1.z)) |
                                 (static_cast<std::uint32_t>(static_cast<std::uint16_t>(v1.w)) << 16u);
        return UInt4Vec{p0, p1, p2, p3};
    }

    /** @brief Return whether any lane of `(v0, v1)` exceeds signed 16-bit range `[-32768, 32767]`. */
    __device__ __forceinline__ bool p2pPairWide(int4 v0, int4 v1) noexcept
    {
        return (v0.x < -32768 || v0.x > 32767 || v0.y < -32768 || v0.y > 32767 ||
                v0.z < -32768 || v0.z > 32767 || v0.w < -32768 || v0.w > 32767 ||
                v1.x < -32768 || v1.x > 32767 || v1.y < -32768 || v1.y > 32767 ||
                v1.z < -32768 || v1.z > 32767 || v1.w < -32768 || v1.w > 32767);
    }

    /**
     * @brief P2b Non-Owner Push: pack one local L2 `row_fixed32` row adaptively (`int16` 5 KB / `int32` 10 KB),
     *        posted-P2P-write to `peer[owner].return_inbox[pslot, rid]`, record wide bit in local L2
     *        `my_pushed_wide_mask`, and write `wide_flags[row] = kMoEOverlayRowWideFlagFoldedIntoPeer (2)`.
     */
    template <unsigned BlockDim>
    __device__ __forceinline__ void p2pPushNonOwnerReturnRow(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned owner_peer,
        unsigned rid,
        unsigned row,
        const std::int32_t *own_row_fixed32,
        std::uint64_t *my_pushed_wide_mask,
        std::int32_t *wide_flags,
        std::int32_t *lds_row_i32,
        std::int32_t &wi_lds,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned chunks = H >> 3u;
        const bool cache_lds = (lds_row_i32 != nullptr) && (H <= 4096u);
        const auto *src_i4 = reinterpret_cast<const int4 *>(own_row_fixed32);

        int local_wide = 0;
        for (unsigned c_idx = tid; c_idx < chunks; c_idx += BlockDim)
        {
            const int4 v0 = src_i4[c_idx * 2u];
            const int4 v1 = src_i4[c_idx * 2u + 1u];
            if (p2pPairWide(v0, v1))
                local_wide = 1;
            if (cache_lds)
            {
                auto *lds4 = reinterpret_cast<int4 *>(lds_row_i32);
                lds4[c_idx * 2u] = v0;
                lds4[c_idx * 2u + 1u] = v1;
            }
        }
        if (tid == 0u)
            wi_lds = 0;
        __syncthreads();
        if (local_wide)
            wi_lds = 1;
        __syncthreads();
        const int any_wide = wi_lds;

        if (tid == 0u)
        {
            wide_flags[row] = kMoEOverlayRowWideFlagFoldedIntoPeer;
            if (any_wide)
            {
                atomicOr(
                    reinterpret_cast<unsigned long long *>(my_pushed_wide_mask + (rid >> 6u)),
                    1ULL << (rid & 63u));
            }
        }

        const unsigned my_cid = p2p.my_clique_id;
        const unsigned owner_cid = static_cast<unsigned>(p2p.peer_clique_ids[owner_peer]);
        const unsigned pslot = p2pPeerSlot(my_cid, owner_cid);
        std::uint8_t *dst_peer = p2pReturnRowPtr(p2p.peer_slabs[owner_peer], p2p.max_rows, H, pslot, rid);
        const auto *rd4 = cache_lds ? reinterpret_cast<const int4 *>(lds_row_i32) : src_i4;

        for (unsigned c_idx = tid; c_idx < chunks; c_idx += BlockDim)
        {
            const int4 v0 = rd4[c_idx * 2u];
            const int4 v1 = rd4[c_idx * 2u + 1u];
            if (!any_wide)
            {
                p2pStoreGlobal<UInt4Vec>(reinterpret_cast<UInt4Vec *>(dst_peer) + c_idx, p2pPack8Int16(v0, v1));
            }
            else
            {
                auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_peer);
                p2pStoreGlobal<Int4Vec>(dst_i4 + c_idx * 2u, Int4Vec{v0.x, v0.y, v0.z, v0.w});
                p2pStoreGlobal<Int4Vec>(dst_i4 + c_idx * 2u + 1u, Int4Vec{v1.x, v1.y, v1.z, v1.w});
            }
        }
        __syncthreads();
    }

    /**
     * @brief P2b Owner Fold & Host Write: associatively sum own L2 `row_fixed32` with all active peers'
     *        local uncached `return_inbox` slices in `int32_t` (`0-ULP`), pack adaptively `int16`/`int32`,
     *        and NT-store once to host-mapped `mapped_out[orig0 * H]`.
     */
    template <unsigned BlockDim>
    __device__ __forceinline__ void p2pFoldAndWriteOwnerReturnRow(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned other_peers_mask,
        unsigned rid,
        unsigned row,
        unsigned orig0,
        std::int32_t *own_row_fixed32,
        float *mapped_out,
        std::int32_t *wide_flags,
        std::int32_t *lds_row_i32,
        std::int32_t &wi_lds,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned chunks = H >> 3u;
        const bool cache_lds = (lds_row_i32 != nullptr) && (H <= 4096u);
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        std::uint8_t *own_slab = p2p.peer_slabs[my_peer];
        const auto *own_ctrl = p2pControlPtr(own_slab);

        // Precompute 8-bit peer-wide mask once per row from uncached p2b_wide_mask.
        unsigned other_wide_bits = 0u;
        {
            unsigned m = other_peers_mask;
            const unsigned w = rid >> 6u;
            const unsigned b = rid & 63u;
            while (m != 0u)
            {
                const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                m &= (m - 1u);
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const std::uint64_t wm =
                    *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->p2b_wide_mask[q_cid].wide_mask[w]);
                if (((wm >> b) & 1ULL) != 0ULL)
                    other_wide_bits |= (1u << q);
            }
        }

        auto *src_i4 = reinterpret_cast<int4 *>(own_row_fixed32);
        int local_wide = 0;
        for (unsigned c_idx = tid; c_idx < chunks; c_idx += BlockDim)
        {
            int4 v0 = src_i4[c_idx * 2u];
            int4 v1 = src_i4[c_idx * 2u + 1u];

            unsigned m = other_peers_mask;
            while (m != 0u)
            {
                const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                m &= (m - 1u);
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const unsigned pslot = p2pPeerSlot(q_cid, my_cid);
                const std::uint8_t *inbox_row = p2pReturnRowPtr(own_slab, p2p.max_rows, H, pslot, rid);
                if (((other_wide_bits >> q) & 1u) == 0u)
                {
                    const UInt4Vec pk =
                        reinterpret_cast<const volatile UInt4Vec *>(inbox_row)[c_idx];
                    v0.x += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] & 0xFFFFu));
                    v0.y += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] >> 16u));
                    v0.z += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] & 0xFFFFu));
                    v0.w += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] >> 16u));
                    v1.x += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[2] & 0xFFFFu));
                    v1.y += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[2] >> 16u));
                    v1.z += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[3] & 0xFFFFu));
                    v1.w += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[3] >> 16u));
                }
                else
                {
                    const auto *p_i4 = reinterpret_cast<const volatile Int4Vec *>(inbox_row);
                    const Int4Vec pv0 = p_i4[c_idx * 2u];
                    const Int4Vec pv1 = p_i4[c_idx * 2u + 1u];
                    v0.x += pv0[0]; v0.y += pv0[1]; v0.z += pv0[2]; v0.w += pv0[3];
                    v1.x += pv1[0]; v1.y += pv1[1]; v1.z += pv1[2]; v1.w += pv1[3];
                }
            }

            if (p2pPairWide(v0, v1))
                local_wide = 1;
            if (cache_lds)
            {
                auto *lds4 = reinterpret_cast<int4 *>(lds_row_i32);
                lds4[c_idx * 2u] = v0;
                lds4[c_idx * 2u + 1u] = v1;
            }
            else if (other_peers_mask != 0u)
            {
                // Stage folded sum into own L2-cached row_fixed32 so Pass 2 avoids re-reading uncached inboxes.
                src_i4[c_idx * 2u] = v0;
                src_i4[c_idx * 2u + 1u] = v1;
            }
        }

        if (tid == 0u)
            wi_lds = 0;
        __syncthreads();
        if (local_wide)
            wi_lds = 1;
        __syncthreads();
        const int any_wide = wi_lds;
        if (tid == 0u)
            wide_flags[row] = any_wide ? 1 : 0;

        float *dst_slot = mapped_out + static_cast<std::size_t>(orig0) * H;
        const auto *rd4 = cache_lds ? reinterpret_cast<const int4 *>(lds_row_i32) : src_i4;
        for (unsigned c_idx = tid; c_idx < chunks; c_idx += BlockDim)
        {
            const int4 v0 = rd4[c_idx * 2u];
            const int4 v1 = rd4[c_idx * 2u + 1u];
            if (!any_wide)
            {
                __builtin_nontemporal_store(
                    p2pPack8Int16(v0, v1), reinterpret_cast<UInt4Vec *>(dst_slot) + c_idx);
            }
            else
            {
                auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
                __builtin_nontemporal_store(Int4Vec{v0.x, v0.y, v0.z, v0.w}, dst_i4 + c_idx * 2u);
                __builtin_nontemporal_store(Int4Vec{v1.x, v1.y, v1.z, v1.w}, dst_i4 + c_idx * 2u + 1u);
            }
        }
        __syncthreads();
    }

} // namespace llaminar2::rocm::mapped_follower_p2p
