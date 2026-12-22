/**
 * @file ROCmInlinePeerPushP4Small.cuh
 * @brief Inline 1-CTA (1024T) Mode-1 P==4 2560-float PeerPush FP32 AllReduce helper (0-ULP, 0B spills).
 *
 * Executes all three Mode-1 PeerPush blocks (`sub_blk = 0, 1, 2` covering `1024 + 1024 + 512 = 2560`
 * floats = `640` float4 vectors across `3 x 256 = 768` threads) concurrently inside a single
 * `1024`-thread cooperative CTA, preserving:
 *   - Exact Mode-1 `PeerPushLayout::elements_per_block` (`1024`-float) inbox & epoch-flag ownership
 *     (`(rank * layout.blocks + sub_blk) * layout.flag_stride`), 100% interoperable with standalone
 *     `peerPushP4SmallFP32Kernel`, Mode-2/Mode-3 transitions, and `rocmShadowWave1AllGatherP4Pair`.
 *   - Exact 0-ULP ascending rank-order FP32 reduction `((v0 + v1) + v2) + v3`.
 *   - Optional direct LDS mirror (`lds_out4`) so `DenseFAM1WithInputMix` Phase 0a feeds
 *     `norm_embedding` without a second global load while `bid 0..3` overlap `norm_hidden[0..3]`.
 *   - Self-resetting last-CTA retirement helper (`rocmRetireLastCTA`) using the unused second half
 *     of `kBarrierBytes` (`bar + 64`, byte offset 256) so `DenseFAPostM1` and `HCFFNM1TP4RouterQ8`
 *     retire 59 CTAs immediately and run AR#1 / AR#2 inline on the 60th retiring CTA.
 */
#pragma once

#include <hip/hip_runtime.h>

#include "collective/PeerPushReduction.h"
#include "kernels/common/DeviceFP32NumericalContract.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier::inline_pp
{
    using Float4Vec = float __attribute__((ext_vector_type(4)));

    // Overlay-safe word offsets inside kBarrierBytes (512 B = 128 uint32 words):
    //   - gridBarrier / gridBarrier1024 uses words 0,4,8,...,60  (bytes [0..255]).
    //   - prefillGridSync<0..7> (PrefillQSA/PLE) uses words 0,16,32,48,64,80,96,112 (Phase * 16).
    // Place our zero-initialized self-resetting counters on separate 64 B cache lines strictly
    // disjoint from every Phase * 16 prefill barrier word:
    //   - word  68 (byte 272, CL4): DenseFAM1WithInputMix norm_hidden arrival counter
    //   - word  84 (byte 336, CL5): DenseFAM1WithInputMix AR#0 + norm_embedding ready flag
    //   - word 100 (byte 400, CL6): rocmRetireLastCTA counter (DenseFAPostM1 / HCFFNM1TP4RouterQ8)
    inline constexpr std::size_t kOverlapNormHiddenArrWordOffset = 68u;
    inline constexpr std::size_t kOverlapEmbReadyWordOffset = 84u;
    inline constexpr std::size_t kRetireCounterWordOffset = 100u;
    inline constexpr std::size_t kRetireLdsFlagByteOffset = 128u; // Disjoint from InlineMode1Shared [0..80).
    inline constexpr std::size_t kInlinePeerPushElems2560 = 2560u;
    inline constexpr std::size_t kInlinePeerPushVecs2560 = 640u;
    inline constexpr unsigned kInlinePeerPushSubBlocks2560 = 3u;
    inline constexpr std::size_t kInlinePeerPushElems2048 = 2048u;
    inline constexpr std::size_t kInlinePeerPushVecs2048 = 512u;
    inline constexpr unsigned kInlinePeerPushSubBlocks2048 = 2u;

    struct alignas(8) InlineMode1EpochState
    {
        std::uint64_t epoch;
        std::uint64_t cur_other;
        int did_transition;
        int pad;
    };

    struct alignas(16) InlineMode1Shared
    {
        InlineMode1EpochState ep[3];
        int shared_aborted;
    };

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
    __device__ __forceinline__ void storeGlobalVolatile(T *ptr, T val) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        *reinterpret_cast<volatile T __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
        *reinterpret_cast<volatile T *>(ptr) = val;
#endif
    }

    template <typename T>
    __device__ __forceinline__ T loadUncached(const T *ptr) noexcept
    {
#if defined(__gfx906__) && defined(__clang__)
        const auto *gptr = reinterpret_cast<const T __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return __builtin_nontemporal_load(gptr);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        return *reinterpret_cast<const volatile T __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
#else
        return *reinterpret_cast<const volatile T *>(ptr);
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

    __device__ __forceinline__ void ldsOnlyBarrier() noexcept
    {
#if defined(__GFX9__) && defined(__clang__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    }

    __device__ __forceinline__ void vmBarrier() noexcept
    {
#if defined(__GFX9__) && defined(__clang__)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    }

    /**
     * @brief Retire all CTAs except the last one (`grid_size`-th), self-resetting `retire_ctr` to 0.
     *
     * Every CTA waits for its own VMEM stores to reach L2 (`vmBarrier`) before atomically incrementing
     * `retire_ctr`. Only the final retiring CTA returns `true` (after an agent-acquire fence); the other
     * `grid_size - 1` CTAs return `false` immediately with zero spinning.
     */
    __device__ __forceinline__ bool rocmRetireLastCTA(
        std::uint32_t *retire_ctr,
        std::uint32_t *lds_flag,
        unsigned grid_size,
        int tid) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        vmBarrier();
        if (__builtin_amdgcn_readfirstlane(tid) < 64)
        {
            unsigned old = 1u;
#if defined(__GFX9__) && defined(__clang__)
            auto *ctr = retire_ctr;
            asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                         : "+s"(old)
                         : "s"(ctr)
                         : "memory");
            const bool is_last = (old == (grid_size - 1u));
            if (is_last)
            {
                unsigned zero = 0u;
                asm volatile("s_atomic_swap %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(zero)
                             : "s"(ctr)
                             : "memory");
            }
            if (tid == 0)
                *lds_flag = is_last ? 1u : 0u;
#else
            if (tid == 0)
            {
                old = __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const bool is_last = (old == (grid_size - 1u));
                if (is_last)
                    __hip_atomic_store(retire_ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                *lds_flag = is_last ? 1u : 0u;
            }
#endif
        }
        ldsOnlyBarrier();
        const bool is_last = (*lds_flag != 0u);
        if (is_last)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
        }
        return is_last;
#else
        (void)retire_ctr;
        (void)lds_flag;
        (void)grid_size;
        (void)tid;
        return false;
#endif
    }

    /**
     * @brief Execute exact Mode-1 P==4 2560-float FP32 AllReduce inside one 1024-thread CTA.
     *
     * @tparam LoadInputUncached Set true when reading L2-resident output just written by sibling CTAs
     *                           within the same kernel (bypasses potentially stale CU L1D lines).
     * @param binding   Authenticated 4-rank PeerPushBinding (`blocks >= 3`, `bank_elements >= 2560`).
     * @param input     Input FP32 buffer (2560 elements, may alias `output` in-place).
     * @param output    Output FP32 buffer (2560 elements, 16B-aligned in production arena).
     * @param lds_raw   Caller-provided 16B-aligned LDS scratch (`>= sizeof(InlineMode1Shared)` = 80 B).
     * @param lds_out4  Optional 640-element `float4` LDS mirror (e.g. `DenseFAM1WithInputMix` Phase 0a).
     */
    template <bool LoadInputUncached, std::size_t Elems = kInlinePeerPushElems2560>
    __device__ __forceinline__ bool rocmInlinePeerPushP4Small(
        const llaminar2::PeerPushBinding &binding,
        const float *__restrict__ input,
        float *__restrict__ output,
        void *lds_raw,
        float4 *lds_out4 = nullptr) noexcept
    {
        static_assert(Elems == kInlinePeerPushElems2560 || Elems == kInlinePeerPushElems2048,
                      "rocmInlinePeerPushP4Small supports 2560 or 2048 FP32 elements");
#if defined(__HIP_DEVICE_COMPILE__)
        constexpr int P = 4;
        constexpr std::size_t kVecs = Elems >> 2u;
        constexpr unsigned kSubBlocks = static_cast<unsigned>((Elems + 1023u) >> 10u);
        const auto layout = binding.layout;
        if (layout.participants != P || !binding.endpoints || !binding.abort ||
            layout.blocks < kSubBlocks ||
            layout.bank_elements < Elems)
        {
            __builtin_trap();
        }

        const unsigned tid = threadIdx.x;
        const unsigned sub_blk = tid >> 8u;   // 0..kSubBlocks-1 active; remaining idle
        const unsigned sub_tid = tid & 255u;  // 0..255
        const bool active_blk = (sub_blk < kSubBlocks);
        const bool has_vec = (tid < kVecs);

        const int r = binding.rank;
        const auto own = binding.endpoints[r];
        const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
        const std::size_t flag_index =
            (std::size_t(r) * layout.blocks + std::size_t(sub_blk)) * layout.flag_stride;

        auto *lds_state = reinterpret_cast<InlineMode1Shared *>(lds_raw);
        if (tid == 0u)
            lds_state->shared_aborted = 0;

        // 1. Issue all 4 uncached Mode-1 epoch loads per sub-block (waves 0, 4, 8) overlapped with input load.
        std::uint64_t flag_word = 0u;
        if (active_blk && sub_tid < 4u)
        {
            const std::size_t off = (sub_tid < 2u)
                ? (flag_index + (sub_tid == 0u ? 0u : 7u))
                : (own_blk0_line + (sub_tid == 2u ? 1u : 5u));
            flag_word = loadUncached(own.flags + off);
        }

        const int p1 = (r + 1) & 3;
        const int p2 = (r + 2) & 3;
        const int p3 = (r + 3) & 3;
        float *const p1_inbox = binding.endpoints[p1].inbox;
        float *const p2_inbox = binding.endpoints[p2].inbox;
        float *const p3_inbox = binding.endpoints[p3].inbox;
        std::uint64_t *const my_release_flag =
            (active_blk && sub_tid < 4u) ? binding.endpoints[sub_tid].flags : nullptr;
        const std::size_t bank = layout.bank_elements;
        const bool in_aligned16 = (reinterpret_cast<std::uintptr_t>(input) & 15u) == 0u;
        const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(output) & 15u) == 0u;

        Float4Vec own_vec{0.0f, 0.0f, 0.0f, 0.0f};
        if (has_vec)
        {
            const float *src_ptr = input + std::size_t(tid << 2u);
            if constexpr (LoadInputUncached)
            {
                if (__builtin_expect(in_aligned16, 1))
                    own_vec = loadUncached(reinterpret_cast<const Float4Vec *>(src_ptr));
                else
                    own_vec = Float4Vec{
                        loadUncached(src_ptr + 0), loadUncached(src_ptr + 1),
                        loadUncached(src_ptr + 2), loadUncached(src_ptr + 3)};
            }
            else
            {
                if (__builtin_expect(in_aligned16, 1))
                    own_vec = loadGlobal<Float4Vec>(src_ptr);
                else
                    own_vec = Float4Vec{src_ptr[0], src_ptr[1], src_ptr[2], src_ptr[3]};
            }
        }

        if (active_blk && sub_tid < 4u)
        {
            auto rd64 = [&](int src_lane) __attribute__((always_inline)) -> std::uint64_t {
#if defined(__GFX9__) && defined(__clang__)
                return static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), src_lane)) |
                       (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), src_lane)) << 32);
#else
                return __shfl(flag_word, src_lane, 4);
#endif
            };
            const std::uint64_t prev_ep = rd64(0);
            const std::uint64_t last_other = rd64(1);
            const std::uint64_t cur_other = rd64(2) + rd64(3);
            if (sub_tid == 0u)
            {
                if (prev_ep + 1u == 0u || prev_ep + 2u == 0u)
                    __builtin_trap();
                lds_state->ep[sub_blk].epoch = prev_ep + 1u;
                lds_state->ep[sub_blk].cur_other = cur_other;
                lds_state->ep[sub_blk].did_transition = (cur_other != last_other) ? 1 : 0;
            }
        }
        ldsOnlyBarrier();

        std::uint64_t epoch = active_blk ? lds_state->ep[sub_blk].epoch : 0u;
        const bool my_transition = active_blk && (lds_state->ep[sub_blk].did_transition != 0);
        const bool any_transition =
            (kSubBlocks == 3u)
                ? ((lds_state->ep[0].did_transition | lds_state->ep[1].did_transition |
                    lds_state->ep[2].did_transition) != 0)
                : ((lds_state->ep[0].did_transition | lds_state->ep[1].did_transition) != 0);
        if (__builtin_expect(any_transition, 0))
        {
            if (my_transition)
            {
                const std::uint64_t enter_ep = epoch;
                if (sub_tid < 4u)
                    releaseGlobalEpoch(my_release_flag + flag_index, enter_ep);
                if (sub_tid < 4u && static_cast<int>(sub_tid) != r)
                {
                    const auto index = (std::size_t(sub_tid) * layout.blocks + std::size_t(sub_blk)) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + index, enter_ep, binding.abort))
                        atomicOr(&lds_state->shared_aborted, 1);
                }
                epoch = enter_ep + 1u;
            }
            ldsOnlyBarrier();
            if (lds_state->shared_aborted != 0)
                return false;
            if (my_transition && sub_tid == 0u)
                storeGlobalVolatile(own.flags + flag_index + 7u, lds_state->ep[sub_blk].cur_other);
        }

        // 2. Push 640 float4 vectors (2560 floats) into all 3 peer inboxes concurrently.
        const std::size_t slot = (epoch & 1u) * std::size_t(P) * bank;
        if (has_vec)
        {
            const std::size_t vec_off = slot + std::size_t(r) * bank + std::size_t(tid << 2u);
            storeGlobal<Float4Vec>(p1_inbox + vec_off, own_vec);
            storeGlobal<Float4Vec>(p2_inbox + vec_off, own_vec);
            storeGlobal<Float4Vec>(p3_inbox + vec_off, own_vec);
        }
        vmBarrier();
        if (active_blk && sub_tid < 4u)
            releaseGlobalEpoch(my_release_flag + flag_index, epoch);

        // 3. Wait for all 3 remote peers per sub-block (waves 0, 4, 8 in parallel).
        if (active_blk && sub_tid < 4u && static_cast<int>(sub_tid) != r)
        {
            const auto index = (std::size_t(sub_tid) * layout.blocks + std::size_t(sub_blk)) * layout.flag_stride;
            if (waitPeerEpochSystem(own.flags + index, epoch, binding.abort))
                atomicOr(&lds_state->shared_aborted, 1);
        }
        ldsOnlyBarrier();
        if (lds_state->shared_aborted != 0)
            return false;

        // 4. Reduce in exact 0-ULP ascending rank order ((v0 + v1) + v2) + v3.
        if (has_vec)
        {
            const std::size_t i = std::size_t(tid << 2u);
            const float *inbox_slot = own.inbox + slot + i;
            const Float4Vec v0 = (r == 0) ? own_vec : loadUncached(reinterpret_cast<const Float4Vec *>(inbox_slot + std::size_t(0) * bank));
            const Float4Vec v1 = (r == 1) ? own_vec : loadUncached(reinterpret_cast<const Float4Vec *>(inbox_slot + std::size_t(1) * bank));
            const Float4Vec v2 = (r == 2) ? own_vec : loadUncached(reinterpret_cast<const Float4Vec *>(inbox_slot + std::size_t(2) * bank));
            const Float4Vec v3 = (r == 3) ? own_vec : loadUncached(reinterpret_cast<const Float4Vec *>(inbox_slot + std::size_t(3) * bank));
            const Float4Vec sum{
                device_fp32_contract::add(device_fp32_contract::add(device_fp32_contract::add(v0[0], v1[0]), v2[0]), v3[0]),
                device_fp32_contract::add(device_fp32_contract::add(device_fp32_contract::add(v0[1], v1[1]), v2[1]), v3[1]),
                device_fp32_contract::add(device_fp32_contract::add(device_fp32_contract::add(v0[2], v1[2]), v2[2]), v3[2]),
                device_fp32_contract::add(device_fp32_contract::add(device_fp32_contract::add(v0[3], v1[3]), v2[3]), v3[3])};
            if (__builtin_expect(out_aligned16, 1))
                storeGlobal<Float4Vec>(output + i, sum);
            else
                for (int k = 0; k < 4; ++k) output[i + k] = sum[k];
            if (lds_out4 != nullptr)
                lds_out4[tid] = make_float4(sum[0], sum[1], sum[2], sum[3]);
        }
        return true;
#else
        (void)binding;
        (void)input;
        (void)output;
        (void)lds_raw;
        (void)lds_out4;
        return false;
#endif
    }

    template <bool LoadInputUncached>
    __device__ __forceinline__ bool rocmInlinePeerPushP4Small2560(
        const llaminar2::PeerPushBinding &binding,
        const float *__restrict__ input,
        float *__restrict__ output,
        void *lds_raw,
        float4 *lds_out4 = nullptr) noexcept
    {
        return rocmInlinePeerPushP4Small<LoadInputUncached, kInlinePeerPushElems2560>(
            binding, input, output, lds_raw, lds_out4);
    }
} // namespace llaminar2::rocm::grouped_verifier::inline_pp
