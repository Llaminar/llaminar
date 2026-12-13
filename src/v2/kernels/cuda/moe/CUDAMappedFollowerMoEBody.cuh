/**
 * @file CUDAMappedFollowerMoEBody.cuh
 * @brief Resident cooperative CUDA mapped-overlay follower megakernel body.
 *
 * Included by `CUDAMappedFollowerMoEShard0.cu`, `CUDAMappedFollowerMoEShard1.cu`,
 * and `CUDAMappedFollowerMoEShardCompat.cu`.
 *
 * Executes the complete per-layer mapped follower pipeline in ONE cooperative
 * CUDA kernel launch (`256` threads/CTA, `0B` register spills, zero `-rdc`
 * non-inlined device calls):
 *   Phase 0 (Block 0): Timeline acquire -> cooperative dispatch validation &
 *           L2 metadata staging -> empty-stage fast return -> RCU execution-bank
 *           acquisition -> parallel local-mask filter & histogram observation.
 *   Phase 1 (Grid): Single-read coalesced PCIe hidden Q8 quantization (supporting
 *           both FP32 and ExactQ8 `MainPrefill` dispatch wire formats, `CompactRows`
 *           and `SharedPhysicalRows`).
 *   Phase 2 (Grid): Resident paired Gate+Up+SwiGLU-Q8 using the exact 16-partition
 *           ordered-K tree (`CUDAMoEBatchInvariantPolicy`, 0-ULP bit-identical to
 *           `M=1` serial and staged `CUDAMoEKernel`).
 *   Phase 3 (Grid): Direct-to-mapped preweighted Down using the exact 16-partition
 *           ordered-K tree, writing coalesced `float4` FP32 stores (standard decode /
 *           grouped MTP verifier / FP32 prefill) OR placement-invariant
 *           `FixedPoint32Adaptive16` int16/int32 pre-folded rows (`MainPrefill`).
 *   Phase 4 (Grid fence + Block 0 Thread 0): System-scope PCIe fence -> return
 *           descriptor & timeline publication -> CUDA `%globaltimer` service telemetry.
 */
#pragma once

#include "kernels/cuda/moe/CUDAMappedFollowerMoE.h"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "execution/moe/MoEOverlayActivationAdmissionPublication.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::mapped_follower_moe::detail
{
    inline constexpr unsigned kFollowerThreads = 256u;
    inline constexpr unsigned kFollowerWarps = kFollowerThreads / 32u; // 8 warps/CTA
    inline constexpr int kOrderedKPartitions =
        llaminar2::CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
    static_assert(kOrderedKPartitions == 16);
    static_assert(llaminar2::CUDAMoEBatchInvariantPolicy::down_k_partitions == 16);

    inline constexpr float kPrefillFixedScale = 4096.0f;
    inline constexpr float kPrefillFixedClamp = 16000.0f;
    inline constexpr unsigned kFollowerMaxGroupC = 4u;
    inline constexpr unsigned kFollowerHistMaxE = 512u;

    /** @brief Convert typed protocol enum to raw ABI integer. */
    template <typename Enum>
    __device__ __forceinline__ std::uint32_t rawEnum(Enum value) noexcept
    {
        return static_cast<std::uint32_t>(value);
    }

    /** @brief Bitwise equality on 128-bit protocol digests. */
    __device__ __forceinline__ bool sameDigest(
        const MoEOverlayActivationDigest &a,
        const MoEOverlayActivationDigest &b) noexcept
    {
        return a.low == b.low && a.high == b.high;
    }

    /** @brief Cache-volatile peer-published scalar load (bypasses L1, observes system memory). */
    template <typename T>
    __device__ __forceinline__ T loadPeerPublished(const T *addr) noexcept
    {
#if defined(__CUDA_ARCH__)
        return __ldcv(addr);
#else
        return *addr;
#endif
    }

    /** @brief System-scope acquire 64-bit load. */
    __device__ __forceinline__ std::uint64_t loadSystemAcquire64(const std::uint64_t *addr) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(
            *const_cast<std::uint64_t *>(addr));
        return ref.load(::cuda::memory_order_acquire);
#else
        return *addr;
#endif
    }

    /** @brief System-scope acquire 32-bit load. */
    __device__ __forceinline__ std::uint32_t loadSystemAcquire32(const std::uint32_t *addr) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> ref(
            *const_cast<std::uint32_t *>(addr));
        return ref.load(::cuda::memory_order_acquire);
#else
        return *addr;
#endif
    }

    /** @brief System-scope relaxed 64-bit load (used in bounded spin-wait). */
    __device__ __forceinline__ std::uint64_t loadSystemRelaxed64(const std::uint64_t *addr) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(
            *const_cast<std::uint64_t *>(addr));
        return ref.load(::cuda::memory_order_relaxed);
#else
        return *addr;
#endif
    }

    /** @brief System-scope spin wait until `*binding.signal >= binding.value`, then acquire fence. */
    __device__ __forceinline__ std::uint64_t waitSystemAcquire64(
        const MoEOverlayActivationTimelineWaitDeviceBinding &binding) noexcept
    {
        std::uint64_t observed = 0u;
        while (true)
        {
            observed = loadSystemRelaxed64(binding.signal);
            if (observed >= binding.value)
                break;
#if defined(__CUDA_ARCH__)
            __nanosleep(64u);
#endif
        }
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_thread_fence(::cuda::memory_order_acquire, ::cuda::thread_scope_system);
#endif
        return observed;
    }

    /** @brief System-scope relaxed 64-bit store after an explicit `__threadfence_system()`. */
    __device__ __forceinline__ void storeSystemRelaxed64(
        const MoEOverlayActivationTimelinePublishDeviceBinding &binding) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*binding.signal);
        ref.store(binding.value, ::cuda::memory_order_relaxed);
#else
        *binding.signal = binding.value;
#endif
    }

    /** @brief CUDA nanosecond wall clock (`%globaltimer`). */
    __device__ __forceinline__ std::uint64_t globalTimerNs() noexcept
    {
#if defined(__CUDA_ARCH__)
        std::uint64_t ns = 0u;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
        return ns;
#else
        return 0u;
#endif
    }

    /** @brief Saturating 64-bit atomic add matching `DeviceMoEOverlayServiceTelemetryDevice.inl`. */
    __device__ __forceinline__ bool saturatingAtomicAdd64(
        std::uint64_t *dst,
        std::uint64_t inc) noexcept
    {
        auto *const addr = reinterpret_cast<unsigned long long *>(dst);
        unsigned long long observed = *addr;
        while (true)
        {
            constexpr unsigned long long kMax = ~0ull;
            const bool overflow = inc > (kMax - observed);
            const unsigned long long desired = overflow ? kMax : (observed + inc);
            const unsigned long long prior = atomicCAS(addr, observed, desired);
            if (prior == observed)
                return !overflow;
            observed = prior;
        }
    }

    /** @brief Quantize one FP32 contribution to exact IEEE RNE fixed-point int32 (scale 2^12). */
    __device__ __forceinline__ std::int32_t quantizePrefillFixed32(float v) noexcept
    {
        const float clamped = fmaxf(-kPrefillFixedClamp, fminf(kPrefillFixedClamp, v));
        return __float2int_rn(clamped * kPrefillFixedScale);
    }

    /** @brief Pack 8 in-range int32 values into one 16-byte uint4 (8 signed int16 values). */
    __device__ __forceinline__ uint4 pack8Int32ToInt16Uint4(
        std::int32_t v0, std::int32_t v1, std::int32_t v2, std::int32_t v3,
        std::int32_t v4, std::int32_t v5, std::int32_t v6, std::int32_t v7) noexcept
    {
        auto pack2 = [](std::int32_t a, std::int32_t b) -> std::uint32_t {
            const auto la = static_cast<std::uint16_t>(static_cast<std::int16_t>(a));
            const auto lb = static_cast<std::uint16_t>(static_cast<std::int16_t>(b));
            return static_cast<std::uint32_t>(la) | (static_cast<std::uint32_t>(lb) << 16u);
        };
        return make_uint4(pack2(v0, v1), pack2(v2, v3), pack2(v4, v5), pack2(v6, v7));
    }

    /** @brief Validate active follower grant (already admitted by Stage 0 grant kernel). */
    __device__ __forceinline__ bool followerGrantActive(
        const MoEOverlayActivationEpochControl *control,
        const MoEOverlayActivationDeviceEpochGrant *grant,
        std::uint32_t stage_ordinal,
        std::int32_t physical_rows) noexcept
    {
        return control && grant && physical_rows > 0 &&
               grant->digest.valid() && grant->generation != 0u &&
               grant->placement_epoch != 0u &&
               grant->stage_count > stage_ordinal &&
               grant->physical_rows == physical_rows &&
               grant->endpoint == rawEnum(MoEOverlayActivationEndpoint::Follower) &&
               grant->graph_role != MoEOverlayInferenceGraphRole::None &&
               grant->state == rawEnum(MoEOverlayActivationEndpointState::Active) &&
               grant->code == rawEnum(MoEOverlayActivationStatusCode::Success);
    }

    /** @brief Lightweight inline failure publisher (zero 192B local snapshot, zero stack frame). */
    __device__ __forceinline__ void followerPublishFailureGranted(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationDeviceEpochGrant *grant,
        MoEOverlayActivationOperation operation,
        MoEOverlayActivationStatusCode code,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::uint64_t observed_timeline,
        std::uint32_t failure_diagnostic = 0u,
        std::uint32_t failure_auxiliary = 0u) noexcept
    {
        if (grant && grant->state == rawEnum(MoEOverlayActivationEndpointState::Aborted))
            return;
        if (grant)
        {
            grant->state = rawEnum(MoEOverlayActivationEndpointState::Aborted);
            grant->code = rawEnum(code);
        }
        if (!control)
            return;
        auto *status = &control->follower_status;
        status->digest = MoEOverlayActivationDigest{
            .low = loadPeerPublished(&control->identity.digest.low),
            .high = loadPeerPublished(&control->identity.digest.high),
        };
        status->generation = loadPeerPublished(&control->identity.epoch_generation);
        status->observed_timeline = observed_timeline;
        status->operation = rawEnum(operation);
        status->code = rawEnum(code);
        status->last_model_layer = model_layer_index;
        status->failure_diagnostic = failure_diagnostic;
        status->failure_auxiliary = failure_auxiliary;
        status->last_consumed_stage = grant ? grant->last_consumed_stage : -1;
        status->last_published_stage = grant ? grant->last_published_stage : -1;
        status->published_payload_bytes = grant ? grant->published_payload_bytes : 0u;
        status->published_shared_hidden_bytes = grant ? grant->published_shared_hidden_bytes : 0u;
        status->published_live_rows = grant ? grant->published_live_rows : 0u;
        status->published_live_entries = grant ? grant->published_live_entries : 0u;
        status->published_stage_count = grant ? grant->published_stage_count : 0u;
        __threadfence_system();
        status->state = rawEnum(MoEOverlayActivationEndpointState::Aborted);
    }

    /** @brief Publish follower success matching `MoEOverlayActivationPacketDevice.inl::publishSuccess`. */
    __device__ __forceinline__ void followerPublishSuccess(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationDeviceEpochGrant *grant,
        MoEOverlayActivationOperation operation,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::uint64_t timeline,
        bool consumed,
        bool published,
        std::uint64_t payload_bytes = 0u,
        std::uint64_t live_rows = 0u,
        std::uint64_t live_entries = 0u) noexcept
    {
        if (!control || !grant)
            return;
        grant->code = rawEnum(MoEOverlayActivationStatusCode::Success);
        if (consumed)
            grant->last_consumed_stage = static_cast<std::int32_t>(stage_ordinal);
        if (published)
            grant->last_published_stage = static_cast<std::int32_t>(stage_ordinal);

        if (published && operation == MoEOverlayActivationOperation::PublishReturn)
        {
            grant->published_payload_bytes += payload_bytes;
            grant->published_live_rows += live_rows;
            grant->published_live_entries += live_entries;
            ++grant->published_stage_count;
        }

        if (stage_ordinal + 1u != grant->stage_count || !consumed || !published)
            return;

        grant->state = rawEnum(MoEOverlayActivationEndpointState::Complete);
        auto *status = &control->follower_status;
        status->digest = grant->digest;
        status->generation = grant->generation;
        status->observed_timeline = timeline;
        status->operation = rawEnum(operation);
        status->code = rawEnum(MoEOverlayActivationStatusCode::Success);
        status->last_model_layer = model_layer_index;
        status->last_consumed_stage = grant->last_consumed_stage;
        status->last_published_stage = grant->last_published_stage;
        status->published_payload_bytes = grant->published_payload_bytes;
        status->published_shared_hidden_bytes = grant->published_shared_hidden_bytes;
        status->published_live_rows = grant->published_live_rows;
        status->published_live_entries = grant->published_live_entries;
        status->published_stage_count = grant->published_stage_count;
        __threadfence_system();
        status->state = rawEnum(MoEOverlayActivationEndpointState::Complete);
    }

    /** @brief Acquire this grant's dispatch publication word with anti-ABA abort check. */
    __device__ __forceinline__ std::uint64_t followerAcquireGrantedDispatchPublication(
        const MoEOverlayActivationEpochControl *control,
        std::uint32_t bank,
        std::uint64_t timeline) noexcept
    {
        return awaitMoEOverlayGrantedDispatchPublication(
            timeline,
            [&]() { return loadSystemAcquire64(&control->buffers[bank].dispatch_signal.value); },
            [&]() {
                return moeOverlayActivationAdmissionWaitAborted(
                    loadSystemAcquire64(&control->admission.ready_signal),
                    [&]() { return loadSystemAcquire32(&control->admission.state); });
            },
            [&]() {
#if defined(__CUDA_ARCH__)
                __nanosleep(64u);
#endif
            });
    }

    /** @brief Protocol-exact return metadata pack using the already-acquired follower grant. */
    __device__ __forceinline__ void followerPackReturnMetadataGranted(
        const MoEOverlayActivationReturnPackLaunch &launch) noexcept
    {
        auto *control = launch.control;
        constexpr auto operation = MoEOverlayActivationOperation::PublishReturn;
        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::int32_t expected_previous =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != static_cast<std::int32_t>(launch.stage_ordinal) ||
            launch.grant->last_published_stage != expected_previous)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
        if (timeline == 0u ||
            launch.grant->live_entries > launch.returned.route_slot_capacity ||
            launch.grant->live_entries >
                launch.grant->live_rows * static_cast<std::uint64_t>(launch.dispatch.top_k))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const bool fp_wire = moeOverlayUsesFixedPointReturnWire(
            launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows);
        const std::uint64_t payload_bytes = moeOverlayReturnPayloadBytesWithPolicy(
            launch.grant->live_rows,
            launch.grant->live_entries,
            static_cast<std::uint32_t>(launch.returned.d_model),
            fp_wire);
        auto &dst_desc = control->buffers[bank].return_descriptor;
        dst_desc.digest = launch.grant->digest;
        dst_desc.timeline = timeline;
        dst_desc.placement_epoch = launch.grant->placement_epoch;
        dst_desc.live_rows = launch.grant->live_rows;
        dst_desc.live_entries = launch.grant->live_entries;
        dst_desc.payload_bytes = payload_bytes;
        dst_desc.stage_ordinal = launch.stage_ordinal;
        dst_desc.model_layer_index = launch.model_layer_index;
        followerPublishSuccess(
            control, launch.grant, operation, launch.stage_ordinal, launch.model_layer_index,
            timeline, /*consumed=*/true, /*published=*/true,
            payload_bytes, launch.grant->live_rows, launch.grant->live_entries);
    }

    /** @brief Resolve one 16-partition slice of a single NativeQuantised projection. */
    template <std::uint8_t CB>
    __device__ __forceinline__ float followerDotPartition(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int N,
        int K,
        int b_start,
        int b_end) noexcept
    {
        if (b_start >= b_end)
            return 0.0f;
        if constexpr (CB == kDynamicCodebook)
        {
            return native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::PartitionPartial>(
                desc, col, act_codes, act_scales, N, K, b_start, b_end);
        }
        else
        {
            return native_quantised_dot_desc_range<CB, NativeMoEDotOrder::PartitionPartial>(
                desc, col, act_codes, act_scales, N, K, b_start, b_end);
        }
    }

    /**
     * @brief Compute one 32-column Down tile via the exact 16-partition ordered-K tree.
     *
     * All 8 warps compute the 16 ordered partitions (`2` partitions/warp) into
     * `s_partials[16][32]`; Warp 0 folds `p = 0..15` via `moe_accumulate_rn`
     * and applies `moe_weight_route_rn(route_weight, sum)`, matching
     * `CUDAMoEKernels.cu` bit-for-bit across `M=1`, `M=2..16`, and `Prefill`.
     */
    template <std::uint8_t DownCB>
    __device__ __forceinline__ float followerComputeDownTile32(
        const DeviceNativeQuantisedMatrixDesc &down_desc,
        const std::int8_t *__restrict__ swiglu_codes,
        const float *__restrict__ swiglu_scales,
        int col_base,
        int H,
        int F,
        float route_weight,
        bool expert_valid,
        float (&s_partials)[kOrderedKPartitions][32]) noexcept
    {
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;
        const int col = col_base + static_cast<int>(lane);
        const int f_blocks = F >> 5;
        const int blocks_per_part = (f_blocks + kOrderedKPartitions - 1) / kOrderedKPartitions;

#pragma unroll
        for (int p = static_cast<int>(warp); p < kOrderedKPartitions; p += static_cast<int>(kFollowerWarps))
        {
            float val = 0.0f;
            if (expert_valid && col < H)
            {
                const int b_start = p * blocks_per_part;
                const int b_end = min(f_blocks, b_start + blocks_per_part);
                val = followerDotPartition<DownCB>(
                    down_desc, col, swiglu_codes, swiglu_scales, H, F, b_start, b_end);
            }
            s_partials[p][lane] = val;
        }
        __syncthreads();

        float weighted = 0.0f;
        if (warp == 0u && col < H)
        {
            float sum = 0.0f;
            if (expert_valid)
            {
#pragma unroll
                for (int p = 0; p < kOrderedKPartitions; ++p)
                    sum = moe_accumulate_rn(sum, s_partials[p][lane]);
                weighted = moe_weight_route_rn(route_weight, sum);
            }
        }
        return weighted;
    }

    /**
     * @brief Multi-row (`1..4` entries sharing expert `eid`) Q8_0 paired Gate+Up partition kernel.
     *
     * Loads each `(block_idx, col)` weight block (`32 B` int8 + `2 B` fp16 scale) ONCE for Gate
     * and ONCE for Up, amortizing HBM weight bandwidth up to `4x` across grouped rows while
     * executing the exact `device_native_quantised_contract::singleScaleBlock` + `__fadd_rn`
     * order (`0-ULP` bit-identical to serial `M=1`).
     */
    __device__ __forceinline__ void followerQ8PairMultiRowRange(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int col,
        const std::int8_t *const (&act_codes)[kFollowerMaxGroupC],
        const float *const (&act_scales)[kFollowerMaxGroupC],
        int g_cnt,
        int N,
        int b_start,
        int b_end,
        float (&g_acc)[kFollowerMaxGroupC],
        float (&u_acc)[kFollowerMaxGroupC]) noexcept
    {
#pragma unroll
        for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
        {
            g_acc[r] = 0.0f;
            u_acc[r] = 0.0f;
        }
        if (col < 0 || col >= N || b_start >= b_end ||
            !gate_desc.payload || !gate_desc.scales || !up_desc.payload || !up_desc.scales)
            return;

        const auto *g_sc = static_cast<const std::uint16_t *>(gate_desc.scales);
        const auto *u_sc = static_cast<const std::uint16_t *>(up_desc.scales);

#pragma unroll 1
        for (int b = b_start; b < b_end; ++b)
        {
            const std::size_t linear = static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col);
            const auto *gp4 = reinterpret_cast<const int4 *>(gate_desc.payload + linear * 32u);
            const int4 gw0 = __ldg(gp4 + 0);
            const int4 gw1 = __ldg(gp4 + 1);
            const float g_sw = llaminar2::cuda_native_quantised::fp16_bits_to_float(__ldg(g_sc + linear));

            const auto *up4 = reinterpret_cast<const int4 *>(up_desc.payload + linear * 32u);
            const int4 uw0 = __ldg(up4 + 0);
            const int4 uw1 = __ldg(up4 + 1);
            const float u_sw = llaminar2::cuda_native_quantised::fp16_bits_to_float(__ldg(u_sc + linear));

            const std::size_t b_off32 = static_cast<std::size_t>(b) * 32u;
#pragma unroll
            for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
            {
                if (r < g_cnt)
                {
                    const auto *ap4 = reinterpret_cast<const int4 *>(act_codes[r] + b_off32);
                    const int4 a0 = ap4[0];
                    const int4 a1 = ap4[1];
                    const float sa = act_scales[r][b];

                    int gd = 0;
                    gd = __dp4a(a0.x, gw0.x, gd);
                    gd = __dp4a(a0.y, gw0.y, gd);
                    gd = __dp4a(a0.z, gw0.z, gd);
                    gd = __dp4a(a0.w, gw0.w, gd);
                    gd = __dp4a(a1.x, gw1.x, gd);
                    gd = __dp4a(a1.y, gw1.y, gd);
                    gd = __dp4a(a1.z, gw1.z, gd);
                    gd = __dp4a(a1.w, gw1.w, gd);
                    g_acc[r] = __fadd_rn(
                        g_acc[r], llaminar2::device_native_quantised_contract::singleScaleBlock(gd, g_sw, sa));

                    int ud = 0;
                    ud = __dp4a(a0.x, uw0.x, ud);
                    ud = __dp4a(a0.y, uw0.y, ud);
                    ud = __dp4a(a0.z, uw0.z, ud);
                    ud = __dp4a(a0.w, uw0.w, ud);
                    ud = __dp4a(a1.x, uw1.x, ud);
                    ud = __dp4a(a1.y, uw1.y, ud);
                    ud = __dp4a(a1.z, uw1.z, ud);
                    ud = __dp4a(a1.w, uw1.w, ud);
                    u_acc[r] = __fadd_rn(
                        u_acc[r], llaminar2::device_native_quantised_contract::singleScaleBlock(ud, u_sw, sa));
                }
            }
        }
    }

    /**
     * @brief Multi-row (`1..4` entries sharing expert `eid`) Q8_0 single-matrix Down partition kernel.
     *
     * Loads `down_desc` ONCE per `(block_idx, col)` across up to 4 grouped entries (`0-ULP` exact).
     */
    __device__ __forceinline__ void followerQ8SingleMultiRowRange(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        const std::int8_t *const (&act_codes)[kFollowerMaxGroupC],
        const float *const (&act_scales)[kFollowerMaxGroupC],
        int g_cnt,
        int N,
        int b_start,
        int b_end,
        float (&acc)[kFollowerMaxGroupC]) noexcept
    {
#pragma unroll
        for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
            acc[r] = 0.0f;
        if (col < 0 || col >= N || b_start >= b_end || !desc.payload || !desc.scales)
            return;

        const auto *w_sc = static_cast<const std::uint16_t *>(desc.scales);
#pragma unroll 1
        for (int b = b_start; b < b_end; ++b)
        {
            const std::size_t linear = static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col);
            const auto *wp4 = reinterpret_cast<const int4 *>(desc.payload + linear * 32u);
            const int4 w0 = __ldg(wp4 + 0);
            const int4 w1 = __ldg(wp4 + 1);
            const float sw = llaminar2::cuda_native_quantised::fp16_bits_to_float(__ldg(w_sc + linear));

            const std::size_t b_off32 = static_cast<std::size_t>(b) * 32u;
#pragma unroll
            for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
            {
                if (r < g_cnt)
                {
                    const auto *ap4 = reinterpret_cast<const int4 *>(act_codes[r] + b_off32);
                    const int4 a0 = ap4[0];
                    const int4 a1 = ap4[1];
                    const float sa = act_scales[r][b];
                    int d = 0;
                    d = __dp4a(a0.x, w0.x, d);
                    d = __dp4a(a0.y, w0.y, d);
                    d = __dp4a(a0.z, w0.z, d);
                    d = __dp4a(a0.w, w0.w, d);
                    d = __dp4a(a1.x, w1.x, d);
                    d = __dp4a(a1.y, w1.y, d);
                    d = __dp4a(a1.z, w1.z, d);
                    d = __dp4a(a1.w, w1.w, d);
                    acc[r] = __fadd_rn(
                        acc[r], llaminar2::device_native_quantised_contract::singleScaleBlock(d, sw, sa));
                }
            }
        }
    }

    /** @brief Per-CTA static shared memory layout (`~4.6 KB`, fits >= 4 CTAs/SM on sm_86). */
    struct alignas(64) MappedFollowerCtaShared
    {
        MappedFollowerHeader header; // 64 B
        union
        {
            struct
            {
                std::uint32_t header_ready;
                std::uint32_t block_valid;
                std::uint32_t admit_hist;
                std::uint32_t pad0;
                std::uint64_t expected_timeline;
                std::uint64_t dispatch_timeline;
                std::uint64_t live_rows;
                std::uint64_t live_entries;
                alignas(64) std::uint64_t desc_words[12];
                std::uint64_t *h_sel;
                std::uint64_t *h_loc;
                std::uint32_t warp_local_counts[kFollowerWarps];
                std::uint32_t exp_cnt[kFollowerHistMaxE];
                std::uint32_t exp_pos[kFollowerHistMaxE];
            } phase0;
            struct
            {
                float partials[2][kOrderedKPartitions][32]; // 4,096 B
            } gate_up;
            struct
            {
                float partials[kOrderedKPartitions][32];    // 2,048 B
            } down;
        } u;
    };
    static_assert(sizeof(MappedFollowerCtaShared) <= 8192u);

    /**
     * @brief Persistent cooperative CUDA mapped-overlay follower megakernel.
     *
     * Specialized kernels (`GateCB != kDynamicCodebook`) use `__launch_bounds__(256, 2)`
     * for >= 2 CTAs/SM (`160` resident CTAs on RTX 3090); the complete 19-codebook
     * compat kernel uses `__launch_bounds__(256, 1)` for strict `0B` register spills.
     */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB, int MinBlocksPerSm = 2>
    __global__ __launch_bounds__(kFollowerThreads, MinBlocksPerSm)
    void cudaMappedFollowerMoEKernel(const __grid_constant__ MappedFollowerMoEArgs args)
    {
        __shared__ MappedFollowerCtaShared sh;
        auto grid = cooperative_groups::this_grid();

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;

        // =====================================================================
        // Phase 0 (Block 0): Acquire + Cooperative Validation + Bank + Filter
        // =====================================================================
        if (bid == 0u)
        {
            if (tid == 0u)
            {
                *args.dispatch.active_row_count_device = 0;
                sh.u.phase0.header_ready = 0u;
                sh.u.phase0.block_valid = 0u;
                sh.u.phase0.admit_hist = 0u;
                sh.u.phase0.live_rows = 0u;
                sh.u.phase0.live_entries = 0u;
                sh.u.phase0.h_sel = nullptr;
                sh.u.phase0.h_loc = nullptr;

                auto *control = const_cast<MoEOverlayActivationEpochControl *>(args.dispatch.control);
                constexpr auto op = MoEOverlayActivationOperation::ConsumeDispatch;
                if (!followerGrantActive(control, args.dispatch.grant, args.dispatch.stage_ordinal, args.physical_rows))
                {
                    followerPublishFailureGranted(
                        control, args.dispatch.grant, op, MoEOverlayActivationStatusCode::InvalidControl,
                        args.dispatch.stage_ordinal, args.dispatch.model_layer_index, 0u);
                }
                else
                {
                    const std::int32_t expected_prev = args.dispatch.stage_ordinal == 0u
                        ? -1
                        : static_cast<std::int32_t>(args.dispatch.stage_ordinal - 1u);
                    if (args.dispatch.grant->last_consumed_stage != expected_prev)
                    {
                        followerPublishFailureGranted(
                            control, args.dispatch.grant, op, MoEOverlayActivationStatusCode::OutOfOrder,
                            args.dispatch.stage_ordinal, args.dispatch.model_layer_index, 0u);
                    }
                    else
                    {
                        const std::uint64_t expected_tl = moeOverlayActivationLeasedTimelineValue(
                            moeOverlayActivationBufferVisit(args.dispatch.stage_ordinal));
                        const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch.stage_ordinal);
                        sh.u.phase0.expected_timeline = expected_tl;
                        std::uint64_t observed_tl = waitSystemAcquire64(args.dispatch_acquire);
                        if (observed_tl < expected_tl)
                            observed_tl = followerAcquireGrantedDispatchPublication(control, bank, expected_tl);
                        sh.u.phase0.dispatch_timeline = observed_tl;
                        if (observed_tl == kMoEOverlayActivationAbortTimeline)
                        {
                            followerPublishFailureGranted(
                                control, args.dispatch.grant, op, MoEOverlayActivationStatusCode::PeerAborted,
                                args.dispatch.stage_ordinal, args.dispatch.model_layer_index, observed_tl);
                        }
                        else
                        {
                            sh.u.phase0.header_ready = 1u;
                        }
                    }
                }
            }
            __syncthreads();

            // Parallel coalesced snapshot of dispatch_descriptor (64..96 B).
            constexpr unsigned kDescWords =
                sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
            static_assert(kDescWords <= 12u);
            if (sh.u.phase0.header_ready != 0u && tid < kDescWords)
            {
                const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch.stage_ordinal);
                const auto *desc_src = reinterpret_cast<const std::uint64_t *>(
                    &args.dispatch.control->buffers[bank].dispatch_descriptor);
                sh.u.phase0.desc_words[tid] = loadPeerPublished(desc_src + tid);
            }
            __syncthreads();

            if (sh.u.phase0.header_ready != 0u && tid == 0u)
            {
                const auto &desc = *reinterpret_cast<const MoEOverlayActivationPayloadDescriptor *>(
                    sh.u.phase0.desc_words);
                const auto &grant = *args.dispatch.grant;
                const bool desc_ok =
                    sh.u.phase0.dispatch_timeline == sh.u.phase0.expected_timeline &&
                    sameDigest(desc.digest, grant.digest) &&
                    desc.timeline == sh.u.phase0.expected_timeline &&
                    desc.placement_epoch == grant.placement_epoch &&
                    desc.stage_ordinal == args.dispatch.stage_ordinal &&
                    desc.model_layer_index == args.dispatch.model_layer_index &&
                    desc.live_rows <= static_cast<std::uint64_t>(args.physical_rows) &&
                    desc.live_rows <= args.dispatch.packet.row_capacity &&
                    desc.live_entries <= args.dispatch.packet.entry_capacity &&
                    desc.live_entries <= desc.live_rows * static_cast<std::uint64_t>(args.top_k) &&
                    desc.payload_bytes == moeOverlayDispatchPayloadBytes(
                        desc.live_rows, desc.live_entries, static_cast<std::uint32_t>(args.hidden_columns)) &&
                    loadPeerPublished(args.dispatch.packet.entry_offsets) == 0;
                sh.u.phase0.live_rows = desc.live_rows;
                sh.u.phase0.live_entries = desc.live_entries;
                sh.u.phase0.block_valid = desc_ok ? 1u : 0u;
                if (desc_ok)
                    args.scratch_entry_offsets[desc.live_rows] = static_cast<std::int32_t>(desc.live_entries);
            }
            __syncthreads();

            // Cooperative validation AND single-pass L2 staging of row & route metadata.
            if (sh.u.phase0.header_ready != 0u && sh.u.phase0.block_valid != 0u)
            {
                const std::uint64_t live_rows = sh.u.phase0.live_rows;
                const std::uint64_t live_entries = sh.u.phase0.live_entries;
                const auto &pkt = args.dispatch.packet;

                for (std::uint64_t row = tid; row < live_rows; row += kFollowerThreads)
                {
                    const std::int32_t row_id = loadPeerPublished(pkt.row_ids + row);
                    const std::int32_t begin = loadPeerPublished(pkt.entry_offsets + row);
                    const std::int32_t end = loadPeerPublished(pkt.entry_offsets + row + 1u);
                    const std::int32_t prior_row =
                        (row == 0u) ? -1 : loadPeerPublished(pkt.row_ids + row - 1u);
                    bool row_ok =
                        row_id > prior_row && row_id >= 0 && row_id < args.physical_rows &&
                        begin >= 0 && (row != 0u || begin == 0) &&
                        end > begin && (end - begin) <= args.top_k &&
                        end <= static_cast<std::int32_t>(live_entries) &&
                        (row + 1u != live_rows || end == static_cast<std::int32_t>(live_entries));

                    args.scratch_row_ids[row] = row_id;
                    args.scratch_entry_offsets[row] = begin;

                    std::int32_t prior_orig = row_id * args.top_k - 1;
                    for (std::int32_t e = begin; row_ok && e < end; ++e)
                    {
                        const std::int32_t orig_slot = loadPeerPublished(pkt.original_route_slots + e);
                        const std::int32_t comp_slot = loadPeerPublished(pkt.compact_route_slots + e);
                        const std::int32_t exp_comp =
                            static_cast<std::int32_t>(row) * args.top_k + (e - begin);
                        row_ok =
                            orig_slot >= 0 &&
                            (orig_slot / args.top_k) == row_id &&
                            (orig_slot % args.top_k) >= 0 &&
                            orig_slot > prior_orig &&
                            comp_slot == exp_comp;
                        prior_orig = orig_slot;
                        args.scratch_entry_row[e] = static_cast<std::int32_t>(row);
                        args.scratch_entry_orig_slot[e] = orig_slot;
                    }
                    if (!row_ok)
                        atomicExch(&sh.u.phase0.block_valid, 0u);
                }

                for (std::uint64_t e = tid; e < live_entries; e += kFollowerThreads)
                {
                    const std::int32_t eid = loadPeerPublished(pkt.expert_ids + e);
                    const float rw = loadPeerPublished(pkt.route_weights + e);
                    if (eid < 0 || !isfinite(rw))
                        atomicExch(&sh.u.phase0.block_valid, 0u);
                    args.scratch_entry_expert[e] = eid;
                    args.scratch_entry_weight[e] = rw;
                }
            }
            __syncthreads();

            // Thread 0 finalizes dispatch grant, empty fast-return, OR active RCU bank acquisition.
            if (tid == 0u)
            {
                auto *control = const_cast<MoEOverlayActivationEpochControl *>(args.dispatch.control);
                auto *grant = args.dispatch.grant;
                if (sh.u.phase0.header_ready != 0u && sh.u.phase0.block_valid == 0u)
                {
                    followerPublishFailureGranted(
                        control, grant, MoEOverlayActivationOperation::ConsumeDispatch,
                        MoEOverlayActivationStatusCode::PayloadMismatch,
                        args.dispatch.stage_ordinal, args.dispatch.model_layer_index,
                        sh.u.phase0.dispatch_timeline);
                }

                const bool dispatch_ok = (sh.u.phase0.header_ready != 0u && sh.u.phase0.block_valid != 0u);
                const std::uint32_t lr = dispatch_ok ? static_cast<std::uint32_t>(sh.u.phase0.live_rows) : 0u;
                const std::uint32_t le = dispatch_ok ? static_cast<std::uint32_t>(sh.u.phase0.live_entries) : 0u;

                if (dispatch_ok)
                {
                    *args.dispatch.active_row_count_device = static_cast<std::int32_t>(lr);
                    grant->live_rows = lr;
                    grant->live_entries = le;
                    grant->single_row_id = (lr == 1u) ? args.scratch_row_ids[0] : -1;
                }

                const bool active_work = dispatch_ok && lr > 0u && le > 0u;
                if (!active_work)
                {
                    if (dispatch_ok)
                        grant->last_consumed_stage = static_cast<std::int32_t>(args.dispatch.stage_ordinal);
                    followerPackReturnMetadataGranted(args.returned);
                    __threadfence_system();
                    storeSystemRelaxed64(args.return_publication);
                    if (args.service_telemetry_sample &&
                        args.service_telemetry_sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        args.service_telemetry_sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        args.service_telemetry_sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    sh.header = MappedFollowerHeader{};
                    *args.scratch_header = sh.header;
                }
                else
                {
                    followerPublishSuccess(
                        control, grant, MoEOverlayActivationOperation::ConsumeDispatch,
                        args.dispatch.stage_ordinal, args.dispatch.model_layer_index,
                        sh.u.phase0.expected_timeline, /*consumed=*/true, /*published=*/false);

                    if (args.service_telemetry_sample)
                    {
                        args.service_telemetry_sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        args.service_telemetry_sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                        args.service_telemetry_sample->begin_tick = globalTimerNs();
                        args.service_telemetry_sample->armed = 1u;
                    }

                    // Validate RCU execution bank (supports dynamic Track 66 bank flips).
                    auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(args.runtime);
                    if (!rt || rt->active_epoch == 0u ||
                        rt->expert_count != static_cast<std::uint32_t>(args.experts) ||
                        rt->current_batch_llep_transient_bank_active != 0u)
                    {
                        asm("trap;");
                    }
                    const std::uint32_t bank_idx = runtime_execution_bank(rt);
                    const DeviceMoEPlacementBankView *banks = runtime_placement_banks(rt);
                    if (bank_idx == kInvalidRuntimeExecutionBank || bank_idx > 1u || !banks)
                        asm("trap;");
                    const DeviceMoEPlacementBankView &bank = banks[bank_idx];
                    if (bank.expert_count != static_cast<std::uint32_t>(args.experts))
                        asm("trap;");

                    std::uint32_t hist_source = 0u;
                    const MoEOverlayInferenceGraphRole role = args.service_graph_role
                        ? *args.service_graph_role
                        : grant->graph_role;
                    const std::uint32_t hint = static_cast<std::uint32_t>(
                        moeOverlayServicePhaseHintForGraphRole(role));
                    if (hint >= 1u && hint <= kDeviceMoEOverlayServicePhaseCount)
                        hist_source = hint - 1u;

                    const bool admit_hist =
                        (args.observe_histogram != 0u) && runtime_histogram_admits_rows(*rt);
                    sh.u.phase0.admit_hist = admit_hist ? 1u : 0u;
                    if (admit_hist)
                    {
                        sh.u.phase0.h_sel = runtime_selected_histogram(*rt, hist_source);
                        sh.u.phase0.h_loc = runtime_local_histogram(*rt, hist_source);
                    }

                    const bool q8_wire = moeOverlayUsesExactQ8DispatchWire(
                        args.dispatch.prefill_wire_policy, grant->graph_role, args.dispatch.physical_rows);
                    const bool fp_ret = moeOverlayUsesFixedPointReturnWire(
                        args.returned.prefill_wire_policy, grant->graph_role, args.returned.physical_rows);
                    sh.header.live_rows = lr;
                    sh.header.live_entries = le;
                    sh.header.local_live_count = 0u;
                    sh.header.expert_count = bank.expert_count;
                    sh.header.valid_active = 1u;
                    sh.header.use_q8_wire = q8_wire ? 1u : 0u;
                    sh.header.use_fp_return = fp_ret ? 1u : 0u;
                    sh.header.hist_source = hist_source;
                    sh.header.experts_table = bank.experts;
                    sh.header.local_compute_mask = bank.local_compute_mask;
                    sh.header.num_groups = 0u;
                    sh.header.pad0 = 0u;
                    sh.header.pad1 = 0u;
                }
            }
            __syncthreads();

            // Parallel route local-mask filter, histogram observation, and expert-grouped chunking (<= 4/group).
            if (sh.header.valid_active != 0u)
            {
                const std::uint32_t le = sh.header.live_entries;
                const std::uint32_t ec = sh.header.expert_count;
                const std::uint8_t *local_mask = sh.header.local_compute_mask;
                const bool admit_hist = (sh.u.phase0.admit_hist != 0u);
                const bool fast_hist = (ec <= kFollowerHistMaxE);
                std::uint64_t *h_sel = sh.u.phase0.h_sel;
                std::uint64_t *h_loc = sh.u.phase0.h_loc;

                if (fast_hist)
                {
                    for (std::uint32_t e = tid; e < ec; e += kFollowerThreads)
                        sh.u.phase0.exp_cnt[e] = 0u;
                    __syncthreads();
                }

                std::uint32_t local_cnt = 0u;
                for (std::uint32_t e = tid; e < le; e += kFollowerThreads)
                {
                    const std::int32_t eid = args.scratch_entry_expert[e];
                    const bool is_local =
                        (eid >= 0 && static_cast<std::uint32_t>(eid) < ec && local_mask[eid] != 0u);
                    if (is_local)
                    {
                        ++local_cnt;
                        if (fast_hist)
                            atomicAdd(&sh.u.phase0.exp_cnt[eid], 1u);
                        if (admit_hist)
                        {
                            if (h_sel)
                                atomicAdd(reinterpret_cast<unsigned long long *>(h_sel + eid), 1ull);
                            if (h_loc)
                                atomicAdd(reinterpret_cast<unsigned long long *>(h_loc + eid), 1ull);
                        }
                    }
                    else
                    {
                        args.scratch_entry_expert[e] = -1;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, off);
                if (lane == 0u)
                    sh.u.phase0.warp_local_counts[warp] = local_cnt;
                __syncthreads();
                if (tid == 0u)
                {
                    std::uint32_t total_local = 0u;
#pragma unroll
                    for (unsigned w = 0u; w < kFollowerWarps; ++w)
                        total_local += sh.u.phase0.warp_local_counts[w];
                    sh.header.local_live_count = total_local;

                    std::uint32_t num_groups = 0u;
                    if (fast_hist)
                    {
                        std::uint32_t running = 0u;
                        for (std::uint32_t ex = 0u; ex < ec; ++ex)
                        {
                            const std::uint32_t cnt = sh.u.phase0.exp_cnt[ex];
                            sh.u.phase0.exp_pos[ex] = running;
                            if (cnt > 0u)
                            {
                                std::uint32_t rem = cnt;
                                std::uint32_t off = running;
                                while (rem > 0u)
                                {
                                    const std::uint32_t take = (rem > kFollowerMaxGroupC) ? kFollowerMaxGroupC : rem;
                                    args.scratch_group_eid[num_groups] = static_cast<std::int32_t>(ex);
                                    args.scratch_group_meta[num_groups] = (off << 8u) | take;
                                    ++num_groups;
                                    off += take;
                                    rem -= take;
                                }
                                running += cnt;
                            }
                        }
                    }
                    else
                    {
                        for (std::uint32_t e = 0u; e < le; ++e)
                        {
                            const std::int32_t eid = args.scratch_entry_expert[e];
                            if (eid >= 0)
                            {
                                args.scratch_sorted_entries[num_groups] = static_cast<std::int32_t>(e);
                                args.scratch_group_eid[num_groups] = eid;
                                args.scratch_group_meta[num_groups] = (num_groups << 8u) | 1u;
                                ++num_groups;
                            }
                        }
                    }
                    sh.header.num_groups = num_groups;
                    *args.scratch_header = sh.header;
                }
                __syncthreads();
                if (fast_hist && sh.header.local_live_count > 0u)
                {
                    for (std::uint32_t e = tid; e < le; e += kFollowerThreads)
                    {
                        const std::int32_t eid = args.scratch_entry_expert[e];
                        if (eid >= 0)
                        {
                            const std::uint32_t pos = atomicAdd(&sh.u.phase0.exp_pos[eid], 1u);
                            args.scratch_sorted_entries[pos] = static_cast<std::int32_t>(e);
                        }
                    }
                }
            }
        }

        // Barrier 0: Block 0 published either empty/abort return OR active L2 header + metadata + expert groups.
        grid.sync();

        if (bid != 0u && tid == 0u)
            sh.header = *args.scratch_header;
        __syncthreads();

        if (sh.header.valid_active == 0u || sh.header.live_entries == 0u)
            return;

        const std::uint32_t live_rows = sh.header.live_rows;
        const std::uint32_t live_entries = sh.header.live_entries;
        const std::uint32_t num_groups = sh.header.num_groups;
        const int H = args.hidden_columns;
        const int F = args.routed_columns;
        const int h_blocks = H >> 5;
        const int f_blocks = F >> 5;

        // =====================================================================
        // Phase 1 (Grid): Direct Coalesced PCIe ExactQ8 Copy OR FP32->Q8 Quantize
        //                 + Fused L2 `scratch_row_fixed32` Zero (0 extra grid.sync!)
        // =====================================================================
        {
            const std::uint32_t total_h_blocks = live_rows * static_cast<std::uint32_t>(h_blocks);
            const std::uint32_t global_warps = gdim * kFollowerWarps;
            const bool shared_rows =
                (args.dispatch.hidden_payload_layout ==
                 MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
            const bool use_q8_wire = (sh.header.use_q8_wire != 0u);
            const float *src_hidden_base = args.dispatch.packet.hidden_rows_fp32;
            const bool aligned16_base = ((reinterpret_cast<std::uintptr_t>(src_hidden_base) & 15u) == 0u);

            for (std::uint32_t gb = bid * kFollowerWarps + warp;
                 gb < total_h_blocks;
                 gb += global_warps)
            {
                const std::uint32_t r = gb / static_cast<std::uint32_t>(h_blocks);
                const std::uint32_t b = gb % static_cast<std::uint32_t>(h_blocks);
                const std::size_t src_row_idx = shared_rows
                    ? static_cast<std::size_t>(args.scratch_row_ids[r])
                    : static_cast<std::size_t>(r);
                const float *src_row = src_hidden_base + src_row_idx * static_cast<std::size_t>(H);
                std::int8_t *dst_codes =
                    args.scratch_hidden_q8_codes + static_cast<std::size_t>(r) * static_cast<std::size_t>(H) + b * 32u;
                float *dst_scale =
                    args.scratch_hidden_q8_scales + static_cast<std::size_t>(r) * static_cast<std::size_t>(h_blocks) + b;

                float val = 0.0f;
                if (use_q8_wire)
                {
                    // Coalesced 16-byte PCIe burst (2 uint4 + 1 float per 32-elem block = 16x fewer PCIe ops!)
                    // followed by exact warp-register dequantize/requantize preserving 0-ULP bit-identity
                    // with FP32Canonical round-tripped hidden wires.
                    const auto *src_qs = reinterpret_cast<const std::int8_t *>(src_row) + b * 32u;
                    const auto *src_scales = reinterpret_cast<const float *>(
                        reinterpret_cast<const std::uint8_t *>(src_row) + static_cast<std::size_t>(H));
                    std::int8_t q = 0;
                    float s = 0.0f;
                    if (aligned16_base)
                    {
                        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
                        if (lane < 2u)
                            pk = loadPeerPublished(reinterpret_cast<const uint4 *>(src_qs) + lane);
                        if (lane == 0u)
                            s = loadPeerPublished(src_scales + b);
                        const std::uint32_t src_lane = lane >> 4u;
                        const std::uint32_t word_idx = (lane >> 2u) & 3u;
                        const std::uint32_t byte_shift = (lane & 3u) << 3u;
                        const std::uint32_t w0 = __shfl_sync(0xffffffffu, pk.x, src_lane);
                        const std::uint32_t w1 = __shfl_sync(0xffffffffu, pk.y, src_lane);
                        const std::uint32_t w2 = __shfl_sync(0xffffffffu, pk.z, src_lane);
                        const std::uint32_t w3 = __shfl_sync(0xffffffffu, pk.w, src_lane);
                        const std::uint32_t word =
                            (word_idx == 0u) ? w0 : ((word_idx == 1u) ? w1 : ((word_idx == 2u) ? w2 : w3));
                        q = static_cast<std::int8_t>(static_cast<std::uint8_t>((word >> byte_shift) & 0xFFu));
                        s = __shfl_sync(0xffffffffu, s, 0);
                    }
                    else
                    {
                        q = loadPeerPublished(src_qs + lane);
                        if (lane == 0u)
                            s = loadPeerPublished(src_scales + b);
                        s = __shfl_sync(0xffffffffu, s, 0);
                    }
                    val = static_cast<float>(q) * s;
                }
                else
                {
                    val = loadPeerPublished(src_row + b * 32u + lane);
                }

                float amax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(val, 0.0f);
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                {
                    amax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(
                        amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                }
                const float scale = llaminar2::device_q8_activation_contract::scale(amax);
                if (lane == 0u)
                    *dst_scale = scale;
                dst_codes[lane] = static_cast<std::int8_t>(
                    llaminar2::device_q8_activation_contract::quantize(val, scale));
            }

            if (sh.header.use_fp_return != 0u)
            {
                const std::size_t total_z4 =
                    (static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(H)) >> 2u;
                auto *dst4 = reinterpret_cast<int4 *>(args.scratch_row_fixed32);
                for (std::size_t i = static_cast<std::size_t>(bid) * kFollowerThreads + tid;
                     i < total_z4;
                     i += static_cast<std::size_t>(gdim) * kFollowerThreads)
                {
                    dst4[i] = make_int4(0, 0, 0, 0);
                }
            }
        }

        // Barrier 1: All live_rows Q8 hidden vectors (+ zeroed row_fixed32) visible in L2.
        grid.sync();

        // =====================================================================
        // Phase 2 (Grid): Resident Expert-Grouped Paired Gate + Up + Fused SwiGLU-Q8
        // =====================================================================
        {
            const auto *experts_table =
                static_cast<const DeviceMoEExpertDescriptorView *>(sh.header.experts_table);
            const std::uint32_t expert_count = sh.header.expert_count;
            const std::uint32_t total_f_packets = num_groups * static_cast<std::uint32_t>(f_blocks);
            const int blocks_per_part = (h_blocks + kOrderedKPartitions - 1) / kOrderedKPartitions;

            for (std::uint32_t pkt = bid; pkt < total_f_packets; pkt += gdim)
            {
                const std::uint32_t g = pkt / static_cast<std::uint32_t>(f_blocks);
                const std::uint32_t f_pkt = pkt % static_cast<std::uint32_t>(f_blocks);
                const std::int32_t eid = args.scratch_group_eid[g];
                if (eid < 0 || static_cast<std::uint32_t>(eid) >= expert_count)
                    continue;

                const std::uint32_t meta = args.scratch_group_meta[g];
                const std::uint32_t g_start = meta >> 8u;
                const int g_cnt = static_cast<int>(meta & 0xFFu);
                const auto &exp = experts_table[eid];
                if (exp.projection_set != DeviceMoEProjectionSet::CompleteExpert ||
                    exp.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                {
                    asm("trap;");
                }
                const int col = static_cast<int>(f_pkt * 32u + lane);

                if constexpr (GateCB == 19u && UpCB == 19u)
                {
                    const std::int8_t *act_c[kFollowerMaxGroupC]{};
                    const float *act_s[kFollowerMaxGroupC]{};
                    std::int32_t entries[kFollowerMaxGroupC]{};
#pragma unroll
                    for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
                    {
                        if (r < g_cnt)
                        {
                            const std::int32_t entry = args.scratch_sorted_entries[g_start + static_cast<std::uint32_t>(r)];
                            const std::int32_t row = args.scratch_entry_row[entry];
                            entries[r] = entry;
                            act_c[r] = args.scratch_hidden_q8_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                            act_s[r] = args.scratch_hidden_q8_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(h_blocks);
                        }
                    }

                    // Each warp handles 2 ordered partitions (p = warp and p = warp + 8),
                    // loading Q8_0 Gate+Up weights ONCE for all g_cnt (1..4) rows!
                    float g_p0[kFollowerMaxGroupC], u_p0[kFollowerMaxGroupC];
                    float g_p1[kFollowerMaxGroupC], u_p1[kFollowerMaxGroupC];
                    {
                        const int p0 = static_cast<int>(warp);
                        const int b0_start = p0 * blocks_per_part;
                        const int b0_end = min(h_blocks, b0_start + blocks_per_part);
                        followerQ8PairMultiRowRange(
                            exp.gate, exp.up, col, act_c, act_s, g_cnt, F, b0_start, b0_end, g_p0, u_p0);
                    }
                    {
                        const int p1 = static_cast<int>(warp) + static_cast<int>(kFollowerWarps);
                        const int b1_start = p1 * blocks_per_part;
                        const int b1_end = min(h_blocks, b1_start + blocks_per_part);
                        followerQ8PairMultiRowRange(
                            exp.gate, exp.up, col, act_c, act_s, g_cnt, F, b1_start, b1_end, g_p1, u_p1);
                    }

#pragma unroll
                    for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
                    {
                        if (r < g_cnt)
                        {
                            sh.u.gate_up.partials[0][warp][lane] = g_p0[r];
                            sh.u.gate_up.partials[1][warp][lane] = u_p0[r];
                            sh.u.gate_up.partials[0][warp + kFollowerWarps][lane] = g_p1[r];
                            sh.u.gate_up.partials[1][warp + kFollowerWarps][lane] = u_p1[r];
                            __syncthreads();
                            if (warp == 0u)
                            {
                                float gate_sum = 0.0f;
                                float up_sum = 0.0f;
#pragma unroll
                                for (int p = 0; p < kOrderedKPartitions; ++p)
                                {
                                    gate_sum = moe_accumulate_rn(gate_sum, sh.u.gate_up.partials[0][p][lane]);
                                    up_sum = moe_accumulate_rn(up_sum, sh.u.gate_up.partials[1][p][lane]);
                                }
                                const std::int32_t entry = entries[r];
                                publish_decode_swiglu_q8(
                                    gate_sum, up_sum,
                                    args.scratch_swiglu_q8_codes + static_cast<std::size_t>(entry) * static_cast<std::size_t>(F) + f_pkt * 32u,
                                    args.scratch_swiglu_q8_scales + static_cast<std::size_t>(entry) * static_cast<std::size_t>(f_blocks) + f_pkt,
                                    static_cast<int>(lane));
                            }
                            __syncthreads();
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (int r = 0; r < g_cnt; ++r)
                    {
                        const std::int32_t entry = args.scratch_sorted_entries[g_start + static_cast<std::uint32_t>(r)];
                        const std::int32_t row = args.scratch_entry_row[entry];
                        const std::int8_t *act_codes =
                            args.scratch_hidden_q8_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                        const float *act_scales =
                            args.scratch_hidden_q8_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(h_blocks);

                        if constexpr (GateCB == kDynamicCodebook)
                        {
#pragma unroll 1
                            for (int role = 0; role < 2; ++role)
                            {
                                const DeviceNativeQuantisedMatrixDesc &w = (role == 0) ? exp.gate : exp.up;
#pragma unroll
                                for (int p = static_cast<int>(warp);
                                     p < kOrderedKPartitions;
                                     p += static_cast<int>(kFollowerWarps))
                                {
                                    const int b_start = p * blocks_per_part;
                                    const int b_end = min(h_blocks, b_start + blocks_per_part);
                                    sh.u.gate_up.partials[role][p][lane] = followerDotPartition<kDynamicCodebook>(
                                        w, col, act_codes, act_scales, F, H, b_start, b_end);
                                }
                            }
                        }
                        else if constexpr (GateCB == UpCB && (GateCB == 5u || GateCB == 7u))
                        {
#pragma unroll
                            for (int p = static_cast<int>(warp);
                                 p < kOrderedKPartitions;
                                 p += static_cast<int>(kFollowerWarps))
                            {
                                const int b_start = p * blocks_per_part;
                                const int b_end = min(h_blocks, b_start + blocks_per_part);
                                float g_part = 0.0f;
                                float u_part = 0.0f;
                                if (b_start < b_end)
                                {
                                    native_quantised_dot_desc_pair_range<GateCB>(
                                        exp.gate, exp.up, col, act_codes, act_scales,
                                        F, H, b_start, b_end, g_part, u_part);
                                }
                                sh.u.gate_up.partials[0][p][lane] = g_part;
                                sh.u.gate_up.partials[1][p][lane] = u_part;
                            }
                        }
                        else
                        {
#pragma unroll
                            for (int p = static_cast<int>(warp);
                                 p < kOrderedKPartitions;
                                 p += static_cast<int>(kFollowerWarps))
                            {
                                const int b_start = p * blocks_per_part;
                                const int b_end = min(h_blocks, b_start + blocks_per_part);
                                float g_part = 0.0f;
                                float u_part = 0.0f;
                                if constexpr (GateCB != UpCB)
                                {
                                    if (exp.gate.codebook_id == GateCB)
                                        g_part = followerDotPartition<GateCB>(exp.gate, col, act_codes, act_scales, F, H, b_start, b_end);
                                    else if (exp.gate.codebook_id == UpCB)
                                        g_part = followerDotPartition<UpCB>(exp.gate, col, act_codes, act_scales, F, H, b_start, b_end);
                                    else
                                        asm("trap;");

                                    if (exp.up.codebook_id == UpCB)
                                        u_part = followerDotPartition<UpCB>(exp.up, col, act_codes, act_scales, F, H, b_start, b_end);
                                    else if (exp.up.codebook_id == GateCB)
                                        u_part = followerDotPartition<GateCB>(exp.up, col, act_codes, act_scales, F, H, b_start, b_end);
                                    else
                                        asm("trap;");
                                }
                                else
                                {
                                    g_part = followerDotPartition<GateCB>(exp.gate, col, act_codes, act_scales, F, H, b_start, b_end);
                                    u_part = followerDotPartition<GateCB>(exp.up, col, act_codes, act_scales, F, H, b_start, b_end);
                                }
                                sh.u.gate_up.partials[0][p][lane] = g_part;
                                sh.u.gate_up.partials[1][p][lane] = u_part;
                            }
                        }
                        __syncthreads();

                        if (warp == 0u)
                        {
                            float gate_sum = 0.0f;
                            float up_sum = 0.0f;
#pragma unroll
                            for (int p = 0; p < kOrderedKPartitions; ++p)
                            {
                                gate_sum = moe_accumulate_rn(gate_sum, sh.u.gate_up.partials[0][p][lane]);
                                up_sum = moe_accumulate_rn(up_sum, sh.u.gate_up.partials[1][p][lane]);
                            }
                            publish_decode_swiglu_q8(
                                gate_sum, up_sum,
                                args.scratch_swiglu_q8_codes + static_cast<std::size_t>(entry) * static_cast<std::size_t>(F) + f_pkt * 32u,
                                args.scratch_swiglu_q8_scales + static_cast<std::size_t>(entry) * static_cast<std::size_t>(f_blocks) + f_pkt,
                                static_cast<int>(lane));
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Barrier 2: All live_entries SwiGLU-Q8 activations visible in L2.
        grid.sync();

        // =====================================================================
        // Phase 3 (Grid): Full-Grid Expert-Grouped Preweighted Down
        //                 (Both Direct-to-Mapped FP32 AND Full-Grid Atomic L2
        //                  FixedPoint32Adaptive16 + Coalesced Pack!)
        // =====================================================================
        {
            const auto *experts_table =
                static_cast<const DeviceMoEExpertDescriptorView *>(sh.header.experts_table);
            const std::uint32_t expert_count = sh.header.expert_count;
            float *mapped_out = args.returned.returned.canonical_route_contributions_fp32;
            const std::size_t slot_cap = args.returned.returned.route_slot_capacity;
            const bool use_fp_ret = (sh.header.use_fp_return != 0u);
            const std::uint32_t col_tiles = static_cast<std::uint32_t>(h_blocks);
            const std::uint32_t total_tiles = num_groups * col_tiles;
            const bool mapped_aligned =
                ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u) && ((H & 31) == 0);
            const int blocks_per_part_dn = (f_blocks + kOrderedKPartitions - 1) / kOrderedKPartitions;

            auto emit_down_tile = [&](std::int32_t entry, int col_base, float weighted) __attribute__((always_inline)) {
                if (warp != 0u)
                    return;
                const int col = col_base + static_cast<int>(lane);
                if (col >= H)
                    return;
                if (use_fp_ret)
                {
                    const std::int32_t row = args.scratch_entry_row[entry];
                    const std::int32_t qval = quantizePrefillFixed32(weighted);
                    if (qval != 0)
                        atomicAdd(args.scratch_row_fixed32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(H) + col, qval);
                }
                else
                {
                    const std::int32_t orig_slot = args.scratch_entry_orig_slot[entry];
                    if (orig_slot < 0 || static_cast<std::size_t>(orig_slot) >= slot_cap)
                        return;
                    float *dst = mapped_out + static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(H) + col_base;
                    if (mapped_aligned)
                    {
                        sh.u.down.partials[0][lane] = weighted;
                        __syncwarp(0xffffffffu);
                        if (lane < 8u)
                        {
                            const float4 *src4 = reinterpret_cast<const float4 *>(sh.u.down.partials[0]);
                            reinterpret_cast<float4 *>(dst)[lane] = src4[lane];
                        }
                    }
                    else
                    {
                        dst[lane] = weighted;
                    }
                }
            };

            for (std::uint32_t tile = bid; tile < total_tiles; tile += gdim)
            {
                const std::uint32_t g = tile / col_tiles;
                const std::uint32_t col_tile = tile % col_tiles;
                const int col_base = static_cast<int>(col_tile * 32u);
                const int col = col_base + static_cast<int>(lane);
                const std::int32_t eid = args.scratch_group_eid[g];
                if (eid < 0 || static_cast<std::uint32_t>(eid) >= expert_count)
                    continue;
                const std::uint32_t meta = args.scratch_group_meta[g];
                const std::uint32_t g_start = meta >> 8u;
                const int g_cnt = static_cast<int>(meta & 0xFFu);
                const DeviceNativeQuantisedMatrixDesc &down_desc = experts_table[eid].down;

                if constexpr (DownCB == 19u)
                {
                    const std::int8_t *sw_c[kFollowerMaxGroupC]{};
                    const float *sw_s[kFollowerMaxGroupC]{};
                    std::int32_t entries[kFollowerMaxGroupC]{};
#pragma unroll
                    for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
                    {
                        if (r < g_cnt)
                        {
                            const std::int32_t entry = args.scratch_sorted_entries[g_start + static_cast<std::uint32_t>(r)];
                            entries[r] = entry;
                            sw_c[r] = args.scratch_swiglu_q8_codes + static_cast<std::size_t>(entry) * static_cast<std::size_t>(F);
                            sw_s[r] = args.scratch_swiglu_q8_scales + static_cast<std::size_t>(entry) * static_cast<std::size_t>(f_blocks);
                        }
                    }

                    float d_p0[kFollowerMaxGroupC], d_p1[kFollowerMaxGroupC];
                    {
                        const int p0 = static_cast<int>(warp);
                        const int b0_start = p0 * blocks_per_part_dn;
                        const int b0_end = min(f_blocks, b0_start + blocks_per_part_dn);
                        followerQ8SingleMultiRowRange(
                            down_desc, col, sw_c, sw_s, g_cnt, H, b0_start, b0_end, d_p0);
                    }
                    {
                        const int p1 = static_cast<int>(warp) + static_cast<int>(kFollowerWarps);
                        const int b1_start = p1 * blocks_per_part_dn;
                        const int b1_end = min(f_blocks, b1_start + blocks_per_part_dn);
                        followerQ8SingleMultiRowRange(
                            down_desc, col, sw_c, sw_s, g_cnt, H, b1_start, b1_end, d_p1);
                    }

#pragma unroll
                    for (int r = 0; r < static_cast<int>(kFollowerMaxGroupC); ++r)
                    {
                        if (r < g_cnt)
                        {
                            sh.u.down.partials[warp][lane] = d_p0[r];
                            sh.u.down.partials[warp + kFollowerWarps][lane] = d_p1[r];
                            __syncthreads();
                            if (warp == 0u && col < H)
                            {
                                float sum = 0.0f;
#pragma unroll
                                for (int p = 0; p < kOrderedKPartitions; ++p)
                                    sum = moe_accumulate_rn(sum, sh.u.down.partials[p][lane]);
                                const std::int32_t entry = entries[r];
                                const float weighted = moe_weight_route_rn(args.scratch_entry_weight[entry], sum);
                                emit_down_tile(entry, col_base, weighted);
                            }
                            __syncthreads();
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (int r = 0; r < g_cnt; ++r)
                    {
                        const std::int32_t entry = args.scratch_sorted_entries[g_start + static_cast<std::uint32_t>(r)];
                        const float rw = args.scratch_entry_weight[entry];
                        const std::int8_t *sw_codes =
                            args.scratch_swiglu_q8_codes + static_cast<std::size_t>(entry) * static_cast<std::size_t>(F);
                        const float *sw_scales =
                            args.scratch_swiglu_q8_scales + static_cast<std::size_t>(entry) * static_cast<std::size_t>(f_blocks);

                        const float weighted = followerComputeDownTile32<DownCB>(
                            down_desc, sw_codes, sw_scales, col_base, H, F, rw, true, sh.u.down.partials);
                        emit_down_tile(entry, col_base, weighted);
                        __syncthreads();
                    }
                }
            }

            if (!use_fp_ret && sh.header.local_live_count < live_entries)
            {
                // Preserve exact zeroed mapped output for any non-local filtered entry on FP32 return path.
                for (std::uint32_t e = bid; e < live_entries; e += gdim)
                {
                    if (args.scratch_entry_expert[e] < 0)
                    {
                        const std::int32_t orig_slot = args.scratch_entry_orig_slot[e];
                        if (orig_slot >= 0 && static_cast<std::size_t>(orig_slot) < slot_cap)
                        {
                            float *dst = mapped_out + static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(H);
                            for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kFollowerThreads))
                                dst[c] = 0.0f;
                        }
                    }
                }
            }

            if (use_fp_ret)
            {
                // Wait for all full-grid atomic L2 fixed32 folds before coalesced PCIe int16/int32 pack.
                grid.sync();

                const bool aligned_out =
                    ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u) && ((H & 7) == 0);
                for (std::uint32_t r = bid; r < live_rows; r += gdim)
                {
                    const std::int32_t begin = args.scratch_entry_offsets[r];
                    const std::int32_t end = args.scratch_entry_offsets[r + 1u];
                    if (begin < 0 || end <= begin || static_cast<std::uint32_t>(end) > live_entries)
                        continue;
                    const std::int32_t orig0 = args.scratch_entry_orig_slot[begin];
                    if (orig0 < 0 || static_cast<std::size_t>(orig0) >= slot_cap)
                        continue;

                    const std::int32_t *row_acc =
                        args.scratch_row_fixed32 + static_cast<std::size_t>(r) * static_cast<std::size_t>(H);
                    int local_wide = 0;
                    for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kFollowerThreads))
                    {
                        const std::int32_t v = row_acc[c];
                        if (v < -32768 || v > 32767)
                            local_wide = 1;
                    }
                    const int any_wide = __syncthreads_or(local_wide);
                    const bool can_pack16 =
                        (!any_wide) && aligned_out && (args.returned.returned.row_wide_flags != nullptr);
                    if (tid == 0u && args.returned.returned.row_wide_flags != nullptr)
                        args.returned.returned.row_wide_flags[r] = can_pack16 ? 0 : 1;

                    float *dst_slot =
                        mapped_out + static_cast<std::size_t>(orig0) * static_cast<std::size_t>(H);
                    if (can_pack16)
                    {
                        const int chunks = H >> 3;
                        auto *dst_u4 = reinterpret_cast<uint4 *>(dst_slot);
                        for (int c = static_cast<int>(tid); c < chunks; c += static_cast<int>(kFollowerThreads))
                        {
                            const int base = c << 3;
                            dst_u4[c] = pack8Int32ToInt16Uint4(
                                row_acc[base + 0], row_acc[base + 1], row_acc[base + 2], row_acc[base + 3],
                                row_acc[base + 4], row_acc[base + 5], row_acc[base + 6], row_acc[base + 7]);
                        }
                    }
                    else if (aligned_out)
                    {
                        const int vecs = H >> 2;
                        auto *dst_i4 = reinterpret_cast<int4 *>(dst_slot);
                        for (int v = static_cast<int>(tid); v < vecs; v += static_cast<int>(kFollowerThreads))
                        {
                            const int base = v << 2;
                            dst_i4[v] = make_int4(
                                row_acc[base + 0], row_acc[base + 1], row_acc[base + 2], row_acc[base + 3]);
                        }
                    }
                    else
                    {
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                        for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kFollowerThreads))
                            dst_i32[c] = row_acc[c];
                    }
                    __syncthreads();
                }
            }
        }

        // Every CTA flushes its mapped PCIe writes to system scope before Barrier 3
        // so Block 0's timeline release strictly orders ALL CTAs' host-visible bytes.
        __threadfence_system();
        grid.sync();

        // =====================================================================
        // Phase 4 (Block 0, Thread 0): Release Return Packet + Record Telemetry
        // =====================================================================
        if (bid == 0u && tid == 0u)
        {
            followerPackReturnMetadataGranted(args.returned);
            __threadfence_system();
            storeSystemRelaxed64(args.return_publication);

            auto *layer_tel = args.service_telemetry_layer;
            auto *sample = args.service_telemetry_sample;
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                const std::uint32_t phase = sh.header.hist_source;
                const std::uint64_t activations = static_cast<std::uint64_t>(sh.header.local_live_count);
                sample->previous_local_activations[phase] += activations;
                const std::uint64_t end_ns = globalTimerNs();
                const std::uint64_t elapsed_ns =
                    (end_ns > sample->begin_tick) ? (end_ns - sample->begin_tick) : 0u;
                if (activations > 0u && elapsed_ns > 0u)
                {
                    auto &cell = layer_tel[phase];
                    const bool d_ok = saturatingAtomicAdd64(&cell.total_nanoseconds, elapsed_ns);
                    const bool a_ok = saturatingAtomicAdd64(&cell.activation_count, activations);
                    const bool s_ok = saturatingAtomicAdd64(&cell.sample_count, 1u);
                    if (!d_ok || !a_ok || !s_ok)
                        atomicExch(&cell.overflowed, 1u);
                }
                else
                {
                    atomicAdd(
                        reinterpret_cast<unsigned long long *>(&layer_tel[phase].dropped_samples),
                        1ull);
                }
            }
        }
    }

    /** @brief Extract single physical codebook id when `mask` has exactly one set bit. */
    inline bool extractSingleCodebookBit(std::uint32_t mask, std::uint8_t &codebook) noexcept
    {
        if (mask == 0u || (mask & (mask - 1u)) != 0u)
            return false;
        std::uint8_t bit = 0u;
        while ((mask & 1u) == 0u)
        {
            mask >>= 1u;
            ++bit;
        }
        codebook = bit;
        return true;
    }

} // namespace llaminar2::cuda::mapped_follower_moe::detail
