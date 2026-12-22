/**
 * @file ROCmMappedOverlayDeviceHelpers.cuh
 * @brief Compact inline HIP device helpers for mapped-overlay continuation megakernels.
 *
 * Provides stateless cooperative grid barriers (matching gfx906 & gfx1100 ISA memory
 * models with zero live registers across phases) and zero-node inline early CPU
 * dispatch ticket publication so Region-1 ROCm continuation megakernels wake host
 * CPU experts immediately after Top-K without emitting extra graph kernel nodes.
 */
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::mapped_overlay_device
{
    /** @brief Frozen mapped device aliases for inline early CPU dispatch ticket publication. */
    struct MappedTicketPublishDeviceArgs
    {
        std::int32_t *logical_row_count_dst = nullptr;
        const std::int32_t *logical_row_count_src = nullptr;
        std::uint64_t *residency_epoch_dst = nullptr;
        const std::uint64_t *residency_epoch_src = nullptr;
        float *routing_indices_dst = nullptr;
        const float *routing_indices_src = nullptr;
        float *routing_weights_dst = nullptr;
        const float *routing_weights_src = nullptr;
        float *hidden_rows_dst = nullptr;
        const float *hidden_rows_src = nullptr;
        std::uint64_t *publication_signal_dst = nullptr;
        int bucket_rows = 0;
        int top_k = 0;
        int d_model = 0;
        /// Non-zero int32 offset from `logical_row_count_dst` to mapped header `hidden_wire_encoding`
        /// when inline mapped ticket publication may emit 0-ULP ExactQ8 wire (`[qs | scales]`,
        /// `2,880 B/row` at H=2560). Packed into the existing 4-byte tail padding of this struct
        /// so `sizeof(MappedTicketPublishDeviceArgs)` stays 104 B (0 extra SGPRs in general shards).
        std::int32_t hidden_wire_encoding_int32_offset = 0;

#if defined(__HIPCC__)
        __host__ __device__ __forceinline__
#else
        inline
#endif
        std::uint32_t *hiddenWireEncodingDst() const noexcept
        {
            return (hidden_wire_encoding_int32_offset != 0 && logical_row_count_dst != nullptr)
                       ? reinterpret_cast<std::uint32_t *>(logical_row_count_dst + hidden_wire_encoding_int32_offset)
                       : nullptr;
        }

#if defined(__HIPCC__)
        __host__ __device__ __forceinline__
#else
        inline
#endif
        bool valid() const noexcept
        {
            return routing_indices_dst != nullptr &&
                   routing_indices_src != nullptr &&
                   routing_weights_dst != nullptr &&
                   routing_weights_src != nullptr &&
                   hidden_rows_dst != nullptr &&
                   hidden_rows_src != nullptr &&
                   publication_signal_dst != nullptr &&
                   bucket_rows > 0 && top_k > 0 && d_model > 0;
        }
    };

#if defined(__HIPCC__)

    /**
     * @brief Stateless compile-time phase cooperative grid barrier safe across infinite replays.
     *
     * Uses a 16-bit arrival counter in the low half and a monotonic 16-bit epoch in
     * the high half (`kStride = 65536u`) so repeated HIP graph replays never require
     * a per-replay memset node.
     */
    template <unsigned Phase, unsigned MaxPhases = 16u, unsigned WordsPerPhase = 4u>
    __device__ __forceinline__ void cooperativeGridSync(std::uint32_t *barrier_base) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(Phase < MaxPhases);
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        auto *counter = barrier_base + WordsPerPhase * Phase;
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
#if defined(__GFX9__)
        __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __asm__ volatile("s_barrier" ::: "memory");
        if (threadIdx.x < 64u)
        {
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true)
            {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before)
                    break;
                __builtin_amdgcn_s_sleep(1);
            }
            __asm__ volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
        }
        __asm__ volatile("s_barrier" ::: "memory");
#else
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, inc);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __threadfence();
#endif
#else
        (void)barrier_base;
#endif
    }

    /**
     * @brief Cooperatively copy live ticket payload to mapped host memory and system-release publish.
     *
     * Must be called by all CTAs in a cooperative grid after `routing_indices_src`,
     * `routing_weights_src`, and `hidden_rows_src` are globally visible. Copies ONLY
     * `live_rows` active rows (zero padding waste over PCIe), synchronizes via
     * @p sync_before_release, then issues one system fence + atomic release store on
     * `publication_signal_dst = 1` from CTA 0 Thread 0 to wake CPU experts immediately.
     */
    template <bool EnableExactQ8 = false, bool EnableCtaSlice = false, typename GridSyncFn, typename ScaleSrcT = float>
    __device__ __forceinline__ void cooperativePublishMappedDispatchTicket(
        const MappedTicketPublishDeviceArgs &args,
        int live_rows,
        GridSyncFn &&sync_before_release,
        const std::int8_t *hidden_q8_src = nullptr,
        const ScaleSrcT *hidden_scales_src = nullptr,
        std::uint32_t *hidden_wire_encoding_dst = nullptr,
        const std::uint8_t *local_compute_mask = nullptr,
        std::uint32_t cta_offset = 0u,
        std::uint32_t cta_count = 0u) noexcept
    {
        if (!args.valid())
            return;

        const std::uint32_t eff_ctas = (EnableCtaSlice && cta_count > 0u) ? cta_count : gridDim.x;
        const bool participates =
            !EnableCtaSlice || ((blockIdx.x >= cta_offset) && (blockIdx.x < cta_offset + eff_ctas));
        const std::uint32_t local_bid =
            EnableCtaSlice ? (participates ? (blockIdx.x - cta_offset) : 0u) : blockIdx.x;

        const int clamped_rows =
            live_rows < 0 ? 0 : (live_rows > args.bucket_rows ? args.bucket_rows : live_rows);
        const std::size_t route_elems =
            static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(args.top_k);
        const std::size_t hidden_elems =
            static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(args.d_model);
        std::uint32_t *const enc_dst =
            hidden_wire_encoding_dst ? hidden_wire_encoding_dst : args.hiddenWireEncodingDst();
        bool use_exact_q8 = false;
        if constexpr (EnableExactQ8)
        {
            use_exact_q8 =
                enc_dst != nullptr &&
                hidden_q8_src != nullptr &&
                hidden_scales_src != nullptr &&
                clamped_rows >= 1 &&
                ((args.d_model & 31) == 0);
        }

        const std::size_t global_tid =
            static_cast<std::size_t>(local_bid) * static_cast<std::size_t>(blockDim.x) +
            static_cast<std::size_t>(threadIdx.x);
        const std::size_t global_stride =
            static_cast<std::size_t>(eff_ctas) * static_cast<std::size_t>(blockDim.x);

        if (participates)
        {
        if (local_bid == 0u && threadIdx.x == 0u)
        {
            if (args.logical_row_count_dst)
            {
                const std::int32_t published_rows =
                    args.logical_row_count_src ? *args.logical_row_count_src
                                               : static_cast<std::int32_t>(clamped_rows);
                *args.logical_row_count_dst = published_rows;
            }
            if (args.residency_epoch_dst && args.residency_epoch_src)
            {
                *args.residency_epoch_dst = *args.residency_epoch_src;
            }
            if constexpr (EnableExactQ8)
            {
                if (enc_dst)
                {
                    *enc_dst = use_exact_q8 ? 1u : 0u;
                }
            }
            else if (std::uint32_t *const fallback_enc_dst = args.hiddenWireEncodingDst())
            {
                *fallback_enc_dst = 0u;
            }
        }

        for (std::size_t i = global_tid; i < route_elems; i += global_stride)
        {
            args.routing_indices_dst[i] = args.routing_indices_src[i];
            args.routing_weights_dst[i] = args.routing_weights_src[i];
        }

        bool copied_q8 = false;
        if constexpr (EnableExactQ8)
        {
            if (use_exact_q8)
            {
                // Zero-ALU 0-ULP ExactQ8 wire copy straight from already-quantized scratch
                // (`[int8_t qs[d_model] | float scales[d_model/32]]`, 2,880 B/row vs 10,240 B/row at H=2560).
                // When route_participant_ids is supplied, skip GPU-only rows (all route participants >= 0)
                // since external CPU participants never read rows with zero external routes.
                const std::uint32_t width = static_cast<std::uint32_t>(args.d_model);
                const std::uint32_t qs_u4 = width >> 4u;
                const std::uint32_t num_scales = width >> 5u;
                const std::uint32_t urows = static_cast<std::uint32_t>(clamped_rows);
#pragma unroll 1
                for (std::uint32_t r = local_bid; r < urows; r += eff_ctas)
                {
                    if (local_compute_mask != nullptr)
                    {
                        int has_ext = 0;
                        if (threadIdx.x < static_cast<std::uint32_t>(args.top_k))
                        {
                            const std::size_t slot =
                                static_cast<std::size_t>(r) * static_cast<std::size_t>(args.top_k) + threadIdx.x;
                            const float rw = args.routing_weights_src[slot];
                            if (rw != 0.0f)
                            {
                                const int eid = static_cast<int>(args.routing_indices_src[slot]);
                                has_ext = (local_compute_mask[eid] == 0u) ? 1 : 0;
                            }
                        }
                        if (!__syncthreads_or(has_ext))
                            continue;
                    }
                    auto *__restrict__ dst_row_bytes = reinterpret_cast<std::uint8_t *>(
                        args.hidden_rows_dst + static_cast<std::size_t>(r) * width);
                    const auto *__restrict__ src_qs4 = reinterpret_cast<const uint4 *>(
                        hidden_q8_src + static_cast<std::size_t>(r) * width);
                    auto *__restrict__ dst_qs4 = reinterpret_cast<uint4 *>(dst_row_bytes);
#pragma unroll 1
                    for (std::uint32_t v = threadIdx.x; v < qs_u4; v += blockDim.x)
                        dst_qs4[v] = src_qs4[v];
                    const ScaleSrcT *__restrict__ src_sc =
                        hidden_scales_src + static_cast<std::size_t>(r) * num_scales;
                    auto *__restrict__ dst_sc = reinterpret_cast<float *>(dst_row_bytes + width);
#pragma unroll 1
                    for (std::uint32_t s = threadIdx.x; s < num_scales; s += blockDim.x)
                    {
                        if constexpr (sizeof(ScaleSrcT) == sizeof(float2))
                            dst_sc[s] = src_sc[s].x;
                        else
                            dst_sc[s] = src_sc[s];
                    }
                }
                copied_q8 = true;
            }
        }
        if (!copied_q8)
        {
            const bool vec4_ok =
                ((args.d_model & 3) == 0) &&
                (((reinterpret_cast<std::uintptr_t>(args.hidden_rows_src) |
                   reinterpret_cast<std::uintptr_t>(args.hidden_rows_dst)) & 15u) == 0u);
            if (vec4_ok)
            {
                const std::size_t vecs = hidden_elems >> 2u;
                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(args.hidden_rows_src);
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(args.hidden_rows_dst);
                for (std::size_t v = global_tid; v < vecs; v += global_stride)
                    dst4[v] = src4[v];
            }
            else
            {
                for (std::size_t i = global_tid; i < hidden_elems; i += global_stride)
                    args.hidden_rows_dst[i] = args.hidden_rows_src[i];
            }
        }
        } // end if (participates)

        // Ensure every CTA's mapped payload writes reach system scope before release.
        __threadfence_system();
        sync_before_release();

        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            __threadfence_system();
#if defined(__HIP_DEVICE_COMPILE__)
            __hip_atomic_store(
                args.publication_signal_dst,
                std::uint64_t{1u},
                __ATOMIC_RELEASE,
                __HIP_MEMORY_SCOPE_SYSTEM);
#else
            *args.publication_signal_dst = std::uint64_t{1u};
#endif
        }
    }
#endif // defined(__HIPCC__)

} // namespace llaminar2::rocm::mapped_overlay_device
