/**
 * @file CUDAPeerPushRowShardedInline.cuh
 * @brief Shared inline Bulk128/Bulk256 streaming row-sharded CUDA PeerPush device routines (0-ULP, 0B spills).
 *
 * Used by both standalone row-sharded collective kernels (`CUDAPeerPushRowShardedKernels.cu`)
 * and the fused persistent cooperative `CUDARetainedPrefillSPHC` megakernel (Phase 0 ReduceScatter
 * + Phases 1..3 local HC + Phase 4 AllGather in a single captured CUDA graph kernel node).
 *
 * Uses zero shared memory and parameterizes active collective blocks by `peer_blocks`
 * (`<= min(gridDim.x, layout.blocks)`) so cooperative megakernels launched at full SM occupancy
 * safely execute Bulk128 streaming on `bid < peer_blocks` while inactive CTAs proceed straight
 * to `cg::this_grid().sync()` without touching PeerPush inboxes or flags.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::peer_push_row_sharded
{
    inline constexpr std::size_t kLLPacketsPerBlock = 2u * PeerPushLayout::threads;      // 512 uint64_t packets = 4 KB/block
    inline constexpr std::size_t kRowFP32ElemsPerChunk = PeerPushLayout::elements_per_block; // 1024 floats = 4 KB/block
    inline constexpr std::size_t kRowFP16PairsPerChunk = 2u * kLLPacketsPerBlock;        // 1024 half2 = 2048 halfs = 4 KB/block

    __host__ __device__ __forceinline__ std::size_t cudaFusedPeerPushBlocks(
        const PeerPushLayout &layout, std::size_t grid_blocks) noexcept
    {
        return (grid_blocks < layout.blocks) ? grid_blocks : layout.blocks;
    }

    __device__ __forceinline__ void storeReleaseSysU64(std::uint64_t *addr, std::uint64_t val) noexcept
    {
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
    }

    __device__ __forceinline__ std::uint64_t loadAcquireSysU64(const std::uint64_t *addr) noexcept
    {
        std::uint64_t val = 0u;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
        return val;
    }

    __device__ __forceinline__ void storeRelaxedSysU128(uint4 *addr, uint4 v) noexcept
    {
        asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    __device__ __forceinline__ void storeRelaxedGpuU128(uint4 *addr, uint4 v) noexcept
    {
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    __device__ __forceinline__ uint4 loadRelaxedSysU128(const uint4 *addr) noexcept
    {
        uint4 v;
        asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
        return v;
    }

    __device__ __forceinline__ bool pollAcquireFlagEpoch(
        const std::uint64_t *addr, std::uint64_t target_epoch,
        const volatile std::uint32_t *abort_flag) noexcept
    {
        unsigned spins = 0u;
        while (loadAcquireSysU64(addr) < target_epoch)
        {
            ++spins;
            if ((spins & 63u) == 0u)
            {
#if __CUDA_ARCH__ >= 700
                __nanosleep(256u);
#endif
                if ((spins & 4095u) == 0u && *abort_flag != 0u)
                    return true;
            }
        }
        return false;
    }

    __device__ __forceinline__ std::uint64_t nextEpoch(std::uint64_t prev) noexcept
    {
        std::uint64_t ep = prev + 1u;
        if (static_cast<std::uint32_t>(ep) == 0u)
            ep += 2u;
        return ep;
    }

    __device__ __forceinline__ bool cudaExchangeChunkFlags(
        const PeerPushBinding &binding, std::size_t flag_index, std::uint64_t epoch) noexcept
    {
        const auto layout = binding.layout;
        const auto own = binding.endpoints[binding.rank];
        __syncthreads();
        for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
            if (peer != binding.rank)
                storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
        bool aborted = false;
        for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
            if (peer != binding.rank)
            {
                const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                {
                    aborted = true;
                    break;
                }
            }
        return __syncthreads_or(aborted);
    }

    /** @brief Inline Bulk128 CUDA rank-ordered FP32 row-sharded ReduceScatter (`0-ULP`). */
    __device__ __forceinline__ bool cudaPeerPushReduceScatterRowsFP32Inline(
        const PeerPushBinding &binding,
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
        const std::size_t total_chunks = (chunk_elems + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
        if (static_cast<std::size_t>(blockIdx.x) >= peer_blocks ||
            static_cast<std::size_t>(blockIdx.x) >= total_chunks)
            return false;

        const auto own = binding.endpoints[r];
        const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
        std::uint64_t epoch = __ldcv(own.flags + flag_index);
        const std::size_t ll_stride = layout.bank_elements / 2u;
        const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
        const std::size_t own_start_elem = static_cast<std::size_t>(own_slice.row_start) * columns;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += peer_blocks)
        {
            epoch = nextEpoch(epoch);
            const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
            const std::size_t elem_off = chunk * kRowFP32ElemsPerChunk + static_cast<std::size_t>(threadIdx.x) * 4u;

            for (int peer = 0; peer < P; ++peer)
            {
                if (peer == r) continue;
                const auto dst_slice = computeQwen4ExpSPRowSlice(live, peer, P);
                const std::size_t dst_elems = static_cast<std::size_t>(dst_slice.row_count) * columns;
                uint4 v = zero4;
                if (elem_off < dst_elems)
                {
                    const std::uint32_t *src_u32 = reinterpret_cast<const std::uint32_t *>(
                        input + static_cast<std::size_t>(dst_slice.row_start) * columns + elem_off);
                    if (elem_off + 4u <= dst_elems && ((reinterpret_cast<std::uintptr_t>(src_u32) & 15u) == 0u))
                    {
                        v = *reinterpret_cast<const uint4 *>(src_u32);
                    }
                    else
                    {
                        v.x = src_u32[0];
                        if (elem_off + 1u < dst_elems) v.y = src_u32[1];
                        if (elem_off + 2u < dst_elems) v.z = src_u32[2];
                        if (elem_off + 3u < dst_elems) v.w = src_u32[3];
                    }
                    const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                    auto *dst = reinterpret_cast<uint4 *>(
                        reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                    storeRelaxedSysU128(dst + threadIdx.x, v);
                }
            }

            if (cudaExchangeChunkFlags(binding, flag_index, epoch))
                return true;

            uint4 own_u4 = zero4;
            if (elem_off < own_elems)
            {
                const std::uint32_t *own_u32 = reinterpret_cast<const std::uint32_t *>(input + own_start_elem + elem_off);
                if (elem_off + 4u <= own_elems && ((reinterpret_cast<std::uintptr_t>(own_u32) & 15u) == 0u))
                {
                    own_u4 = *reinterpret_cast<const uint4 *>(own_u32);
                }
                else
                {
                    own_u4.x = own_u32[0];
                    if (elem_off + 1u < own_elems) own_u4.y = own_u32[1];
                    if (elem_off + 2u < own_elems) own_u4.z = own_u32[2];
                    if (elem_off + 3u < own_elems) own_u4.w = own_u32[3];
                }

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int peer = 0; peer < P; ++peer)
                {
                    uint4 rv = own_u4;
                    if (peer != r)
                    {
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) +
                            slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
                        rv = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                    }
                    const float v0 = __uint_as_float(rv.x);
                    const float v1 = __uint_as_float(rv.y);
                    const float v2 = __uint_as_float(rv.z);
                    const float v3 = __uint_as_float(rv.w);
                    s0 = (peer == 0) ? v0 : __fadd_rn(s0, v0);
                    s1 = (peer == 0) ? v1 : __fadd_rn(s1, v1);
                    s2 = (peer == 0) ? v2 : __fadd_rn(s2, v2);
                    s3 = (peer == 0) ? v3 : __fadd_rn(s3, v3);
                }
                if (elem_off + 4u <= own_elems && ((reinterpret_cast<std::uintptr_t>(output + elem_off) & 15u) == 0u))
                {
                    *reinterpret_cast<float4 *>(output + elem_off) = make_float4(s0, s1, s2, s3);
                }
                else
                {
                    output[elem_off] = s0;
                    if (elem_off + 1u < own_elems) output[elem_off + 1u] = s1;
                    if (elem_off + 2u < own_elems) output[elem_off + 2u] = s2;
                    if (elem_off + 3u < own_elems) output[elem_off + 3u] = s3;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0u)
            __stwt(own.flags + flag_index, epoch);
        __syncthreads();
        if ((payload_bytes || metadata_bytes) && blockIdx.x == 0u && threadIdx.x == 0u)
        {
            const std::size_t sent_elems = (static_cast<std::size_t>(live) - static_cast<std::size_t>(own_slice.row_count)) * columns;
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(sent_elems * sizeof(float)));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(total_chunks * sizeof(std::uint64_t) * static_cast<std::size_t>(P - 1)));
        }
        return false;
    }

    /** @brief Inline Bulk256 CUDA rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (`0-ULP`). */
    __device__ __forceinline__ bool cudaPeerPushReduceScatterRowsFP32ViaFP16Inline(
        const PeerPushBinding &binding,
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
        const std::size_t chunk_pairs = (chunk_elems + 1u) / 2u;
        const std::size_t total_chunks = (chunk_pairs + kRowFP16PairsPerChunk - 1u) / kRowFP16PairsPerChunk;
        if (static_cast<std::size_t>(blockIdx.x) >= peer_blocks ||
            static_cast<std::size_t>(blockIdx.x) >= total_chunks)
            return false;

        const auto own = binding.endpoints[r];
        const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
        std::uint64_t epoch = __ldcv(own.flags + flag_index);
        const std::size_t ll_stride = layout.bank_elements / 2u;
        const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
        const std::size_t own_start_elem = static_cast<std::size_t>(own_slice.row_start) * columns;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto pack8 = [](const float *base_ptr, std::size_t off, std::size_t limit) noexcept -> uint4 {
            if (off + 8u <= limit && ((reinterpret_cast<std::uintptr_t>(base_ptr + off) & 15u) == 0u))
            {
                const float4 a = *reinterpret_cast<const float4 *>(base_ptr + off);
                const float4 b = *reinterpret_cast<const float4 *>(base_ptr + off + 4u);
                const __half2 h0 = __floats2half2_rn(a.x, a.y);
                const __half2 h1 = __floats2half2_rn(a.z, a.w);
                const __half2 h2 = __floats2half2_rn(b.x, b.y);
                const __half2 h3 = __floats2half2_rn(b.z, b.w);
                return make_uint4(
                    *reinterpret_cast<const std::uint32_t *>(&h0),
                    *reinterpret_cast<const std::uint32_t *>(&h1),
                    *reinterpret_cast<const std::uint32_t *>(&h2),
                    *reinterpret_cast<const std::uint32_t *>(&h3));
            }
            auto pack2 = [&](std::size_t e) noexcept -> std::uint32_t {
                const float f0 = (e < limit) ? base_ptr[e] : 0.0f;
                const float f1 = (e + 1u < limit) ? base_ptr[e + 1u] : 0.0f;
                const __half2 h2 = __floats2half2_rn(f0, f1);
                return *reinterpret_cast<const std::uint32_t *>(&h2);
            };
            return make_uint4(pack2(off), pack2(off + 2u), pack2(off + 4u), pack2(off + 6u));
        };

        #pragma unroll 1
        for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += peer_blocks)
        {
            epoch = nextEpoch(epoch);
            const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
            const std::size_t pair_base = chunk * kRowFP16PairsPerChunk + static_cast<std::size_t>(threadIdx.x) * 4u;
            const std::size_t elem_off = pair_base * 2u;

            for (int peer = 0; peer < P; ++peer)
            {
                if (peer == r) continue;
                const auto dst_slice = computeQwen4ExpSPRowSlice(live, peer, P);
                const std::size_t dst_elems = static_cast<std::size_t>(dst_slice.row_count) * columns;
                if (elem_off < dst_elems)
                {
                    const uint4 pk = pack8(input + static_cast<std::size_t>(dst_slice.row_start) * columns, elem_off, dst_elems);
                    const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                    auto *dst = reinterpret_cast<uint4 *>(
                        reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                    storeRelaxedSysU128(dst + threadIdx.x, pk);
                }
            }

            if (cudaExchangeChunkFlags(binding, flag_index, epoch))
                return true;

            if (elem_off < own_elems)
            {
                const uint4 own_u4 = pack8(input + own_start_elem, elem_off, own_elems);
                __half2 s0{}, s1{}, s2{}, s3{};
                for (int peer = 0; peer < P; ++peer)
                {
                    uint4 rv = own_u4;
                    if (peer != r)
                    {
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) +
                            slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
                        rv = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                    }
                    const __half2 v0 = *reinterpret_cast<const __half2 *>(&rv.x);
                    const __half2 v1 = *reinterpret_cast<const __half2 *>(&rv.y);
                    const __half2 v2 = *reinterpret_cast<const __half2 *>(&rv.z);
                    const __half2 v3 = *reinterpret_cast<const __half2 *>(&rv.w);
                    s0 = (peer == 0) ? v0 : __hadd2(s0, v0);
                    s1 = (peer == 0) ? v1 : __hadd2(s1, v1);
                    s2 = (peer == 0) ? v2 : __hadd2(s2, v2);
                    s3 = (peer == 0) ? v3 : __hadd2(s3, v3);
                }
                const float2 f0 = __half22float2(s0);
                const float2 f1 = __half22float2(s1);
                const float2 f2 = __half22float2(s2);
                const float2 f3 = __half22float2(s3);
                if (elem_off + 8u <= own_elems && ((reinterpret_cast<std::uintptr_t>(output + elem_off) & 15u) == 0u))
                {
                    *reinterpret_cast<float4 *>(output + elem_off) = make_float4(f0.x, f0.y, f1.x, f1.y);
                    *reinterpret_cast<float4 *>(output + elem_off + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
                else
                {
                    auto store2 = [&](std::size_t e, float2 fv) noexcept {
                        if (e < own_elems) output[e] = fv.x;
                        if (e + 1u < own_elems) output[e + 1u] = fv.y;
                    };
                    store2(elem_off + 0u, f0);
                    store2(elem_off + 2u, f1);
                    store2(elem_off + 4u, f2);
                    store2(elem_off + 6u, f3);
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0u)
            __stwt(own.flags + flag_index, epoch);
        __syncthreads();
        if ((payload_bytes || metadata_bytes) && blockIdx.x == 0u && threadIdx.x == 0u)
        {
            const std::size_t sent_elems = (static_cast<std::size_t>(live) - static_cast<std::size_t>(own_slice.row_count)) * columns;
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(sent_elems * sizeof(__half)));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(total_chunks * sizeof(std::uint64_t) * static_cast<std::size_t>(P - 1)));
        }
        return false;
    }

    /** @brief Inline Bulk128 CUDA bit-exact uint32 contiguous row-sharded AllGather (`[r_count, cols] -> [live, cols]`). */
    __device__ __forceinline__ bool cudaPeerPushAllGatherRowsFP32Inline(
        const PeerPushBinding &binding,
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
        const std::size_t total_chunks = (chunk_elems + kRowFP32ElemsPerChunk - 1u) / kRowFP32ElemsPerChunk;
        if (static_cast<std::size_t>(blockIdx.x) >= peer_blocks ||
            static_cast<std::size_t>(blockIdx.x) >= total_chunks)
            return false;

        const auto own = binding.endpoints[r];
        const auto flag_index = (std::size_t(r) * layout.blocks + blockIdx.x) * layout.flag_stride;
        std::uint64_t epoch = __ldcv(own.flags + flag_index);
        const std::size_t ll_stride = layout.bank_elements / 2u;
        const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
        const std::size_t own_elems = static_cast<std::size_t>(own_slice.row_count) * columns;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += peer_blocks)
        {
            epoch = nextEpoch(epoch);
            const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
            const std::size_t elem_off = chunk * kRowFP32ElemsPerChunk + static_cast<std::size_t>(threadIdx.x) * 4u;

            uint4 own_u4 = zero4;
            if (elem_off < own_elems)
            {
                if (elem_off + 4u <= own_elems && ((reinterpret_cast<std::uintptr_t>(input + elem_off) & 15u) == 0u))
                {
                    own_u4 = *reinterpret_cast<const uint4 *>(input + elem_off);
                }
                else
                {
                    own_u4.x = input[elem_off];
                    if (elem_off + 1u < own_elems) own_u4.y = input[elem_off + 1u];
                    if (elem_off + 2u < own_elems) own_u4.z = input[elem_off + 2u];
                    if (elem_off + 3u < own_elems) own_u4.w = input[elem_off + 3u];
                }
                const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                for (int peer = 0; peer < P; ++peer)
                {
                    if (peer != r)
                    {
                        auto *dst = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                        storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                    }
                }
            }

            if (cudaExchangeChunkFlags(binding, flag_index, epoch))
                return true;

            for (int peer = 0; peer < P; ++peer)
            {
                const auto p_slice = computeQwen4ExpSPRowSlice(live, peer, P);
                const std::size_t p_elems = static_cast<std::size_t>(p_slice.row_count) * columns;
                if (elem_off < p_elems)
                {
                    uint4 rv = own_u4;
                    if (peer != r)
                    {
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) +
                            slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
                        rv = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                    }
                    std::uint32_t *dst_out = output + static_cast<std::size_t>(p_slice.row_start) * columns + elem_off;
                    if (elem_off + 4u <= p_elems && ((reinterpret_cast<std::uintptr_t>(dst_out) & 15u) == 0u))
                    {
                        *reinterpret_cast<uint4 *>(dst_out) = rv;
                    }
                    else
                    {
                        dst_out[0] = rv.x;
                        if (elem_off + 1u < p_elems) dst_out[1] = rv.y;
                        if (elem_off + 2u < p_elems) dst_out[2] = rv.z;
                        if (elem_off + 3u < p_elems) dst_out[3] = rv.w;
                    }
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0u)
            __stwt(own.flags + flag_index, epoch);
        __syncthreads();
        if ((payload_bytes || metadata_bytes) && blockIdx.x == 0u && threadIdx.x == 0u)
        {
            if (payload_bytes)
                atomicAdd(payload_bytes, static_cast<unsigned long long>(own_elems * sizeof(float) * static_cast<std::size_t>(P - 1)));
            if (metadata_bytes)
                atomicAdd(metadata_bytes, static_cast<unsigned long long>(total_chunks * sizeof(std::uint64_t) * static_cast<std::size_t>(P - 1)));
        }
        return false;
    }
} // namespace llaminar2::cuda::peer_push_row_sharded
