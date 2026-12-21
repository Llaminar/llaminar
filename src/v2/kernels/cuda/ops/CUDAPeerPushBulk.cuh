/** @file CUDAPeerPushBulk.cuh
 * @brief Two-slot peer inbox operations shared by persistent and independent CUDA collectives.
 * Each participating CTA must publish before waiting, read the matching slot only after
 * acquire, and retire all readers before advancing the same lane. The original abort
 * observation belongs to the communicator and is never reset by a collective.
 */
#pragma once
#include "collective/PeerPushReduction.h"
#include <cuda_runtime.h>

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
        const PeerPushBinding &binding, std::size_t flag_index, std::uint64_t epoch, unsigned lane) noexcept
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
                const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + lane) * layout.flag_stride;
                if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                {
                    aborted = true;
                    break;
                }
            }
        return __syncthreads_or(aborted);
    }
}
