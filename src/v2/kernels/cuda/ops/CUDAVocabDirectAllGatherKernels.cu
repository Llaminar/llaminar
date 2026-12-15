/**
 * @file CUDAVocabDirectAllGatherKernels.cu
 * @brief Bit-exact CUDA streaming PeerPush AllGather with direct row-major column-shard placement.
 *
 * Uses the exact same Bulk128 2-slot inbox layout (`256` threads x `uint4` = `1024`
 * floats = `4 KB` per CTA per chunk) and per-block epoch flag protocol as
 * `CUDAPeerPushRowShardedInline.cuh` and `CUDAPeerPushReductionKernels.cu` (clearing
 * local inbox slots on read for 100% LL64 interoperability), while writing own and
 * received peer shards directly into final row-major vocabulary positions:
 *   `output[row * (P * columns) + peer * columns + col]`.
 *
 * 2D `(row, col_tile)` tiling keeps every CTA tile strictly inside a single row,
 * avoiding integer division inside the streaming loop and delivering 100% coalesced
 * 16B `uint4` global loads/stores for all 4-aligned vocabulary widths (with an exact
 * raw `uint32_t` scalar path for odd test widths such as `257`). Zero spills (`0B`).
 */
#include "collective/VocabDirectAllGather.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    namespace
    {
        constexpr std::size_t kLLPacketsPerBlock = 2u * PeerPushLayout::threads; // 512 uint64_t = 4 KB/block
        constexpr std::size_t kShardElems = kCUDAVocabDirectShardElems;          // 1024 uint32_t = 4 KB/block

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

        __device__ __forceinline__ uint4 loadTileVec(
            const std::uint32_t *src, std::size_t e, std::size_t tile_len, bool aligned16) noexcept
        {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (e + 4u <= tile_len)
            {
                if (aligned16)
                {
                    v = *reinterpret_cast<const uint4 *>(src + e);
                }
                else
                {
                    v.x = src[e];
                    v.y = src[e + 1u];
                    v.z = src[e + 2u];
                    v.w = src[e + 3u];
                }
            }
            else if (e < tile_len)
            {
                v.x = src[e];
                if (e + 1u < tile_len) v.y = src[e + 1u];
                if (e + 2u < tile_len) v.z = src[e + 2u];
                if (e + 3u < tile_len) v.w = src[e + 3u];
            }
            return v;
        }

        __device__ __forceinline__ void storeTileVec(
            std::uint32_t *dst, std::size_t e, std::size_t tile_len, uint4 v, bool aligned16) noexcept
        {
            if (e + 4u <= tile_len)
            {
                if (aligned16)
                {
                    *reinterpret_cast<uint4 *>(dst + e) = v;
                }
                else
                {
                    dst[e] = v.x;
                    dst[e + 1u] = v.y;
                    dst[e + 2u] = v.z;
                    dst[e + 3u] = v.w;
                }
            }
            else if (e < tile_len)
            {
                dst[e] = v.x;
                if (e + 1u < tile_len) dst[e + 1u] = v.y;
                if (e + 2u < tile_len) dst[e + 2u] = v.z;
                if (e + 3u < tile_len) dst[e + 3u] = v.w;
            }
        }

        /**
         * @brief Direct row-major 2D-tiled streaming Bulk128 PeerPush AllGather kernel.
         *
         * Every active block processes tiles `bid, bid + gridDim.x, ...` across
         * `[0, live) x [0, tiles_per_row)`. Own-shard global writes are overlapped
         * between flag release and peer arrival polling so local HBM writes hide
         * behind P2P wire latency.
         */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        __global__ __launch_bounds__(PeerPushLayout::threads, 3)
#else
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
#endif
        void cudaVocabDirectAllGatherFP32Kernel(
            PeerPushBinding binding,
            const std::uint32_t *__restrict__ in_u32,
            std::uint32_t *__restrict__ out_u32,
            const std::int32_t *__restrict__ live_rows,
            std::size_t rows,
            std::size_t columns,
            unsigned long long *payload_bytes)
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const int live = live_rows ? *live_rows : static_cast<int>(rows);
            if (live < 0 || static_cast<std::size_t>(live) > rows)
                asm volatile("trap;");

            const std::size_t tiles_per_row = (columns + kShardElems - 1u) / kShardElems;
            const std::size_t live_tiles = static_cast<std::size_t>(live) * tiles_per_row;
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);
            if (bid >= live_tiles)
                return;

            const auto own = binding.endpoints[r];
            const std::size_t flag_index = (static_cast<std::size_t>(r) * layout.blocks + bid) * layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = bid * kLLPacketsPerBlock;
            const std::size_t full_vocab = static_cast<std::size_t>(P) * columns;
            const std::size_t e = static_cast<std::size_t>(threadIdx.x) * 4u;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

            const bool col_aligned4 = ((columns & 3u) == 0u);
            const bool in_aligned16 = col_aligned4 && ((reinterpret_cast<std::uintptr_t>(in_u32) & 15u) == 0u);
            const bool out_aligned16 = col_aligned4 && ((reinterpret_cast<std::uintptr_t>(out_u32) & 15u) == 0u);

            const std::size_t stride = static_cast<std::size_t>(gridDim.x);
            const std::size_t row_step = stride / tiles_per_row;
            const std::size_t col_step = stride % tiles_per_row;
            std::size_t row = bid / tiles_per_row;
            std::size_t col_tile = bid % tiles_per_row;

            #pragma unroll 1
            for (std::size_t tile = bid; tile < live_tiles; tile += stride)
            {
                epoch = nextEpoch(epoch);
                const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
                const std::size_t col_base = col_tile * kShardElems;
                const std::size_t tile_len =
                    (col_base + kShardElems <= columns) ? kShardElems : (columns - col_base);

                const std::uint32_t *in_tile = in_u32 + row * columns + col_base;
                const uint4 own_u4 = loadTileVec(in_tile, e, tile_len, in_aligned16);

                if (e < tile_len)
                {
                    const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        auto *dst = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                        storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                    }
                }
                __syncthreads();

                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                        storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                }

                // Overlap own-shard direct row-major placement while peers push across PCIe/NVLink.
                std::uint32_t *row_out_base = out_u32 + row * full_vocab + col_base;
                storeTileVec(row_out_base + static_cast<std::size_t>(r) * columns,
                             e, tile_len, own_u4, out_aligned16);

                bool aborted = false;
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += static_cast<int>(blockDim.x))
                {
                    if (peer != r)
                    {
                        const std::size_t peer_flag_idx =
                            (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (__syncthreads_or(aborted))
                    return;

                if (e < tile_len)
                {
                    for (int s = 1; s < P; ++s)
                    {
                        const int peer = (r + s < P) ? (r + s) : (r + s - P);
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) +
                            slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
                        const uint4 rv = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                        storeTileVec(row_out_base + static_cast<std::size_t>(peer) * columns,
                                     e, tile_len, rv, out_aligned16);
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

            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (payload_bytes && bid == 0u && threadIdx.x == 0u)
            {
                atomicAdd(payload_bytes,
                          static_cast<unsigned long long>(
                              static_cast<std::size_t>(P - 1) * static_cast<std::size_t>(live) * columns * sizeof(float)));
            }
        }
    } // namespace

    bool launchCUDAVocabDirectAllGatherFP32(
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
        if (!canUseVocabDirectAllGather(binding, rows, columns, /*is_rocm=*/false) ||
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
        if (cudaSetDevice(device_ordinal) != cudaSuccess)
            return false;
        const std::size_t tiles_per_row = (columns + kShardElems - 1u) / kShardElems;
        const std::size_t max_tiles = rows * tiles_per_row;
        const std::size_t grid = (max_tiles < binding.layout.blocks) ? max_tiles : binding.layout.blocks;
        cudaVocabDirectAllGatherFP32Kernel<<<dim3(static_cast<unsigned>(grid)),
            dim3(static_cast<unsigned>(PeerPushLayout::threads)), 0, static_cast<cudaStream_t>(stream)>>>(
            binding,
            reinterpret_cast<const std::uint32_t *>(input),
            reinterpret_cast<std::uint32_t *>(output),
            live_rows,
            rows,
            columns,
            payload_bytes);
        return cudaGetLastError() == cudaSuccess;
    }
} // namespace llaminar2
