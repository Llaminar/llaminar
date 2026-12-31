/**
 * @file CUDAPeerPushReductionKernels.cu
 * @brief Register-resident CUDA In-Band LL direct-P2P reductions and broadcasts with device-owned epochs.
 *
 * Uses NCCL-LL-style 64-bit in-band packets (`[epoch32 : data32]`) transferred via
 * `st.relaxed.sys.global.u64` and acquired via `ld.relaxed.sys.global.u64` directly
 * across PCIe/NVLink BAR without any `MEMBAR.SYS` global L2 drain or separate flag
 * roundtrips. Each block `b` owns a disjoint 512-packet (`uint64_t`) slice across all
 * five kernels (`FP32`, `FP16`, `FP32ViaFP16`, `ReduceFP32`, `BroadcastFP32`) and its
 * own per-block monotonically advancing epoch word in `own.flags`, making arbitrary
 * mixed sequences across arbitrary complete P2P cliques (`participants >= 2`) 100%
 * race-free and deadlock-free without host synchronization or replay-time allocations.
 */
#include "collective/PeerPushReduction.h"
#include "backends/cuda/CUDAHardwareMetadata.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace llaminar2
{
    namespace
    {
        constexpr std::size_t kLLPacketsPerBlock = 2u * PeerPushLayout::threads; // 512 uint64_t packets/block
        constexpr std::size_t kBulk128MinFP32Elements = 8192u;                   // 32 KB payload crossover
        constexpr std::size_t kBulk128MinFP16Elements = 16384u;                  // 32 KB payload crossover

        /** @brief System-scope relaxed 64-bit store directly into peer BAR / L2 without MEMBAR.SYS. */
        __device__ __forceinline__ void storeRelaxedSysU64(std::uint64_t *addr, std::uint64_t val) noexcept
        {
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
        }

        /** @brief System-scope release 64-bit store publishing prior relaxed peer payload stores. */
        __device__ __forceinline__ void storeReleaseSysU64(std::uint64_t *addr, std::uint64_t val) noexcept
        {
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
        }

        /** @brief System-scope relaxed 64-bit load bypassing SM L1 without MEMBAR.SYS. */
        __device__ __forceinline__ std::uint64_t loadRelaxedSysU64(const std::uint64_t *addr) noexcept
        {
            std::uint64_t val = 0u;
            asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
            return val;
        }

        /** @brief System-scope acquire 64-bit load ordering subsequent relaxed payload reads. */
        __device__ __forceinline__ std::uint64_t loadAcquireSysU64(const std::uint64_t *addr) noexcept
        {
            std::uint64_t val = 0u;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
            return val;
        }

        /** @brief System-scope relaxed 128-bit vector store for full PCIe/NVLink write combining. */
        __device__ __forceinline__ void storeRelaxedSysU128(uint4 *addr, uint4 v) noexcept
        {
            asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }

        /** @brief Local GPU-scope relaxed 128-bit store for clearing local own.inbox slots in L2 without PCIe flush. */
        __device__ __forceinline__ void storeRelaxedGpuU128(uint4 *addr, uint4 v) noexcept
        {
            asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }

        /** @brief System-scope relaxed 128-bit vector load bypassing SM L1. */
        __device__ __forceinline__ uint4 loadRelaxedSysU128(const uint4 *addr) noexcept
        {
            uint4 v;
            asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
            return v;
        }

        /** @brief Poll a peer flag word with acquire semantics until `>= target_epoch`. */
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
                    // Throttle host-pinned PCIe abort reads to ~1/ms so 256 waiting CTAs never clog PXB!
                    if ((spins & 4095u) == 0u && *abort_flag != 0u)
                        return true;
                }
            }
            return false;
        }

        /** @brief Poll an in-band LL packet until its upper 32-bit epoch matches `epoch32`. */
        __device__ __forceinline__ bool pollLLPacket(
            const std::uint64_t *addr, std::uint32_t epoch32,
            const volatile std::uint32_t *abort_flag, std::uint32_t &payload_out) noexcept
        {
            unsigned spins = 0u;
            while (true)
            {
                const std::uint64_t pkt = loadRelaxedSysU64(addr);
                if (static_cast<std::uint32_t>(pkt >> 32) == epoch32)
                {
                    payload_out = static_cast<std::uint32_t>(pkt & 0xffffffffu);
                    return false;
                }
                ++spins;
                if ((spins & 63u) == 0u)
                {
#if __CUDA_ARCH__ >= 700
                    __nanosleep(32u);
#endif
                    if ((spins & 4095u) == 0u && *abort_flag != 0u)
                        return true;
                }
            }
        }

        /** @brief Poll a peer acknowledgment word in `own.flags` until `>= target_epoch`. */
        __device__ __forceinline__ bool pollAckEpoch(
            const std::uint64_t *addr, std::uint64_t target_epoch,
            const volatile std::uint32_t *abort_flag) noexcept
        {
            unsigned spins = 0u;
            while (loadRelaxedSysU64(addr) < target_epoch)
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

        /** @brief Advance per-block 64-bit epoch while guaranteeing non-zero lower 32-bit tag. */
        __device__ __forceinline__ std::uint64_t nextEpoch(std::uint64_t prev) noexcept
        {
            std::uint64_t ep = prev + 1u;
            if (static_cast<std::uint32_t>(ep) == 0u)
                ep += 2u; // Skip tag == 0 (initial zeroed inbox) while preserving (ep & 1) parity step if needed.
            return ep;
        }

        /** @brief Exact FP32 allreduce sum in ascending rank order via overlapped LL64 (small) or Bulk128+flag (large). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushFP32Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
                asm volatile("trap;");

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= live_elements)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;

            bool aborted = false;
            const bool use_bulk128 = (live_elements >= kBulk128MinFP32Elements);
            if (use_bulk128)
            {
                // Bulk128 path: 128 threads x 16B (4 floats) = 2,048B packed into the first half
                // of this block's 4,096B inbox slice, followed by a release/acquire flag and local
                // zeroing of own_inbox so subsequent LL64 calls on this slot remain 100% collision-free.
                const std::size_t base = block_base + std::size_t(threadIdx.x) * 4u;
                const bool active = (threadIdx.x < 128u) && (base < live_elements);
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                const bool full4 = active && (base + 4u <= live_elements);
                if (active)
                {
                    if (full4 && ((reinterpret_cast<std::uintptr_t>(input + base) & 15u) == 0u))
                    {
                        const float4 fv = *reinterpret_cast<const float4 *>(input + base);
                        f0 = fv.x; f1 = fv.y; f2 = fv.z; f3 = fv.w;
                    }
                    else
                    {
                        f0 = input[base];
                        if (base + 1u < live_elements) f1 = input[base + 1u];
                        if (base + 2u < live_elements) f2 = input[base + 2u];
                        if (base + 3u < live_elements) f3 = input[base + 3u];
                    }
                    const uint4 v = make_uint4(
                        __float_as_uint(f0), __float_as_uint(f1),
                        __float_as_uint(f2), __float_as_uint(f3));
                    const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + block_base;
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        if (peer != binding.rank)
                        {
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                            storeRelaxedSysU128(dst + threadIdx.x, v);
                        }
                    }
                }
                __syncthreads();
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                        storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                }
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                    {
                        const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (__syncthreads_or(aborted))
                    return;

                if (active)
                {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        float v0 = f0, v1 = f1, v2 = f2, v3 = f3;
                        if (peer != binding.rank)
                        {
                            auto *src = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(own.inbox) +
                                slot_base + std::size_t(peer) * ll_stride + block_base);
                            const uint4 rv = loadRelaxedSysU128(src + threadIdx.x);
                            v0 = __uint_as_float(rv.x);
                            v1 = __uint_as_float(rv.y);
                            v2 = __uint_as_float(rv.z);
                            v3 = __uint_as_float(rv.w);
                            storeRelaxedGpuU128(src + threadIdx.x, zero4);
                        }
                        s0 = (peer == 0) ? v0 : __fadd_rn(s0, v0);
                        s1 = (peer == 0) ? v1 : __fadd_rn(s1, v1);
                        s2 = (peer == 0) ? v2 : __fadd_rn(s2, v2);
                        s3 = (peer == 0) ? v3 : __fadd_rn(s3, v3);
                    }
                    if (full4 && ((reinterpret_cast<std::uintptr_t>(output + base) & 15u) == 0u))
                    {
                        *reinterpret_cast<float4 *>(output + base) = make_float4(s0, s1, s2, s3);
                    }
                    else
                    {
                        output[base] = s0;
                        if (base + 1u < live_elements) output[base + 1u] = s1;
                        if (base + 2u < live_elements) output[base + 2u] = s2;
                        if (base + 3u < live_elements) output[base + 3u] = s3;
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                    __stwt(own.flags + flag_index, epoch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    const std::size_t live_blocks = (live_elements + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
                    if (payload_bytes)
                        atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * (layout.participants - 1)));
                    if (metadata_bytes)
                        atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_blocks * sizeof(std::uint64_t) * (layout.participants - 1)));
                }
                return;
            }

            // Overlapped LL64 path: emit BOTH passes before polling so pass 0 and pass 1
            // share a single PCIe/NVLink RTT instead of serializing two roundtrips.
            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) + slot_base;
            const std::size_t idx0 = block_base + threadIdx.x;
            const std::size_t idx1 = idx0 + PeerPushLayout::threads;
            const bool valid0 = idx0 < live_elements;
            const bool valid1 = idx1 < live_elements;
            const float own0 = valid0 ? input[idx0] : 0.0f;
            const float own1 = valid1 ? input[idx1] : 0.0f;
            const std::uint64_t pkt0 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(__float_as_uint(own0));
            const std::uint64_t pkt1 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(__float_as_uint(own1));
            const std::size_t send_base = slot_base + std::size_t(binding.rank) * ll_stride;
            for (int peer = 0; peer < layout.participants; ++peer)
            {
                if (peer != binding.rank)
                {
                    auto *peer_dst = reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_base;
                    if (valid0)
                        storeRelaxedSysU64(peer_dst + idx0, pkt0);
                    if (valid1)
                        storeRelaxedSysU64(peer_dst + idx1, pkt1);
                }
            }

            // Two independent LL64 packets per lane, one ordered walk over
            // ranks. Each volatile relaxed system load still returns one
            // indivisible epoch/payload word. Do not combine into a 128-bit
            // transaction: the original tag protocol is per 64-bit packet.
            if (valid0)
            {
                float sum0 = 0.f, sum1 = 0.f;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    float val0 = own0, val1 = own1;
                    if (peer != binding.rank)
                    {
                        const auto *const src = own_inbox + std::size_t(peer) * ll_stride;
                        // A ragged single-value lane must never read the
                        // suffix. Keep it outside the full-pair polling loop:
                        // predicating the second word with the first creates
                        // a dependency on that first load in the hot path.
                        if (!valid1)
                        {
                            std::uint32_t payload = 0u;
                            aborted = pollLLPacket(src + idx0, epoch32, binding.abort, payload);
                            if (aborted) break;
                            val0 = __uint_as_float(payload);
                        }
                        else for (unsigned spins = 0u;;)
                        {
                            const auto first = loadRelaxedSysU64(src + idx0);
                            const auto second = loadRelaxedSysU64(src + idx1);
                            if (static_cast<std::uint32_t>(first >> 32) == epoch32 &&
                                static_cast<std::uint32_t>(second >> 32) == epoch32)
                            {
                                val0 = __uint_as_float(static_cast<std::uint32_t>(first));
                                val1 = __uint_as_float(static_cast<std::uint32_t>(second));
                                break;
                            }
                            ++spins;
                            if ((spins & 63u) == 0u)
                            {
#if __CUDA_ARCH__ >= 700
                                __nanosleep(32u);
#endif
                                if ((spins & 4095u) == 0u && *binding.abort != 0u)
                                {
                                    aborted = true;
                                    break;
                                }
                            }
                        }
                        if (aborted) break;
                    }
                    sum0 = (peer == 0) ? val0 : __fadd_rn(sum0, val0);
                    if (valid1) sum1 = (peer == 0) ? val1 : __fadd_rn(sum1, val1);
                }
                if (!aborted)
                {
                    output[idx0] = sum0;
                    if (valid1) output[idx1] = sum1;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * (layout.participants - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_elements * sizeof(std::uint32_t) * (layout.participants - 1)));
            }
        }

        /** @brief Rooted FP32 sum reduction in ascending rank order via 64-bit In-Band LL packets + ack. */
        __global__ __launch_bounds__(PeerPushLayout::threads)
        void cudaPeerPushReduceFP32Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= total_elements)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;

            bool aborted = false;
            if (binding.rank != root)
            {
                auto *root_inbox = reinterpret_cast<std::uint64_t *>(binding.endpoints[root].inbox) +
                    slot_base + std::size_t(binding.rank) * ll_stride;
                #pragma unroll
                for (std::size_t pass = 0u; pass < 2u; ++pass)
                {
                    const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                    if (idx < total_elements)
                    {
                        const std::uint32_t fbits = __float_as_uint(input[idx]);
                        const std::uint64_t pkt = (static_cast<std::uint64_t>(epoch32) << 32) | static_cast<std::uint64_t>(fbits);
                        storeRelaxedSysU64(root_inbox + idx, pkt);
                    }
                }
                if (threadIdx.x == 0u)
                {
                    const auto root_ack_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
                    aborted = pollAckEpoch(own.flags + root_ack_idx, epoch, binding.abort);
                }
                if (__syncthreads_or(aborted))
                    return;
                if (threadIdx.x == 0u)
                    __stwt(own.flags + flag_index, epoch);
                return;
            }

            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) + slot_base;
            #pragma unroll
            for (std::size_t pass = 0u; pass < 2u; ++pass)
            {
                const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                if (idx < total_elements)
                {
                    const float own_val = input[idx];
                    float sum = 0.0f;
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        float val = own_val;
                        if (peer != root)
                        {
                            std::uint32_t pbits = 0u;
                            if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx, epoch32, binding.abort, pbits))
                            {
                                aborted = true;
                                break;
                            }
                            val = __uint_as_float(pbits);
                        }
                        sum = (peer == 0) ? val : __fadd_rn(sum, val);
                    }
                    if (!aborted)
                        output[idx] = sum;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
            {
                if (peer != root)
                    storeRelaxedSysU64(binding.endpoints[peer].flags + flag_index, epoch);
            }
        }

        /**
         * @brief Drain a prior epoch's pipelined broadcast ack iff this rank fired `(epoch - 1)` as root.
         *
         * Preserves the double-buffer induction invariant across all `participants >= 2`,
         * arbitrary root rotations, and arbitrary interleavings with `AllReduce`/`Reduce`:
         * at exit from epoch `e`, every peer has finished all ops `<= e - 1`, leaving at most
         * slot `e & 1` in flight on peers and guaranteeing slot `(e + 1) & 1` is free and zeroed
         * before this rank can ever write to it. Uses offset `+1u` inside the existing 64B flag
         * cache line (`flag_stride == 8`), completely disjoint from `+0u` (epoch / Bulk128 ready).
         */
        __device__ __forceinline__ bool drainPriorPendingBroadcast(
            const PeerPushBinding &binding,
            const PeerPushEndpoint &own,
            std::size_t flag_index,
            std::size_t blk,
            std::uint64_t epoch) noexcept
        {
            const std::uint64_t prev_pending = __ldcv(own.flags + flag_index + 1u);
            if (prev_pending == 0u || prev_pending != epoch - 1u)
                return false;
            bool aborted = false;
            const auto layout = binding.layout;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
            {
                if (peer != binding.rank)
                {
                    const auto ack_idx = (std::size_t(peer) * layout.blocks + blk) * layout.flag_stride + 1u;
                    if (pollAcquireFlagEpoch(own.flags + ack_idx, prev_pending, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            return aborted;
        }

        /** @brief Poll every remote peer's `+1u` broadcast ack word until `>= target_epoch`. */
        __device__ __forceinline__ bool drainAllPeerBroadcastAcks(
            const PeerPushBinding &binding,
            const PeerPushEndpoint &own,
            std::size_t blk,
            std::uint64_t target_epoch) noexcept
        {
            bool aborted = false;
            const auto layout = binding.layout;
            for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
            {
                if (peer != binding.rank)
                {
                    const auto ack_idx = (std::size_t(peer) * layout.blocks + blk) * layout.flag_stride + 1u;
                    if (pollAcquireFlagEpoch(own.flags + ack_idx, target_epoch, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            return aborted;
        }

        /** @brief Pack up to 8 FP32 elements into 4 __half2 lanes inside one 16B uint4 (RN rounding). */
        __device__ __forceinline__ uint4 packFloat8ToHalf8U4(
            const float *input, std::size_t elem_base, std::size_t total_elements, bool full8) noexcept
        {
            if (full8 && ((reinterpret_cast<std::uintptr_t>(input + elem_base) & 15u) == 0u))
            {
                const float4 a = *reinterpret_cast<const float4 *>(input + elem_base);
                const float4 b = *reinterpret_cast<const float4 *>(input + elem_base + 4u);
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
            auto pack_pair = [&](std::size_t e) -> std::uint32_t {
                const float f0 = (e < total_elements) ? input[e] : 0.0f;
                const float f1 = (e + 1u < total_elements) ? input[e + 1u] : 0.0f;
                const __half2 h2 = __floats2half2_rn(f0, f1);
                return *reinterpret_cast<const std::uint32_t *>(&h2);
            };
            return make_uint4(
                pack_pair(elem_base + 0u),
                pack_pair(elem_base + 2u),
                pack_pair(elem_base + 4u),
                pack_pair(elem_base + 6u));
        }

        /** @brief Unpack 4 __half2 lanes inside one 16B uint4 and store up to 8 FP32 outputs. */
        __device__ __forceinline__ void unpackHalf8U4ToFloat8(
            float *output, std::size_t elem_base, std::size_t total_elements, bool full8, uint4 u4) noexcept
        {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.w));
            if (full8 && ((reinterpret_cast<std::uintptr_t>(output + elem_base) & 15u) == 0u))
            {
                *reinterpret_cast<float4 *>(output + elem_base) = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4 *>(output + elem_base + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
                return;
            }
            auto store_pair = [&](std::size_t e, float2 v) {
                if (e < total_elements) output[e] = v.x;
                if (e + 1u < total_elements) output[e + 1u] = v.y;
            };
            store_pair(elem_base + 0u, f0);
            store_pair(elem_base + 2u, f1);
            store_pair(elem_base + 4u, f2);
            store_pair(elem_base + 6u, f3);
        }

        /** @brief Pipelined chain Bulk128 32-bit broadcast for P > 2 multi-chunk payloads (1x per-link egress). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        __global__ __launch_bounds__(PeerPushLayout::threads, 4)
#else
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
#endif
        void cudaPeerPushBroadcastChainFP32Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t total_chunks =
                (total_elements + PeerPushLayout::elements_per_block - 1u) / PeerPushLayout::elements_per_block;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const int P = layout.participants;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t inbox_block_base = std::size_t(blockIdx.x) * PeerPushLayout::elements_per_block;
            const auto *in_u32 = reinterpret_cast<const std::uint32_t *>(input);
            auto *out_u32 = reinterpret_cast<std::uint32_t *>(output);

            const int s = (binding.rank - root + P) % P;
            const int prev_peer = (binding.rank + P - 1) % P;
            const int next_peer = (binding.rank + 1) % P;
            const auto prev_flag_idx = (std::size_t(prev_peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const auto next_ack_idx = (std::size_t(next_peer) * layout.blocks + blockIdx.x) * layout.flag_stride + 1u;

            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            bool aborted = false;
            std::uint64_t prev_ep = epoch;
            std::size_t iter = 0u;
            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
            {
                prev_ep = epoch;
                epoch = nextEpoch(epoch);
                const bool is_last = (chunk + std::size_t(gridDim.x) >= total_chunks);
                const std::size_t slot_base_u32 = (epoch & 1u) * std::size_t(P) * layout.bank_elements;
                const std::size_t base = chunk * PeerPushLayout::elements_per_block + std::size_t(threadIdx.x) * 4u;
                const bool active = base < total_elements;
                const bool full4 = active && (base + 4u <= total_elements);

                uint4 v = zero4;
                if (s == 0)
                {
                    if (active)
                    {
                        if (full4 && ((reinterpret_cast<std::uintptr_t>(in_u32 + base) & 15u) == 0u))
                        {
                            v = *reinterpret_cast<const uint4 *>(in_u32 + base);
                        }
                        else
                        {
                            v.x = in_u32[base];
                            if (base + 1u < total_elements) v.y = in_u32[base + 1u];
                            if (base + 2u < total_elements) v.z = in_u32[base + 2u];
                            if (base + 3u < total_elements) v.w = in_u32[base + 3u];
                        }
                        const std::size_t send_off_u32 =
                            slot_base_u32 + std::size_t(binding.rank) * layout.bank_elements + inbox_block_base;
                        auto *dst = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint32_t *>(binding.endpoints[next_peer].inbox) + send_off_u32);
                        storeRelaxedSysU128(dst + threadIdx.x, v);
                        if (out_u32 != in_u32)
                        {
                            if (full4 && ((reinterpret_cast<std::uintptr_t>(out_u32 + base) & 15u) == 0u))
                                *reinterpret_cast<uint4 *>(out_u32 + base) = v;
                            else
                            {
                                out_u32[base] = v.x;
                                if (base + 1u < total_elements) out_u32[base + 1u] = v.y;
                                if (base + 2u < total_elements) out_u32[base + 2u] = v.z;
                                if (base + 3u < total_elements) out_u32[base + 3u] = v.w;
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        storeReleaseSysU64(binding.endpoints[next_peer].flags + flag_index, epoch);
                        if (iter == 0u || is_last)
                            aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, epoch, binding.abort);
                        else if (iter >= 2u)
                            aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, prev_ep, binding.abort);
                    }
                    if (__syncthreads_or(aborted))
                        return;
                }
                else
                {
                    if (threadIdx.x == 0u)
                        aborted = pollAcquireFlagEpoch(own.flags + prev_flag_idx, epoch, binding.abort);
                    if (__syncthreads_or(aborted))
                        return;
                    if (active)
                    {
                        const std::size_t recv_off_u32 =
                            slot_base_u32 + std::size_t(prev_peer) * layout.bank_elements + inbox_block_base;
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint32_t *>(own.inbox) + recv_off_u32);
                        v = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                        if (s < P - 1)
                        {
                            const std::size_t send_off_u32 =
                                slot_base_u32 + std::size_t(binding.rank) * layout.bank_elements + inbox_block_base;
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint32_t *>(binding.endpoints[next_peer].inbox) + send_off_u32);
                            storeRelaxedSysU128(dst + threadIdx.x, v);
                        }
                        if (full4 && ((reinterpret_cast<std::uintptr_t>(out_u32 + base) & 15u) == 0u))
                            *reinterpret_cast<uint4 *>(out_u32 + base) = v;
                        else
                        {
                            out_u32[base] = v.x;
                            if (base + 1u < total_elements) out_u32[base + 1u] = v.y;
                            if (base + 2u < total_elements) out_u32[base + 2u] = v.z;
                            if (base + 3u < total_elements) out_u32[base + 3u] = v.w;
                        }
                    }
                    __syncthreads();
                    if (s < P - 1)
                    {
                        if (threadIdx.x == 0u)
                        {
                            storeReleaseSysU64(binding.endpoints[next_peer].flags + flag_index, epoch);
                            if (iter == 0u || is_last)
                            {
                                aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, epoch, binding.abort);
                                if (!aborted)
                                    storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                            }
                            else
                            {
                                storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                                if (iter >= 2u)
                                    aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, prev_ep, binding.abort);
                            }
                        }
                        if (__syncthreads_or(aborted))
                            return;
                    }
                    else
                    {
                        if (threadIdx.x == 0u)
                            storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                    }
                }
            }
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
        }

        /**
         * @brief Bit-exact 32-bit (FP32/INT32) rooted broadcast via LL64 (<32 KB) or streaming Bulk128 (>=32 KB, arbitrary count).
         */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushBroadcastFP32Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const bool use_bulk128 = (total_elements >= kBulk128MinFP32Elements) || (total_elements > ll_stride);

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const auto *in_u32 = reinterpret_cast<const std::uint32_t *>(input);
            auto *out_u32 = reinterpret_cast<std::uint32_t *>(output);

            bool aborted = false;
            if (use_bulk128)
            {
                const std::size_t total_chunks =
                    (total_elements + PeerPushLayout::elements_per_block - 1u) / PeerPushLayout::elements_per_block;
                if (std::size_t(blockIdx.x) >= total_chunks)
                    return;

                const std::size_t inbox_block_base = std::size_t(blockIdx.x) * PeerPushLayout::elements_per_block;
                std::uint64_t epoch = __ldcv(own.flags + flag_index);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                const bool multi_chunk = (std::size_t(blockIdx.x) + std::size_t(gridDim.x)) < total_chunks;
                std::uint64_t prev_ep = epoch;
                std::size_t iter = 0u;
                for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
                {
                    prev_ep = epoch;
                    epoch = nextEpoch(epoch);
                    const std::size_t slot_base_u32 =
                        (epoch & 1u) * std::size_t(layout.participants) * layout.bank_elements;
                    const std::size_t peer_off_u32 =
                        slot_base_u32 + std::size_t(root) * layout.bank_elements + inbox_block_base;
                    const std::size_t base = chunk * PeerPushLayout::elements_per_block + std::size_t(threadIdx.x) * 4u;
                    const bool active = base < total_elements;
                    const bool full4 = active && (base + 4u <= total_elements);

                    if (binding.rank == root)
                    {
                        if (active)
                        {
                            uint4 v = zero4;
                            if (full4 && ((reinterpret_cast<std::uintptr_t>(in_u32 + base) & 15u) == 0u))
                            {
                                v = *reinterpret_cast<const uint4 *>(in_u32 + base);
                            }
                            else
                            {
                                v.x = in_u32[base];
                                if (base + 1u < total_elements) v.y = in_u32[base + 1u];
                                if (base + 2u < total_elements) v.z = in_u32[base + 2u];
                                if (base + 3u < total_elements) v.w = in_u32[base + 3u];
                            }
                            for (int peer = 0; peer < layout.participants; ++peer)
                            {
                                if (peer != root)
                                {
                                    auto *dst = reinterpret_cast<uint4 *>(
                                        reinterpret_cast<std::uint32_t *>(binding.endpoints[peer].inbox) + peer_off_u32);
                                    storeRelaxedSysU128(dst + threadIdx.x, v);
                                }
                            }
                            if (out_u32 != in_u32)
                            {
                                if (full4 && ((reinterpret_cast<std::uintptr_t>(out_u32 + base) & 15u) == 0u))
                                {
                                    *reinterpret_cast<uint4 *>(out_u32 + base) = v;
                                }
                                else
                                {
                                    out_u32[base] = v.x;
                                    if (base + 1u < total_elements) out_u32[base + 1u] = v.y;
                                    if (base + 2u < total_elements) out_u32[base + 2u] = v.z;
                                    if (base + 3u < total_elements) out_u32[base + 3u] = v.w;
                                }
                            }
                        }
                        __syncthreads();
                        for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                        {
                            if (peer != root)
                                storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                        }
                        if (!multi_chunk)
                        {
                            aborted = drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch);
                        }
                        else if (iter == 0u)
                        {
                            aborted = drainAllPeerBroadcastAcks(binding, own, blockIdx.x, epoch);
                        }
                        else if (iter >= 2u)
                        {
                            aborted = drainAllPeerBroadcastAcks(binding, own, blockIdx.x, prev_ep);
                        }
                        if (__syncthreads_or(aborted))
                            return;
                    }
                    else
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto root_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
                            if (pollAcquireFlagEpoch(own.flags + root_idx, epoch, binding.abort))
                                aborted = true;
                        }
                        if (__syncthreads_or(aborted))
                            return;
                        if (active)
                        {
                            auto *src = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint32_t *>(own.inbox) + peer_off_u32);
                            const uint4 rv = loadRelaxedSysU128(src + threadIdx.x);
                            storeRelaxedGpuU128(src + threadIdx.x, zero4);
                            if (full4 && ((reinterpret_cast<std::uintptr_t>(out_u32 + base) & 15u) == 0u))
                            {
                                *reinterpret_cast<uint4 *>(out_u32 + base) = rv;
                            }
                            else
                            {
                                out_u32[base] = rv.x;
                                if (base + 1u < total_elements) out_u32[base + 1u] = rv.y;
                                if (base + 2u < total_elements) out_u32[base + 2u] = rv.z;
                                if (base + 3u < total_elements) out_u32[base + 3u] = rv.w;
                            }
                        }
                        __syncthreads();
                        if (threadIdx.x == 0u)
                            storeReleaseSysU64(binding.endpoints[root].flags + flag_index + 1u, epoch);
                        if (!multi_chunk)
                        {
                            if (drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch))
                                aborted = true;
                            if (__syncthreads_or(aborted))
                                return;
                        }
                    }
                }
                if (threadIdx.x == 0u)
                {
                    if (binding.rank == root)
                        __stwt(own.flags + flag_index + 1u, epoch);
                    __stwt(own.flags + flag_index, epoch);
                }
                return;
            }

            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= total_elements)
                return;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;
            if (binding.rank == root)
            {
                const std::size_t send_off = slot_base + std::size_t(root) * ll_stride;
                #pragma unroll
                for (std::size_t pass = 0u; pass < 2u; ++pass)
                {
                    const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                    if (idx < total_elements)
                    {
                        const std::uint32_t bits = in_u32[idx];
                        const std::uint64_t pkt = (static_cast<std::uint64_t>(epoch32) << 32) |
                            static_cast<std::uint64_t>(bits);
                        for (int peer = 0; peer < layout.participants; ++peer)
                        {
                            if (peer != root)
                                storeRelaxedSysU64(reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off + idx, pkt);
                        }
                        if (out_u32 != in_u32)
                            out_u32[idx] = bits;
                    }
                }
                aborted = drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch);
                if (__syncthreads_or(aborted))
                    return;
                if (threadIdx.x == 0u)
                {
                    __stwt(own.flags + flag_index + 1u, epoch);
                    __stwt(own.flags + flag_index, epoch);
                }
                return;
            }

            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) +
                slot_base + std::size_t(root) * ll_stride;
            #pragma unroll
            for (std::size_t pass = 0u; pass < 2u; ++pass)
            {
                const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                if (idx < total_elements)
                {
                    std::uint32_t pbits = 0u;
                    if (pollLLPacket(own_inbox + idx, epoch32, binding.abort, pbits))
                    {
                        aborted = true;
                        break;
                    }
                    out_u32[idx] = pbits;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                storeReleaseSysU64(binding.endpoints[root].flags + flag_index + 1u, epoch);
            if (drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch))
                aborted = true;
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
        }

        /** @brief Pipelined chain Bulk256 FP32->FP16->FP32 broadcast for P > 2 multi-chunk payloads. */
        __global__ __launch_bounds__(PeerPushLayout::threads, 4)
        void cudaPeerPushBroadcastChainFP32ViaFP16Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            constexpr std::size_t kBulk256PairsPerChunk = 2u * kLLPacketsPerBlock;
            const auto layout = binding.layout;
            const std::size_t live_pairs = (total_elements + 1u) / 2u;
            const std::size_t total_chunks =
                (live_pairs + kBulk256PairsPerChunk - 1u) / kBulk256PairsPerChunk;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const int P = layout.participants;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;

            const int s = (binding.rank - root + P) % P;
            const int prev_peer = (binding.rank + P - 1) % P;
            const int next_peer = (binding.rank + 1) % P;
            const auto prev_flag_idx = (std::size_t(prev_peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const auto next_ack_idx = (std::size_t(next_peer) * layout.blocks + blockIdx.x) * layout.flag_stride + 1u;

            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            bool aborted = false;
            std::uint64_t prev_ep = epoch;
            std::size_t iter = 0u;
            for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
            {
                prev_ep = epoch;
                epoch = nextEpoch(epoch);
                const bool is_last = (chunk + std::size_t(gridDim.x) >= total_chunks);
                const std::size_t slot_base = (epoch & 1u) * std::size_t(P) * ll_stride;
                const std::size_t pair_base = chunk * kBulk256PairsPerChunk + std::size_t(threadIdx.x) * 4u;
                const std::size_t elem_base = pair_base * 2u;
                const bool active = (pair_base < live_pairs);
                const bool full8 = active && (elem_base + 8u <= total_elements);

                if (s == 0)
                {
                    if (active)
                    {
                        const uint4 v = packFloat8ToHalf8U4(input, elem_base, total_elements, full8);
                        const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + inbox_block_base;
                        auto *dst = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(binding.endpoints[next_peer].inbox) + send_off);
                        storeRelaxedSysU128(dst + threadIdx.x, v);
                        unpackHalf8U4ToFloat8(output, elem_base, total_elements, full8, v);
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        storeReleaseSysU64(binding.endpoints[next_peer].flags + flag_index, epoch);
                        if (iter == 0u || is_last)
                            aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, epoch, binding.abort);
                        else if (iter >= 2u)
                            aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, prev_ep, binding.abort);
                    }
                    if (__syncthreads_or(aborted))
                        return;
                }
                else
                {
                    if (threadIdx.x == 0u)
                        aborted = pollAcquireFlagEpoch(own.flags + prev_flag_idx, epoch, binding.abort);
                    if (__syncthreads_or(aborted))
                        return;
                    if (active)
                    {
                        const std::size_t recv_off = slot_base + std::size_t(prev_peer) * ll_stride + inbox_block_base;
                        auto *src = reinterpret_cast<uint4 *>(
                            reinterpret_cast<std::uint64_t *>(own.inbox) + recv_off);
                        const uint4 v = loadRelaxedSysU128(src + threadIdx.x);
                        storeRelaxedGpuU128(src + threadIdx.x, zero4);
                        if (s < P - 1)
                        {
                            const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + inbox_block_base;
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(binding.endpoints[next_peer].inbox) + send_off);
                            storeRelaxedSysU128(dst + threadIdx.x, v);
                        }
                        unpackHalf8U4ToFloat8(output, elem_base, total_elements, full8, v);
                    }
                    __syncthreads();
                    if (s < P - 1)
                    {
                        if (threadIdx.x == 0u)
                        {
                            storeReleaseSysU64(binding.endpoints[next_peer].flags + flag_index, epoch);
                            if (iter == 0u || is_last)
                            {
                                aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, epoch, binding.abort);
                                if (!aborted)
                                    storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                            }
                            else
                            {
                                storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                                if (iter >= 2u)
                                    aborted = pollAcquireFlagEpoch(own.flags + next_ack_idx, prev_ep, binding.abort);
                            }
                        }
                        if (__syncthreads_or(aborted))
                            return;
                    }
                    else
                    {
                        if (threadIdx.x == 0u)
                            storeReleaseSysU64(binding.endpoints[prev_peer].flags + flag_index + 1u, epoch);
                    }
                }
            }
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
        }

        /**
         * @brief Fused FP32->FP16->FP32 rooted broadcast via LL64 (<32 KB FP16) or streaming Bulk256 (arbitrary count).
         */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushBroadcastFP32ViaFP16Kernel(PeerPushBinding binding, const float *input,
            float *output, int root, std::size_t total_elements)
        {
            const auto layout = binding.layout;
            const std::size_t live_pairs = (total_elements + 1u) / 2u;
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const bool use_bulk256 = (total_elements >= kBulk128MinFP16Elements) || (live_pairs > ll_stride);

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;

            bool aborted = false;
            if (use_bulk256)
            {
                constexpr std::size_t kBulk256PairsPerChunk = 2u * kLLPacketsPerBlock;
                const std::size_t total_chunks =
                    (live_pairs + kBulk256PairsPerChunk - 1u) / kBulk256PairsPerChunk;
                if (std::size_t(blockIdx.x) >= total_chunks)
                    return;

                const std::size_t inbox_block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
                std::uint64_t epoch = __ldcv(own.flags + flag_index);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                const bool multi_chunk = (std::size_t(blockIdx.x) + std::size_t(gridDim.x)) < total_chunks;
                std::uint64_t prev_ep = epoch;
                std::size_t iter = 0u;
                for (std::size_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x, ++iter)
                {
                    prev_ep = epoch;
                    epoch = nextEpoch(epoch);
                    const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;
                    const std::size_t peer_off = slot_base + std::size_t(root) * ll_stride + inbox_block_base;
                    const std::size_t pair_base = chunk * kBulk256PairsPerChunk + std::size_t(threadIdx.x) * 4u;
                    const std::size_t elem_base = pair_base * 2u;
                    const bool active = (pair_base < live_pairs);
                    const bool full8 = active && (elem_base + 8u <= total_elements);

                    if (binding.rank == root)
                    {
                        if (active)
                        {
                            const uint4 own_u4 = packFloat8ToHalf8U4(input, elem_base, total_elements, full8);
                            for (int peer = 0; peer < layout.participants; ++peer)
                            {
                                if (peer != root)
                                {
                                    auto *dst = reinterpret_cast<uint4 *>(
                                        reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + peer_off);
                                    storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                                }
                            }
                            unpackHalf8U4ToFloat8(output, elem_base, total_elements, full8, own_u4);
                        }
                        __syncthreads();
                        for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                        {
                            if (peer != root)
                                storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                        }
                        if (!multi_chunk)
                        {
                            aborted = drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch);
                        }
                        else if (iter == 0u)
                        {
                            aborted = drainAllPeerBroadcastAcks(binding, own, blockIdx.x, epoch);
                        }
                        else if (iter >= 2u)
                        {
                            aborted = drainAllPeerBroadcastAcks(binding, own, blockIdx.x, prev_ep);
                        }
                        if (__syncthreads_or(aborted))
                            return;
                    }
                    else
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto root_idx = (std::size_t(root) * layout.blocks + blockIdx.x) * layout.flag_stride;
                            if (pollAcquireFlagEpoch(own.flags + root_idx, epoch, binding.abort))
                                aborted = true;
                        }
                        if (__syncthreads_or(aborted))
                            return;
                        if (active)
                        {
                            auto *src = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(own.inbox) + peer_off);
                            const uint4 rv = loadRelaxedSysU128(src + threadIdx.x);
                            storeRelaxedGpuU128(src + threadIdx.x, zero4);
                            unpackHalf8U4ToFloat8(output, elem_base, total_elements, full8, rv);
                        }
                        __syncthreads();
                        if (threadIdx.x == 0u)
                            storeReleaseSysU64(binding.endpoints[root].flags + flag_index + 1u, epoch);
                        if (!multi_chunk)
                        {
                            if (drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch))
                                aborted = true;
                            if (__syncthreads_or(aborted))
                                return;
                        }
                    }
                }
                if (threadIdx.x == 0u)
                {
                    if (binding.rank == root)
                        __stwt(own.flags + flag_index + 1u, epoch);
                    __stwt(own.flags + flag_index, epoch);
                }
                return;
            }

            // Overlapped LL64 path (< 16K elements = < 32 KB FP16 -> single wave, 2 FP16/packet).
            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= live_pairs)
                return;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;

            if (binding.rank == root)
            {
                const std::size_t send_off = slot_base + std::size_t(root) * ll_stride;
                #pragma unroll
                for (std::size_t pass = 0u; pass < 2u; ++pass)
                {
                    const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                    if (idx < live_pairs)
                    {
                        const std::size_t e = idx * 2u;
                        const bool has1 = (e + 1u < total_elements);
                        const __half2 h2 = __floats2half2_rn(input[e], has1 ? input[e + 1u] : 0.0f);
                        const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
                        const std::uint64_t pkt = (static_cast<std::uint64_t>(epoch32) << 32) |
                            static_cast<std::uint64_t>(bits);
                        for (int peer = 0; peer < layout.participants; ++peer)
                        {
                            if (peer != root)
                                storeRelaxedSysU64(
                                    reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off + idx,
                                    pkt);
                        }
                        const float2 out_f = __half22float2(h2);
                        output[e] = out_f.x;
                        if (has1)
                            output[e + 1u] = out_f.y;
                    }
                }
                aborted = drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch);
                if (__syncthreads_or(aborted))
                    return;
                if (threadIdx.x == 0u)
                {
                    __stwt(own.flags + flag_index + 1u, epoch);
                    __stwt(own.flags + flag_index, epoch);
                }
                return;
            }

            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) +
                slot_base + std::size_t(root) * ll_stride;
            #pragma unroll
            for (std::size_t pass = 0u; pass < 2u; ++pass)
            {
                const std::size_t idx = block_base + pass * PeerPushLayout::threads + threadIdx.x;
                if (idx < live_pairs)
                {
                    std::uint32_t pbits = 0u;
                    if (pollLLPacket(own_inbox + idx, epoch32, binding.abort, pbits))
                    {
                        aborted = true;
                        break;
                    }
                    const float2 out_f = __half22float2(*reinterpret_cast<const __half2 *>(&pbits));
                    const std::size_t e = idx * 2u;
                    output[e] = out_f.x;
                    if (e + 1u < total_elements)
                        output[e + 1u] = out_f.y;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                storeReleaseSysU64(binding.endpoints[root].flags + flag_index + 1u, epoch);
            if (drainPriorPendingBroadcast(binding, own, flag_index, blockIdx.x, epoch))
                aborted = true;
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
        }

        /**
         * @brief Bit-exact packed multi-field 32-bit rooted broadcast in one LL64 CTA.
         *
         * Collapses 1..8 small non-contiguous INT32/FP32 buffers (total <= 512 words)
         * into a single Block-0 LL64 epoch across all P2P clique participants.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushBroadcastPackedKernel(PeerPushBinding binding,
            PeerPushPackedBroadcastPacket packet, int root)
        {
            const auto layout = binding.layout;
            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks) * layout.flag_stride;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;

            bool aborted = false;
            if (binding.rank == root)
            {
                const std::size_t send_off = slot_base + std::size_t(root) * ll_stride;
                for (std::uint32_t f = 0u; f < packet.field_count; ++f)
                {
                    const auto &field = packet.fields[f];
                    const auto *src_u32 = static_cast<const std::uint32_t *>(field.send_ptr);
                    auto *dst_u32 = static_cast<std::uint32_t *>(field.recv_ptr);
                    for (std::uint32_t w = threadIdx.x; w < field.words; w += blockDim.x)
                    {
                        const std::uint32_t bits = src_u32[w];
                        const std::uint64_t pkt = (static_cast<std::uint64_t>(epoch32) << 32) |
                            static_cast<std::uint64_t>(bits);
                        const std::size_t idx = std::size_t(field.offset_words) + w;
                        for (int peer = 0; peer < layout.participants; ++peer)
                        {
                            if (peer != root)
                                storeRelaxedSysU64(
                                    reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off + idx,
                                    pkt);
                        }
                        if (dst_u32 != src_u32)
                            dst_u32[w] = bits;
                    }
                }
                aborted = drainPriorPendingBroadcast(binding, own, flag_index, 0u, epoch);
                if (__syncthreads_or(aborted))
                    return;
                if (threadIdx.x == 0u)
                {
                    __stwt(own.flags + flag_index + 1u, epoch);
                    __stwt(own.flags + flag_index, epoch);
                }
                return;
            }

            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) +
                slot_base + std::size_t(root) * ll_stride;
            for (std::uint32_t f = 0u; f < packet.field_count && !aborted; ++f)
            {
                const auto &field = packet.fields[f];
                auto *dst_u32 = static_cast<std::uint32_t *>(field.recv_ptr);
                for (std::uint32_t w = threadIdx.x; w < field.words; w += blockDim.x)
                {
                    std::uint32_t pbits = 0u;
                    if (pollLLPacket(own_inbox + std::size_t(field.offset_words) + w,
                                     epoch32, binding.abort, pbits))
                    {
                        aborted = true;
                        break;
                    }
                    dst_u32[w] = pbits;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                storeReleaseSysU64(binding.endpoints[root].flags + flag_index + 1u, epoch);
            if (drainPriorPendingBroadcast(binding, own, flag_index, 0u, epoch))
                aborted = true;
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
        }

        /** @brief Exact FP16 allreduce sum in ascending rank order via overlapped LL64 (small) or Bulk128+flag (large). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushFP16Kernel(PeerPushBinding binding, const __half *input, __half *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
                asm volatile("trap;");

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t live_pairs = (live_elements + 1u) / 2u;
            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= live_pairs)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;

            bool aborted = false;
            if (live_elements >= kBulk128MinFP16Elements)
            {
                // Bulk128 path: 128 threads x 16B (8 FP16 = 4 half2) = 2,048B packed into first half
                // of this block's 4,096B inbox slice, plus local post-read zeroing for LL64 safety.
                const std::size_t pair_base = block_base + std::size_t(threadIdx.x) * 4u;
                const std::size_t elem_base = pair_base * 2u;
                const bool active = (threadIdx.x < 128u) && (pair_base < live_pairs);
                const bool full8 = active && (elem_base + 8u <= live_elements);
                uint4 own_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (active)
                {
                    if (full8 && ((reinterpret_cast<std::uintptr_t>(input + elem_base) & 15u) == 0u))
                    {
                        own_u4 = *reinterpret_cast<const uint4 *>(input + elem_base);
                    }
                    else
                    {
                        auto pack_pair = [&](std::size_t e) -> std::uint32_t {
                            const __half h0 = (e < live_elements) ? input[e] : __float2half(0.0f);
                            const __half h1 = (e + 1u < live_elements) ? input[e + 1u] : __float2half(0.0f);
                            const __half2 h2 = __halves2half2(h0, h1);
                            return *reinterpret_cast<const std::uint32_t *>(&h2);
                        };
                        own_u4.x = pack_pair(elem_base + 0u);
                        own_u4.y = pack_pair(elem_base + 2u);
                        own_u4.z = pack_pair(elem_base + 4u);
                        own_u4.w = pack_pair(elem_base + 6u);
                    }
                    const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + block_base;
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        if (peer != binding.rank)
                        {
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                            storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                        }
                    }
                }
                __syncthreads();
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                        storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                }
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                    {
                        const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (__syncthreads_or(aborted))
                    return;

                if (active)
                {
                    __half2 s0 = *reinterpret_cast<const __half2 *>(&own_u4.x);
                    __half2 s1 = *reinterpret_cast<const __half2 *>(&own_u4.y);
                    __half2 s2 = *reinterpret_cast<const __half2 *>(&own_u4.z);
                    __half2 s3 = *reinterpret_cast<const __half2 *>(&own_u4.w);
                    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        uint4 rv = own_u4;
                        if (peer != binding.rank)
                        {
                            auto *src = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(own.inbox) +
                                slot_base + std::size_t(peer) * ll_stride + block_base);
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
                    if (full8 && ((reinterpret_cast<std::uintptr_t>(output + elem_base) & 15u) == 0u))
                    {
                        *reinterpret_cast<uint4 *>(output + elem_base) = make_uint4(
                            *reinterpret_cast<const std::uint32_t *>(&s0),
                            *reinterpret_cast<const std::uint32_t *>(&s1),
                            *reinterpret_cast<const std::uint32_t *>(&s2),
                            *reinterpret_cast<const std::uint32_t *>(&s3));
                    }
                    else
                    {
                        auto store_pair = [&](std::size_t e, __half2 h2) {
                            if (e < live_elements) output[e] = __low2half(h2);
                            if (e + 1u < live_elements) output[e + 1u] = __high2half(h2);
                        };
                        store_pair(elem_base + 0u, s0);
                        store_pair(elem_base + 2u, s1);
                        store_pair(elem_base + 4u, s2);
                        store_pair(elem_base + 6u, s3);
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                    __stwt(own.flags + flag_index, epoch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    const std::size_t live_blocks = (live_pairs + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
                    if (payload_bytes)
                        atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                    if (metadata_bytes)
                        atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_blocks * sizeof(std::uint64_t) * (layout.participants - 1)));
                }
                return;
            }

            // Overlapped LL64 path: emit BOTH passes before polling.
            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) + slot_base;
            const std::size_t idx0 = block_base + threadIdx.x;
            const std::size_t idx1 = idx0 + PeerPushLayout::threads;
            const bool valid0 = idx0 < live_pairs;
            const bool valid1 = idx1 < live_pairs;
            const std::size_t e0 = 2u * idx0;
            const std::size_t e1 = 2u * idx1;
            const bool has1_0 = valid0 && (e0 + 1u < live_elements);
            const bool has1_1 = valid1 && (e1 + 1u < live_elements);
            const __half2 own_h2_0 = valid0
                ? __halves2half2(input[e0], has1_0 ? input[e0 + 1u] : __float2half(0.0f))
                : __floats2half2_rn(0.0f, 0.0f);
            const __half2 own_h2_1 = valid1
                ? __halves2half2(input[e1], has1_1 ? input[e1 + 1u] : __float2half(0.0f))
                : __floats2half2_rn(0.0f, 0.0f);
            const std::uint64_t pkt0 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(*reinterpret_cast<const std::uint32_t *>(&own_h2_0));
            const std::uint64_t pkt1 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(*reinterpret_cast<const std::uint32_t *>(&own_h2_1));
            const std::size_t send_base = slot_base + std::size_t(binding.rank) * ll_stride;
            for (int peer = 0; peer < layout.participants; ++peer)
            {
                if (peer != binding.rank)
                {
                    auto *peer_dst = reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_base;
                    if (valid0)
                        storeRelaxedSysU64(peer_dst + idx0, pkt0);
                    if (valid1)
                        storeRelaxedSysU64(peer_dst + idx1, pkt1);
                }
            }

            if (valid0)
            {
                __half2 sum = own_h2_0;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    __half2 val = own_h2_0;
                    if (peer != binding.rank)
                    {
                        std::uint32_t pbits = 0u;
                        if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx0, epoch32, binding.abort, pbits))
                        {
                            aborted = true;
                            break;
                        }
                        val = *reinterpret_cast<const __half2 *>(&pbits);
                    }
                    sum = (peer == 0) ? val : __hadd2(sum, val);
                }
                if (!aborted)
                {
                    output[e0] = __low2half(sum);
                    if (has1_0)
                        output[e0 + 1u] = __high2half(sum);
                }
            }
            if (!aborted && valid1)
            {
                __half2 sum = own_h2_1;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    __half2 val = own_h2_1;
                    if (peer != binding.rank)
                    {
                        std::uint32_t pbits = 0u;
                        if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx1, epoch32, binding.abort, pbits))
                        {
                            aborted = true;
                            break;
                        }
                        val = *reinterpret_cast<const __half2 *>(&pbits);
                    }
                    sum = (peer == 0) ? val : __hadd2(sum, val);
                }
                if (!aborted)
                {
                    output[e1] = __low2half(sum);
                    if (has1_1)
                        output[e1 + 1u] = __high2half(sum);
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_pairs * sizeof(std::uint32_t) * (layout.participants - 1)));
            }
        }

        /** @brief Fused FP32->FP16->rank-ordered-sum->FP32 allreduce via overlapped LL64 (small) or streaming Bulk128+flag (large). */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushFP32ViaFP16Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
                asm volatile("trap;");

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t live_pairs = (live_elements + 1u) / 2u;
            const std::size_t total_chunks = (live_pairs + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
            if (std::size_t(blockIdx.x) >= total_chunks)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;

            bool aborted = false;
            if (live_elements >= kBulk128MinFP16Elements)
            {
                // Bulk256: all 256 threads stream 16B each = 4,096 B/chunk = 1,024 FP16 pairs (100% of each block's 4KB inbox slice).
                constexpr std::size_t kBulk256PairsPerChunk = 2u * kLLPacketsPerBlock;
                const std::size_t total_bulk_chunks =
                    (live_pairs + kBulk256PairsPerChunk - 1u) / kBulk256PairsPerChunk;
                if (std::size_t(blockIdx.x) >= total_bulk_chunks)
                    return;

                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (std::size_t chunk = blockIdx.x; chunk < total_bulk_chunks; chunk += gridDim.x)
                {
                    epoch = nextEpoch(epoch);
                    const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;
                    const std::size_t pair_base = chunk * kBulk256PairsPerChunk + std::size_t(threadIdx.x) * 4u;
                    const std::size_t elem_base = pair_base * 2u;
                    const bool active = (pair_base < live_pairs);
                    const bool full8 = active && (elem_base + 8u <= live_elements);
                    uint4 own_u4 = make_uint4(0u, 0u, 0u, 0u);
                    if (active)
                    {
                        if (full8 && ((reinterpret_cast<std::uintptr_t>(input + elem_base) & 15u) == 0u))
                        {
                            const float4 a = *reinterpret_cast<const float4 *>(input + elem_base);
                            const float4 b = *reinterpret_cast<const float4 *>(input + elem_base + 4u);
                            const __half2 h0 = __floats2half2_rn(a.x, a.y);
                            const __half2 h1 = __floats2half2_rn(a.z, a.w);
                            const __half2 h2 = __floats2half2_rn(b.x, b.y);
                            const __half2 h3 = __floats2half2_rn(b.z, b.w);
                            own_u4 = make_uint4(
                                *reinterpret_cast<const std::uint32_t *>(&h0),
                                *reinterpret_cast<const std::uint32_t *>(&h1),
                                *reinterpret_cast<const std::uint32_t *>(&h2),
                                *reinterpret_cast<const std::uint32_t *>(&h3));
                        }
                        else
                        {
                            auto pack_pair = [&](std::size_t e) -> std::uint32_t {
                                const float f0 = (e < live_elements) ? input[e] : 0.0f;
                                const float f1 = (e + 1u < live_elements) ? input[e + 1u] : 0.0f;
                                const __half2 h2 = __floats2half2_rn(f0, f1);
                                return *reinterpret_cast<const std::uint32_t *>(&h2);
                            };
                            own_u4.x = pack_pair(elem_base + 0u);
                            own_u4.y = pack_pair(elem_base + 2u);
                            own_u4.z = pack_pair(elem_base + 4u);
                            own_u4.w = pack_pair(elem_base + 6u);
                        }
                        const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + inbox_block_base;
                        for (int peer = 0; peer < layout.participants; ++peer)
                        {
                            if (peer != binding.rank)
                            {
                                auto *dst = reinterpret_cast<uint4 *>(
                                    reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                                storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                            }
                        }
                    }
                    __syncthreads();
                    for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                    {
                        if (peer != binding.rank)
                            storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                    }
                    for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                    {
                        if (peer != binding.rank)
                        {
                            const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                            if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                            {
                                aborted = true;
                                break;
                            }
                        }
                    }
                    if (__syncthreads_or(aborted))
                        return;

                    if (active)
                    {
                        __half2 s0 = *reinterpret_cast<const __half2 *>(&own_u4.x);
                        __half2 s1 = *reinterpret_cast<const __half2 *>(&own_u4.y);
                        __half2 s2 = *reinterpret_cast<const __half2 *>(&own_u4.z);
                        __half2 s3 = *reinterpret_cast<const __half2 *>(&own_u4.w);
                        for (int peer = 0; peer < layout.participants; ++peer)
                        {
                            uint4 rv = own_u4;
                            if (peer != binding.rank)
                            {
                                auto *src = reinterpret_cast<uint4 *>(
                                    reinterpret_cast<std::uint64_t *>(own.inbox) +
                                    slot_base + std::size_t(peer) * ll_stride + inbox_block_base);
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
                        if (full8 && ((reinterpret_cast<std::uintptr_t>(output + elem_base) & 15u) == 0u))
                        {
                            *reinterpret_cast<float4 *>(output + elem_base) = make_float4(f0.x, f0.y, f1.x, f1.y);
                            *reinterpret_cast<float4 *>(output + elem_base + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
                        }
                        else
                        {
                            auto store_pair = [&](std::size_t e, float2 v) {
                                if (e < live_elements) output[e] = v.x;
                                if (e + 1u < live_elements) output[e + 1u] = v.y;
                            };
                            store_pair(elem_base + 0u, f0);
                            store_pair(elem_base + 2u, f1);
                            store_pair(elem_base + 4u, f2);
                            store_pair(elem_base + 6u, f3);
                        }
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0u)
                    __stwt(own.flags + flag_index, epoch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    if (payload_bytes)
                        atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                    if (metadata_bytes)
                        atomicAdd(metadata_bytes, static_cast<unsigned long long>(total_bulk_chunks * sizeof(std::uint64_t) * (layout.participants - 1)));
                }
                return;
            }

            // Overlapped LL64 path (< 16K elements -> guaranteed single wave): emit BOTH passes before polling.
            epoch = nextEpoch(epoch);
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;
            const std::size_t block_base = inbox_block_base;
            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) + slot_base;
            const std::size_t idx0 = block_base + threadIdx.x;
            const std::size_t idx1 = idx0 + PeerPushLayout::threads;
            const bool valid0 = idx0 < live_pairs;
            const bool valid1 = idx1 < live_pairs;
            const std::size_t e0 = 2u * idx0;
            const std::size_t e1 = 2u * idx1;
            const bool has1_0 = valid0 && (e0 + 1u < live_elements);
            const bool has1_1 = valid1 && (e1 + 1u < live_elements);
            const __half2 own_h2_0 = valid0
                ? __floats2half2_rn(input[e0], has1_0 ? input[e0 + 1u] : 0.0f)
                : __floats2half2_rn(0.0f, 0.0f);
            const __half2 own_h2_1 = valid1
                ? __floats2half2_rn(input[e1], has1_1 ? input[e1 + 1u] : 0.0f)
                : __floats2half2_rn(0.0f, 0.0f);
            const std::uint64_t pkt0 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(*reinterpret_cast<const std::uint32_t *>(&own_h2_0));
            const std::uint64_t pkt1 = (static_cast<std::uint64_t>(epoch32) << 32) |
                static_cast<std::uint64_t>(*reinterpret_cast<const std::uint32_t *>(&own_h2_1));
            const std::size_t send_base = slot_base + std::size_t(binding.rank) * ll_stride;
            for (int peer = 0; peer < layout.participants; ++peer)
            {
                if (peer != binding.rank)
                {
                    auto *peer_dst = reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_base;
                    if (valid0)
                        storeRelaxedSysU64(peer_dst + idx0, pkt0);
                    if (valid1)
                        storeRelaxedSysU64(peer_dst + idx1, pkt1);
                }
            }

            if (valid0)
            {
                __half2 sum = own_h2_0;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    __half2 val = own_h2_0;
                    if (peer != binding.rank)
                    {
                        std::uint32_t pbits = 0u;
                        if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx0, epoch32, binding.abort, pbits))
                        {
                            aborted = true;
                            break;
                        }
                        val = *reinterpret_cast<const __half2 *>(&pbits);
                    }
                    sum = (peer == 0) ? val : __hadd2(sum, val);
                }
                if (!aborted)
                {
                    const float2 out_f = __half22float2(sum);
                    output[e0] = out_f.x;
                    if (has1_0)
                        output[e0 + 1u] = out_f.y;
                }
            }
            if (!aborted && valid1)
            {
                __half2 sum = own_h2_1;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    __half2 val = own_h2_1;
                    if (peer != binding.rank)
                    {
                        std::uint32_t pbits = 0u;
                        if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx1, epoch32, binding.abort, pbits))
                        {
                            aborted = true;
                            break;
                        }
                        val = *reinterpret_cast<const __half2 *>(&pbits);
                    }
                    sum = (peer == 0) ? val : __hadd2(sum, val);
                }
                if (!aborted)
                {
                    const float2 out_f = __half22float2(sum);
                    output[e1] = out_f.x;
                    if (has1_1)
                        output[e1 + 1u] = out_f.y;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(__half) * (layout.participants - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_pairs * sizeof(std::uint32_t) * (layout.participants - 1)));
            }
        }

        /**
         * @brief Bit-exact FP32 direct-push allgather preserving raw 32-bit patterns and capacity bank stride.
         *
         * Uses overlapped LL64 for small payloads (`< kBulk128MinFP32Elements`, e.g. compact
         * shard-argmax `(value, global_id)` pairs) and Bulk128+flag for larger single-pass banks.
         * Copies pure `uint32_t` words so bit-packed integer indices (`__int_as_float`) and NaNs
         * traverse P2P without any FP32 normalization or FTZ modification.
         */
        __global__ __launch_bounds__(PeerPushLayout::threads, 5)
        void cudaPeerPushAllGatherFP32Kernel(PeerPushBinding binding, const float *input, float *output,
            const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
            unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
        {
            const auto layout = binding.layout;
            const int live = live_rows ? *live_rows : int(rows);
            if (live < 0 || std::size_t(live) > rows)
                asm volatile("trap;");

            const std::size_t live_elements = std::size_t(live) * columns;
            const std::size_t block_base = std::size_t(blockIdx.x) * kLLPacketsPerBlock;
            if (block_base >= live_elements)
                return;

            const auto own = binding.endpoints[binding.rank];
            const auto flag_index = (std::size_t(binding.rank) * layout.blocks + blockIdx.x) * layout.flag_stride;
            const std::uint64_t epoch = nextEpoch(__ldcv(own.flags + flag_index));
            const std::uint32_t epoch32 = static_cast<std::uint32_t>(epoch);
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t slot_base = (epoch & 1u) * std::size_t(layout.participants) * ll_stride;
            const std::size_t rank_stride = rows * columns;

            const auto *in_u32 = reinterpret_cast<const std::uint32_t *>(input);
            auto *out_u32 = reinterpret_cast<std::uint32_t *>(output);

            bool aborted = false;
            const bool use_bulk128 = (live_elements >= kBulk128MinFP32Elements);
            if (use_bulk128)
            {
                const std::size_t base = block_base + std::size_t(threadIdx.x) * 4u;
                const bool active = (threadIdx.x < 128u) && (base < live_elements);
                uint4 own_u4 = make_uint4(0u, 0u, 0u, 0u);
                const bool full4 = active && (base + 4u <= live_elements);
                if (active)
                {
                    if (full4 && ((reinterpret_cast<std::uintptr_t>(in_u32 + base) & 15u) == 0u))
                    {
                        own_u4 = *reinterpret_cast<const uint4 *>(in_u32 + base);
                    }
                    else
                    {
                        own_u4.x = in_u32[base];
                        if (base + 1u < live_elements) own_u4.y = in_u32[base + 1u];
                        if (base + 2u < live_elements) own_u4.z = in_u32[base + 2u];
                        if (base + 3u < live_elements) own_u4.w = in_u32[base + 3u];
                    }
                    const std::size_t send_off = slot_base + std::size_t(binding.rank) * ll_stride + block_base;
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        if (peer != binding.rank)
                        {
                            auto *dst = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                            storeRelaxedSysU128(dst + threadIdx.x, own_u4);
                        }
                    }
                }
                __syncthreads();
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                        storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
                }
                for (int peer = threadIdx.x; peer < layout.participants; peer += blockDim.x)
                {
                    if (peer != binding.rank)
                    {
                        const auto peer_flag_idx = (std::size_t(peer) * layout.blocks + blockIdx.x) * layout.flag_stride;
                        if (pollAcquireFlagEpoch(own.flags + peer_flag_idx, epoch, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (__syncthreads_or(aborted))
                    return;

                if (active)
                {
                    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                    for (int peer = 0; peer < layout.participants; ++peer)
                    {
                        uint4 rv = own_u4;
                        if (peer != binding.rank)
                        {
                            auto *src = reinterpret_cast<uint4 *>(
                                reinterpret_cast<std::uint64_t *>(own.inbox) +
                                slot_base + std::size_t(peer) * ll_stride + block_base);
                            rv = loadRelaxedSysU128(src + threadIdx.x);
                            storeRelaxedGpuU128(src + threadIdx.x, zero4);
                        }
                        std::uint32_t *peer_out = out_u32 + std::size_t(peer) * rank_stride + base;
                        if (full4 && ((reinterpret_cast<std::uintptr_t>(peer_out) & 15u) == 0u))
                        {
                            *reinterpret_cast<uint4 *>(peer_out) = rv;
                        }
                        else
                        {
                            peer_out[0] = rv.x;
                            if (base + 1u < live_elements) peer_out[1] = rv.y;
                            if (base + 2u < live_elements) peer_out[2] = rv.z;
                            if (base + 3u < live_elements) peer_out[3] = rv.w;
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                    __stwt(own.flags + flag_index, epoch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    const std::size_t live_blocks = (live_elements + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
                    if (payload_bytes)
                        atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * (layout.participants - 1)));
                    if (metadata_bytes)
                        atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_blocks * sizeof(std::uint64_t) * (layout.participants - 1)));
                }
                return;
            }

            const auto *own_inbox = reinterpret_cast<const std::uint64_t *>(own.inbox) + slot_base;
            const std::size_t idx0 = block_base + threadIdx.x;
            const std::size_t idx1 = idx0 + PeerPushLayout::threads;
            const bool valid0 = idx0 < live_elements;
            const bool valid1 = idx1 < live_elements;
            const std::uint32_t own0 = valid0 ? in_u32[idx0] : 0u;
            const std::uint32_t own1 = valid1 ? in_u32[idx1] : 0u;
            const std::uint64_t pkt0 = (static_cast<std::uint64_t>(epoch32) << 32) | static_cast<std::uint64_t>(own0);
            const std::uint64_t pkt1 = (static_cast<std::uint64_t>(epoch32) << 32) | static_cast<std::uint64_t>(own1);
            const std::size_t send_base = slot_base + std::size_t(binding.rank) * ll_stride;
            for (int peer = 0; peer < layout.participants; ++peer)
            {
                if (peer != binding.rank)
                {
                    auto *peer_dst = reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_base;
                    if (valid0)
                        storeRelaxedSysU64(peer_dst + idx0, pkt0);
                    if (valid1)
                        storeRelaxedSysU64(peer_dst + idx1, pkt1);
                }
            }

            if (valid0)
            {
                out_u32[std::size_t(binding.rank) * rank_stride + idx0] = own0;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    if (peer == binding.rank)
                        continue;
                    std::uint32_t pbits = 0u;
                    if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx0, epoch32, binding.abort, pbits))
                    {
                        aborted = true;
                        break;
                    }
                    out_u32[std::size_t(peer) * rank_stride + idx0] = pbits;
                }
            }
            if (!aborted && valid1)
            {
                out_u32[std::size_t(binding.rank) * rank_stride + idx1] = own1;
                for (int peer = 0; peer < layout.participants; ++peer)
                {
                    if (peer == binding.rank)
                        continue;
                    std::uint32_t pbits = 0u;
                    if (pollLLPacket(own_inbox + std::size_t(peer) * ll_stride + idx1, epoch32, binding.abort, pbits))
                    {
                        aborted = true;
                        break;
                    }
                    out_u32[std::size_t(peer) * rank_stride + idx1] = pbits;
                }
            }
            if (__syncthreads_or(aborted))
                return;
            if (threadIdx.x == 0u)
                __stwt(own.flags + flag_index, epoch);
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                if (payload_bytes)
                    atomicAdd(payload_bytes, static_cast<unsigned long long>(live_elements * sizeof(float) * (layout.participants - 1)));
                if (metadata_bytes)
                    atomicAdd(metadata_bytes, static_cast<unsigned long long>(live_elements * sizeof(std::uint32_t) * (layout.participants - 1)));
            }
        }
    } // namespace

    bool cudaPeerPushResidentCapacity(std::size_t &capacity)
    {
        capacity = 0;
        int per_sm_fp32 = 0, per_sm_fp16 = 0, per_sm_fused = 0, per_sm_red = 0,
            per_sm_bcast = 0, per_sm_bcast_chain = 0, per_sm_bcast_fp16 = 0, per_sm_bcast_chain_fp16 = 0,
            per_sm_bcast_packed = 0, per_sm_ag = 0, device = -1;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_fp32, cudaPeerPushFP32Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_fp16, cudaPeerPushFP16Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_fused, cudaPeerPushFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_red, cudaPeerPushReduceFP32Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_bcast, cudaPeerPushBroadcastFP32Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_bcast_chain, cudaPeerPushBroadcastChainFP32Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_bcast_fp16, cudaPeerPushBroadcastFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_bcast_chain_fp16, cudaPeerPushBroadcastChainFP32ViaFP16Kernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_bcast_packed, cudaPeerPushBroadcastPackedKernel, PeerPushLayout::threads, 0) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_ag, cudaPeerPushAllGatherFP32Kernel, PeerPushLayout::threads, 0) != cudaSuccess)
        {
            return false;
        }
        int effective = per_sm_fp32;
        if (per_sm_fp16 < effective) effective = per_sm_fp16;
        if (per_sm_fused < effective) effective = per_sm_fused;
        if (per_sm_red < effective) effective = per_sm_red;
        if (per_sm_bcast < effective) effective = per_sm_bcast;
        if (per_sm_bcast_chain < effective) effective = per_sm_bcast_chain;
        if (per_sm_bcast_fp16 < effective) effective = per_sm_bcast_fp16;
        if (per_sm_bcast_chain_fp16 < effective) effective = per_sm_bcast_chain_fp16;
        if (per_sm_ag < effective) effective = per_sm_ag;
        if (effective <= 0 || per_sm_bcast_packed <= 0)
            return false;
        capacity = std::size_t(effective) * std::size_t(cudaHardwareMetadata().at(device).sm_count);
        return true;
    }

    bool launchCUDAPeerPushFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        const std::size_t max_fp32 = binding.layout.bank_elements / 2u;
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > max_fp32 / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) != 0u)
            return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - elements * sizeof(float) || b > UINTPTR_MAX - elements * sizeof(float) ||
            (a != b && a < b + elements * sizeof(float) && b < a + elements * sizeof(float)))
            return false;
        const std::size_t grid = (elements + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
        cudaPeerPushFP32Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushReduceFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        const std::size_t max_fp32 = binding.layout.bank_elements / 2u;
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !count || count > max_fp32 ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u)
            return false;
        const std::size_t grid = (count + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
        cudaPeerPushReduceFP32Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, root, count);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushBroadcastFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !count || count > (SIZE_MAX / sizeof(float)) ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(std::uint32_t) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(std::uint32_t) != 0u)
            return false;
        const bool use_bulk128 =
            (count >= kBulk128MinFP32Elements) || (count > (binding.layout.bank_elements / 2u));
        const std::size_t total_chunks = use_bulk128
            ? PeerPushLayout::blocksFor(count)
            : ((count + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock);
        const std::size_t grid = (total_chunks < binding.layout.blocks) ? total_chunks : binding.layout.blocks;
        if (use_bulk128 && binding.layout.participants > 2 && total_chunks > binding.layout.blocks)
        {
            cudaPeerPushBroadcastChainFP32Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
                binding, input, output, root, count);
        }
        else
        {
            cudaPeerPushBroadcastFP32Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
                binding, input, output, root, count);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushBroadcastFP32ViaFP16(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !count || count > (SIZE_MAX / sizeof(float)) ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u)
            return false;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - count * sizeof(float) || b > UINTPTR_MAX - count * sizeof(float) ||
            (a != b && a < b + count * sizeof(float) && b < a + count * sizeof(float)))
            return false;
        const std::size_t live_pairs = (count + 1u) / 2u;
        const std::size_t ll_stride = binding.layout.bank_elements / 2u;
        const bool use_bulk256 = (count >= kBulk128MinFP16Elements) || (live_pairs > ll_stride);
        constexpr std::size_t kBulk256PairsPerChunk = 2u * kLLPacketsPerBlock;
        const std::size_t total_chunks = use_bulk256
            ? ((live_pairs + kBulk256PairsPerChunk - 1u) / kBulk256PairsPerChunk)
            : ((live_pairs + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock);
        const std::size_t grid = (total_chunks < binding.layout.blocks) ? total_chunks : binding.layout.blocks;
        if (use_bulk256 && binding.layout.participants > 2 && total_chunks > binding.layout.blocks)
        {
            cudaPeerPushBroadcastChainFP32ViaFP16Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
                binding, input, output, root, count);
        }
        else
        {
            cudaPeerPushBroadcastFP32ViaFP16Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
                binding, input, output, root, count);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushBroadcastPacked(const PeerPushBinding &binding,
        const PeerPushPackedBroadcastPacket &packet, int root, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            root < 0 || root >= binding.layout.participants ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            packet.field_count == 0u || packet.field_count > PeerPushPackedBroadcastPacket::kMaxFields ||
            packet.total_words == 0u || packet.total_words > PeerPushPackedBroadcastPacket::kMaxTotalWords ||
            packet.total_words > binding.layout.bank_elements / 2u)
            return false;
        std::uint32_t expected_offset = 0u;
        for (std::uint32_t f = 0u; f < packet.field_count; ++f)
        {
            const auto &field = packet.fields[f];
            if (!field.send_ptr || !field.recv_ptr || field.words == 0u ||
                field.offset_words != expected_offset ||
                reinterpret_cast<std::uintptr_t>(field.send_ptr) % alignof(std::uint32_t) != 0u ||
                reinterpret_cast<std::uintptr_t>(field.recv_ptr) % alignof(std::uint32_t) != 0u)
                return false;
            expected_offset += field.words;
        }
        if (expected_offset != packet.total_words)
            return false;
        cudaPeerPushBroadcastPackedKernel<<<dim3(1u), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, packet, root);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushFP16(const PeerPushBinding &binding, const void *input, void *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > binding.layout.bank_elements / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(__half) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(__half) != 0u ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) != 0u)
            return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - elements * sizeof(__half) || b > UINTPTR_MAX - elements * sizeof(__half) ||
            (a != b && a < b + elements * sizeof(__half) && b < a + elements * sizeof(__half)))
            return false;
        cudaPeerPushFP16Kernel<<<dim3(PeerPushLayout::blocksFor(elements)),
            dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, static_cast<const __half *>(input), static_cast<__half *>(output),
            live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > (SIZE_MAX / sizeof(float)) / rows ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) != 0u)
            return false;
        const auto elements = rows * columns;
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - elements * sizeof(float) || b > UINTPTR_MAX - elements * sizeof(float) ||
            (a != b && a < b + elements * sizeof(float) && b < a + elements * sizeof(float)))
            return false;
        // A bulk block carries twice the values of a packet block. With a live count the kernel chooses between the two paths on
        // the device, and the packet path does not loop: the grid must then hold the largest payload of that path as well.
        constexpr std::size_t kBulkBlockValues = 2u * PeerPushLayout::elements_per_block;
        const bool bulk = elements >= kBulk128MinFP16Elements;
        const std::size_t bulk_blocks = (elements + kBulkBlockValues - 1u) / kBulkBlockValues;
        const std::size_t packet_blocks = PeerPushLayout::blocksFor(bulk ? kBulk128MinFP16Elements - 1u : elements);
        const std::size_t needed_blocks = !bulk || (live_rows && packet_blocks > bulk_blocks) ? packet_blocks : bulk_blocks;
        const std::size_t grid = (needed_blocks < binding.layout.blocks) ? needed_blocks : binding.layout.blocks;
        cudaPeerPushFP32ViaFP16Kernel<<<dim3(grid),
            dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDAPeerPushAllGatherFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream)
    {
        const std::size_t max_fp32 = binding.layout.bank_elements / 2u;
        if (!binding.endpoints || !binding.abort || binding.rank < 0 ||
            binding.rank >= binding.layout.participants || binding.layout.participants < 2 ||
            !input || !output || reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
            !rows || rows > std::size_t(INT32_MAX) || !columns ||
            columns > max_fp32 / rows ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks ||
            reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0u ||
            reinterpret_cast<std::uintptr_t>(live_rows) % alignof(std::int32_t) != 0u)
            return false;
        const std::size_t elements = rows * columns;
        const std::size_t in_bytes = elements * sizeof(float);
        if (elements > (SIZE_MAX / sizeof(float)) / std::size_t(binding.layout.participants))
            return false;
        const std::size_t out_bytes = in_bytes * std::size_t(binding.layout.participants);
        const auto a = reinterpret_cast<std::uintptr_t>(input), b = reinterpret_cast<std::uintptr_t>(output);
        if (a > UINTPTR_MAX - in_bytes || b > UINTPTR_MAX - out_bytes ||
            (a < b + out_bytes && b < a + in_bytes))
            return false;
        const std::size_t grid = (elements + kLLPacketsPerBlock - 1u) / kLLPacketsPerBlock;
        cudaPeerPushAllGatherFP32Kernel<<<dim3(grid), dim3(PeerPushLayout::threads), 0, static_cast<cudaStream_t>(stream)>>>(
            binding, input, output, live_rows, rows, columns, payload_bytes, metadata_bytes);
        return cudaGetLastError() == cudaSuccess;
    }
} // namespace llaminar2
