/**
 * @file ROCmDistributedStochasticSamplerKernels.hip
 * @brief Captured ROCm Zero-AllGather distributed stochastic sampling & MTP rejection kernels (Wave-3 H-5).
 *
 * Symmetric ROCm counterpart to `CUDADistributedStochasticSamplerKernels.cu`, executing all
 * three Zero-AllGather Track 14A + 11/14B kernels over the admitted `PeerPushBinding` using
 * the exact Mode-3 (+1/+2/+4) per-block 2-slot uncached inbox protocol:
 *   1. `rocmDistributedTopKTopPDistributionsF32Kernel`: shard-local penalized top-k -> `8k B/rank/row`
 *      PeerPush merge -> exact `SamplingMath` `[rows, top_k]` `(target_token_ids, target_probs)` tables.
 *   2. `rocmDistributedFullSupportSampleF32Kernel`: full-support (`top_k <= 0`) `temperature > 0`,
 *      exact 2-phase shifted-log `min_p`, and exact `top_p` in `<= 8` 16-way adaptive rounds over
 *      commutative `2^-44` fixed-point lattice weights + exact contiguous tie split + canonical CDF draw.
 *   3. `rocmDistributedStochasticMTPRejectF32Kernel`: aligned target/draft (or one-hot) distributed
 *      rejection with compact `24 B/rank/row` FP64 accept check, optional Track 11/14B partition
 *      enclosure early-exit, and Zero-AllGather sharded residual `(p_v - q_v)_+` resampling.
 *
 * Zero host syncs, zero dynamic allocations, exact non-null HIP stream, `0B` spills across
 * both `gfx906` and `gfx1100`.
 */
#include <hip/hip_runtime.h>

#include "collective/DistributedStochasticSamplerGPU.h"
#include "kernels/common/DistributedStochasticSamplerDevice.inl"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    namespace
    {
        using namespace dist_sampling_dev;

        using UInt4Vec = std::uint32_t __attribute__((ext_vector_type(4)));
        constexpr int kCachedPeerLimit = 32;
        constexpr int kBlockThreads = static_cast<int>(PeerPushLayout::threads); // 256
        constexpr std::size_t kBlockElems = PeerPushLayout::elements_per_block;  // 1024 uint32_t = 4096 B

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
        __device__ __forceinline__ T loadUncachedInbox(const T *ptr) noexcept
        {
#if defined(__gfx906__) && defined(__clang__)
            const auto *gptr = reinterpret_cast<const T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            return __builtin_nontemporal_load(gptr);
#else
            return *reinterpret_cast<const volatile T *>(ptr);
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

        __device__ __forceinline__ bool blockJoinAbort(
            bool local_aborted, int participants, int &shared_aborted) noexcept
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

        struct Mode3State
        {
            std::size_t own_line;
            std::uint64_t enter_ep;
            std::uint64_t base_tile_ep;
            std::size_t n_iters;
            std::size_t active_slot;
        };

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

        __device__ __forceinline__ std::size_t mode3SlotOff(
            int P, std::size_t slot, int peer_slot) noexcept
        {
            const std::size_t pm1 = static_cast<std::size_t>(P - 1);
            const std::size_t blk_stride = static_cast<std::size_t>(gridDim.x);
            return (slot * pm1 + static_cast<std::size_t>(peer_slot)) * blk_stride * kBlockElems +
                   static_cast<std::size_t>(blockIdx.x) * kBlockElems;
        }

        __device__ __forceinline__ bool mode3Begin(
            const PeerPushBinding &binding,
            float **cached_inboxes,
            std::uint64_t **cached_flags,
            int &shared_aborted,
            Mode3State &st) noexcept
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);

            if (P <= kCachedPeerLimit && static_cast<int>(threadIdx.x) < P)
            {
                cached_inboxes[threadIdx.x] = binding.endpoints[threadIdx.x].inbox;
                cached_flags[threadIdx.x] = binding.endpoints[threadIdx.x].flags;
            }
            __syncthreads();

            const std::size_t own_line = (static_cast<std::size_t>(r) * layout.blocks + bid) * layout.flag_stride;
            const std::size_t own_blk0_line = (static_cast<std::size_t>(r) * layout.blocks) * layout.flag_stride;
            const std::uint64_t prev_exit_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u);
            const std::uint64_t small_ep =
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line) +
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_blk0_line + 5u);
            const std::uint64_t last_small_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 4u);
            const std::uint64_t enter_ep = prev_exit_ep + 1u;
            const std::uint64_t base_tile_ep = *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 2u);
            if (!enter_ep || enter_ep + 1u == 0u)
                __builtin_trap();
            if (threadIdx.x == 0u)
            {
                st.own_line = own_line;
                st.enter_ep = enter_ep;
                st.base_tile_ep = base_tile_ep;
                st.n_iters = 0u;
                st.active_slot = 0u;
            }
            __syncthreads();

            const bool need_enter_handshake = (prev_exit_ep == 0u) || (small_ep != last_small_ep);
            if (!need_enter_handshake)
                return false;

            if (threadIdx.x == 0u)
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + own_line + 1u) = enter_ep;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 1u,
                        enter_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                {
                    const std::size_t peer_line =
                        (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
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

        __device__ __forceinline__ bool mode3End(
            const PeerPushBinding &binding,
            std::uint64_t *const *cached_flags,
            int &shared_aborted,
            const Mode3State &st) noexcept
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);
            const std::uint64_t exit_ep = st.enter_ep + 1u;

            __syncthreads();
            if (threadIdx.x == 0u)
            {
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + st.own_line + 2u) = st.base_tile_ep + st.n_iters;
                *reinterpret_cast<volatile std::uint64_t *>(own.flags + st.own_line + 1u) = exit_ep;
            }
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + st.own_line + 1u,
                        exit_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                {
                    const std::size_t peer_line =
                        (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + peer_line + 1u, exit_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            return blockJoinAbort(aborted, P, shared_aborted);
        }

        __device__ __forceinline__ bool rocmPeerPushSmallExchange(
            const PeerPushBinding &binding,
            float *const *cached_inboxes,
            std::uint64_t *const *cached_flags,
            int &shared_aborted,
            Mode3State &st,
            const std::uint32_t *s_send,
            int n_words,
            unsigned long long *payload_bytes) noexcept
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);

            const std::size_t cur_iters = st.n_iters;
            const std::uint64_t tile_ep = st.base_tile_ep + cur_iters + 1u;
            const std::size_t slot = cur_iters & 1u;
            const std::size_t own_line = st.own_line;

            if (cur_iters >= 2u)
            {
                bool aborted = false;
                for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                    if (peer != r)
                    {
                        const std::size_t peer_line =
                            (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                        if (waitPeerEpochSystem(own.flags + peer_line + 2u, tile_ep - 1u, binding.abort))
                        {
                            aborted = true;
                            break;
                        }
                    }
                if (blockJoinAbort(aborted, P, shared_aborted))
                    return true;
            }

            const int n_vec4 = (n_words + 3) >> 2;
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < n_vec4)
            {
                const int w = static_cast<int>(threadIdx.x) << 2;
                const UInt4Vec v{
                    s_send[w],
                    (w + 1 < n_words) ? s_send[w + 1] : 0u,
                    (w + 2 < n_words) ? s_send[w + 2] : 0u,
                    (w + 3 < n_words) ? s_send[w + 3] : 0u};
                for (int s = 1; s < P; ++s)
                {
                    const int dst = (r + s < P) ? (r + s) : (r + s - P);
                    const int r_slot = (r < dst) ? r : (r - 1);
                    auto *dst_ptr =
                        reinterpret_cast<std::uint32_t *>(peerInboxPtr(binding.endpoints, cached_inboxes, dst)) +
                        mode3SlotOff(P, slot, r_slot);
                    storeGlobal<UInt4Vec>(dst_ptr + w, v);
                }
            }
            __syncthreads();

            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                    __hip_atomic_store(peerFlagsPtr(binding.endpoints, cached_flags, peer) + own_line + 2u,
                        tile_ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
                if (peer != r)
                {
                    const std::size_t peer_line =
                        (static_cast<std::size_t>(peer) * layout.blocks + bid) * layout.flag_stride;
                    if (waitPeerEpochSystem(own.flags + peer_line + 2u, tile_ep, binding.abort))
                    {
                        aborted = true;
                        break;
                    }
                }
            if (blockJoinAbort(aborted, P, shared_aborted))
                return true;

            if (threadIdx.x == 0u)
            {
                st.active_slot = slot;
                st.n_iters = cur_iters + 1u;
                if (payload_bytes)
                {
                    atomicAdd(payload_bytes,
                              static_cast<unsigned long long>(static_cast<std::size_t>(P - 1) * static_cast<std::size_t>(n_words) * sizeof(std::uint32_t)));
                }
            }
            __syncthreads();
            return false;
        }

        __device__ __forceinline__ std::uint32_t rocmReadPeerWord(
            const PeerPushBinding &binding,
            std::size_t slot,
            int peer,
            int word_idx,
            const std::uint32_t *s_send) noexcept
        {
            const int r = binding.rank;
            if (peer == r)
                return s_send[word_idx];
            const int P = binding.layout.participants;
            const int p_slot = (peer < r) ? peer : (peer - 1);
            const auto *base = reinterpret_cast<const std::uint32_t *>(binding.endpoints[r].inbox) +
                               mode3SlotOff(P, slot, p_slot);
            return loadUncachedInbox(base + word_idx);
        }

        __device__ __forceinline__ void packDouble(std::uint32_t *dst, double v) noexcept
        {
            const std::uint64_t bits = static_cast<std::uint64_t>(__double_as_longlong(v));
            dst[0] = static_cast<std::uint32_t>(bits & 0xFFFFFFFFULL);
            dst[1] = static_cast<std::uint32_t>(bits >> 32);
        }

        __device__ __forceinline__ double unpackDouble(std::uint32_t lo, std::uint32_t hi) noexcept
        {
            const std::uint64_t bits = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
            return __longlong_as_double(static_cast<long long>(bits));
        }

        __device__ __forceinline__ void packU64(std::uint32_t *dst, std::uint64_t v) noexcept
        {
            dst[0] = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
            dst[1] = static_cast<std::uint32_t>(v >> 32);
        }

        __device__ __forceinline__ std::uint64_t unpackU64(std::uint32_t lo, std::uint32_t hi) noexcept
        {
            return static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        }

        // =====================================================================
        // Kernel 1: Zero-AllGather Distributed Top-k / Top-p / Min-p Distributions
        // =====================================================================
        template <bool WithHistory>
        __global__ __launch_bounds__(kBlockThreads)
        void rocmDistributedTopKTopPDistributionsF32Kernel(
            PeerPushBinding binding,
            const float *__restrict__ local_logits,
            int row_count,
            int local_vocab,
            int logits_row_stride,
            int vocab_offset,
            const std::int32_t *__restrict__ active_rows,
            int top_k,
            float top_p,
            float min_p,
            float temperature,
            sampling_math::PenaltyLogitRead history,
            std::int32_t *__restrict__ out_token_ids,
            float *__restrict__ out_probs,
            int output_row_stride,
            unsigned long long *payload_bytes)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int live = active_rows ? *active_rows : row_count;
            if (live < 0 || live > row_count)
                __builtin_trap();
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const int local_k = (top_k < local_vocab) ? top_k : local_vocab;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            __shared__ float s_sort_v[1024];
            __shared__ int s_sort_i[1024];
            __shared__ std::uint32_t s_send[512];
            __shared__ float s_weights[sampling_math::kMaxTopK];
            __shared__ int s_cand_count;
            __shared__ float s_thresh_v;
            __shared__ int s_thresh_i;

            for (int i = tid; i < 1024; i += kBlockThreads)
            {
                s_sort_v[i] = -FLT_MAX;
                s_sort_i[i] = -1;
            }
            if (tid == 0)
            {
                s_cand_count = 0;
                s_thresh_v = -FLT_MAX;
                s_thresh_i = -1;
            }
            __syncthreads();

            const float *row_ptr = local_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(logits_row_stride);
            const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u);
            float thresh_v = -FLT_MAX;
            int thresh_i = -1;

            auto flushCandidates = [&]()
            {
                const int filled_end = 256 + s_cand_count;
                for (int i = filled_end + tid; i < 1024; i += kBlockThreads)
                {
                    s_sort_v[i] = -FLT_MAX;
                    s_sort_i[i] = -1;
                }
                for (int i = local_k + tid; i < 256; i += kBlockThreads)
                {
                    s_sort_v[i] = -FLT_MAX;
                    s_sort_i[i] = -1;
                }
                __syncthreads();
                blockBitonicSortDesc(s_sort_v, s_sort_i, 1024);
                if (tid == 0)
                {
                    s_cand_count = 0;
                    s_thresh_v = s_sort_v[local_k - 1];
                    s_thresh_i = s_sort_i[local_k - 1];
                }
                __syncthreads();
                thresh_v = s_thresh_v;
                thresh_i = s_thresh_i;
            };

            // Coalesced float4 streaming pass over local shard `[0, local_vocab)` (4x fewer barriers).
            for (int base = 0; base < local_vocab; base += kBlockThreads * 4)
            {
                float vals[4];
                int gids[4];
                bool hits[4] = {false, false, false, false};
                const int col0 = base + tid * 4;
                if (aligned16 && col0 + 4 <= local_vocab)
                {
                    const float4 fv = *reinterpret_cast<const float4 *>(row_ptr + col0);
                    vals[0] = fv.x;
                    vals[1] = fv.y;
                    vals[2] = fv.z;
                    vals[3] = fv.w;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const int gid = vocab_offset + col0 + j;
                        gids[j] = gid;
                        float val = sampling_math::historyLogit<WithHistory>(vals[j], gid, row, history);
                        if (isfinite(val))
                        {
                            if (val == 0.0f)
                                val = 0.0f;
                            vals[j] = val;
                            hits[j] = isBetterCand(val, gid, thresh_v, thresh_i);
                        }
                    }
                }
                else
                {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const int col = col0 + j;
                        if (col < local_vocab)
                        {
                            const int gid = vocab_offset + col;
                            gids[j] = gid;
                            float val = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                            if (isfinite(val))
                            {
                                if (val == 0.0f)
                                    val = 0.0f;
                                vals[j] = val;
                                hits[j] = isBetterCand(val, gid, thresh_v, thresh_i);
                            }
                        }
                    }
                }

                if (!__syncthreads_or(hits[0] || hits[1] || hits[2] || hits[3]))
                    continue;

                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (hits[j] && isBetterCand(vals[j], gids[j], thresh_v, thresh_i))
                    {
                        const int slot = atomicAdd(&s_cand_count, 1);
                        s_sort_v[256 + slot] = vals[j];
                        s_sort_i[256 + slot] = gids[j];
                    }
                    __syncthreads();
                    if (s_cand_count >= 256)
                        flushCandidates();
                }
            }
            if (s_cand_count > 0)
                flushCandidates();

            if (tid < local_k)
            {
                s_send[2 * tid] = __float_as_uint(s_sort_v[tid]);
                s_send[2 * tid + 1] = static_cast<std::uint32_t>(s_sort_i[tid]);
            }

            __shared__ Mode3State m3;
            if (mode3Begin(binding, cached_inboxes, cached_flags, shared_aborted, m3))
                return;
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 2 * local_k, payload_bytes))
                return;

            const int P = binding.layout.participants;
            const int r = binding.rank;
            int batch_off = 256;
            for (int peer = 0; peer < P; ++peer)
            {
                if (peer == r)
                    continue;
                if (batch_off + local_k > 1024)
                {
                    for (int i = batch_off + tid; i < 1024; i += kBlockThreads)
                    {
                        s_sort_v[i] = -FLT_MAX;
                        s_sort_i[i] = -1;
                    }
                    for (int i = top_k + tid; i < 256; i += kBlockThreads)
                    {
                        s_sort_v[i] = -FLT_MAX;
                        s_sort_i[i] = -1;
                    }
                    __syncthreads();
                    blockBitonicSortDesc(s_sort_v, s_sort_i, 1024);
                    batch_off = 256;
                }
                if (tid < local_k)
                {
                    const std::uint32_t v_bits = rocmReadPeerWord(binding, m3.active_slot, peer, 2 * tid, s_send);
                    const std::uint32_t id_bits = rocmReadPeerWord(binding, m3.active_slot, peer, 2 * tid + 1, s_send);
                    s_sort_v[batch_off + tid] = __uint_as_float(v_bits);
                    s_sort_i[batch_off + tid] = static_cast<int>(id_bits);
                }
                batch_off += local_k;
                __syncthreads();
            }
            if (batch_off > 256)
            {
                for (int i = batch_off + tid; i < 1024; i += kBlockThreads)
                {
                    s_sort_v[i] = -FLT_MAX;
                    s_sort_i[i] = -1;
                }
                for (int i = top_k + tid; i < 256; i += kBlockThreads)
                {
                    s_sort_v[i] = -FLT_MAX;
                    s_sort_i[i] = -1;
                }
                __syncthreads();
                blockBitonicSortDesc(s_sort_v, s_sort_i, 1024);
            }

            if (mode3End(binding, cached_flags, shared_aborted, m3))
                return;

            if (tid == 0)
            {
                int valid_k = 0;
                for (int i = 0; i < top_k; ++i)
                {
                    if (s_sort_i[i] >= 0)
                        ++valid_k;
                    else
                        break;
                }
                if (min_p > 0.0f && valid_k > 1)
                {
                    const double inv_t = 1.0 / static_cast<double>(temperature);
                    const double m = static_cast<double>(s_sort_v[0]) * inv_t;
                    int kept = 1;
                    for (int i = 1; i < valid_k; ++i)
                    {
                        if (passesMinP(static_cast<double>(s_sort_v[i]) * inv_t, m, min_p))
                            kept = i + 1;
                        else
                            break;
                    }
                    valid_k = kept;
                }
                const std::size_t out_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(output_row_stride);
                if (valid_k > 0)
                {
                    sampling_math::build_topk_topp_distribution_from_sorted(
                        s_sort_v, s_sort_i, valid_k, top_p, temperature,
                        out_token_ids + out_off, out_probs + out_off, s_weights);
                }
                for (int i = valid_k; i < top_k; ++i)
                {
                    out_token_ids[out_off + i] = -1;
                    out_probs[out_off + i] = 0.0f;
                }
            }
        }

        // =====================================================================
        // Kernel 2: Zero-AllGather Full-Support (`top_k <= 0`) Distributed Sampling
        // =====================================================================
        template <bool WithHistory>
        __global__ __launch_bounds__(kBlockThreads, 1)
        void rocmDistributedFullSupportSampleF32Kernel(
            PeerPushBinding binding,
            const float *__restrict__ local_logits,
            int row_count,
            int local_vocab,
            int logits_row_stride,
            int vocab_offset,
            const std::int32_t *__restrict__ active_rows,
            float temperature,
            float min_p,
            float top_p,
            sampling_math::PenaltyLogitRead history,
            const float *__restrict__ thresholds,
            std::int32_t *__restrict__ out_tokens,
            std::uint32_t *__restrict__ out_cutoff_keys,
            unsigned long long *payload_bytes)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int live = active_rows ? *active_rows : row_count;
            if (live < 0 || live > row_count)
                __builtin_trap();
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const int P = binding.layout.participants;
            const int r = binding.rank;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            __shared__ std::uint32_t s_send[32];
            __shared__ std::uint64_t s_u64[kBlockThreads];
            __shared__ std::uint32_t s_u32_a[kBlockThreads];
            __shared__ std::uint32_t s_u32_b[kBlockThreads];
            __shared__ std::uint64_t s_bins[16];
            __shared__ std::uint32_t s_pivots[16];
            __shared__ float s_global_max_z;
            __shared__ std::uint32_t s_search_lo;
            __shared__ std::uint32_t s_search_hi;
            __shared__ int s_n_bins;
            __shared__ std::uint64_t s_target_lo;
            __shared__ std::uint64_t s_target_hi;
            __shared__ std::uint64_t s_own_tie_quota;
            __shared__ int s_chosen_shard;
            __shared__ std::uint64_t s_shard_target_lo;
            __shared__ std::uint64_t s_shard_target_hi;
            __shared__ int s_selected_token;
            __shared__ double s_inv_temp;
            __shared__ double s_m;
            __shared__ Mode3State m3;

            if (tid == 0)
                s_inv_temp = 1.0 / static_cast<double>(temperature);
            if (mode3Begin(binding, cached_inboxes, cached_flags, shared_aborted, m3))
                return;

            const float *row_ptr = local_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(logits_row_stride);

            // Phase 1: Local max & ordered key bounds.
            std::uint32_t l_min_k = 0xFFFFFFFFu;
            std::uint32_t l_max_k = 0u;
            int l_any = 0;
            for (int col = tid; col < local_vocab; col += kBlockThreads)
            {
                const int gid = vocab_offset + col;
                float z = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                if (!isfinite(z))
                    continue;
                if (z == 0.0f)
                    z = 0.0f;
                const std::uint32_t k = fp32ToOrderedKey(z);
                if (!l_any)
                {
                    l_min_k = k;
                    l_max_k = k;
                    l_any = 1;
                }
                else
                {
                    if (k < l_min_k) l_min_k = k;
                    if (k > l_max_k) l_max_k = k;
                }
            }
            s_u32_a[tid] = l_any ? l_min_k : 0xFFFFFFFFu;
            s_u32_b[tid] = l_any ? l_max_k : 0u;
            s_u64[tid] = static_cast<std::uint64_t>(l_any);
            __syncthreads();
            for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
            {
                if (tid < s)
                {
                    if (s_u32_a[tid + s] < s_u32_a[tid]) s_u32_a[tid] = s_u32_a[tid + s];
                    if (s_u32_b[tid + s] > s_u32_b[tid]) s_u32_b[tid] = s_u32_b[tid + s];
                    s_u64[tid] |= s_u64[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                s_send[0] = s_u32_a[0];
                s_send[1] = s_u32_b[0];
                s_send[2] = static_cast<std::uint32_t>(s_u64[0] != 0ULL ? 1u : 0u);
                s_send[3] = 0u;
            }
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 4, payload_bytes))
                return;

            if (tid == 0)
            {
                std::uint32_t g_min_k = 0xFFFFFFFFu;
                std::uint32_t g_max_k = 0u;
                bool g_any = false;
                for (int p = 0; p < P; ++p)
                {
                    if (rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send) != 0u)
                    {
                        const std::uint32_t pk_lo = rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send);
                        const std::uint32_t pk_hi = rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send);
                        if (!g_any || pk_lo < g_min_k) g_min_k = pk_lo;
                        if (!g_any || pk_hi > g_max_k) g_max_k = pk_hi;
                        g_any = true;
                    }
                }
                s_global_max_z = g_any ? orderedKeyToFp32(g_max_k) : -FLT_MAX;
                s_search_lo = g_min_k;
                s_search_hi = g_max_k;
                s_selected_token = g_any ? 0 : -1;
            }
            __syncthreads();
            if (s_selected_token < 0)
            {
                (void)mode3End(binding, cached_flags, shared_aborted, m3);
                if (tid == 0)
                    out_tokens[row] = -1;
                return;
            }

            // Phase 2: Exact commutative `2^-44` lattice mass over `min_p`-surviving support.
            if (tid == 0)
                s_m = static_cast<double>(s_global_max_z) * s_inv_temp;
            __syncthreads();
            const bool use_min_p = (min_p > 0.0f);
            std::uint64_t t_mass = 0ULL;
            l_min_k = 0xFFFFFFFFu;
            l_max_k = 0u;
            {
                const double inv_temp = s_inv_temp;
                const double m = s_m;
                for (int col = tid; col < local_vocab; col += kBlockThreads)
                {
                    const int gid = vocab_offset + col;
                    float z = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                    if (!isfinite(z))
                        continue;
                    if (z == 0.0f)
                        z = 0.0f;
                    const double x = static_cast<double>(z) * inv_temp;
                    if (use_min_p && !passesMinP(x, m, min_p))
                        continue;
                    t_mass += quantizeNormalizedExpWeight(exp(x - m));
                    const std::uint32_t k = fp32ToOrderedKey(z);
                    if (k < l_min_k) l_min_k = k;
                    if (k > l_max_k) l_max_k = k;
                }
            }
            s_u64[tid] = t_mass;
            s_u32_a[tid] = l_min_k;
            s_u32_b[tid] = l_max_k;
            __syncthreads();
            for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
            {
                if (tid < s)
                {
                    s_u64[tid] += s_u64[tid + s];
                    if (s_u32_a[tid + s] < s_u32_a[tid]) s_u32_a[tid] = s_u32_a[tid + s];
                    if (s_u32_b[tid + s] > s_u32_b[tid]) s_u32_b[tid] = s_u32_b[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                packU64(s_send, s_u64[0]);
                s_send[2] = s_u32_a[0];
                s_send[3] = s_u32_b[0];
            }
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 4, payload_bytes))
                return;

            const bool use_top_p = (top_p < 1.0f);
            if (tid == 0)
            {
                UInt128 total{0ULL, 0ULL};
                std::uint32_t g_lo = 0xFFFFFFFFu;
                std::uint32_t g_hi = 0u;
                for (int p = 0; p < P; ++p)
                {
                    const std::uint64_t pm = unpackU64(
                        rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                        rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                    total = u128Add64(total, pm);
                    if (pm > 0ULL)
                    {
                        const std::uint32_t plo = rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send);
                        const std::uint32_t phi = rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send);
                        if (plo < g_lo) g_lo = plo;
                        if (phi > g_hi) g_hi = phi;
                    }
                }
                s_search_lo = g_lo;
                s_search_hi = g_hi;
                if (use_top_p)
                {
                    const UInt128 nuc = computeNucleusTarget(total, top_p);
                    s_target_lo = nuc.lo;
                    s_target_hi = nuc.hi;
                }
                else
                {
                    const UInt128 cdf = computeCdfTarget(total, thresholds[row]);
                    UInt128 prefix{0ULL, 0ULL};
                    int chosen = P - 1;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t pm = unpackU64(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        if (pm == 0ULL)
                            continue;
                        const UInt128 next = u128Add64(prefix, pm);
                        if (u128Gt(next, cdf))
                        {
                            chosen = p;
                            break;
                        }
                        prefix = next;
                    }
                    const UInt128 rem = u128Sub(cdf, prefix);
                    s_chosen_shard = chosen;
                    s_shard_target_lo = rem.lo;
                    s_shard_target_hi = rem.hi;
                    s_own_tie_quota = 0ULL;
                }
            }
            __syncthreads();

            // Phase 3: Exact 16-way adaptive narrowing (`<= 8` rounds) + exact contiguous tie split.
            if (use_top_p)
            {
                while (s_search_lo < s_search_hi)
                {
                    if (tid == 0)
                    {
                        const std::uint64_t span =
                            static_cast<std::uint64_t>(s_search_hi) - static_cast<std::uint64_t>(s_search_lo);
                        if (span < 15ULL)
                        {
                            s_n_bins = static_cast<int>(span) + 1;
                            for (int b = 0; b < s_n_bins; ++b)
                                s_pivots[b] = s_search_lo + static_cast<std::uint32_t>(b);
                        }
                        else
                        {
                            s_n_bins = 16;
                            for (int b = 0; b < 16; ++b)
                            {
                                s_pivots[b] = static_cast<std::uint32_t>(
                                    static_cast<std::uint64_t>(s_search_lo) +
                                    (static_cast<std::uint64_t>(b) * (span + 1ULL)) / 16ULL);
                            }
                        }
                    }
                    if (tid < 16)
                        s_bins[tid] = 0ULL;
                    __syncthreads();

                    const std::uint32_t cur_lo = s_search_lo;
                    const std::uint32_t cur_hi = s_search_hi;
                    const int n_bins = s_n_bins;
                    const double inv_temp = s_inv_temp;
                    const double m = s_m;
                    for (int col = tid; col < local_vocab; col += kBlockThreads)
                    {
                        const int gid = vocab_offset + col;
                        float z = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                        if (!isfinite(z))
                            continue;
                        if (z == 0.0f)
                            z = 0.0f;
                        const std::uint32_t k = fp32ToOrderedKey(z);
                        if (k < cur_lo)
                            continue;
                        const double x = static_cast<double>(z) * inv_temp;
                        if (use_min_p && !passesMinP(x, m, min_p))
                            continue;
                        const std::uint64_t qw = quantizeNormalizedExpWeight(exp(x - m));
                        int b = n_bins - 1;
                        if (k <= cur_hi)
                        {
                            int lo_b = 0;
                            int hi_b = n_bins - 1;
                            while (lo_b < hi_b)
                            {
                                const int mid_b = lo_b + ((hi_b - lo_b + 1) >> 1);
                                if (s_pivots[mid_b] <= k)
                                    lo_b = mid_b;
                                else
                                    hi_b = mid_b - 1;
                            }
                            b = lo_b;
                        }
                        atomicAdd(reinterpret_cast<unsigned long long *>(&s_bins[b]),
                                  static_cast<unsigned long long>(qw));
                    }
                    __syncthreads();
                    if (tid < n_bins)
                        packU64(&s_send[2 * tid], s_bins[tid]);

                    if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                            m3, s_send, 2 * n_bins, payload_bytes))
                        return;

                    if (tid == 0)
                    {
                        const UInt128 target{s_target_lo, s_target_hi};
                        UInt128 suffix{0ULL, 0ULL};
                        int passing_bin = 0;
                        for (int b = n_bins - 1; b >= 0; --b)
                        {
                            for (int p = 0; p < P; ++p)
                            {
                                const std::uint64_t bm = unpackU64(
                                    rocmReadPeerWord(binding, m3.active_slot, p, 2 * b, s_send),
                                    rocmReadPeerWord(binding, m3.active_slot, p, 2 * b + 1, s_send));
                                suffix = u128Add64(suffix, bm);
                            }
                            if (u128Ge(suffix, target))
                            {
                                passing_bin = b;
                                break;
                            }
                        }
                        const std::uint32_t next_lo = s_pivots[passing_bin];
                        const std::uint32_t next_hi =
                            (passing_bin + 1 < n_bins) ? (s_pivots[passing_bin + 1] - 1u) : cur_hi;
                        s_search_lo = next_lo;
                        s_search_hi = next_hi;
                    }
                    __syncthreads();
                }

                // Boundary tie split (`canonical_nucleus_tie_split` for contiguous shards).
                const std::uint32_t cutoff_key = s_search_lo;
                std::uint64_t t_strict_mass = 0ULL;
                std::uint32_t t_ties = 0u;
                {
                    const double inv_temp = s_inv_temp;
                    const double m = s_m;
                    for (int col = tid; col < local_vocab; col += kBlockThreads)
                    {
                        const int gid = vocab_offset + col;
                        float z = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                        if (!isfinite(z))
                            continue;
                        if (z == 0.0f)
                            z = 0.0f;
                        const std::uint32_t k = fp32ToOrderedKey(z);
                        if (k < cutoff_key)
                            continue;
                        const double x = static_cast<double>(z) * inv_temp;
                        if (use_min_p && !passesMinP(x, m, min_p))
                            continue;
                        if (k > cutoff_key)
                            t_strict_mass += quantizeNormalizedExpWeight(exp(x - m));
                        else
                            ++t_ties;
                    }
                }
                s_u64[tid] = t_strict_mass;
                s_u32_a[tid] = t_ties;
                __syncthreads();
                for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
                {
                    if (tid < s)
                    {
                        s_u64[tid] += s_u64[tid + s];
                        s_u32_a[tid] += s_u32_a[tid + s];
                    }
                    __syncthreads();
                }
                if (tid == 0)
                {
                    packU64(s_send, s_u64[0]);
                    s_send[2] = s_u32_a[0];
                    s_send[3] = 0u;
                }
                if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                        m3, s_send, 4, payload_bytes))
                    return;

                if (tid == 0)
                {
                    const float cutoff_z = orderedKeyToFp32(cutoff_key);
                    const std::uint64_t tie_w =
                        quantizeNormalizedExpWeight(exp(static_cast<double>(cutoff_z) * s_inv_temp - s_m));
                    UInt128 g_strict{0ULL, 0ULL};
                    std::uint64_t g_ties = 0ULL;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t sm = unpackU64(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        g_strict = u128Add64(g_strict, sm);
                        g_ties += static_cast<std::uint64_t>(rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send));
                    }
                    const UInt128 nuc_target{s_target_lo, s_target_hi};
                    std::uint64_t tie_quota = 0ULL;
                    if (u128Gt(nuc_target, g_strict) && g_ties > 0ULL)
                        tie_quota = computeTieQuota(u128Sub(nuc_target, g_strict), tie_w, g_ties);
                    if (u128IsZero(g_strict) && tie_quota == 0ULL && g_ties > 0ULL)
                        tie_quota = 1ULL;

                    UInt128 total_kept{0ULL, 0ULL};
                    std::uint64_t rem_ties = tie_quota;
                    std::uint64_t own_quota = 0ULL;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t sm = unpackU64(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        const std::uint64_t pt =
                            static_cast<std::uint64_t>(rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send));
                        const std::uint64_t take = (rem_ties < pt) ? rem_ties : pt;
                        rem_ties -= take;
                        if (p == r)
                            own_quota = take;
                        const UInt128 shard_m = u128Add(u128From64(sm), u128Mul64x64(take, tie_w));
                        total_kept = u128Add(total_kept, shard_m);
                    }
                    s_own_tie_quota = own_quota;

                    const UInt128 cdf = computeCdfTarget(total_kept, thresholds[row]);
                    UInt128 prefix{0ULL, 0ULL};
                    rem_ties = tie_quota;
                    int chosen = P - 1;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t sm = unpackU64(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        const std::uint64_t pt =
                            static_cast<std::uint64_t>(rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send));
                        const std::uint64_t take = (rem_ties < pt) ? rem_ties : pt;
                        rem_ties -= take;
                        const UInt128 shard_m = u128Add(u128From64(sm), u128Mul64x64(take, tie_w));
                        if (u128IsZero(shard_m))
                            continue;
                        const UInt128 next = u128Add(prefix, shard_m);
                        if (u128Gt(next, cdf))
                        {
                            chosen = p;
                            break;
                        }
                        prefix = next;
                    }
                    const UInt128 rem = u128Sub(cdf, prefix);
                    s_chosen_shard = chosen;
                    s_shard_target_lo = rem.lo;
                    s_shard_target_hi = rem.hi;
                }
                __syncthreads();
            }

            // Phase 4: Canonical ID-order CDF draw inside `chosen_shard`, then 4B publish.
            const std::uint32_t cutoff_key = s_search_lo;
            if (tid == 0)
                s_selected_token = -1;
            __syncthreads();

            if (r == s_chosen_shard)
            {
                const double inv_temp = s_inv_temp;
                const double m = s_m;
                UInt128 accum{0ULL, 0ULL};
                const UInt128 shard_target{s_shard_target_lo, s_shard_target_hi};
                std::uint64_t ties_seen = 0ULL;
                const std::uint64_t own_quota = s_own_tie_quota;
                int last_valid = -1;

                for (int base = 0; base < local_vocab && s_selected_token < 0; base += kBlockThreads)
                {
                    const int col = base + tid;
                    std::uint64_t qw = 0ULL;
                    std::uint32_t is_tie = 0u;
                    if (col < local_vocab)
                    {
                        const int gid = vocab_offset + col;
                        float z = sampling_math::historyLogit<WithHistory>(row_ptr[col], gid, row, history);
                        if (isfinite(z))
                        {
                            if (z == 0.0f)
                                z = 0.0f;
                            const double x = static_cast<double>(z) * inv_temp;
                            if (!use_min_p || passesMinP(x, m, min_p))
                            {
                                const std::uint32_t k = fp32ToOrderedKey(z);
                                if (!use_top_p || k > cutoff_key)
                                {
                                    qw = quantizeNormalizedExpWeight(exp(x - m));
                                }
                                else if (k == cutoff_key)
                                {
                                    is_tie = 1u;
                                    qw = quantizeNormalizedExpWeight(exp(x - m));
                                }
                            }
                        }
                    }

                    if (use_top_p)
                    {
                        s_u32_a[tid] = is_tie;
                        __syncthreads();
                        for (int offset = 1; offset < kBlockThreads; offset <<= 1)
                        {
                            const std::uint32_t add = (tid >= offset) ? s_u32_a[tid - offset] : 0u;
                            __syncthreads();
                            s_u32_a[tid] += add;
                            __syncthreads();
                        }
                        if (is_tie && (ties_seen + static_cast<std::uint64_t>(s_u32_a[tid] - 1u) >= own_quota))
                            qw = 0ULL;
                        ties_seen += static_cast<std::uint64_t>(s_u32_a[kBlockThreads - 1]);
                    }

                    s_u64[tid] = qw;
                    __syncthreads();
                    for (int offset = 1; offset < kBlockThreads; offset <<= 1)
                    {
                        const std::uint64_t add = (tid >= offset) ? s_u64[tid - offset] : 0ULL;
                        __syncthreads();
                        s_u64[tid] += add;
                        __syncthreads();
                    }
                    const std::uint64_t tile_sum = s_u64[kBlockThreads - 1];
                    const UInt128 next_accum = u128Add64(accum, tile_sum);
                    if (tile_sum > 0ULL)
                    {
                        if (u128Gt(next_accum, shard_target))
                        {
                            const std::uint64_t incl = s_u64[tid];
                            const std::uint64_t excl = incl - qw;
                            const UInt128 before_me = u128Add64(accum, excl);
                            const UInt128 after_me = u128Add64(accum, incl);
                            if (qw > 0ULL && !u128Gt(before_me, shard_target) && u128Gt(after_me, shard_target))
                                s_selected_token = vocab_offset + col;
                        }
                        if (tid == 0)
                        {
                            for (int j = kBlockThreads - 1; j >= 0; --j)
                            {
                                const std::uint64_t j_prev = (j > 0) ? s_u64[j - 1] : 0ULL;
                                if (s_u64[j] > j_prev)
                                {
                                    last_valid = vocab_offset + base + j;
                                    break;
                                }
                            }
                        }
                    }
                    accum = next_accum;
                    __syncthreads();
                }
                if (tid == 0 && s_selected_token < 0)
                    s_selected_token = last_valid;
            }
            __syncthreads();

            if (tid == 0)
                s_send[0] = static_cast<std::uint32_t>(s_selected_token);
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 1, payload_bytes))
                return;

            int final_tok = -1;
            if (tid == 0)
                final_tok = static_cast<int>(rocmReadPeerWord(binding, m3.active_slot, s_chosen_shard, 0, s_send));

            if (mode3End(binding, cached_flags, shared_aborted, m3))
                return;

            if (tid == 0)
            {
                out_tokens[row] = final_tok;
                if (out_cutoff_keys)
                    out_cutoff_keys[row] = use_top_p ? cutoff_key : 0u;
            }
        }

        // =====================================================================
        // Kernel 3: Zero-AllGather Distributed Stochastic MTP Rejection
        // =====================================================================
        template <bool WithHistory, bool HasDraftLogits>
        __global__ __launch_bounds__(kBlockThreads, 1)
        void rocmDistributedStochasticMTPRejectF32Kernel(
            PeerPushBinding binding,
            const float *__restrict__ target_logits,
            const float *__restrict__ draft_logits,
            int row_count,
            int local_vocab,
            int target_row_stride,
            int draft_row_stride,
            int vocab_offset,
            const std::int32_t *__restrict__ active_rows,
            float temperature,
            float min_p,
            sampling_math::PenaltyLogitRead history,
            const std::int32_t *__restrict__ draft_tokens,
            const float *__restrict__ accept_thresholds,
            const float *__restrict__ residual_thresholds,
            const DistributedGPUPartitionEnclosureRow *__restrict__ enclosures,
            std::int32_t *__restrict__ out_tokens,
            std::int32_t *__restrict__ out_accepted,
            unsigned long long *payload_bytes)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int live = active_rows ? *active_rows : row_count;
            if (live < 0 || live > row_count)
                __builtin_trap();
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const std::int32_t draft_tok = draft_tokens[row];
            const double accept_u = static_cast<double>(sampling_math::clamp_unit_threshold(accept_thresholds[row]));

            // Phase 0: Optional Track 11/14B partition-bounded early accept certificate.
            if (enclosures)
            {
                const auto enc = enclosures[row];
                if (enc.valid != 0 && enc.z_hi > 0.0 && enc.draft_q > 0.0 && enc.draft_unnorm_p >= 0.0)
                {
                    const double alpha_lo = fmin(1.0, (enc.draft_unnorm_p / enc.z_hi) / enc.draft_q);
                    if (accept_u < alpha_lo)
                    {
                        if (tid == 0)
                        {
                            out_tokens[row] = draft_tok;
                            out_accepted[row] = 1;
                        }
                        return;
                    }
                }
            }

            const int P = binding.layout.participants;
            const int r = binding.rank;

            __shared__ float *cached_inboxes[kCachedPeerLimit];
            __shared__ std::uint64_t *cached_flags[kCachedPeerLimit];
            __shared__ int shared_aborted;
            __shared__ std::uint32_t s_send[16];
            __shared__ double s_d[kBlockThreads];
            __shared__ double s_tp_max;
            __shared__ double s_tp_sum;
            __shared__ double s_dq_max;
            __shared__ double s_dq_sum;
            __shared__ int s_accepted;
            __shared__ int s_chosen_shard;
            __shared__ int s_use_residual;
            __shared__ double s_rem_r;
            __shared__ int s_selected_token;
            __shared__ Mode3State m3;

            if (mode3Begin(binding, cached_inboxes, cached_flags, shared_aborted, m3))
                return;

            const double inv_temp = 1.0 / static_cast<double>(temperature);
            const bool use_min_p = (min_p > 0.0f);
            const float *t_row = target_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(target_row_stride);
            const float *d_row = HasDraftLogits
                                     ? (draft_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(draft_row_stride))
                                     : nullptr;

            auto reduceShardSummary = [&](const float *src_row, double &out_m, double &out_s, float &out_draft_z)
            {
                double l_max = -DBL_MAX;
                for (int col = tid; col < local_vocab; col += kBlockThreads)
                {
                    const int gid = vocab_offset + col;
                    const float z = sampling_math::historyLogit<WithHistory>(src_row[col], gid, row, history);
                    if (!isfinite(z))
                        continue;
                    const double x = static_cast<double>(z) * inv_temp;
                    if (x > l_max)
                        l_max = x;
                }
                s_d[tid] = l_max;
                __syncthreads();
                for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
                {
                    if (tid < s && s_d[tid + s] > s_d[tid])
                        s_d[tid] = s_d[tid + s];
                    __syncthreads();
                }
                const double m_local = s_d[0];
                double l_sum = 0.0;
                for (int col = tid; col < local_vocab; col += kBlockThreads)
                {
                    const int gid = vocab_offset + col;
                    const float z = sampling_math::historyLogit<WithHistory>(src_row[col], gid, row, history);
                    if (!isfinite(z))
                        continue;
                    l_sum += exp(static_cast<double>(z) * inv_temp - m_local);
                }
                s_d[tid] = l_sum;
                __syncthreads();
                for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
                {
                    if (tid < s)
                        s_d[tid] += s_d[tid + s];
                    __syncthreads();
                }
                if (tid == 0)
                {
                    out_m = m_local;
                    out_s = s_d[0];
                    if (draft_tok >= vocab_offset && draft_tok < vocab_offset + local_vocab)
                    {
                        const int lc = draft_tok - vocab_offset;
                        const float z = sampling_math::historyLogit<WithHistory>(src_row[lc], draft_tok, row, history);
                        out_draft_z = isfinite(z) ? z : -FLT_MAX;
                    }
                    else
                    {
                        out_draft_z = -FLT_MAX;
                    }
                }
                __syncthreads();
            };

            double tm_loc = -DBL_MAX, ts_loc = 0.0;
            float tz_draft = -FLT_MAX;
            reduceShardSummary(t_row, tm_loc, ts_loc, tz_draft);

            double dm_loc = -DBL_MAX, ds_loc = 0.0;
            float dz_draft = -FLT_MAX;
            if constexpr (HasDraftLogits)
                reduceShardSummary(d_row, dm_loc, ds_loc, dz_draft);

            if (tid == 0)
            {
                packDouble(&s_send[0], tm_loc);
                packDouble(&s_send[2], ts_loc);
                s_send[4] = __float_as_uint(tz_draft);
                s_send[5] = (draft_tok >= vocab_offset && draft_tok < vocab_offset + local_vocab) ? 1u : 0u;
                if constexpr (HasDraftLogits)
                {
                    packDouble(&s_send[6], dm_loc);
                    packDouble(&s_send[8], ds_loc);
                    s_send[10] = __float_as_uint(dz_draft);
                    s_send[11] = s_send[5];
                }
            }
            const int accept_words = HasDraftLogits ? 12 : 6;
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, accept_words, payload_bytes))
                return;

            if (tid == 0)
            {
                double gm_t = -DBL_MAX, gs_t = 0.0;
                float gd_tz = -FLT_MAX;
                bool found_t = false;
                for (int p = 0; p < P; ++p)
                {
                    const double pm = unpackDouble(
                        rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                        rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                    const double ps = unpackDouble(
                        rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send),
                        rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send));
                    if (ps > 0.0)
                    {
                        if (!(gs_t > 0.0))
                        {
                            gm_t = pm;
                            gs_t = ps;
                        }
                        else
                        {
                            const double nm = (pm > gm_t) ? pm : gm_t;
                            gs_t = gs_t * exp(gm_t - nm) + ps * exp(pm - nm);
                            gm_t = nm;
                        }
                    }
                    if (rocmReadPeerWord(binding, m3.active_slot, p, 5, s_send) != 0u)
                    {
                        gd_tz = __uint_as_float(rocmReadPeerWord(binding, m3.active_slot, p, 4, s_send));
                        found_t = true;
                    }
                }
                s_tp_max = gm_t;
                s_tp_sum = gs_t;

                double gm_d = -DBL_MAX, gs_d = 0.0;
                float gd_dz = -FLT_MAX;
                bool found_d = false;
                if constexpr (HasDraftLogits)
                {
                    for (int p = 0; p < P; ++p)
                    {
                        const double pm = unpackDouble(
                            rocmReadPeerWord(binding, m3.active_slot, p, 6, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 7, s_send));
                        const double ps = unpackDouble(
                            rocmReadPeerWord(binding, m3.active_slot, p, 8, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 9, s_send));
                        if (ps > 0.0)
                        {
                            if (!(gs_d > 0.0))
                            {
                                gm_d = pm;
                                gs_d = ps;
                            }
                            else
                            {
                                const double nm = (pm > gm_d) ? pm : gm_d;
                                gs_d = gs_d * exp(gm_d - nm) + ps * exp(pm - nm);
                                gm_d = nm;
                            }
                        }
                        if (rocmReadPeerWord(binding, m3.active_slot, p, 11, s_send) != 0u)
                        {
                            gd_dz = __uint_as_float(rocmReadPeerWord(binding, m3.active_slot, p, 10, s_send));
                            found_d = true;
                        }
                    }
                }
                s_dq_max = gm_d;
                s_dq_sum = gs_d;

                double p_y = 0.0;
                if (found_t && isfinite(gd_tz) && gd_tz > -FLT_MAX && gs_t > 0.0)
                {
                    const double xt = static_cast<double>(gd_tz) * inv_temp;
                    if (!use_min_p || passesMinP(xt, gm_t, min_p))
                        p_y = exp(xt - gm_t) / gs_t;
                }
                double q_y = 1.0;
                if constexpr (HasDraftLogits)
                {
                    q_y = 0.0;
                    if (found_d && isfinite(gd_dz) && gd_dz > -FLT_MAX && gs_d > 0.0)
                    {
                        const double xd = static_cast<double>(gd_dz) * inv_temp;
                        if (!use_min_p || passesMinP(xd, gm_d, min_p))
                            q_y = exp(xd - gm_d) / gs_d;
                    }
                }
                double alpha = 0.0;
                if (p_y > 0.0)
                    alpha = (q_y > 0.0) ? fmin(1.0, p_y / q_y) : 1.0;
                s_accepted = (!use_min_p && accept_u < alpha) ? 1 : 0;
            }
            __syncthreads();

            if (use_min_p)
            {
                const double gm_t = s_tp_max;
                const double gm_d = s_dq_max;
                double l_ts = 0.0, l_ds = 0.0;
                for (int col = tid; col < local_vocab; col += kBlockThreads)
                {
                    const int gid = vocab_offset + col;
                    const float zt = sampling_math::historyLogit<WithHistory>(t_row[col], gid, row, history);
                    if (isfinite(zt))
                    {
                        const double xt = static_cast<double>(zt) * inv_temp;
                        if (passesMinP(xt, gm_t, min_p))
                            l_ts += exp(xt - gm_t);
                    }
                    if constexpr (HasDraftLogits)
                    {
                        const float zd = sampling_math::historyLogit<WithHistory>(d_row[col], gid, row, history);
                        if (isfinite(zd))
                        {
                            const double xd = static_cast<double>(zd) * inv_temp;
                            if (passesMinP(xd, gm_d, min_p))
                                l_ds += exp(xd - gm_d);
                        }
                    }
                }
                s_d[tid] = l_ts;
                __syncthreads();
                for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
                {
                    if (tid < s) s_d[tid] += s_d[tid + s];
                    __syncthreads();
                }
                const double shard_ts = s_d[0];
                double shard_ds = 0.0;
                if constexpr (HasDraftLogits)
                {
                    s_d[tid] = l_ds;
                    __syncthreads();
                    for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
                    {
                        if (tid < s) s_d[tid] += s_d[tid + s];
                        __syncthreads();
                    }
                    shard_ds = s_d[0];
                }
                if (tid == 0)
                {
                    packDouble(&s_send[0], shard_ts);
                    packDouble(&s_send[2], shard_ds);
                }
                const int mp_words = HasDraftLogits ? 4 : 2;
                if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                        m3, s_send, mp_words, payload_bytes))
                    return;
                if (tid == 0)
                {
                    double gts = 0.0, gds = 0.0;
                    for (int p = 0; p < P; ++p)
                    {
                        gts += unpackDouble(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        if constexpr (HasDraftLogits)
                        {
                            gds += unpackDouble(
                                rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send),
                                rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send));
                        }
                    }
                    s_tp_sum = gts;
                    s_dq_sum = gds;
                    double p_y = 0.0;
                    if (draft_tok >= vocab_offset && draft_tok < vocab_offset + local_vocab && gts > 0.0)
                    {
                        const float zt = sampling_math::historyLogit<WithHistory>(t_row[draft_tok - vocab_offset], draft_tok, row, history);
                        if (isfinite(zt))
                        {
                            const double xt = static_cast<double>(zt) * inv_temp;
                            if (passesMinP(xt, gm_t, min_p))
                                p_y = exp(xt - gm_t) / gts;
                        }
                    }
                    double q_y = HasDraftLogits ? 0.0 : 1.0;
                    if constexpr (HasDraftLogits)
                    {
                        if (draft_tok >= vocab_offset && draft_tok < vocab_offset + local_vocab && gds > 0.0)
                        {
                            const float zd = sampling_math::historyLogit<WithHistory>(d_row[draft_tok - vocab_offset], draft_tok, row, history);
                            if (isfinite(zd))
                            {
                                const double xd = static_cast<double>(zd) * inv_temp;
                                if (passesMinP(xd, gm_d, min_p))
                                    q_y = exp(xd - gm_d) / gds;
                            }
                        }
                    }
                    packDouble(&s_send[0], p_y);
                    packDouble(&s_send[2], q_y);
                }
                if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                        m3, s_send, 4, payload_bytes))
                    return;
                if (tid == 0)
                {
                    double p_y = 0.0, q_y = HasDraftLogits ? 0.0 : 1.0;
                    for (int p = 0; p < P; ++p)
                    {
                        p_y += unpackDouble(
                            rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                            rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                        if constexpr (HasDraftLogits)
                        {
                            q_y += unpackDouble(
                                rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send),
                                rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send));
                        }
                    }
                    double alpha = 0.0;
                    if (p_y > 0.0)
                        alpha = (q_y > 0.0) ? fmin(1.0, p_y / q_y) : 1.0;
                    s_accepted = (accept_u < alpha) ? 1 : 0;
                }
                __syncthreads();
            }

            if (s_accepted != 0)
            {
                if (mode3End(binding, cached_flags, shared_aborted, m3))
                    return;
                if (tid == 0)
                {
                    out_tokens[row] = draft_tok;
                    out_accepted[row] = 1;
                }
                return;
            }

            // Phase 2 (Rejected row): Zero-AllGather Sharded Residual Resampling `(p_v - q_v)_+`.
            const double gm_t = s_tp_max;
            const double inv_ts = (s_tp_sum > 0.0) ? (1.0 / s_tp_sum) : 0.0;
            const double gm_d = s_dq_max;
            const double inv_ds = (HasDraftLogits && s_dq_sum > 0.0) ? (1.0 / s_dq_sum) : 0.0;

            auto evalWeights = [&](int col, double &out_p, double &out_r) noexcept
            {
                const int gid = vocab_offset + col;
                out_p = 0.0;
                const float zt = sampling_math::historyLogit<WithHistory>(t_row[col], gid, row, history);
                if (isfinite(zt))
                {
                    const double xt = static_cast<double>(zt) * inv_temp;
                    if (!use_min_p || passesMinP(xt, gm_t, min_p))
                        out_p = exp(xt - gm_t) * inv_ts;
                }
                double q = 0.0;
                if constexpr (HasDraftLogits)
                {
                    const float zd = sampling_math::historyLogit<WithHistory>(d_row[col], gid, row, history);
                    if (isfinite(zd))
                    {
                        const double xd = static_cast<double>(zd) * inv_temp;
                        if (!use_min_p || passesMinP(xd, gm_d, min_p))
                            q = exp(xd - gm_d) * inv_ds;
                    }
                }
                else
                {
                    q = (gid == draft_tok) ? 1.0 : 0.0;
                }
                out_r = (out_p > q) ? (out_p - q) : 0.0;
            };

            double l_res = 0.0, l_p = 0.0;
            for (int col = tid; col < local_vocab; col += kBlockThreads)
            {
                double pv = 0.0, rv = 0.0;
                evalWeights(col, pv, rv);
                l_res += rv;
                l_p += pv;
            }
            s_d[tid] = l_res;
            __syncthreads();
            for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
            {
                if (tid < s) s_d[tid] += s_d[tid + s];
                __syncthreads();
            }
            const double shard_res = s_d[0];
            s_d[tid] = l_p;
            __syncthreads();
            for (int s = kBlockThreads >> 1; s > 0; s >>= 1)
            {
                if (tid < s) s_d[tid] += s_d[tid + s];
                __syncthreads();
            }
            if (tid == 0)
            {
                packDouble(&s_send[0], shard_res);
                packDouble(&s_send[2], s_d[0]);
            }
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 4, payload_bytes))
                return;

            if (tid == 0)
            {
                double tot_r = 0.0, tot_p = 0.0;
                for (int p = 0; p < P; ++p)
                {
                    tot_r += unpackDouble(
                        rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                        rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send));
                    tot_p += unpackDouble(
                        rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send),
                        rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send));
                }
                const bool use_res = (tot_r > 0.0);
                s_use_residual = use_res ? 1 : 0;
                const double u_res = static_cast<double>(sampling_math::clamp_unit_threshold(residual_thresholds[row]));
                const double target = u_res * (use_res ? tot_r : tot_p);
                double prefix = 0.0;
                int chosen = P - 1;
                for (int p = 0; p < P; ++p)
                {
                    const double w = use_res
                                         ? unpackDouble(rocmReadPeerWord(binding, m3.active_slot, p, 0, s_send),
                                                        rocmReadPeerWord(binding, m3.active_slot, p, 1, s_send))
                                         : unpackDouble(rocmReadPeerWord(binding, m3.active_slot, p, 2, s_send),
                                                        rocmReadPeerWord(binding, m3.active_slot, p, 3, s_send));
                    if (!(w > 0.0))
                        continue;
                    if (prefix + w > target)
                    {
                        chosen = p;
                        break;
                    }
                    prefix += w;
                }
                s_chosen_shard = chosen;
                s_rem_r = fmax(0.0, target - prefix);
                s_selected_token = -1;
            }
            __syncthreads();

            if (r == s_chosen_shard)
            {
                const bool use_res = (s_use_residual != 0);
                const double rem_r = s_rem_r;
                double accum = 0.0;
                int last_valid = -1;
                for (int base = 0; base < local_vocab && s_selected_token < 0; base += kBlockThreads)
                {
                    const int col = base + tid;
                    double w = 0.0;
                    if (col < local_vocab)
                    {
                        double pv = 0.0, rv = 0.0;
                        evalWeights(col, pv, rv);
                        w = use_res ? rv : pv;
                    }
                    s_d[tid] = w;
                    __syncthreads();
                    for (int offset = 1; offset < kBlockThreads; offset <<= 1)
                    {
                        const double add = (tid >= offset) ? s_d[tid - offset] : 0.0;
                        __syncthreads();
                        s_d[tid] += add;
                        __syncthreads();
                    }
                    const double tile_sum = s_d[kBlockThreads - 1];
                    if (tile_sum > 0.0)
                    {
                        if (accum + tile_sum > rem_r)
                        {
                            const double incl = s_d[tid];
                            const double excl = incl - w;
                            if (w > 0.0 && (accum + excl) <= rem_r && (accum + incl) > rem_r)
                                s_selected_token = vocab_offset + col;
                        }
                        if (tid == 0)
                        {
                            for (int j = kBlockThreads - 1; j >= 0; --j)
                            {
                                const double j_prev = (j > 0) ? s_d[j - 1] : 0.0;
                                if (s_d[j] > j_prev)
                                {
                                    last_valid = vocab_offset + base + j;
                                    break;
                                }
                            }
                        }
                    }
                    accum += tile_sum;
                    __syncthreads();
                }
                if (tid == 0 && s_selected_token < 0)
                    s_selected_token = (last_valid >= 0) ? last_valid : vocab_offset;
            }
            __syncthreads();

            if (tid == 0)
                s_send[0] = static_cast<std::uint32_t>(s_selected_token);
            if (rocmPeerPushSmallExchange(binding, cached_inboxes, cached_flags, shared_aborted,
                    m3, s_send, 1, payload_bytes))
                return;

            int final_tok = -1;
            if (tid == 0)
                final_tok = static_cast<int>(rocmReadPeerWord(binding, m3.active_slot, s_chosen_shard, 0, s_send));

            if (mode3End(binding, cached_flags, shared_aborted, m3))
                return;

            if (tid == 0)
            {
                out_tokens[row] = final_tok;
                out_accepted[row] = 0;
            }
        }
    } // namespace

    bool launchROCmDistributedTopKTopPDistributionsF32(const DistributedTopKTopPParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/true) ||
            params.device_ordinal < 0 ||
            !params.local_logits_device || !params.out_token_ids_device || !params.out_probs_device ||
            reinterpret_cast<std::uintptr_t>(params.stream) <= 2u ||
            params.local_vocab <= 0 || params.logits_row_stride < params.local_vocab ||
            params.vocab_offset < 0 ||
            params.top_k <= 0 || params.top_k > sampling_math::kMaxTopK ||
            params.output_row_stride < params.top_k ||
            !(params.temperature > 0.0f) || !(params.top_p > 0.0f) || params.top_p > 1.0f ||
            params.min_p < 0.0f || params.min_p > 1.0f)
        {
            return false;
        }
        if (hipSetDevice(params.device_ordinal) != hipSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<hipStream_t>(params.stream);
        if (params.penalty_history.enabled())
        {
            hipLaunchKernelGGL(rocmDistributedTopKTopPDistributionsF32Kernel<true>,
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.top_k, params.top_p, params.min_p, params.temperature, history,
                params.out_token_ids_device, params.out_probs_device, params.output_row_stride,
                params.payload_bytes_device);
        }
        else
        {
            hipLaunchKernelGGL(rocmDistributedTopKTopPDistributionsF32Kernel<false>,
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.top_k, params.top_p, params.min_p, params.temperature, history,
                params.out_token_ids_device, params.out_probs_device, params.output_row_stride,
                params.payload_bytes_device);
        }
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmDistributedFullSupportSampleF32(const DistributedFullSupportSampleParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/true) ||
            params.device_ordinal < 0 ||
            !params.local_logits_device || !params.thresholds_device || !params.out_tokens_device ||
            reinterpret_cast<std::uintptr_t>(params.stream) <= 2u ||
            params.local_vocab <= 0 || params.logits_row_stride < params.local_vocab ||
            params.vocab_offset < 0 ||
            !(params.temperature > 0.0f) || !(params.top_p > 0.0f) || params.top_p > 1.0f ||
            params.min_p < 0.0f || params.min_p > 1.0f)
        {
            return false;
        }
        if (hipSetDevice(params.device_ordinal) != hipSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<hipStream_t>(params.stream);
        if (params.penalty_history.enabled())
        {
            hipLaunchKernelGGL(rocmDistributedFullSupportSampleF32Kernel<true>,
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.temperature, params.min_p, params.top_p, history,
                params.thresholds_device, params.out_tokens_device, params.out_cutoff_keys_device,
                params.payload_bytes_device);
        }
        else
        {
            hipLaunchKernelGGL(rocmDistributedFullSupportSampleF32Kernel<false>,
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.temperature, params.min_p, params.top_p, history,
                params.thresholds_device, params.out_tokens_device, params.out_cutoff_keys_device,
                params.payload_bytes_device);
        }
        return hipGetLastError() == hipSuccess;
    }

    bool launchROCmDistributedStochasticMTPRejectF32(const DistributedStochasticMTPRejectParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/true) ||
            params.device_ordinal < 0 ||
            !params.target_local_logits_device || !params.draft_tokens_device ||
            !params.accept_thresholds_device || !params.residual_thresholds_device ||
            !params.out_tokens_device || !params.out_accepted_device ||
            reinterpret_cast<std::uintptr_t>(params.stream) <= 2u ||
            params.local_vocab <= 0 || params.target_row_stride < params.local_vocab ||
            (params.draft_local_logits_device && params.draft_row_stride < params.local_vocab) ||
            params.vocab_offset < 0 ||
            !(params.temperature > 0.0f) || params.min_p < 0.0f || params.min_p > 1.0f)
        {
            return false;
        }
        if (hipSetDevice(params.device_ordinal) != hipSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<hipStream_t>(params.stream);
        const bool with_hist = params.penalty_history.enabled();
        const bool has_draft = params.draft_local_logits_device != nullptr;
        if (with_hist && has_draft)
        {
            hipLaunchKernelGGL((rocmDistributedStochasticMTPRejectF32Kernel<true, true>),
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.target_local_logits_device, params.draft_local_logits_device,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else if (with_hist && !has_draft)
        {
            hipLaunchKernelGGL((rocmDistributedStochasticMTPRejectF32Kernel<true, false>),
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.target_local_logits_device, nullptr,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else if (!with_hist && has_draft)
        {
            hipLaunchKernelGGL((rocmDistributedStochasticMTPRejectF32Kernel<false, true>),
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.target_local_logits_device, params.draft_local_logits_device,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else
        {
            hipLaunchKernelGGL((rocmDistributedStochasticMTPRejectF32Kernel<false, false>),
                dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream,
                params.peer_push, params.target_local_logits_device, nullptr,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        return hipGetLastError() == hipSuccess;
    }
} // namespace llaminar2
