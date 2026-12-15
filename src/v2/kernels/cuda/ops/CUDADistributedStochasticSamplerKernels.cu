/**
 * @file CUDADistributedStochasticSamplerKernels.cu
 * @brief Captured CUDA Zero-AllGather distributed stochastic sampling & MTP rejection kernels (Wave-3 H-5).
 *
 * Implements all three symmetric GPU kernels over `PeerPushBinding` (Bulk128 2-slot inbox
 * + per-block epoch flags with local inbox clearing for 100% LL64 interop):
 *   1. `cudaDistributedTopKTopPDistributionsF32Kernel`: shard-local penalized top-k (1 pass
 *      256-thread streaming threshold + shared bitonic sort) -> `8k B/rank/row` PeerPush merge
 *      -> exact `SamplingMath` `[rows, top_k]` `(target_token_ids, target_probs)` tables.
 *   2. `cudaDistributedFullSupportSampleF32Kernel`: full-support (`top_k <= 0`) `temperature > 0`,
 *      exact 2-phase shifted-log `min_p`, and exact `top_p` in `<= 8` 16-way adaptive rounds over
 *      commutative `2^-44` fixed-point lattice weights + exact contiguous tie split + canonical CDF draw.
 *   3. `cudaDistributedStochasticMTPRejectF32Kernel`: aligned target/draft (or one-hot) distributed
 *      rejection with compact `24 B/rank/row` FP64 accept check, optional Track 11/14B partition
 *      enclosure early-exit, and Zero-AllGather sharded residual `(p_v - q_v)_+` resampling.
 *
 * Zero host syncs, zero dynamic allocations, exact non-null stream, `0B` spills on `sm_86`.
 */
#include <cuda_runtime.h>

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

        constexpr std::size_t kLLPacketsPerBlock = 2u * PeerPushLayout::threads; // 512 uint64_t = 4096 B
        constexpr int kBlockThreads = static_cast<int>(PeerPushLayout::threads); // 256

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

        /**
         * @brief Push `n_words <= 1024` `uint32_t` words from `s_send` to all peers and synchronize.
         *
         * After returning `false` (not aborted), peer `p != r`'s words reside in `own.inbox` at
         * `slot_base + p * ll_stride + bid * 512` (in `uint64_t` units) and MUST be cleared to
         * zero via `cudaClearPeerInboxWords` before advancing to another round.
         */
        __device__ __forceinline__ bool cudaPeerPushSmallExchange(
            const PeerPushBinding &binding,
            const std::uint32_t *s_send,
            int n_words,
            std::size_t flag_index,
            std::uint64_t &epoch,
            std::size_t &slot_base_out,
            unsigned long long *payload_bytes) noexcept
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const std::size_t bid = static_cast<std::size_t>(blockIdx.x);
            const auto own = binding.endpoints[r];
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = bid * kLLPacketsPerBlock;

            epoch = nextEpoch(epoch);
            const std::size_t slot_base = (epoch & 1u) * static_cast<std::size_t>(P) * ll_stride;
            slot_base_out = slot_base;
            const int n_vec4 = (n_words + 3) >> 2;

            __syncthreads();
            if (static_cast<int>(threadIdx.x) < n_vec4)
            {
                const int w = static_cast<int>(threadIdx.x) << 2;
                uint4 v = make_uint4(
                    s_send[w],
                    (w + 1 < n_words) ? s_send[w + 1] : 0u,
                    (w + 2 < n_words) ? s_send[w + 2] : 0u,
                    (w + 3 < n_words) ? s_send[w + 3] : 0u);
                const std::size_t send_off = slot_base + static_cast<std::size_t>(r) * ll_stride + inbox_block_base;
                for (int s = 1; s < P; ++s)
                {
                    const int peer = (r + s < P) ? (r + s) : (r + s - P);
                    auto *dst = reinterpret_cast<uint4 *>(
                        reinterpret_cast<std::uint64_t *>(binding.endpoints[peer].inbox) + send_off);
                    storeRelaxedSysU128(dst + threadIdx.x, v);
                }
            }
            __syncthreads();

            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
            {
                if (peer != r)
                    storeReleaseSysU64(binding.endpoints[peer].flags + flag_index, epoch);
            }

            bool aborted = false;
            for (int peer = static_cast<int>(threadIdx.x); peer < P; peer += kBlockThreads)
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
                return true;

            if (payload_bytes && threadIdx.x == 0u)
            {
                atomicAdd(payload_bytes,
                          static_cast<unsigned long long>(static_cast<std::size_t>(P - 1) * static_cast<std::size_t>(n_words) * sizeof(std::uint32_t)));
            }
            return false;
        }

        __device__ __forceinline__ void cudaClearPeerInboxWords(
            const PeerPushBinding &binding,
            std::size_t slot_base,
            int n_words) noexcept
        {
            const auto layout = binding.layout;
            const int P = layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t ll_stride = layout.bank_elements / 2u;
            const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
            const int n_vec4 = (n_words + 3) >> 2;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < n_vec4)
            {
                for (int peer = 0; peer < P; ++peer)
                {
                    if (peer == r)
                        continue;
                    auto *src = reinterpret_cast<uint4 *>(
                        reinterpret_cast<std::uint64_t *>(own.inbox) +
                        slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
                    storeRelaxedGpuU128(src + threadIdx.x, zero4);
                }
            }
            __syncthreads();
        }

        __device__ __forceinline__ std::uint32_t cudaReadPeerWord(
            const PeerPushBinding &binding,
            std::size_t slot_base,
            int peer,
            int word_idx,
            const std::uint32_t *s_send) noexcept
        {
            if (peer == binding.rank)
                return s_send[word_idx];
            const std::size_t ll_stride = binding.layout.bank_elements / 2u;
            const std::size_t inbox_block_base = static_cast<std::size_t>(blockIdx.x) * kLLPacketsPerBlock;
            const auto *base = reinterpret_cast<const std::uint32_t *>(
                reinterpret_cast<const std::uint64_t *>(binding.endpoints[binding.rank].inbox) +
                slot_base + static_cast<std::size_t>(peer) * ll_stride + inbox_block_base);
            // System-scope load via uint4 to bypass L1.
            const auto *vptr = reinterpret_cast<const uint4 *>(base + (word_idx & ~3));
            const uint4 v = loadRelaxedSysU128(vptr);
            const int lane = word_idx & 3;
            return (lane == 0) ? v.x : (lane == 1) ? v.y : (lane == 2) ? v.z : v.w;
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
        __global__ __launch_bounds__(kBlockThreads, 4)
        void cudaDistributedTopKTopPDistributionsF32Kernel(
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
                asm volatile("trap;");
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const int local_k = (top_k < local_vocab) ? top_k : local_vocab;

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

            // Pack local top-`local_k` into `2 * local_k` words (`8 * local_k` B/rank/row).
            if (tid < local_k)
            {
                s_send[2 * tid] = __float_as_uint(s_sort_v[tid]);
                s_send[2 * tid + 1] = static_cast<std::uint32_t>(s_sort_i[tid]);
            }

            const auto own = binding.endpoints[binding.rank];
            const std::size_t flag_index =
                (static_cast<std::size_t>(binding.rank) * binding.layout.blocks + static_cast<std::size_t>(row)) *
                binding.layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            std::size_t slot_base = 0u;
            const int n_words = 2 * local_k;
            if (cudaPeerPushSmallExchange(binding, s_send, n_words, flag_index, epoch, slot_base, payload_bytes))
                return;

            // Merge remote peers' sorted local top-`local_k` lists into `s_sort[0..top_k-1]`.
            // Handles arbitrary `P >= 2` by batching peers into slots `[256..1023]`.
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
                    const std::uint32_t v_bits = cudaReadPeerWord(binding, slot_base, peer, 2 * tid, s_send);
                    const std::uint32_t id_bits = cudaReadPeerWord(binding, slot_base, peer, 2 * tid + 1, s_send);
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

            cudaClearPeerInboxWords(binding, slot_base, n_words);
            if (tid == 0)
                __stwt(own.flags + flag_index, epoch);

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        __global__ __launch_bounds__(kBlockThreads, 2)
#else
        __global__ __launch_bounds__(kBlockThreads, 4)
#endif
        void cudaDistributedFullSupportSampleF32Kernel(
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
                asm volatile("trap;");
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const int P = binding.layout.participants;
            const int r = binding.rank;
            const auto own = binding.endpoints[r];
            const std::size_t flag_index =
                (static_cast<std::size_t>(r) * binding.layout.blocks + static_cast<std::size_t>(row)) *
                binding.layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            std::size_t slot_base = 0u;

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

            const float *row_ptr = local_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(logits_row_stride);
            const double inv_temp = 1.0 / static_cast<double>(temperature);

            // Phase 1: Local max logit & ordered key bounds (`16 B/rank/row`).
            float l_max = -FLT_MAX;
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
                    l_max = z;
                    l_min_k = k;
                    l_max_k = k;
                    l_any = 1;
                }
                else
                {
                    if (z > l_max) l_max = z;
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
            if (cudaPeerPushSmallExchange(binding, s_send, 4, flag_index, epoch, slot_base, payload_bytes))
                return;

            if (tid == 0)
            {
                std::uint32_t g_min_k = 0xFFFFFFFFu;
                std::uint32_t g_max_k = 0u;
                bool g_any = false;
                for (int p = 0; p < P; ++p)
                {
                    const std::uint32_t p_any = cudaReadPeerWord(binding, slot_base, p, 2, s_send);
                    if (p_any)
                    {
                        const std::uint32_t pk_lo = cudaReadPeerWord(binding, slot_base, p, 0, s_send);
                        const std::uint32_t pk_hi = cudaReadPeerWord(binding, slot_base, p, 1, s_send);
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
            cudaClearPeerInboxWords(binding, slot_base, 4);
            if (s_selected_token < 0)
            {
                if (tid == 0)
                {
                    __stwt(own.flags + flag_index, epoch);
                    out_tokens[row] = -1;
                }
                return;
            }

            // Phase 2: Exact commutative `2^-44` lattice mass over `min_p`-surviving support (`16 B/rank/row`).
            const double m = static_cast<double>(s_global_max_z) * inv_temp;
            const bool use_min_p = (min_p > 0.0f);
            std::uint64_t t_mass = 0ULL;
            l_min_k = 0xFFFFFFFFu;
            l_max_k = 0u;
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
            if (cudaPeerPushSmallExchange(binding, s_send, 4, flag_index, epoch, slot_base, payload_bytes))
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
                        cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                        cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                    total = u128Add64(total, pm);
                    if (pm > 0ULL)
                    {
                        const std::uint32_t plo = cudaReadPeerWord(binding, slot_base, p, 2, s_send);
                        const std::uint32_t phi = cudaReadPeerWord(binding, slot_base, p, 3, s_send);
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
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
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
            cudaClearPeerInboxWords(binding, slot_base, 4);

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

                    if (cudaPeerPushSmallExchange(binding, s_send, 2 * n_bins, flag_index, epoch, slot_base, payload_bytes))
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
                                    cudaReadPeerWord(binding, slot_base, p, 2 * b, s_send),
                                    cudaReadPeerWord(binding, slot_base, p, 2 * b + 1, s_send));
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
                    cudaClearPeerInboxWords(binding, slot_base, 2 * n_bins);
                }

                // Boundary tie split (`canonical_nucleus_tie_split` for contiguous shards, 16 B/rank/row).
                const std::uint32_t cutoff_key = s_search_lo;
                std::uint64_t t_strict_mass = 0ULL;
                std::uint32_t t_ties = 0u;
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
                if (cudaPeerPushSmallExchange(binding, s_send, 4, flag_index, epoch, slot_base, payload_bytes))
                    return;

                if (tid == 0)
                {
                    const float cutoff_z = orderedKeyToFp32(cutoff_key);
                    const std::uint64_t tie_w =
                        quantizeNormalizedExpWeight(exp(static_cast<double>(cutoff_z) * inv_temp - m));
                    UInt128 g_strict{0ULL, 0ULL};
                    std::uint64_t g_ties = 0ULL;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t sm = unpackU64(
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                        g_strict = u128Add64(g_strict, sm);
                        g_ties += static_cast<std::uint64_t>(cudaReadPeerWord(binding, slot_base, p, 2, s_send));
                    }
                    const UInt128 nuc_target{s_target_lo, s_target_hi};
                    std::uint64_t tie_quota = 0ULL;
                    if (u128Gt(nuc_target, g_strict) && g_ties > 0ULL)
                    {
                        tie_quota = computeTieQuota(u128Sub(nuc_target, g_strict), tie_w, g_ties);
                    }
                    if (u128IsZero(g_strict) && tie_quota == 0ULL && g_ties > 0ULL)
                        tie_quota = 1ULL;

                    UInt128 total_kept{0ULL, 0ULL};
                    std::uint64_t rem_ties = tie_quota;
                    std::uint64_t own_quota = 0ULL;
                    for (int p = 0; p < P; ++p)
                    {
                        const std::uint64_t sm = unpackU64(
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                        const std::uint64_t pt =
                            static_cast<std::uint64_t>(cudaReadPeerWord(binding, slot_base, p, 2, s_send));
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
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                        const std::uint64_t pt =
                            static_cast<std::uint64_t>(cudaReadPeerWord(binding, slot_base, p, 2, s_send));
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
                cudaClearPeerInboxWords(binding, slot_base, 4);
            }

            // Phase 4: Exact canonical ID-order CDF draw inside `chosen_shard`, then 4B publish.
            const std::uint32_t cutoff_key = s_search_lo;
            if (tid == 0)
                s_selected_token = -1;
            __syncthreads();

            if (r == s_chosen_shard)
            {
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
                        // Inclusive prefix sum of `is_tie` across the 256-thread tile.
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

                    // Inclusive prefix sum of `qw` across the 256-thread tile (`256 * 2^44 < 2^52 < 2^64`).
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
                            // Track last non-zero token in case of boundary clamping.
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
            if (cudaPeerPushSmallExchange(binding, s_send, 1, flag_index, epoch, slot_base, payload_bytes))
                return;

            if (tid == 0)
            {
                const int chosen = s_chosen_shard;
                const int tok = static_cast<int>(cudaReadPeerWord(binding, slot_base, chosen, 0, s_send));
                out_tokens[row] = tok;
                if (out_cutoff_keys)
                    out_cutoff_keys[row] = use_top_p ? cutoff_key : 0u;
            }
            cudaClearPeerInboxWords(binding, slot_base, 1);
            if (tid == 0)
                __stwt(own.flags + flag_index, epoch);
        }

        // =====================================================================
        // Kernel 3: Zero-AllGather Distributed Stochastic MTP Rejection
        // =====================================================================
        template <bool WithHistory, bool HasDraftLogits>
        __global__ __launch_bounds__(kBlockThreads, 2)
        void cudaDistributedStochasticMTPRejectF32Kernel(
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
                asm volatile("trap;");
            if (row >= live)
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const std::int32_t draft_tok = draft_tokens[row];
            const double accept_u = static_cast<double>(sampling_math::clamp_unit_threshold(accept_thresholds[row]));

            // Phase 0: Optional Track 11/14B partition-bounded early accept certificate (zero scans/collectives).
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
            const auto own = binding.endpoints[r];
            const std::size_t flag_index =
                (static_cast<std::size_t>(r) * binding.layout.blocks + static_cast<std::size_t>(row)) *
                binding.layout.flag_stride;
            std::uint64_t epoch = __ldcv(own.flags + flag_index);
            std::size_t slot_base = 0u;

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

            const double inv_temp = 1.0 / static_cast<double>(temperature);
            const bool use_min_p = (min_p > 0.0f);
            const float *t_row = target_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(target_row_stride);
            const float *d_row = HasDraftLogits
                                     ? (draft_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(draft_row_stride))
                                     : nullptr;

            // Phase 1: Shard-local target (and optional draft) online-softmax summary + owned draft logit.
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
            {
                reduceShardSummary(d_row, dm_loc, ds_loc, dz_draft);
            }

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
            if (cudaPeerPushSmallExchange(binding, s_send, accept_words, flag_index, epoch, slot_base, payload_bytes))
                return;

            if (tid == 0)
            {
                double gm_t = -DBL_MAX;
                double gs_t = 0.0;
                float gd_tz = -FLT_MAX;
                bool found_t = false;
                for (int p = 0; p < P; ++p)
                {
                    const double pm = unpackDouble(
                        cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                        cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                    const double ps = unpackDouble(
                        cudaReadPeerWord(binding, slot_base, p, 2, s_send),
                        cudaReadPeerWord(binding, slot_base, p, 3, s_send));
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
                    if (cudaReadPeerWord(binding, slot_base, p, 5, s_send) != 0u)
                    {
                        gd_tz = __uint_as_float(cudaReadPeerWord(binding, slot_base, p, 4, s_send));
                        found_t = true;
                    }
                }
                s_tp_max = gm_t;
                s_tp_sum = gs_t;

                double gm_d = -DBL_MAX;
                double gs_d = 0.0;
                float gd_dz = -FLT_MAX;
                bool found_d = false;
                if constexpr (HasDraftLogits)
                {
                    for (int p = 0; p < P; ++p)
                    {
                        const double pm = unpackDouble(
                            cudaReadPeerWord(binding, slot_base, p, 6, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 7, s_send));
                        const double ps = unpackDouble(
                            cudaReadPeerWord(binding, slot_base, p, 8, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 9, s_send));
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
                        if (cudaReadPeerWord(binding, slot_base, p, 11, s_send) != 0u)
                        {
                            gd_dz = __uint_as_float(cudaReadPeerWord(binding, slot_base, p, 10, s_send));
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
            cudaClearPeerInboxWords(binding, slot_base, accept_words);

            // When `min_p > 0`, recompute exact surviving denominators before accept check.
            if (use_min_p)
            {
                const double gm_t = s_tp_max;
                double l_ts = 0.0;
                double l_ds = 0.0;
                const double gm_d = s_dq_max;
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
                if (cudaPeerPushSmallExchange(binding, s_send, mp_words, flag_index, epoch, slot_base, payload_bytes))
                    return;
                if (tid == 0)
                {
                    double gts = 0.0, gds = 0.0;
                    for (int p = 0; p < P; ++p)
                    {
                        gts += unpackDouble(
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                        if constexpr (HasDraftLogits)
                        {
                            gds += unpackDouble(
                                cudaReadPeerWord(binding, slot_base, p, 2, s_send),
                                cudaReadPeerWord(binding, slot_base, p, 3, s_send));
                        }
                    }
                    s_tp_sum = gts;
                    s_dq_sum = gds;
                    // Re-evaluate accept probability with filtered denominators.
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
                cudaClearPeerInboxWords(binding, slot_base, mp_words);
                if (cudaPeerPushSmallExchange(binding, s_send, 4, flag_index, epoch, slot_base, payload_bytes))
                    return;
                if (tid == 0)
                {
                    double p_y = 0.0, q_y = HasDraftLogits ? 0.0 : 1.0;
                    for (int p = 0; p < P; ++p)
                    {
                        p_y += unpackDouble(
                            cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                            cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                        if constexpr (HasDraftLogits)
                        {
                            q_y += unpackDouble(
                                cudaReadPeerWord(binding, slot_base, p, 2, s_send),
                                cudaReadPeerWord(binding, slot_base, p, 3, s_send));
                        }
                    }
                    double alpha = 0.0;
                    if (p_y > 0.0)
                        alpha = (q_y > 0.0) ? fmin(1.0, p_y / q_y) : 1.0;
                    s_accepted = (accept_u < alpha) ? 1 : 0;
                }
                cudaClearPeerInboxWords(binding, slot_base, 4);
            }

            if (s_accepted != 0)
            {
                if (tid == 0)
                {
                    __stwt(own.flags + flag_index, epoch);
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

            double l_res = 0.0;
            double l_p = 0.0;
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
            if (cudaPeerPushSmallExchange(binding, s_send, 4, flag_index, epoch, slot_base, payload_bytes))
                return;

            if (tid == 0)
            {
                double tot_r = 0.0;
                double tot_p = 0.0;
                for (int p = 0; p < P; ++p)
                {
                    tot_r += unpackDouble(
                        cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                        cudaReadPeerWord(binding, slot_base, p, 1, s_send));
                    tot_p += unpackDouble(
                        cudaReadPeerWord(binding, slot_base, p, 2, s_send),
                        cudaReadPeerWord(binding, slot_base, p, 3, s_send));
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
                                         ? unpackDouble(cudaReadPeerWord(binding, slot_base, p, 0, s_send),
                                                        cudaReadPeerWord(binding, slot_base, p, 1, s_send))
                                         : unpackDouble(cudaReadPeerWord(binding, slot_base, p, 2, s_send),
                                                        cudaReadPeerWord(binding, slot_base, p, 3, s_send));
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
            cudaClearPeerInboxWords(binding, slot_base, 4);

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
            if (cudaPeerPushSmallExchange(binding, s_send, 1, flag_index, epoch, slot_base, payload_bytes))
                return;

            if (tid == 0)
            {
                const int tok = static_cast<int>(cudaReadPeerWord(binding, slot_base, s_chosen_shard, 0, s_send));
                out_tokens[row] = tok;
                out_accepted[row] = 0;
            }
            cudaClearPeerInboxWords(binding, slot_base, 1);
            if (tid == 0)
                __stwt(own.flags + flag_index, epoch);
        }
    } // namespace

    bool launchCUDADistributedTopKTopPDistributionsF32(const DistributedTopKTopPParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/false) ||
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
        if (cudaSetDevice(params.device_ordinal) != cudaSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<cudaStream_t>(params.stream);
        if (params.penalty_history.enabled())
        {
            cudaDistributedTopKTopPDistributionsF32Kernel<true><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.top_k, params.top_p, params.min_p, params.temperature, history,
                params.out_token_ids_device, params.out_probs_device, params.output_row_stride,
                params.payload_bytes_device);
        }
        else
        {
            cudaDistributedTopKTopPDistributionsF32Kernel<false><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.top_k, params.top_p, params.min_p, params.temperature, history,
                params.out_token_ids_device, params.out_probs_device, params.output_row_stride,
                params.payload_bytes_device);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDADistributedFullSupportSampleF32(const DistributedFullSupportSampleParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/false) ||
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
        if (cudaSetDevice(params.device_ordinal) != cudaSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<cudaStream_t>(params.stream);
        if (params.penalty_history.enabled())
        {
            cudaDistributedFullSupportSampleF32Kernel<true><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.temperature, params.min_p, params.top_p, history,
                params.thresholds_device, params.out_tokens_device, params.out_cutoff_keys_device,
                params.payload_bytes_device);
        }
        else
        {
            cudaDistributedFullSupportSampleF32Kernel<false><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.local_logits_device, params.row_count, params.local_vocab,
                params.logits_row_stride, params.vocab_offset, params.active_rows_device,
                params.temperature, params.min_p, params.top_p, history,
                params.thresholds_device, params.out_tokens_device, params.out_cutoff_keys_device,
                params.payload_bytes_device);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchCUDADistributedStochasticMTPRejectF32(const DistributedStochasticMTPRejectParams &params)
    {
        if (!canUseDistributedStochasticPeerPush(params.peer_push, params.row_count, /*is_rocm=*/false) ||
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
        if (cudaSetDevice(params.device_ordinal) != cudaSuccess)
            return false;

        sampling_math::PenaltyLogitRead history{
            params.penalty_history.generated_token_counts_device,
            static_cast<const MTPGreedyPenaltyPolicy *>(params.penalty_history.penalty_policy_device),
            params.penalty_history.verifier_input_tokens_device};
        const auto stream = static_cast<cudaStream_t>(params.stream);
        const bool with_hist = params.penalty_history.enabled();
        const bool has_draft = params.draft_local_logits_device != nullptr;
        if (with_hist && has_draft)
        {
            cudaDistributedStochasticMTPRejectF32Kernel<true, true><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.target_local_logits_device, params.draft_local_logits_device,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else if (with_hist && !has_draft)
        {
            cudaDistributedStochasticMTPRejectF32Kernel<true, false><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.target_local_logits_device, nullptr,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else if (!with_hist && has_draft)
        {
            cudaDistributedStochasticMTPRejectF32Kernel<false, true><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.target_local_logits_device, params.draft_local_logits_device,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        else
        {
            cudaDistributedStochasticMTPRejectF32Kernel<false, false><<<dim3(static_cast<unsigned>(params.row_count)),
                dim3(static_cast<unsigned>(kBlockThreads)), 0, stream>>>(
                params.peer_push, params.target_local_logits_device, nullptr,
                params.row_count, params.local_vocab, params.target_row_stride, params.draft_row_stride,
                params.vocab_offset, params.active_rows_device, params.temperature, params.min_p, history,
                params.draft_tokens_device, params.accept_thresholds_device, params.residual_thresholds_device,
                params.enclosures_device, params.out_tokens_device, params.out_accepted_device,
                params.payload_bytes_device);
        }
        return cudaGetLastError() == cudaSuccess;
    }
} // namespace llaminar2
