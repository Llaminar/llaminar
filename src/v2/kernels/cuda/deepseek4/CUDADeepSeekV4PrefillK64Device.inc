/** @file CUDADeepSeekV4PrefillK64Device.inc
 * @brief Selected R4 attention with direct Q/index producer and ordered K64 WGMMA consumers.
 * Adapted from FlashMLA (b18ed7442d7da2fdc38eac11436e28acc04cb1e6),
 * csrc/cuda_kernels/legacy/sm90/prefill/sparse/etap.cuh and sm90/helpers.h.
 */
/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
namespace k64_sparse {
using namespace cute;
using bf16 = cutlass::bfloat16_t;
using transac_bar_t = cutlass::arch::ClusterTransactionBarrier;
using cutlass::arch::NamedBarrier;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::fence_barrier_init;

struct Inputs
{
    const bf16 *kv;
    const float *attn_sink;
    bf16 *out;
    float *max_logits; ///< Bounded FP32 Wo-a output loan, retired before any Wo write.
    int s_q;
    float sm_scale_div_log2;
};

__forceinline__ __device__ void cp_async_cacheglobal_l2_prefetch_256B(const void* src, void* dst, bool pred, int64_t cache_policy) {
    uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;\n"
        :: "r"(dst_addr),
           "l"(src),
           "r"(pred?16:0),
           "l"(cache_policy));
}

__forceinline__ __device__ int64_t createpolicy_evict_last() {
    int64_t res;
    asm volatile(
        "createpolicy.fractional.L2::evict_last.b64 %0, 1.0; \n\t"
        : "=l"(res)
        :
    );
    return res;
}

__forceinline__ __device__ int get_AorC_row_idx(int local_row_idx, int idx_in_warpgroup) {
    // In the layout of fragment A and fragment C during WGMMA, the data each thread holds resides in two particular rows. This function converts the local_row_idx (0~2) to the actual row_idx
    // You may refer to this link for the detailed layout: https://docs.nvidia.com/cuda/parallel-thread-execution/#wgmma-64n16-a
    int row_idx = (idx_in_warpgroup/32)*16 + local_row_idx*8 + (idx_in_warpgroup%32/4);
    return row_idx;
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__forceinline__ __device__ void gemm_ss(bool clear_accum, TiledMma tiled_mma, Tensor0 const &sA, Tensor1 const &sB, Tensor2 &rC_frag, int idx_in_warpgroup) {
    using namespace cute;
    ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
    Tensor sA_frag = thr_mma.partition_fragment_A(sA);
    Tensor sB_frag = thr_mma.partition_fragment_B(sB);
    static_assert(size<2>(sA_frag) == size<2>(sB_frag));

    warpgroup_fence_operand(rC_frag);
    warpgroup_arrive();
    tiled_mma.accumulate_ = clear_accum ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < size<2>(sA_frag); ++k) {
        cute::gemm(tiled_mma, sA_frag(_, _, k), sB_frag(_, _, k), rC_frag);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_fence_operand(rC_frag);
}

// ETAP (transposed attention) for h_q = 8 / 16 / 32 and D_QK = 512 / 576. Keys
// sit on the WGMMA M dim and heads on the N dim, so small head counts need no
// padding:
//   S^T [64 keys x H] = K Q^T,    O^T [512 x H] = V^T P^T
// V is the first 512 dims of every KV row, so for D_QK = 576 the trailing RoPE
// tile only enters the QK GEMM.
// A persistent CTA walks over queries. WG2 gathers Q and the 64-key KV blocks;
// block b of a query goes to buffer b%2, which belongs to math warpgroup b%2.
// Each math warpgroup runs its own online softmax over its blocks into a full
// O^T, so the two warpgroups do not wait for each other inside the loop; their
// partial results are merged in the epilogue. Softmax statistics are per head,
// i.e. per column of S^T: the column max is reduced across the 4 warps of a
// warpgroup for every block, while the column sums are kept per thread and
// reduced only in the epilogue.
struct SelectedR4 {
static constexpr int H = 32;

static constexpr int D_QK = 512;
static constexpr int D_V = 512;
static constexpr int NUM_KTILES = D_QK/64;         // 64-element tiles along d_qk (8 or 9)
static constexpr int HALF_KTILES = NUM_KTILES/2;   // Tiles in the first half of a KV buffer; the
                                                   // second half also holds the trailing RoPE tile.
static constexpr int B_TOPK = 64;
static constexpr int NUM_THREADS = 128*3;
static constexpr float MAX_INIT_VAL = -1e30;
static constexpr int NUM_COLS = H/4;      // Head columns held by each thread of a 64xH accumulator
static constexpr int O_LD = D_V + 8;      // Padded row stride of the output staging tile

template<int NUM_TILES>
using SmemLayoutKTiles = decltype(coalesce(tile_to_shape(
    GMMA::Layout_SW128_Atom<bf16, GMMA::Major::K>{},
    Shape<Int<B_TOPK>, Int<64*NUM_TILES>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));

using SmemLayoutQ = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<D_QK>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));
using SmemLayoutK = SmemLayoutKTiles<D_QK/64>;
// V^T over half of the value dims, i.e. an MN-major view of 4 K tiles
using SmemLayoutHalfVt = decltype(composition(
    SmemLayoutKTiles<D_V/64/2>{},
    Layout<Shape<Int<D_V/2>, Int<B_TOPK>>, Stride<Int<B_TOPK>, _1>>{}
));
// P^T is the K-major B operand of the PV GEMM: [head][key]
using SmemLayoutP = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<B_TOPK>>{}
), Shape<_1, _1>{}));
using SmemLayoutPTransposed = decltype(composition(
    SmemLayoutP{},
    Layout<Shape<Int<B_TOPK>, Int<H>>, Stride<Int<H>, _1>>{}
));
// O [head][dim] with a padded row stride, viewed as (dim, head)
using SmemLayoutOTransposed = Layout<Shape<Int<D_V/2>, Int<H>>, Stride<_1, Int<O_LD>>>;

// fp32 elements of half of a warpgroup's O^T accumulator
static constexpr int HALF_O = D_V/2*H/128;

struct SharedMemoryPlan {
    array_aligned<bf16, cosize_v<SmemLayoutQ>, 1024> q;
    array_aligned<bf16, cosize_v<SmemLayoutP>, 1024> p[2];
    union {
        array_aligned<bf16, cosize_v<SmemLayoutK>, 1024> k[2];
        struct {
        float exchange[HALF_O*128];     // Half of a partial O^T, indexed [elem][thread]
        } partial;
        bf16 o[H*O_LD];
    } bank;
    float col_max[2][4][H];             // Per-warp column max of the current block, [WG][warp][head]
    float col_sum[2][4][H], final_max[2][H];
    bool is_kv_valid[2][B_TOPK];
    volatile int liveRows; // Reload at query boundaries, not across the WGMMA register window.
    // [buffer][half]: half 0 / 1 holds value dims [0, 256) / [256, 512)
    transac_bar_t bar_q_ready, bar_q_free, bar_k_ready[2][2], bar_k_free[2][2], bar_is_kv_valid_ready[2];
};
static_assert(sizeof(SharedMemoryPlan::bank.k[0]) == B_TOPK*D_QK*sizeof(bf16));    // The producer addresses k[1] from k[0]

// Tiles of the first ([0, HALF_KTILES)) and second ([HALF_KTILES, NUM_KTILES)) half of a
// KV buffer. The math warpgroup releases each half after the matching half of the PV,
// so the producer can refill it while the other half is still in use.
static constexpr int k_half_begin(int half) { return half ? HALF_KTILES : 0; }
static constexpr int k_half_end(int half) { return half ? NUM_KTILES : HALF_KTILES; }

using TiledMMA_QK = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::K, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_PV = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::MN, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

// Transposing stmatrix for a 64xH accumulator; a warp holds 16 x H of it.
using STSM_T = std::conditional_t<H == 8, SM90_U16x4_STSM_T, SM90_U16x8_STSM_T>;

enum NamedBarriers : uint32_t {
    wg0_sync = 0,
    wg1_sync = 1,
    epilogue_sync = 2
};

// Head column of the s-th column slot of this thread in a 64xH accumulator
static __device__ __forceinline__ int get_col(int s, int idx_in_warpgroup) {
    return 8*(s/2) + (idx_in_warpgroup%4)*2 + (s&1);
}

// Column slot of the i-th element of this thread in an mxH accumulator
static __device__ __forceinline__ constexpr int get_col_slot(int i) {
    return (i % (H/2))/4*2 + (i&1);
}

/// Resolve each recorded live key at its original ordinal; no per-query KV
/// expansion or global Q/shortlist staging is needed by the producer.
struct IndexedRows {
    const float* query;
    const int* selected;
    int start, compressed, raw_base;
    static constexpr int window=128, ratio=4, topk=512;

    __device__ __forceinline__ int raw_first(int row) const {
        return max(0,start+row-window+1);
    }
    __device__ __forceinline__ int length(int row) const {
        const int position=start+row;
        return position-raw_first(row)+1+min(topk,(position+1)/ratio);
    }
    __device__ __forceinline__ int key(int row,int ordinal,int first) const {
        const int raw=start+row-first+1;
        if (ordinal<raw) return compressed+first+ordinal-raw_base;
        const int k=ordinal-raw;
        const int id=__ldg(selected+std::size_t(row)*topk+k);
        if (id>=(start+row+1)/ratio) cuda_detail::invalidDeviceState();
        return id;
    }
};

static __device__ __forceinline__ void load_q(const IndexedRows &rows, bf16* sq,
    int s_q_idx, int tid, transac_bar_t &bar) {
    Tensor sQ=make_tensor(make_smem_ptr(sq),SmemLayoutQ{});
    const float* q=rows.query+std::size_t(s_q_idx)*H*D_QK;
    CUTE_UNROLL
    for (int i=tid;i<H*(D_QK/8);i+=128) {
        const auto* src=reinterpret_cast<const float4*>(q+i*8);
        const float4 low=src[0], high=src[1];
        auto* dst=reinterpret_cast<__nv_bfloat162*>(&sQ(i/(D_QK/8),(i%(D_QK/8))*8));
        dst[0]=__floats2bfloat162_rn(low.x,low.y);
        dst[1]=__floats2bfloat162_rn(low.z,low.w);
        dst[2]=__floats2bfloat162_rn(high.x,high.y);
        dst[3]=__floats2bfloat162_rn(high.z,high.w);
    }
    fence_view_async_shared();
    bar.arrive();
}

static __device__ __forceinline__ void run(const Inputs &params, const IndexedRows &indexed) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;

    extern __shared__ __align__(16) unsigned char storage[];
    auto* wksp_buf=storage+((0u-cute::cast_smem_ptr_to_uint(storage))&1023u);
    __shared__ float retainedO[64][128];
    auto* tail=params.max_logits+blockIdx.x*64*128;
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    if (warp_idx == 0 && elect_one_sync()) {
        CUTE_UNROLL
        for (int buf = 0; buf < 2; ++buf) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                plan.bar_k_ready[buf][half].init(128);
                plan.bar_k_free[buf][half].init(128);
            }
            plan.bar_is_kv_valid_ready[buf].init(16);
        }
        plan.liveRows=params.s_q;
        plan.bar_q_ready.init(128);
        plan.bar_q_free.init(256);
        fence_barrier_init();
    }
    asm volatile("bar.sync 14, 384;" ::: "memory");

    if (warpgroup_idx == 0 || warpgroup_idx == 1) {
        const int lane_idx = threadIdx.x % 32;
        const int warp_in_wg = idx_in_warpgroup / 32;
        const int row0 = get_AorC_row_idx(0, idx_in_warpgroup);
        const int row1 = get_AorC_row_idx(1, idx_in_warpgroup);
        const uint32_t wg_sync = warpgroup_idx ? NamedBarriers::wg1_sync : NamedBarriers::wg0_sync;
        Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(plan.bank.k[warpgroup_idx].data()), SmemLayoutK{});
        Tensor sP = make_tensor(make_smem_ptr(plan.p[warpgroup_idx].data()), SmemLayoutP{});
        Tensor sPt = make_tensor(make_smem_ptr(plan.p[warpgroup_idx].data()), SmemLayoutPTransposed{});
        Tensor rO = make_tensor<float>(Shape<Int<64>>{});
        Tensor rS = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_TOPK>, Int<H>>{});
        Tensor rP = make_fragment_like<bf16>(rS);

        int k_phase = 0, q_phase = 0;
        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < plan.liveRows; s_q_idx += gridDim.x) {
            const int length = indexed.length(s_q_idx);
            const int num_blocks = (length+B_TOPK-1)/B_TOPK;
            float rM[NUM_COLS], rL[NUM_COLS];
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                rM[s] = MAX_INIT_VAL;
                rL[s] = 0.0f;
            }
            cute::fill(rO, 0.0f);
            CUTE_UNROLL
            for (int i=0;i<64;++i) (warpgroup_idx==0 ? retainedO[i][idx_in_warpgroup] : tail[(i)*128+idx_in_warpgroup])=0;
            auto readO = [&](auto i) {
                constexpr int n=decltype(i)::value;
                if constexpr(n<64) return rO(n);
                else return (warpgroup_idx==0 ? retainedO[n-64][idx_in_warpgroup] : tail[(n-64)*128+idx_in_warpgroup]);
            };

            plan.bar_q_ready.wait(q_phase);
            q_phase ^= 1;
            if (warpgroup_idx >= num_blocks)
                plan.bar_q_free.arrive();

            CUTE_NO_UNROLL
            for (int block_idx = warpgroup_idx; block_idx < num_blocks; block_idx += 2) {
                // S^T = K Q^T
                CUTE_UNROLL
                for (int half = 0; half < 2; ++half) {
                    plan.bar_k_ready[warpgroup_idx][half].wait(k_phase);
                    CUTE_UNROLL
                    for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                        Tensor sK_tile = flat_divide(sK, Tile<Int<B_TOPK>, _64>{})(_, _, _0{}, tile_idx);
                        Tensor sQ_tile = flat_divide(sQ, Tile<Int<H>, _64>{})(_, _, _0{}, tile_idx);
                        gemm_ss(tile_idx == 0, TiledMMA_QK{}, sK_tile, sQ_tile, rS, idx_in_warpgroup);
                    }
                }
                warpgroup_commit_batch();
                warpgroup_wait<0>();
                if (block_idx + 2 >= num_blocks)
                    plan.bar_q_free.arrive();

                // Mask invalid keys (rows), scale, and reduce the column max over the 4 warps
                plan.bar_is_kv_valid_ready[warpgroup_idx].wait(k_phase);
                const bool is_valid0 = plan.is_kv_valid[warpgroup_idx][row0];
                const bool is_valid1 = plan.is_kv_valid[warpgroup_idx][row1];
                const float scale = params.sm_scale_div_log2;
                CUTE_UNROLL
                for (int s = 0; s < NUM_COLS; ++s) {
                    int i = (s/2)*4 + (s&1);
                    rS(i) = is_valid0 ? rS(i)*scale : -INFINITY;
                    rS(i+2) = is_valid1 ? rS(i+2)*scale : -INFINITY;
                    float cur_max = max(rS(i), rS(i+2));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 4));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 8));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 16));
                    if (lane_idx < 4)
                        plan.col_max[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = cur_max;
                }
                NamedBarrier::arrive_and_wait(128, wg_sync);

                float scale_for_o[NUM_COLS];
                CUTE_UNROLL
                for (int s = 0; s < NUM_COLS; ++s) {
                    const int col = get_col(s, idx_in_warpgroup);
                    float new_max = rM[s];
                    CUTE_UNROLL
                    for (int w = 0; w < 4; ++w)
                        new_max = max(new_max, plan.col_max[warpgroup_idx][w][col]);
                    scale_for_o[s] = exp2f(rM[s] - new_max);
                    rM[s] = new_max;

                    int i = (s/2)*4 + (s&1);
                    float p0 = exp2f(rS(i) - new_max), p1 = exp2f(rS(i+2) - new_max);
                    rL[s] = rL[s]*scale_for_o[s] + (p0 + p1);
                    rP(i) = (bf16)p0;
                    rP(i+2) = (bf16)p1;
                }

                // Save P^T (the previous PV has finished reading it), rescale O^T
                {
                    auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_QK{});
                    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
                    cute::copy(r2s_copy, thr_copy.retile_S(rP), thr_copy.partition_D(sPt));
                }
                fence_view_async_shared();
                CUTE_UNROLL
                for (int i = 0; i < size(rO); ++i)
                    rO(i) *= scale_for_o[get_col_slot(i)];
                // Also guarantees that all warps have read col_max before it is rewritten
                NamedBarrier::arrive_and_wait(128, wg_sync);

                // O^T += V^T P^T, one half of the value dims at a time so that the
                // first half of the buffer is released early
                auto pv = [&](auto chunk, auto data) {
                    constexpr int c=decltype(chunk)::value;
                    Tensor sVt = make_tensor(make_smem_ptr(plan.bank.k[warpgroup_idx].data()+c*(B_TOPK*D_V/4)),
                                               SmemLayoutHalfVt{});
                    auto vs=local_tile(sVt,Shape<Int<D_V/4>,Int<B_TOPK>>{},make_coord(0,0));
                    using Mma128=decltype(make_tiled_mma(GMMA::MMA_64x32x16_F32BF16BF16_SS<GMMA::Major::MN,GMMA::Major::K>{}));
                    auto acc = make_tensor(data,partition_fragment_C(Mma128{},Shape<Int<D_V/4>,Int<H>>{}).layout());
                    gemm_ss(false,Mma128{},vs,sP,acc,idx_in_warpgroup);
                    warpgroup_commit_batch();
                    warpgroup_wait<0>();
                };
                pv(Int<0>{},rO.data()); pv(Int<1>{},rO.data()+32);
                plan.bar_k_free[warpgroup_idx][0].arrive();
                auto staged = [&](auto chunk) {
                    constexpr int offset=(decltype(chunk)::value-2)*32;
                    auto last=make_tensor<float>(Shape<Int<32>>{});
                    CUTE_UNROLL
                    for(int i=0;i<32;++i) last(i)=(warpgroup_idx==0 ? retainedO[offset+i][idx_in_warpgroup] : tail[(offset+i)*128+idx_in_warpgroup])*scale_for_o[get_col_slot(i)];
                    pv(chunk,last.data());
                    CUTE_UNROLL
                    for(int i=0;i<32;++i) (warpgroup_idx==0 ? retainedO[offset+i][idx_in_warpgroup] : tail[(offset+i)*128+idx_in_warpgroup])=last(i);
                };
                staged(Int<2>{}); staged(Int<3>{});
                plan.bar_k_free[warpgroup_idx][1].arrive();

                k_phase ^= 1;
            }

            asm volatile("bar.sync 14, 384;" ::: "memory");
            // Reduce L over the threads of this warpgroup holding the same head column
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 4);
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 8);
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 16);
                if (lane_idx < 4) {
                    plan.col_sum[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = rL[s];
                    if (warp_in_wg == 0)
                        plan.final_max[warpgroup_idx][get_col(s, idx_in_warpgroup)] = rM[s];
                }
            }
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);

            // Merge the two partial softmax states; own_factors scales this warpgroup's O^T.
            // rO is only indexed with compile-time offsets below, otherwise it would be
            // demoted to local memory.
            float own_factors[NUM_COLS];
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                const int head = get_col(s, idx_in_warpgroup);
                const float m0 = plan.final_max[0][head], m1 = plan.final_max[1][head];
                const float m = max(m0, m1);
                float l0 = 0.0f, l1 = 0.0f;
                CUTE_UNROLL
                for (int w = 0; w < 4; ++w) {
                    l0 += plan.col_sum[0][w][head];
                    l1 += plan.col_sum[1][w][head];
                }
                const float scale0 = exp2f(m0 - m), scale1 = exp2f(m1 - m);
                const float l = l0*scale0 + l1*scale1;
                float attn_sink = params.attn_sink[head]*CUDART_L2E_F;
                float scale_factor = l == 0.0f ? 0.0f : 1.0f / (l + exp2f(attn_sink - m));    // The output should be 0 whatever attn_sink is
                own_factors[s] = (warpgroup_idx == 0 ? scale0 : scale1)*scale_factor;

            }

            // Warpgroup w keeps the value dims [w*256, w*256+256). The other half of
            // each partial O^T is handed over through the exchange buffer, in
            // accumulator order so that the thread with the same index reads it: WG1
            // writes first, then each WG0 thread reads its slots and refills them.
            float* exchange = plan.bank.partial.exchange;
            auto rOb = make_fragment_like<bf16>(partition_fragment_C(TiledMMA_PV{}, Shape<Int<D_V/2>, Int<H>>{}));
            auto put_peer_half = [&](auto wg) {
                constexpr int WG = decltype(wg)::value;
                cute::for_each(make_seq<HALF_O/2>{}, [&](auto pair) {
                    constexpr int i=decltype(pair)::value*2;
                    *reinterpret_cast<float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]) =
                        make_float2(readO(Int<(WG^1)*HALF_O + i>{})*own_factors[get_col_slot(i)], readO(Int<(WG^1)*HALF_O + i + 1>{})*own_factors[get_col_slot(i+1)]);
                });
            };
            auto merge_own_half = [&](auto wg) {
                constexpr int WG = decltype(wg)::value;
                cute::for_each(make_seq<HALF_O/2>{}, [&](auto pair) {
                    constexpr int i=decltype(pair)::value*2;
                    float2 peer = *reinterpret_cast<const float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]);
                    rOb(i) = (bf16)(readO(Int<WG*HALF_O + i>{})*own_factors[get_col_slot(i)] + peer.x);
                    rOb(i+1) = (bf16)(readO(Int<WG*HALF_O + i + 1>{})*own_factors[get_col_slot(i+1)] + peer.y);
                });
            };
            if (warpgroup_idx == 1)
                put_peer_half(Int<1>{});
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);
            if (warpgroup_idx == 0) {
                merge_own_half(Int<0>{});
                put_peer_half(Int<0>{});
            }
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);
            if (warpgroup_idx == 1)
                merge_own_half(Int<1>{});
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);

            // O^T -> sO [head][dim], reusing the exchange buffer
            {
                Tensor sOt = make_tensor(make_smem_ptr(plan.bank.o + warpgroup_idx*(D_V/2)), SmemLayoutOTransposed{});
                auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_PV{});
                ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
                cute::copy(r2s_copy, thr_copy.retile_S(rOb), thr_copy.partition_D(sOt));
            }
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);

            // `out` may be a head slice of a padded buffer, so index through the
            // output strides; the vector path additionally needs 16B-aligned rows.
            // The next query's epilogue only rewrites the buffer after its first
            // epilogue barrier, which both warpgroups reach after this store.
            const bf16* sO = plan.bank.o;
            for (int i=threadIdx.x; i<H*(D_V/8); i+=256) {
                const int h=i/(D_V/8), d=8*(i%(D_V/8));
                // The admitted K64 stripe has 4096 physical rows, including partial live replay.
                const size_t dst=(size_t(h/8)*4096+s_q_idx)*4096+(h%8)*512+d;
                *reinterpret_cast<uint4*>(params.out+dst)=*reinterpret_cast<const uint4*>(sO+h*O_LD+d);
            }
            asm volatile("bar.sync 14, 384;" ::: "memory");
        }
    } else {
        // Producer warpgroup
        constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128/GROUP_SIZE;
        constexpr int NUM_ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
        int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
        int group_idx = idx_in_warpgroup / GROUP_SIZE;

        bf16* my_sKV_base = &(make_tensor(make_smem_ptr(plan.bank.k[0].data()), SmemLayoutKTiles<1>{})(group_idx, idx_in_group*8));
        const bf16* my_gKV_base = params.kv + idx_in_group*8;
        int64_t cache_policy = createpolicy_evict_last();
        // The pinned decoded image and its 1024-byte records are 16-byte aligned.

        int free_phases = 0b11;    // Bit b: the phase to wait on bar_k_free[b][*]
        int q_free_phase = 0;
        bool is_first_query = true;

        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < plan.liveRows; s_q_idx += gridDim.x) {
            const int topk_length = indexed.length(s_q_idx);
            const int num_blocks = (topk_length+B_TOPK-1)/B_TOPK;
            const int first = indexed.raw_first(s_q_idx);

            // Q is free once both math warpgroups have issued their last QK of the previous query
            if (!is_first_query) {
                plan.bar_q_free.wait(q_free_phase);
                q_free_phase ^= 1;
            }
            is_first_query = false;
            load_q(indexed,plan.q.data(),s_q_idx,idx_in_warpgroup,plan.bar_q_ready);

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
                const int buf = block_idx & 1;
                int64_t token_offsets[NUM_ROWS_PER_GROUP];
                bool is_token_valid[NUM_ROWS_PER_GROUP];
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    int offs = block_idx*B_TOPK + local_row*NUM_GROUPS + group_idx;
                    int t=-1;
                    if (offs<topk_length) {
                        t=indexed.key(s_q_idx,offs,first);
                    }
                    is_token_valid[local_row] = t >= 0;
                    token_offsets[local_row] = is_token_valid[local_row] ? t*(int64_t)D_QK : 0;
                }

                CUTE_UNROLL
                for (int half = 0; half < 2; ++half) {
                    plan.bar_k_free[buf][half].wait((free_phases >> buf) & 1);
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                        CUTE_UNROLL
                        for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                            cp_async_cacheglobal_l2_prefetch_256B(
                                my_gKV_base + token_offsets[local_row] + tile_idx*64,
                                my_sKV_base + (buf*B_TOPK*D_QK + tile_idx*(B_TOPK*64) + local_row*NUM_GROUPS*64),
                                is_token_valid[local_row],
                                cache_policy
                            );
                        }
                    }
                    cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&plan.bar_k_ready[buf][half]));
                }
                free_phases ^= 1 << buf;

                // Valid mask
                // NOTE: The buffer being free implies that the masking of its previous block has finished
                if (idx_in_group == 0) {
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row)
                        plan.is_kv_valid[buf][local_row*NUM_GROUPS + group_idx] = is_token_valid[local_row];
                    plan.bar_is_kv_valid_ready[buf].arrive();
                }
            }
            asm volatile("bar.sync 14, 384;" ::: "memory");
            asm volatile("bar.sync 14, 384;" ::: "memory");
        }
    }
#else
    cuda_detail::invalidDeviceState();
#endif
}

};


} // namespace k64_sparse
