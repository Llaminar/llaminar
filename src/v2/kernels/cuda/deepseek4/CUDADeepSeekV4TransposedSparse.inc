/** @file sw_sparse.inc
 * @brief Transposed sparse attention: one CTA per query row, all 32 local heads, WGMMA in transposed form.
 *
 * The gathered BF16 key tile [64 keys][512 dims] is written once per tile in the SW128 layout. Read
 * K-major it is the A operand of S^T = K Q^T (M = keys, N = heads, K = dims); read MN-major it is the
 * A operand of O^T = V^T P^T (M = dims, N = heads, K = keys). Both views address identical bytes, so
 * one gather serves QK and PV and each record is copied once per row instead of once per head group.
 *
 * Warpgroup 0 owns the scores, the online softmax and dims [0, 64*kScoreValueTiles); warpgroup 1 owns
 * the remaining dims. Per 64-key tile the CTA joins three times: keys ready, P ready, keys retired.
 *
 * Arithmetic contract (unchanged operands, different association): Q and K/V are BF16, scores and
 * outputs accumulate in FP32, P is rounded to BF16 for PV while the denominator keeps FP32 p, the
 * softmax is seeded with the sink (m = sink, l = 1). Reduction trees are fixed.
 *
 * Each BF16 query occupies the leading half of its original FP32 head slot.
 */
namespace sw
{
using namespace cute;
using E = cute::bfloat16_t;
inline constexpr int kKeys = 64, kHeads = 32, kDim = 512, kNope = 448, kWG = 128, kThreads = 256;
inline constexpr int kScoreValueTiles = 4; ///< Dim tiles accumulated by the score warpgroup.
inline constexpr unsigned kKeyBytes = kKeys * kDim * 2u, kQBlockBytes = kHeads * 128u, kPBytes = kHeads * 128u;
using KAtom = SM90::GMMA::Layout_K_SW128_Atom<E>;
using MNAtom = SM90::GMMA::Layout_MN_SW128_Atom<E>;
using KeysQK = decltype(tile_to_shape(KAtom{}, Shape<_64, _512>{}));
using KeysPV = decltype(tile_to_shape(MNAtom{}, Shape<_512, _64>{}, Step<_2, _1>{}));
using HeadTile = decltype(tile_to_shape(KAtom{}, Shape<_32, _64>{})); ///< B[head][64 of K]: one Q block or P.
using QK = SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<SM90::GMMA::Major::K, SM90::GMMA::Major::K>;
using PV = SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<SM90::GMMA::Major::MN, SM90::GMMA::Major::K>;

/** @brief One query row. Key order is raw window first, then compressed. */
struct Row
{
    const std::uint16_t *query;      ///< [32][512] BF16, 16-byte aligned.
    const std::uint8_t *raw;         ///< rawCount contiguous decoded records of 1024 B.
    const std::uint8_t *compressed;  ///< Decoded pool, 1024 B records.
    const std::int32_t *selected;    ///< [total-rawCount] ids, or null for the identity.
    const float *sinks;              ///< [32].
    int rawCount, total, visible;
    float scale;
    const void *map;                 ///< Descriptors::decodedKeys.
    int rawIndex;                    ///< Record index of raw in the decoded image.
};

/** @brief CTA-shared softmax state: the CTA has a 128-register budget, so nothing row-wide stays in registers. */
struct State
{
    Row row;              ///< Written by thread 0 before the row's first join.
    float peak[2][32];    ///< Running max per head; tile t reads [t&1] and writes [~t&1].
    float sum[4][32];     ///< Running denominator per score warp and head.
    float4 logits[4][128]; ///< Paired heads for two keys per vector.
    float correction[32]; ///< exp(previous max - new max) of the current tile.
    std::uint8_t valid[64];
    std::uint16_t *dst[kHeads];
    std::uint64_t arrived; ///< Completes one phase per tile that comes in boxes.
    unsigned phase;
};

/** @brief CTA scratch. Every operand base is 1024-byte aligned so the SW128 XOR is base-relative. */
struct Scratch
{
    std::uint8_t *keys;  ///< kKeyBytes.
    std::uint8_t *qLow;  ///< Q blocks 0..3 (4 * kQBlockBytes).
    std::uint8_t *qHigh; ///< Q blocks 4..7.
    std::uint8_t *p;     ///< kPBytes.
    State *state;
    __device__ __forceinline__ std::uint8_t *q(int block) const { return block < 4 ? qLow + block * kQBlockBytes : qHigh + (block - 4) * kQBlockBytes; }
};

__device__ __forceinline__ unsigned shared32(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void join(unsigned id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }

/** @brief Copy the row's BF16 queries into the eight K64 blocks; the first gather's wait retires them. */
__device__ __forceinline__ void stageQuery(const Scratch &s)
{
    const auto *const query = reinterpret_cast<const std::uint8_t *>(s.state->row.query);
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j)
    {
        const unsigned sector = cuda::pre_attention::thread() + 256u * j, h = sector / 64u, c = sector % 64u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(shared32(s.q(static_cast<int>(c / 8u)) + h * 128u + (((c % 8u) ^ (h & 7u)) << 4u))), "l"(query + h * (kDim * sizeof(float)) + c * 16u) : "memory");
    }
}

__device__ __forceinline__ unsigned swTid() {
    unsigned t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t;
}
/** @brief Records of a tile that are 64 neighbours in the image: whole tiles of the raw window or of an exhaustive compressed range.
 * @return The first record index, or -1 when the tile has to be gathered. */
__device__ __forceinline__ int neighbours(const Row &row, int tile)
{
    if (tile + kKeys <= row.rawCount) return row.rawIndex + tile;
    if (!row.selected && tile >= row.rawCount && tile + kKeys <= row.total) return tile - row.rawCount;
    return -1;
}

/** @brief Fetch such a tile as eight boxes of 64 keys by 64 dims, which arrive in the SW128 layout. */
__device__ __forceinline__ void fetchBoxes(const Scratch &s, int first)
{
    asm volatile("cp.async.commit_group;" ::: "memory"); // The query copies of a new row: gather() is not there to close their group.
    const unsigned t = swTid(), barrier = shared32(&s.state->arrived);
    if (t % 4u == 0u) s.state->valid[t / 4u] = 1u;
    if (t == 0u) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(barrier), "r"(kKeyBytes) : "memory");
    if (t % 32u == 0u)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
            :: "r"(shared32(s.keys) + (t / 32u) * 8192u), "l"(s.state->row.map), "r"(barrier), "r"(static_cast<int>(t / 32u) * 64), "r"(first) : "memory");
    const unsigned parity = s.state->phase & 1u;
    unsigned done = 0u;
    do asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(barrier), "r"(parity) : "memory");
    while (!done);
}

/** @brief Issue one 64-key tile: four threads per key, sixteen 16-byte sectors each. */
__device__ __forceinline__ void gather(const Scratch &s, int tile)
{
    const Row &row = s.state->row;
    const unsigned gid = swTid(), key = gid / 4u, part = gid % 4u;
    const int index = tile + static_cast<int>(key);
    const std::uint8_t *source = nullptr;
    if (index < row.rawCount) source = row.raw + std::size_t(index) * 1024u;
    else if (index < row.total)
    {
        const int position = index - row.rawCount;
        const int id = row.selected ? row.selected[position] : position;
        if (id >= row.visible) invalidDeviceState();
        if (id >= 0) source = row.compressed + std::size_t(id) * 1024u;
    }
    if (part == 0u) s.state->valid[key] = source != nullptr;
    const unsigned dst = shared32(s.keys) + key * 128u; // 32-bit shared addresses: the CTA has a 128-register budget
#pragma unroll
    for (unsigned i = 0; i < 16u; ++i)
    {
        const unsigned sector = part + 4u * i, to = (sector / 8u) * 8192u + (((sector % 8u) ^ (key & 7u)) << 4u);
        // An absent key must be +0: PV multiplies it by a zero probability.
        if (source) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + to), "l"(source + sector * 16u) : "memory");
        else *reinterpret_cast<uint4 *>(s.keys + key * 128u + to) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

/** @brief S^T[key][head] over all 512 dims. */
template<class Fragment>
__device__ __forceinline__ void score(const Scratch &s, unsigned lane, Fragment &acc)
{
    const auto mma = make_tiled_mma(QK{});
    const auto thr = mma.get_slice(lane);
    auto a = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.keys)), KeysQK{});
    const auto fa = thr.make_fragment_A(thr.partition_A(a));
    clear(acc);
    warpgroup_fence_operand(acc);
    warpgroup_arrive();
#pragma unroll
    for (int block = 0; block < 8; ++block)
    {
        auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.q(block))), HeadTile{});
        const auto fb = thr.make_fragment_B(thr.partition_B(b));
#pragma unroll
        for (int k = 0; k < 4; ++k) cute::gemm(mma, fa(_, _, 4 * block + k), fb(_, _, k), acc);
    }
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    warpgroup_fence_operand(acc);
}

/** @brief O^T[dim][head] += V^T P^T for Count dim tiles starting at First, after the softmax rescale. */
template<int First, int Count, class Fragment>
__device__ __forceinline__ void value(const Scratch &s, unsigned lane, Fragment (&o)[Count])
{
    const auto mma = make_tiled_mma(PV{});
    const auto thr = mma.get_slice(lane);
    auto a = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.keys)), KeysPV{});
    auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.p)), HeadTile{});
    const auto fa = thr.make_fragment_A(thr.partition_A(a));
    const auto fb = thr.make_fragment_B(thr.partition_B(b));
    const unsigned t0 = lane % 4u;
#pragma unroll
    for (int c = 0; c < 8; ++c)
    {
        const float f = s.state->correction[2u * t0 + (c & 1) + 8u * (c >> 1)];
#pragma unroll
        for (int m = 0; m < Count; ++m)
        {
            o[m]((c & 1) + 4 * (c >> 1)) *= f;
            o[m]((c & 1) + 4 * (c >> 1) + 2) *= f;
        }
    }
#pragma unroll
    for (int m = 0; m < Count; ++m) warpgroup_fence_operand(o[m]);
    warpgroup_arrive();
#pragma unroll
    for (int m = 0; m < Count; ++m)
#pragma unroll
        for (int k = 0; k < 4; ++k) cute::gemm(mma, fa(_, First + m, k), fb(_, _0{}, k), o[m]);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
#pragma unroll
    for (int m = 0; m < Count; ++m) warpgroup_fence_operand(o[m]);
}

/** @brief Permutation of the 32-byte output groups of a head inside the retired key tile. */
__device__ __forceinline__ unsigned outputSwizzle(unsigned head) { return (head >> 1u) & 3u; }

/** @brief Normalize and de-rotate the accumulators, then store eight neighbouring dims at a time. Lane (warp, t0, t1) holds heads
 * 2*t0 + (c&1) + 8*(c>>1) and dims 64*(First+m) + 16*warp + t1 + 8*v; the pair partner is lane ^ 4. The accumulator layout alone
 * would only give pairs, and scattered 4-byte global stores took as long as a whole key tile. The caller joined the CTA after the
 * last value product, so the key tile is free. */
template<int First, int Count, class Fragment, class Frequency, class Store>
__device__ __forceinline__ void publishDirect(const Scratch &s, unsigned lane, Fragment (&o)[Count], int position,
    Frequency frequency, Store store)
{
    const unsigned warp = lane / 32u, t0 = lane % 4u, t1 = (lane % 32u) / 4u;
    float cs[2] = {1.0f, 1.0f}, sn[2] = {0.0f, 0.0f};
    if constexpr (64 * (First + Count - 1) >= kNope)
    {
#pragma unroll
        for (int v = 0; v < 2; ++v)
        {
            const int d = 64 * (First + Count - 1) + 16 * static_cast<int>(warp) + static_cast<int>(t1 & ~1u) + 8 * v;
            const float angle = static_cast<float>(position) * frequency((d - kNope) / 2);
            cs[v] = cosf(angle);
            sn[v] = -sinf(angle);
        }
    }
    // Normalized FP32 outputs [head][dim] go to the retired key tile first. A warp stores four heads at a time, 4 KB apart, so the
    // 32-byte group index is permuted by the head pair: without that all four would meet in the same banks.
    static_assert(kHeads * kDim * sizeof(float) == kKeyBytes);
    const unsigned out = shared32(s.keys);
#pragma unroll
    for (int c = 0; c < 8; ++c)
    {
        const int head = static_cast<int>(2u * t0) + (c & 1) + 8 * (c >> 1);
        const float denom = (s.state->sum[0][head] + s.state->sum[1][head]) + (s.state->sum[2][head] + s.state->sum[3][head]);
#pragma unroll
        for (int m = 0; m < Count; ++m)
#pragma unroll
            for (int v = 0; v < 2; ++v)
            {
                float mine = o[m]((c & 1) + 4 * (c >> 1) + 2 * v) / denom;
                if (64 * (First + m) >= kNope)
                {
                    const float other = __shfl_xor_sync(0xffffffffu, mine, 4);
                    mine = t1 & 1u ? other * sn[v] + mine * cs[v] : mine * cs[v] - other * sn[v];
                }
                const unsigned group = 8u * static_cast<unsigned>(First + m) + 2u * warp + static_cast<unsigned>(v);
                asm volatile("st.shared.f32 [%0], %1;" :: "r"(out + static_cast<unsigned>(head) * 2048u + ((group ^ outputSwizzle(static_cast<unsigned>(head))) << 5u) + t1 * 4u), "f"(mine) : "memory");
            }
    }
    __syncthreads(); // Both warpgroups own disjoint dims of every head.
#pragma unroll 1
    for (unsigned i = swTid(); i < kHeads * kDim / 8u; i += kThreads)
    {
        const unsigned head = i / 64u, group = i % 64u, from = out + head * 2048u + ((group ^ outputSwizzle(head)) << 5u);
        float4 x, y;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x.x),"=f"(x.y),"=f"(x.z),"=f"(x.w) : "r"(from) : "memory");
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(y.x),"=f"(y.y),"=f"(y.z),"=f"(y.w) : "r"(from + 16u) : "memory");
        store(static_cast<int>(head), static_cast<int>(group * 8u), x, y);
    }
    // The next row's boxes overwrite these words through the async proxy: order the plain stores and loads before them.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

/** @brief Transpose the score fragment into four-head warp ownership. Each word contains a pair
 * of heads for keys (k,k+8). The low three vector address bits permute all eight banks both
 * across the writer's consecutive (k,t0) pairs and across the reader's consecutive k. */
__device__ __forceinline__ unsigned scoreWord(unsigned k, unsigned t0)
{
    return 4u*k + (t0 ^ ((k >> 1u) & 3u));
}

template<class Fragment>
__device__ __forceinline__ void shareScores(const Scratch &s, unsigned lane, const Fragment &acc)
{
    const unsigned i = scoreWord(lane/4u, lane%4u);
#pragma unroll
    for (int j=0;j<4;++j)
        s.state->logits[j][i] = make_float4(acc(4*j),acc(4*j+1),acc(4*j+2),acc(4*j+3));
}

/** @brief Maximum over the warp for four values per lane, known to every lane afterwards. The lanes split the four values by halving
 * (strides 1 and 2), finish one value each (strides 4, 8, 16) and hand the results back: 9 shuffles instead of 20. */
__device__ __forceinline__ void allMax(float (&x)[4], unsigned k)
{
    const bool odd=k&1u, high=k&2u;
    // stride 1: even lanes keep values 0 and 2, odd lanes 1 and 3
    float p=fmaxf(odd ? x[1] : x[0],__shfl_xor_sync(0xffffffffu,odd ? x[0] : x[1],1));
    float q=fmaxf(odd ? x[3] : x[2],__shfl_xor_sync(0xffffffffu,odd ? x[2] : x[3],1));
    // stride 2: lanes with bit 1 clear keep the lower one
    float m=fmaxf(high ? q : p,__shfl_xor_sync(0xffffffffu,high ? p : q,2)); // lane k holds value k%4
#pragma unroll
    for (unsigned stride=4;stride<32;stride*=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,stride));
    const float other=__shfl_xor_sync(0xffffffffu,m,2);
    p=high ? other : m; q=high ? m : other; // values (k&1) and (k&1)+2
    const float p1=__shfl_xor_sync(0xffffffffu,p,1), q1=__shfl_xor_sync(0xffffffffu,q,1);
    x[0]=odd ? p1 : p; x[1]=odd ? p : p1; x[2]=odd ? q1 : q; x[3]=odd ? q : q1;
}

/** @brief Sum of value k%4 over the eight lanes of k/8, as ((0+1)+(2+3))+((4+5)+(6+7)). */
__device__ __forceinline__ float foldEight(const float (&x)[4], unsigned k)
{
    const bool odd=k&1u, high=k&2u;
    const float p=(odd ? x[1] : x[0])+__shfl_xor_sync(0xffffffffu,odd ? x[0] : x[1],1);
    const float q=(odd ? x[3] : x[2])+__shfl_xor_sync(0xffffffffu,odd ? x[2] : x[3],1);
    const float m=(high ? q : p)+__shfl_xor_sync(0xffffffffu,high ? p : q,2);
    return m+__shfl_xor_sync(0xffffffffu,m,4);
}

__device__ __forceinline__ void localSoftmax(const Scratch &s, unsigned parity)
{
    State &st = *s.state;
    const unsigned sid=swTid(), w=sid/32u, k=sid%32u, t0=w%4u, key=16u*(k/8u)+k%8u;
    const bool live0=st.valid[key], live1=st.valid[key+8u];
    const float scale=st.row.scale;
    const unsigned h0=16u*(w/4u)+2u*t0;
    float a[4],b[4],peak[4],fold[4];
#pragma unroll
    for (int i=0;i<2;++i)
    {
        const float4 x=st.logits[2u*(w/4u)+i][scoreWord(k,t0)];
        a[2*i]=live0 ? x.x*scale : -FLT_MAX;
        a[2*i+1]=live0 ? x.y*scale : -FLT_MAX;
        b[2*i]=live1 ? x.z*scale : -FLT_MAX;
        b[2*i+1]=live1 ? x.w*scale : -FLT_MAX;
    }
#pragma unroll
    for (int c=0;c<4;++c) peak[c]=fmaxf(a[c],b[c]);
    allMax(peak,k);
#pragma unroll
    for (int c=0;c<4;++c)
    {
        const unsigned head=h0+(c&1)+8*(c>>1);
        const float before=st.peak[parity][head], next=fmaxf(before,peak[c]);
        const float p0=live0 ? expf(a[c]-next) : 0.f, p1=live1 ? expf(b[c]-next) : 0.f;
        auto *const to=s.p+head*128u;
        *reinterpret_cast<std::uint16_t *>(to+(((key>>3u)^(head&7u))<<4u)+(key&7u)*2u)=qat::encodeBF16(p0);
        *reinterpret_cast<std::uint16_t *>(to+((((key>>3u)+1u)^(head&7u))<<4u)+(key&7u)*2u)=qat::encodeBF16(p1);
        fold[c]=p0+p1;
        peak[c]=expf(before-next);
        if (k==0u) {st.peak[parity^1u][head]=next;st.correction[head]=peak[c];}
    }
    const float total=foldEight(fold,k);
    if (k%8u<4u)
    {
        const unsigned c=k%4u, head=h0+(c&1u)+8u*(c>>1u);
        st.sum[k/8u][head]=st.sum[k/8u][head]*(c&2u ? (c&1u ? peak[3] : peak[2]) : (c&1u ? peak[1] : peak[0]))+total;
    }
}

/** @brief Whole row for one warpgroup role. Both roles execute the same CTA joins. The caller has
 * published State::row, seeded peak[0] with the sinks and sum with {1,0,0,0}, and joined the CTA. */
template<bool Score, class Frequency, class Store>
__device__ __forceinline__ void attend(const Scratch &s, unsigned lane, int position, Frequency frequency, Store store)
{
    constexpr int First = Score ? 0 : kScoreValueTiles, Count = Score ? kScoreValueTiles : 8 - kScoreValueTiles;
    using OFragment = decltype(make_tensor<float>(Shape<_16>{})); // one 64-dim x 32-head C fragment
    stageQuery(s); // Before any accumulator is live.
    OFragment o[Count];
#pragma unroll
    for (int m = 0; m < Count; ++m) clear(o[m]);
#pragma unroll 1
    for (int tile = 0; tile < s.state->row.total; tile += kKeys)
    {
        const int boxes = neighbours(s.state->row, tile);
        if (boxes >= 0) fetchBoxes(s, boxes); else gather(s, tile);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (boxes >= 0 && swTid() == 0u) ++s.state->phase; // Every thread has read its parity before the join.
        if constexpr (Score)
        {
            auto acc = partition_fragment_C(make_tiled_mma(QK{}), Shape<_64, _32>{});
            static_assert(size(acc) == 16);
            score(s, lane, acc);
            shareScores(s,swTid()%128u,acc);
        }
        __syncthreads();
        localSoftmax(s, static_cast<unsigned>(tile / kKeys) & 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        value<First, Count>(s, swTid()%128u, o);
        __syncthreads();
    }
    publishDirect<First, Count>(s, swTid()%128u, o, position, frequency, store);
    __syncthreads();
}

/** @brief Seed one row's shared state; every thread calls it, then the CTA joins. */
__device__ __forceinline__ void begin(const Scratch &s, const Row &row)
{
    if (cuda::pre_attention::thread() == 0u) s.state->row = row;
    if (cuda::pre_attention::thread() < 32u) s.state->peak[0][cuda::pre_attention::thread()] = row.sinks[cuda::pre_attention::thread()];
    if (cuda::pre_attention::thread() < 128u) s.state->sum[cuda::pre_attention::thread() / 32u][cuda::pre_attention::thread() % 32u] = cuda::pre_attention::thread() < 32u ? 1.0f : 0.0f;
    __syncthreads();
}
} // namespace sw

/** @brief Engine binding of the transposed sparse body for the resident counted-TP prefill program. */
template<bool Joined = false, class Publication>
__device__ __forceinline__ void swSparseAttentionBody(const CountedPredecodedSparseArgs &a, Publication publish, unsigned char *aligned, const CUtensorMap &keys)
{
    constexpr int groups = 1; // One CTA owns all 32 heads of a live row.
    if (a.heads != sw::kHeads || a.format.headDim != sw::kDim || a.rope.ropeDim != sw::kDim - sw::kNope || a.ratio < 0 ||
        (a.ratio == 0) != (a.access == CompressedAccess::None) ||
        a.layout.rowBytes() != 1024u || blockDim.x != sw::kThreads) invalidDeviceState();
    const int live = liveRows(a.extent);
    if (live <= 0 || static_cast<unsigned>(live) > a.layout.chunkCapacity()) invalidDeviceState();
    const int first = contiguousStart(a.positions, live - 1);
    const auto work = prefillDecodedKVWork(first, live, a.ratio, a.window);
    if (work.compressed > a.layout.poolRows() || work.total() > a.layout.totalRows() ||
        cuda::pre_attention::stride() != (Joined ? a.residentGrid : prefillDecodedKVGrid(work, groups, kWarps, a.residentGrid))) invalidDeviceState();
    decodeSparseOperands(a, first, work);
    asm volatile("fence.proxy.async.global;" ::: "memory"); // Boxes read the image through the async proxy.
    cooperative_groups::this_grid().sync();
    // A joined launch overlays its retired ingress ring. The standalone sparse grid uses
    // its original smaller dynamic allocation and owns the trailing planes statically.
    const sw::Scratch s = [&] {
        if constexpr (Joined)
        {
            constexpr unsigned high = sw::kKeyBytes + 4 * sw::kQBlockBytes;
            constexpr unsigned prob = high + 4 * sw::kQBlockBytes, state = prob + sw::kPBytes;
            static_assert(high%1024 == 0 && prob%1024 == 0 && state%alignof(sw::State) == 0);
            static_assert(state + sizeof(sw::State) <= cuda::pre_attention::kDynamicBytes);
            return sw::Scratch{aligned, aligned + sw::kKeyBytes, aligned + high, aligned + prob,
                reinterpret_cast<sw::State *>(aligned + state)};
        }
        else
        {
            __shared__ __align__(1024) unsigned char qHigh[4 * sw::kQBlockBytes];
            __shared__ __align__(1024) unsigned char probabilities[sw::kPBytes];
            __shared__ sw::State state;
            return sw::Scratch{aligned, aligned + sw::kKeyBytes, qHigh, probabilities, &state};
        }
    }();
    auto &state = *s.state;
    if (cuda::pre_attention::thread() == 0u)
    {
        state.phase = 0u;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sw::shared32(&state.arrived)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int publishedRawFirst = first - static_cast<int>(work.carry);
    const auto *const image = reinterpret_cast<const std::uint8_t *>(a.decoded);
    const auto *const publishedRaw = image + std::size_t(work.rawBase()) * 1024u;
    for (int r = static_cast<int>(cuda::pre_attention::block()); r < live; r += static_cast<int>(cuda::pre_attention::stride()))
    {
        const int start = contiguousStart(a.positions, r), pos = start + r;
        const auto span = imageSpanExtent(a.tokens, live, r, a.imageIds);
        const int rawFirst = max(0, pos - max(a.window - 1, span.left));
        const int rawCount = pos + span.right - rawFirst + 1;
        const int visible = a.ratio ? (pos + 1) / a.ratio : 0;
        int compCount = 0;
        if (a.access == CompressedAccess::All) compCount = visible;
        else if (a.access == CompressedAccess::Selected) compCount = min(a.topK, visible);
        if (rawFirst < publishedRawFirst || rawCount <= 0 || rawFirst + rawCount - 1 >= start + live) invalidDeviceState();
        const sw::Row row{reinterpret_cast<const std::uint16_t *>(a.query + std::size_t(r) * sw::kHeads * sw::kDim),
            publishedRaw + std::size_t(rawFirst - publishedRawFirst) * 1024u, image,
            a.stripeDegree ? ShortlistStripe::make(a.stripeDegree,0u,a.extent.rows,start,live).ids(r,a.selected,a.rankMajor)
                : a.access == CompressedAccess::Selected ? a.selected + std::size_t(r) * a.topK : nullptr,
            a.sinks, rawCount, rawCount + compCount, visible, a.scale, &keys, static_cast<int>(work.rawBase()) + rawFirst - publishedRawFirst};
        const auto frequency = [&](int pair) { return math::ropeFrequency(a.rope, pair); };
        if (cuda::pre_attention::thread() < sw::kHeads) state.dst[cuda::pre_attention::thread()] = publish.head(a, r, cuda::pre_attention::thread(), sw::kDim);
        const auto store = [&](int h, int d, float4 low, float4 high) { publish.octet(state.dst[h], d, low, high); };
        sw::begin(s, row);
        if (cuda::pre_attention::thread() < sw::kWG) sw::attend<true>(s, cuda::pre_attention::thread(), pos, frequency, store);
        else sw::attend<false>(s, cuda::pre_attention::thread() - sw::kWG, pos, frequency, store);
    }
    __syncthreads();
    if (cuda::pre_attention::thread() == 0u) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sw::shared32(&state.arrived)) : "memory");
}
