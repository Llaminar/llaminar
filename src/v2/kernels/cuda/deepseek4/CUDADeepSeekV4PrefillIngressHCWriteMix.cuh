#pragma once
/** @file CUDADeepSeekV4PrefillIngressHCWriteMix.cuh
 * @brief FFN HC write and attention mixer of a BF16 trunk in one pass over the residual streams.
 *
 * The separate phases read the 32 KB of a trunk row three times: once to update it and once for each of the two
 * 16-column tiles of the mixer. Here a CTA of 256 threads owns 64 rows and all four streams. Every new block of 64
 * columns goes to global memory and, through shared memory, straight into the products. Warpgroup g accumulates the
 * streams 2g and 2g+1, which is what the 128 registers of a CTA that shares its SM can hold.
 *
 * The trunk has the bits of hc_row::writeBF16(). The mixer adds ascending K16 steps within a stream and then the
 * streams as ((s0+s1)+s2)+s3; the operands are rounded as before. The post kernel has its own form with compensated
 * weights and 384 threads (CUDADeepSeekV4PrefillHCWriteMix.cuh).
 *
 * Included inside the anonymous ingress namespace after waitStage() and producePlane().
 */
namespace hc_write_mix
{
constexpr unsigned kStreams = 4, kHidden = 4096, kK = 64, kN = 24, kSlots = 2, kStages = kHidden / kK;

/** @brief One block of 64 columns for 64 rows and the matching mixer weights, in rows of 128 bytes (SW128). */
struct Slot
{
    std::uint16_t a[kStreams][64][kK];
    std::uint16_t b[kStreams][kN][kK];
};
static_assert(sizeof(Slot) % 1024u == 0u && kSlots * sizeof(Slot) <= kHopperIngressDynamicShared);
static_assert((kStages / kSlots) % 2u == 0u, "every tile leaves the barrier parities as it found them");

/** @brief The FFN block and the old streams of one 8-column word. */
struct Word
{
    uint4 own, peer, stream[kStreams];
};

/** @brief Word i (0 or 1) of this thread: 64 rows x 64 columns are 512 words. */
__device__ __forceinline__ void place(unsigned i, unsigned &row, unsigned &column)
{
    const unsigned word = threadIdx.x + Threads * i;
    row = word / 8u;
    column = (word % 8u) * 8u;
}

/** @param received The peer's half of the block, or null if the block is complete. Rows past the last live one repeat it. */
__device__ __forceinline__ Word request(const HCWriteArgs &h, const std::uint16_t *received, unsigned first, unsigned rows,
    unsigned d, unsigned i)
{
    unsigned r, c;
    place(i, r, c);
    const std::size_t row = min(first + r, rows - 1u), at = row * kHidden + d + c;
    Word w;
    w.own = *reinterpret_cast<const uint4 *>(reinterpret_cast<const std::uint16_t *>(h.block) + at);
    w.peer = received ? *reinterpret_cast<const uint4 *>(received + at) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
        w.stream[s] = *reinterpret_cast<const uint4 *>(hc_row::row16(h.trunk, row) + s * kHidden + d + c);
    return w;
}

__device__ __forceinline__ float4 widen4(uint2 w)
{
    return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
        __uint_as_float(w.y & 0xffff0000u));
}

/** @brief Publish the new streams of a word to the trunk and to the slot. request() read every old stream of it. */
__device__ __forceinline__ void write(const HCWriteArgs &h, bool halves, Slot &slot, unsigned first, unsigned rows, unsigned d,
    unsigned i, const Word &w)
{
    using ::llaminar2::cuda::inline_bank_sum::addPair;
    unsigned r, c;
    place(i, r, c);
    const unsigned row = first + r;
    const std::size_t valid = min(row, rows - 1u);
    const float *post = h.post + valid * kStreams, *comb = h.comb + valid * kStreams * kStreams;
    uint2 out[2][kStreams];
#pragma unroll
    for (unsigned p = 0; p < 2u; ++p) // Half a word at a time keeps the widened values within the register budget.
    {
        const auto part = [&](const uint4 &v) {
            uint2 x = p ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
            asm volatile("" : "+r"(x.x), "+r"(x.y) :: "memory"); // Widened here, not with the first half.
            return x;
        };
        const uint2 own = part(w.own), peer = part(w.peer);
        // A complete block is taken as it is: adding zero would turn a negative zero into a positive one.
        const float4 b = widen4(halves ? make_uint2(addPair(own.x, peer.x), addPair(own.y, peer.y)) : own);
        const float4 x0 = widen4(part(w.stream[0])), x1 = widen4(part(w.stream[1]));
        const float4 x2 = widen4(part(w.stream[2])), x3 = widen4(part(w.stream[3]));
#pragma unroll
        for (unsigned k = 0; k < kStreams; ++k)
        {
            const auto chain = [&](float v, float e0, float e1, float e2, float e3) {
                float y = post[k] * v;
                y = fmaf(comb[k], e0, y);
                y = fmaf(comb[4u + k], e1, y);
                y = fmaf(comb[8u + k], e2, y);
                return fmaf(comb[12u + k], e3, y);
            };
            const float y0 = chain(b.x, x0.x, x1.x, x2.x, x3.x), y1 = chain(b.y, x0.y, x1.y, x2.y, x3.y);
            const float y2 = chain(b.z, x0.z, x1.z, x2.z, x3.z), y3 = chain(b.w, x0.w, x1.w, x2.w, x3.w);
            out[p][k] = make_uint2(hc_row::roundPair(y0, y1), hc_row::roundPair(y2, y3));
        }
    }
#pragma unroll
    for (unsigned k = 0; k < kStreams; ++k)
    {
        uint4 v = make_uint4(out[0][k].x, out[0][k].y, out[1][k].x, out[1][k].y);
        if (row < rows) *reinterpret_cast<uint4 *>(hc_row::row16(h.trunk, row) + k * kHidden + d + c) = v;
        else v = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&slot.a[k][r][(c / 8u ^ (r & 7u)) * 8u]) = v;
    }
}

/** @brief One thread requests the rounded weights of the 64 columns at @p d of every stream. */
__device__ __forceinline__ void requestWeights(const CUtensorMap &map, Slot &slot, std::uint64_t *ready, unsigned d)
{
    if (threadIdx.x) return;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(sharedAddress(ready)), "r"(unsigned(sizeof(slot.b))) : "memory");
#pragma unroll 1
    for (unsigned s = 0; s < kStreams; ++s)
        SM90_TMA_LOAD_2D::copy(&map, ready, 0, &slot.b[s][0][0], int(s * kHidden + d), 0);
}

/** @brief Operand descriptor of 128-byte rows in SW128: groups of eight rows are 1024 bytes apart. */
__device__ __forceinline__ std::uint64_t descriptor(const void *rows, unsigned k)
{
    return std::uint64_t((sharedAddress(rows) + k * sizeof(std::uint16_t)) >> 4u) | (1ull << 16u) | (64ull << 32u) | (1ull << 62u);
}

/** @brief c[64][24] += a[64][16] * b[24][16]^T for the lanes of one warpgroup. */
__device__ __forceinline__ void product(float (&c)[12], std::uint64_t a, std::uint64_t b)
{
    asm volatile("{ .reg .pred p; setp.eq.b32 p, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]),
          "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
        : "l"(a), "l"(b));
}

/** @brief Bind the asynchronous accumulators to program order. */
__device__ __forceinline__ void hold(float (&c)[2][12])
{
#pragma unroll
    for (unsigned s = 0; s < 2u; ++s)
#pragma unroll
        for (unsigned i = 0; i < 12u; ++i) asm volatile("" : "+f"(c[s][i]) :: "memory");
}

/** @brief Wait for the committed products. */
__device__ __forceinline__ void await(float (&c)[2][12])
{
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    hold(c);
}

/**
 * @brief Update every live row of the trunk and publish the mixer output [rows][24].
 * @param map Rounded weights [24][16384] in boxes of 24 x 64.
 * @param storage CTA storage of kSlots slots, aligned to 1024 bytes.
 */
__device__ __forceinline__ void project(const HCWriteArgs &h, const std::uint16_t *received, const CUtensorMap &map, float *output,
    unsigned rows, unsigned char *storage, std::uint64_t *ready)
{
    if (h.hc != int(kStreams) || h.hidden != int(kHidden) || h.trunk != h.output ||
        ((reinterpret_cast<std::uintptr_t>(h.block) | reinterpret_cast<std::uintptr_t>(h.trunk) |
            reinterpret_cast<std::uintptr_t>(received)) & 15u))
        cuda_detail::invalidDeviceState();
    auto *const slots = reinterpret_cast<Slot *>(storage);
    const unsigned group = threadIdx.x / 128u, lane = threadIdx.x % 128u;
    if (!threadIdx.x)
    {
#pragma unroll
        for (unsigned i = 0; i < kSlots; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned first = blockIdx.x * 64u; first < rows; first += gridDim.x * 64u)
    {
        float acc[2][12]{};
        requestWeights(map, slots[0], ready, 0u);
        requestWeights(map, slots[1], ready + 1, kK);
#pragma unroll 1
        for (unsigned c = 0; c < kStages; ++c)
        {
            // The products of block c-2 read this slot last. Both warpgroups awaited them before the join of block c-1.
            const unsigned own = c & 1u, other = own ^ 1u, d = c * kK;
            Slot &slot = slots[own];
#pragma unroll 1
            for (unsigned i = 0; i < 2u; ++i)
            {
                const Word word = request(h, received, first, rows, d, i);
                write(h, received != nullptr, slot, first, rows, d, i, word);
            }
            if (c) await(acc);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (c && c + 1u < kStages) requestWeights(map, slots[other], ready + other, d + kK);
            waitStage(ready + own, (c >> 1u) & 1u);
            hold(acc);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (unsigned s = 0; s < 2u; ++s)
#pragma unroll
                for (unsigned k = 0; k < kK; k += 16u)
                    product(acc[s], descriptor(&slot.a[2u * group + s], k), descriptor(&slot.b[2u * group + s], k));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        }
        await(acc);
        __syncthreads();
        // The second warpgroup hands its two streams over; both hold the same cells of the tile.
        auto *const passed = reinterpret_cast<float (*)[12][128]>(storage);
        static_assert(2u * 12u * 128u * sizeof(float) <= sizeof(Slot::a));
        if (group)
#pragma unroll
            for (unsigned s = 0; s < 2u; ++s)
#pragma unroll
                for (unsigned e = 0; e < 12u; ++e) passed[s][e][lane] = acc[s][e];
        __syncthreads();
        const unsigned warp = lane / 32u, t0 = lane % 4u, t1 = (lane % 32u) / 4u;
        if (!group)
#pragma unroll
            for (unsigned e = 0; e < 12u; ++e)
            {
                const unsigned n = 2u * t0 + (e & 1u) + 8u * (e >> 2u), row = first + 16u * warp + t1 + 8u * ((e >> 1u) & 1u);
                if (row < rows)
                    output[std::size_t(row) * kN + n] = ((acc[0][e] + acc[1][e]) + passed[0][e][lane]) + passed[1][e][lane];
            }
        __syncthreads();
    }
    if (!threadIdx.x)
#pragma unroll
        for (unsigned i = 0; i < kSlots; ++i)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready + i)) : "memory");
    __syncthreads();
}
} // namespace hc_write_mix
