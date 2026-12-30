/**
 * @file CUDAPagedAttentionBody.cuh
 * @brief Attention of up to sixteen queries that share one KV head, over pages in any order.
 *
 * A block holds 128 lanes. Each of its four warps owns a quarter of the head width.
 * Keys and values arrive in tiles of 16 rows in shared memory. Scores and
 * weighted values are tensor core products with FP32 accumulation. A query and its
 * weights are split into a half and the rest of it, so that rounding them to 16
 * bits loses nothing that FP32 would keep.
 *
 * A query sees keys up to its own position. A key beyond it has weight zero and
 * does not touch the running maximum. So a query gets the same bytes beside longer
 * and shorter ones, and it does not matter whether the other queries are heads of
 * its row or rows of its head.
 *
 * Q8_1 and TurboQuant store rotated vectors. A rotation is linear, so the block
 * rotates its queries and the finished sums, never the history.
 */
#pragma once

#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/common/PagedAttentionGeometry.h"
#include "tensors/BlockStructures.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <utility>

namespace llaminar2::cuda::paged
{
using namespace llaminar2::paged_attention;

inline constexpr int kLanes = 128;
/** Left to itself, ptxas aims for as many blocks as the shared memory allows and then spills registers. */
inline constexpr int kBlocksPerSM = 2;
inline constexpr int kTileKeys = 16;

/** @brief What the tensor cores multiply for a codec. */
template <Codec C> struct Operand
{
    static constexpr bool kBF16 = C == Codec::BF16;
    static constexpr bool kDirect = C == Codec::FP16 || C == Codec::BF16; ///< Page bytes are the operand.
    static constexpr bool kSplit = C == Codec::FP32;                      ///< An element needs two 16-bit values.
};

template <int N, class Fn> __device__ __forceinline__ void repeat(Fn &&fn)
{
    [&]<int... I>(std::integer_sequence<int, I...>) { (fn.template operator()<I>(), ...); }(std::make_integer_sequence<int, N>{});
}

template <bool BF16> __device__ __forceinline__ std::uint32_t packPair(float a, float b)
{
    std::uint32_t bits;
    if constexpr (BF16) { const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b); memcpy(&bits, &pair, 4); }
    else { const __half2 pair = __floats2half2_rn(a, b); memcpy(&bits, &pair, 4); }
    return bits;
}
template <bool BF16> __device__ __forceinline__ float2 unpackPair(std::uint32_t bits)
{
    if constexpr (BF16) { __nv_bfloat162 pair; memcpy(&pair, &bits, 4); return __bfloat1622float2(pair); }
    else { __half2 pair; memcpy(&pair, &bits, 4); return __half22float2(pair); }
}
/** @brief Two values as a rounded pair and the pair of what rounding left. */
template <bool BF16> __device__ __forceinline__ void splitPair(float a, float b, std::uint32_t &high, std::uint32_t &low)
{
    high = packPair<BF16>(a, b);
    const float2 back = unpackPair<BF16>(high);
    low = packPair<BF16>(a - back.x, b - back.y);
}

/** @brief One m16n8k16 product, added to an FP32 accumulator. */
template <bool BF16>
__device__ __forceinline__ void multiplyAdd(float &c0, float &c1, float &c2, float &c3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t b0, std::uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (BF16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/** @brief Shared tiles. An element that needs two 16-bit values has a second plane. */
template <Codec C, int Width>
struct Tiles
{
    // With two stages the next tile arrives while this one is used. Codecs that decode have one:
    // their lanes wait for the bytes anyway.
    static constexpr int kStages = Operand<C>::kDirect ? 2 : 1;
    static constexpr int kPlanes = Operand<C>::kSplit ? 2 : 1;
    static constexpr int kStride = Width + 8; ///< Keeps the rows of one matrix load in different banks.
    alignas(16) std::uint16_t key[kStages][kPlanes][kTileKeys][kStride];
    alignas(16) std::uint16_t value[kStages][kPlanes][kTileKeys][kStride];
    float score[4][kTileQueries][kTileKeys]; ///< Part of each warp's quarter of the width.
};

/** @brief Shared memory of the tiles, used for whole FP32 vectors before the first and after the last tile. */
template <Codec C, int Width> __device__ __forceinline__ float *vectorsIn(Tiles<C, Width> &tiles)
{
    static_assert(sizeof(tiles.key) + sizeof(tiles.value) >= kTileQueries * Width * sizeof(float));
    return reinterpret_cast<float *>(&tiles);
}

/** @brief In-place forward or inverse Hadamard transform of @p count vectors in shared memory. Starts with a barrier. */
__device__ __forceinline__ void hadamard(float *vectors, int count, int width, bool inverse)
{
    namespace kv = llaminar2::kv_hadamard;
    __syncthreads(); // The caller has just written the vectors.
    if (width & (width - 1)) return; // Such heads are stored as they are.
    const int lane = threadIdx.x, lanes = blockDim.x, total = count * width;
    if (!inverse) for (int i = lane; i < total; i += lanes) vectors[i] = kv::applyDiagonalSign(vectors[i], i % width);
    __syncthreads();
    for (int stride = 1; stride < width; stride *= 2)
    {
        for (int i = lane; i < total / 2; i += lanes)
        {
            const int a = i / stride * 2 * stride + i % stride, b = a + stride;
            const float x = vectors[a], y = vectors[b];
            vectors[a] = kv::hdAdd(x, y);
            vectors[b] = kv::hdAdd(x, -y);
        }
        __syncthreads();
    }
    const float norm = kv::invSqrtBlockWidth(width);
    for (int i = lane; i < total; i += lanes)
    {
        const float x = kv::hdMul(vectors[i], norm);
        vectors[i] = inverse ? kv::applyDiagonalSign(x, i % width) : x;
    }
    __syncthreads();
}

/** @brief Write @p count finished vectors in shared memory to their outputs, back in the basis of the model. */
template <Codec C>
__device__ __forceinline__ void writeOutputs(float *vectors, int count, int width, const CodecTables &tables, int head,
    float *out, std::size_t stride)
{
    if constexpr (C == Codec::Q8_1) hadamard(vectors, count, width, true);
    for (int i = threadIdx.x; i < count * width; i += blockDim.x)
    {
        const int query = i / width, d = i % width;
        float value;
        if constexpr (isTurbo(C))
        {
            const float *column = tables.rotation + static_cast<std::size_t>(head) * width * width + d;
            value = 0.0f;
            for (int j = 0; j < width; ++j) value = fmaf(column[static_cast<std::size_t>(j) * width], vectors[query * width + j], value);
        }
        else value = vectors[i];
        out[query * stride + d] = value;
    }
}

/**
 * @brief Reads tiles of 16 consecutive keys of one request and KV head from its pages.
 *
 * Tiles are read in order and a page holds whole tiles. The reader asks for the table entry of the next page when
 * it enters a page, so that no tile waits for the table.
 */
template <Codec C, int Width>
struct PageReader
{
    const Section &section;
    const CodecTables &tables;
    const serving_pages::PageEntry *entries;
    int head, width;
    const std::uint8_t *rows = nullptr; ///< First row of the current page.
    serving_pages::PageEntry next{};
    std::uint32_t page = 0;

    /** @brief Stand on the page of @p first, before the first tile. */
    __device__ __forceinline__ void open(int first)
    {
        page = static_cast<std::uint32_t>(first) / section.page_rows;
        enter(entries[page]);
    }
    __device__ __forceinline__ void enter(serving_pages::PageEntry entry)
    {
        rows = section.rowOf(entry, 0);
        if (page + 1 < section.pages_per_request) next = entries[page + 1];
    }

    __device__ __forceinline__ static float q81(const std::uint8_t *row, int at)
    {
        const auto &block = reinterpret_cast<const Q8_1Block *>(row)[at / 32];
        return __half2float(__ushort_as_half(block.d)) * static_cast<float>(block.qs[at % 32]);
    }
    /** @return Coordinate @p d of the stored key at @p row, before RoPE. */
    __device__ __forceinline__ static float anchoredKey(const std::uint8_t *block, const float *basis, int d)
    {
        const float q = static_cast<float>(reinterpret_cast<const std::int8_t *>(block + sizeof(float))[d]);
        return fmaf(*reinterpret_cast<const float *>(block) * q, fabsf(q), basis[d]);
    }
    __device__ __forceinline__ float key(const std::uint8_t *row, const float *basis, std::uint32_t position, int d) const
    {
        if constexpr (C == Codec::FP32) return reinterpret_cast<const float *>(row)[head * width + d];
        else if constexpr (C == Codec::Q8_1) return q81(row + head * section.key_head_bytes, d);
        else
        {
            const std::uint8_t *block = row + head * section.key_head_bytes;
            const float x = anchoredKey(block, basis, d);
            const int pairs = tables.rope_pairs;
            if (d >= 2 * pairs) return x;
            const bool second = d >= pairs;
            const int pair = second ? d - pairs : d;
            const float y = anchoredKey(block, basis, second ? pair : d + pairs);
            const auto *low = reinterpret_cast<const float2 *>(tables.rope_low) + static_cast<std::size_t>(position % 256) * pairs + pair;
            const auto *high = reinterpret_cast<const float2 *>(tables.rope_high) + static_cast<std::size_t>(position / 256) * pairs + pair;
            const float cosine = fmaf(low->x, high->x, -(low->y * high->y)), sine = fmaf(low->x, high->y, low->y * high->x);
            return second ? fmaf(y, sine, x * cosine) : fmaf(-y, sine, x * cosine);
        }
    }
    /** @return Coordinate @p d of the value at @p row, in the stored basis. */
    __device__ __forceinline__ float value(const std::uint8_t *row, int d) const
    {
        const std::uint8_t *block = row + head * section.value_head_bytes;
        if constexpr (C == Codec::FP32) return reinterpret_cast<const float *>(row)[head * width + d];
        else if constexpr (C == Codec::Q8_1 || C == Codec::AnchoredQ8_1) return q81(block, d);
        else
        {
            const std::uint8_t *codes = block + 2 * sizeof(float);
            int index;
            if constexpr (C == Codec::AnchoredTQ8) index = codes[d];
            else
            {
                // Eight 3-bit fields in three bytes, then one plane with the fourth bits.
                const std::uint8_t *three = codes + d / 8 * 3;
                const std::uint32_t low = three[0] | (three[1] << 8) | (three[2] << 16);
                index = ((low >> (d % 8 * 3)) & 7u) | (((codes[width * 3 / 8 + d / 8] >> (d % 8)) & 1u) << 3);
            }
            return tables.centroids[index] * (reinterpret_cast<const float *>(block)[1] * kv_hadamard::invSqrtBlockWidth(Width));
        }
    }

    /** @brief Start the transfer of keys [@p first, @p end) into stage @p stage. The other rows become zero. */
    __device__ __forceinline__ void load(Tiles<C, Width> &tiles, int stage, int first, int end)
    {
        constexpr int kVectors = Width / 8, kRows = kLanes / kVectors; // Rows that all lanes load at once.
        const int lane = threadIdx.x, column = (lane % kVectors) * 8;
        if (first < end && first >= static_cast<int>((page + 1) * section.page_rows)) { ++page; enter(next); }
        const std::uint8_t *tile = rows + static_cast<std::size_t>(first - static_cast<int>(page * section.page_rows)) * section.row_bytes;
        const float *basis = nullptr;
        if constexpr (isAnchored(C)) basis = reinterpret_cast<const float *>(rows - section.basis_bytes) + head * width;
#pragma unroll (Operand<C>::kDirect ? kTileKeys / kRows : 1)
        for (int turn = 0; turn < kTileKeys / kRows; ++turn)
        {
            const int r = lane / kVectors + turn * kRows;
            const bool live = first + r < end && column < width;
            const std::uint8_t *k = tile + static_cast<std::size_t>(r) * section.row_bytes, *v = k + section.value_offset;
            if constexpr (Operand<C>::kDirect)
            {
                const auto to = [&](std::uint16_t *smem) { return static_cast<std::uint32_t>(__cvta_generic_to_shared(smem)); };
                const std::uint32_t dk = to(&tiles.key[stage][0][r][column]), dv = to(&tiles.value[stage][0][r][column]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (live)
                {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dk), "l"(k + head * section.key_head_bytes + column * 2) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dv), "l"(v + head * section.value_head_bytes + column * 2) : "memory");
                }
                else
                {
                    // Zero bytes are copied: the instruction fills the rest of its 16 bytes with zero.
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dk), "l"(section.pool) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dv), "l"(section.pool) : "memory");
                }
#else
                (void)dk; (void)dv;
#endif
            }
            else
#pragma unroll 1
                for (int d = column; d < column + 8; d += 2)
                {
                    const auto put = [&](auto &planes, auto &&element) {
                        const float a = live && d < width ? element(d) : 0.0f, b = live && d + 1 < width ? element(d + 1) : 0.0f;
                        std::uint32_t high;
                        if constexpr (Operand<C>::kSplit)
                        {
                            std::uint32_t low;
                            splitPair<false>(a, b, high, low);
                            *reinterpret_cast<std::uint32_t *>(&planes[1][r][d]) = low;
                        }
                        else high = packPair<false>(a, b);
                        *reinterpret_cast<std::uint32_t *>(&planes[0][r][d]) = high;
                    };
                    put(tiles.key[stage], [&](int at) { return key(k, basis, first + r, at); });
                    put(tiles.value[stage], [&](int at) { return value(v, at); });
                }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Operand<C>::kDirect) asm volatile("cp.async.commit_group;\n" ::);
#endif
    }
    /** @brief Wait until the oldest tile has arrived; @p newer tiles may still be on their way. */
    template <int Newer> static __device__ __forceinline__ void arrived()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Operand<C>::kDirect) asm volatile("cp.async.wait_group %0;\n" ::"n"(Newer) : "memory");
#endif
    }
};

/** @brief Fold the summary of the next part to what came before it. An empty summary changes nothing. */
__device__ __forceinline__ void foldScales(float &m, float &l, float next_m, float next_l, float &keep, float &take)
{
    if (next_l == 0.0f) { keep = 1.0f; take = 0.0f; return; }
    const float highest = fmaxf(m, next_m);
    keep = __expf(m - highest);
    take = __expf(next_m - highest);
    m = highest;
    l = fmaf(l, keep, next_l * take);
}
__device__ __forceinline__ float foldValue(float sum, float next, float keep, float take)
{
    return take == 0.0f ? sum * keep : fmaf(sum, keep, next * take);
}

/** @brief The queries of a block: @p count vectors, @p stride floats apart. */
struct Queries
{
    const float *first;
    std::size_t stride;
    int count;
    int position; ///< Of the first query.
    int step;     ///< Position from one query to the next: 0 for heads of a row, 1 for rows of a head.
    __device__ __forceinline__ int visible(int query) const { return query < count ? position + query * step + 1 : 0; }
};

/**
 * @brief Summaries of all parts in [@p begin, @p end) for the queries of this block.
 *
 * Every lane calls @p close at the end of a part, with its share of the summary: queries
 * gid and gid + 8, and the coordinates of its warp and position. Rows of one block can
 * have parts of different size, so two flags say which of the two queries ends a part.
 * @pre @p begin starts a part. @p end is the last visible key plus one.
 */
template <Codec C, int Width, bool HighQueries, class Close>
__device__ __forceinline__ void summarizeParts(PageReader<C, Width> &pages, const Queries &queries, float scale,
    int begin, int end, Tiles<C, Width> &tiles, Close &&close)
{
    constexpr bool BF = Operand<C>::kBF16, Split = Operand<C>::kSplit;
    constexpr int kWarpWidth = Width / 4, kSteps = kWarpWidth / 16, kColumns = kWarpWidth / 8, kStages = Tiles<C, Width>::kStages;
    static_assert(Width == 64 || Width == 128 || Width == 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;

    const float *source = queries.first;
    std::size_t source_stride = queries.stride;
    if constexpr (C == Codec::Q8_1)
    {
        float *rotated = vectorsIn(tiles);
        for (int i = threadIdx.x; i < queries.count * pages.width; i += kLanes)
            rotated[i] = source[i / pages.width * source_stride + i % pages.width];
        hadamard(rotated, queries.count, pages.width, false);
        source = rotated;
        source_stride = pages.width;
    }
    // Query fragments. A lane holds four coordinates of query gid and of query gid + 8.
    std::uint32_t q[kSteps][4], q_low[kSteps][4];
    repeat<kSteps>([&]<int S>() {
        const int k = warp * kWarpWidth + S * 16 + t4 * 2;
        const auto fetch = [&](int query, int at, std::uint32_t &high, std::uint32_t &low) {
            const float *from = source + query * source_stride;
            const bool live = query < queries.count;
            splitPair<BF>(live && at < pages.width ? from[at] : 0.0f, live && at + 1 < pages.width ? from[at + 1] : 0.0f, high, low);
        };
        fetch(gid, k, q[S][0], q_low[S][0]);
        fetch(gid, k + 8, q[S][2], q_low[S][2]);
        if constexpr (HighQueries) { fetch(gid + 8, k, q[S][1], q_low[S][1]); fetch(gid + 8, k + 8, q[S][3], q_low[S][3]); }
        else q[S][1] = q[S][3] = q_low[S][1] = q_low[S][3] = 0u;
    });
    const int visible0 = queries.visible(gid), visible1 = HighQueries ? queries.visible(gid + 8) : 0;

    const int keys0 = visible0 ? partKeys(visible0 - 1) : kMostPartKeys, keys1 = visible1 ? partKeys(visible1 - 1) : kMostPartKeys;

    float sum[kColumns][4], m0, l0, m1, l1;
    const auto clear0 = [&] { repeat<kColumns>([&]<int N>() { sum[N][0] = sum[N][1] = 0.0f; }); m0 = -FLT_MAX; l0 = 0.0f; };
    const auto clear1 = [&] { repeat<kColumns>([&]<int N>() { sum[N][2] = sum[N][3] = 0.0f; }); m1 = -FLT_MAX; l1 = 0.0f; };
    clear0();
    clear1();
    if constexpr (C == Codec::Q8_1) __syncthreads(); // The tiles reuse the memory of the rotated queries.

    pages.open(begin);
    pages.load(tiles, 0, begin, end);
    if constexpr (kStages == 2) pages.load(tiles, 1, begin + kTileKeys, end);
    int stage = 0;
    for (int first = begin; first < end; first += kTileKeys)
    {
        PageReader<C, Width>::template arrived<kStages - 1>();
        __syncthreads();

        // Scores: each warp multiplies its quarter of the width.
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        repeat<kSteps>([&]<int S>() {
            const int column = warp * kWarpWidth + S * 16 + ((lane >> 3) & 1) * 8;
            const auto keys = [&](int plane, const std::uint32_t (&a)[4]) {
                std::uint32_t b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1)
                    : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&tiles.key[stage][plane][lane & 7][column]))));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b2), "=r"(b3)
                    : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&tiles.key[stage][plane][8 + (lane & 7)][column]))));
#else
                b0 = b1 = b2 = b3 = 0u;
#endif
                multiplyAdd<BF>(s0, s1, s2, s3, a[0], a[1], a[2], a[3], b0, b1);
                multiplyAdd<BF>(s4, s5, s6, s7, a[0], a[1], a[2], a[3], b2, b3);
            };
            keys(0, q[S]);
            keys(0, q_low[S]);
            if constexpr (Split) keys(1, q[S]);
        });
        auto &score = tiles.score[warp];
        score[gid][t4 * 2] = s0;
        score[gid][t4 * 2 + 1] = s1;
        score[gid][8 + t4 * 2] = s4;
        score[gid][8 + t4 * 2 + 1] = s5;
        if constexpr (HighQueries)
        {
            score[gid + 8][t4 * 2] = s2;
            score[gid + 8][t4 * 2 + 1] = s3;
            score[gid + 8][8 + t4 * 2] = s6;
            score[gid + 8][8 + t4 * 2 + 1] = s7;
        }
        __syncthreads();

        // Weights of these 16 keys: every warp computes them for itself, from the same scores.
        const auto weigh = [&](int query, int visible, float &m, float &l, std::uint32_t &h0, std::uint32_t &h1,
                               std::uint32_t &w0, std::uint32_t &w1) -> float {
            const auto at = [&](int c) {
                if (first + c >= visible) return -FLT_MAX;
                return (((tiles.score[0][query][c] + tiles.score[1][query][c]) + tiles.score[2][query][c]) + tiles.score[3][query][c]) * scale;
            };
            const float a = at(t4 * 2), b = at(t4 * 2 + 1), c = at(8 + t4 * 2), d = at(8 + t4 * 2 + 1);
            float highest = fmaxf(fmaxf(a, b), fmaxf(c, d));
            highest = fmaxf(highest, __shfl_xor_sync(0xffffffffu, highest, 1));
            highest = fmaxf(highest, __shfl_xor_sync(0xffffffffu, highest, 2));
            const float next = fmaxf(m, highest);
            const float keep = highest == -FLT_MAX ? 1.0f : __expf(m - next);
            const auto weight = [&](float s) { return s == -FLT_MAX ? 0.0f : __expf(s - next); };
            const float pa = weight(a), pb = weight(b), pc = weight(c), pd = weight(d);
            float total = (pa + pb) + (pc + pd);
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            l = fmaf(l, keep, total);
            m = next;
            splitPair<BF>(pa, pb, h0, w0);
            splitPair<BF>(pc, pd, h1, w1);
            return keep;
        };
        std::uint32_t p0, p1 = 0u, p2, p3 = 0u, r0, r1 = 0u, r2, r3 = 0u;
        const float keep0 = weigh(gid, visible0, m0, l0, p0, p2, r0, r2);
        float keep1 = 1.0f;
        if constexpr (HighQueries) keep1 = weigh(gid + 8, visible1, m1, l1, p1, p3, r1, r3);

        repeat<kColumns>([&]<int N>() {
            sum[N][0] *= keep0;
            sum[N][1] *= keep0;
            if constexpr (HighQueries) { sum[N][2] *= keep1; sum[N][3] *= keep1; }
            const auto values = [&](int plane, std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3) {
                std::uint32_t b0, b1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1)
                    : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&tiles.value[stage][plane][lane & 15][warp * kWarpWidth + N * 8]))));
#else
                b0 = b1 = 0u;
#endif
                multiplyAdd<BF>(sum[N][0], sum[N][1], sum[N][2], sum[N][3], a0, a1, a2, a3, b0, b1);
            };
            values(0, p0, p1, p2, p3);
            values(0, r0, r1, r2, r3);
            if constexpr (Split) values(1, p0, p1, p2, p3);
        });
        __syncthreads(); // Everyone is done with this stage.

        const int next = first + kTileKeys;
        if (next % kLeastPartKeys == 0 || next >= end)
        {
            const bool ends0 = next >= end || next % keys0 == 0, ends1 = next >= end || next % keys1 == 0;
            close(ends0, ends1, sum, m0, l0, m1, l1);
            if (ends0) clear0();
            if (ends1) clear1();
        }
        pages.load(tiles, stage, first + kStages * kTileKeys, end);
        if constexpr (kStages == 2) stage ^= 1;
    }
    PageReader<C, Width>::template arrived<0>();
}
} // namespace llaminar2::cuda::paged
