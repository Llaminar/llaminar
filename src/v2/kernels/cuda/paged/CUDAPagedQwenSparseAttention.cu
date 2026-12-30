/**
 * @file CUDAPagedQwenSparseAttention.cu
 * @brief Paged CUDA Qwen sparse attention kernels (zero-stack, zero-spill, 0-ULP decode/prefill parity).
 */
#include "kernels/cuda/paged/CUDAPagedQwenSparseAttention.h"

#include "kernels/cuda/paged/CUDAPagedAttention.h"
#include "kernels/cuda/paged/CUDAPagedAttentionBody.cuh"
#include "kernels/qwen4exp/QwenSparseBoundedSelection.h"
#include "kernels/qwen4exp/QwenSparseMath.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace llaminar2::cuda::paged
{
namespace
{
inline constexpr int kQsaHeadDim = 256;
inline constexpr int kQsaIndexDim = 128;
inline constexpr int kQsaIndexHeads = 4;
inline constexpr int kQsaPoolSize = 4;
inline constexpr int kQsaKeepPools = 512;
inline constexpr int kQsaSelectedCap = 2051;
inline constexpr int kQsaPartKeys = 64;
inline constexpr int kQsaMaxParts = (kQsaSelectedCap + kQsaPartKeys - 1) / kQsaPartKeys; // 33
static_assert(kQsaMaxParts == 33);
inline constexpr float kQsaScoreScale = 0.08838834764831844055f;

/** @brief Parameter bundle passed by __grid_constant__ to indexer kernels so frequency table stays in constant memory. */
struct IndexerKernelArgs
{
    Section section;
    const DecodeWork *decode;
    const PrefillWork *piece;
    int rows;
    int width;
    int block_capacity;
    const float *index_query;
    const float *raw_keys;
    const float *query_norm;
    const float *key_norm;
    float norm_epsilon;
    float inverse_frequencies[32];
    float *partial_keys_bank;
    float *partial_keys_trace;
    float *prepared_query;
    float *scores;
    std::int32_t *selected;
    std::int32_t *selected_count;
};

__device__ __forceinline__ int liveRowsOf(const DecodeWork *decode, const PrefillWork *piece)
{
    return decode ? decode->rows : piece->rows;
}
__device__ __forceinline__ Row rowOf(const DecodeWork *decode, const PrefillWork *piece, int row)
{
    return decode ? decode->row[row] : Row{piece->first.request, piece->first.position + static_cast<std::uint32_t>(row)};
}
__device__ __forceinline__ int requestCountOf(const DecodeWork *decode, const PrefillWork *piece, int width)
{
    return decode ? (decode->rows / width) : 1;
}
__device__ __forceinline__ void requestSpanOf(const DecodeWork *decode, const PrefillWork *piece, int width, int req,
    std::uint32_t &seat, std::uint32_t &prefix, int &row_base, int &req_rows)
{
    if (decode)
    {
        row_base = req * width;
        req_rows = width;
        const Row first = decode->row[row_base];
        seat = first.request;
        prefix = first.position;
    }
    else
    {
        row_base = 0;
        req_rows = piece->rows;
        seat = piece->first.request;
        prefix = piece->first.position;
    }
}

/** @brief Zero-stack faithful FP32 cos/sin via FP64 Cody-Waite reduction and minimax polynomial on [-pi/4, pi/4]. */
__device__ __forceinline__ void faithfulCosSinF32(float angle, float &cosine, float &sine) noexcept
{
    constexpr double kInvPiOver2 = 0.636619772367581343075535053490057448;
    constexpr double kPiOver2Hi  = 0x1.921fb54442d18p+0;
    constexpr double kPiOver2Lo  = 0x1.1a62633145c07p-54;
    const double x = static_cast<double>(angle);
    const double kd = rint(x * kInvPiOver2);
    const long long q = __double2ll_rn(kd);
    const double r = fma(-kd, kPiOver2Lo, fma(-kd, kPiOver2Hi, x));
    const double r2 = r * r;
    const double c = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
        -1.0 / 3628800.0, 1.0 / 40320.0), -1.0 / 720.0), 1.0 / 24.0), -0.5), 1.0);
    const double s = fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2,
        -1.0 / 39916800.0, 1.0 / 362880.0), -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), r);
    const int quad = static_cast<int>(q & 3LL);
    const double cd = (quad == 0) ? c : (quad == 1) ? -s : (quad == 2) ? -c : s;
    const double sd = (quad == 0) ? s : (quad == 1) ?  c : (quad == 2) ? -s : -c;
    cosine = static_cast<float>(cd);
    sine = static_cast<float>(sd);
}

/** @brief Exact 128-dim RMSNorm + 64-dim analytic RoPE matching QwenSparseGPU.cuh::prepareHead (FP32, 0-stack). */
__device__ __forceinline__ void prepareIndexHead(float value, const float *weight, int position,
    float norm_epsilon, const float *inverse_frequencies, float *output, float *shared)
{
    const int d = static_cast<int>(threadIdx.x);
    shared[d] = value * value;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1)
    {
        if (d < stride) shared[d] += shared[d + stride];
        __syncthreads();
    }
    const float inverse = 1.0f / sqrtf(shared[0] / 128.0f + norm_epsilon);
    const float normalized = (value * inverse) * weight[d];
    __syncthreads();
    shared[d] = normalized;
    __syncthreads();
    float result = normalized;
    if (d < 64)
    {
        const int pair = d & 31;
        const float angle = static_cast<float>(position) * inverse_frequencies[pair];
        float cosine = 1.0f, sine = 0.0f;
        faithfulCosSinF32(angle, cosine, sine);
        const float partner = d < 32 ? -shared[d + 32] : shared[d - 32];
        result = normalized * cosine + partner * sine;
    }
    if (!isfinite(result)) __trap();
    output[d] = result;
}

/**
 * @brief Step 1: Pool newly completed 4-token index keys into pages AND prepare index queries for ranking rows.
 *
 * First `pool_ctas` CTAs handle completed pools across requests; remaining `rows * 4` CTAs prepare
 * index query heads for any live row whose visible length requires pool ranking (`(pos + 1) / 4 > 512`).
 */
__global__ __launch_bounds__(128, 2) void pagedQsaPrepareAndPool(const __grid_constant__ IndexerKernelArgs p,
    int pools_per_req, int pool_ctas)
{
    __shared__ float shared[kQsaIndexDim];
    const int cta = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);

    if (cta < pool_ctas)
    {
        const int req = cta / pools_per_req;
        const int logical_block = cta % pools_per_req;
        if (req >= requestCountOf(p.decode, p.piece, p.width)) return;
        std::uint32_t seat = 0u, prefix = 0u;
        int row_base = 0, req_rows = 0;
        requestSpanOf(p.decode, p.piece, p.width, req, seat, prefix, row_base, req_rows);
        const std::uint32_t first_block = prefix / kQsaPoolSize;
        const std::uint32_t end_block = (prefix + static_cast<std::uint32_t>(req_rows)) / kQsaPoolSize;
        const std::uint32_t block = first_block + static_cast<std::uint32_t>(logical_block);
        if (block >= end_block) return;

        const float *partial = p.partial_keys_bank + static_cast<std::size_t>(seat) * (kQsaPoolSize * kQsaIndexDim);
        const std::uint32_t partial_origin = first_block * kQsaPoolSize;
        float pooled = 0.0f;
        for (int member = 0; member < kQsaPoolSize; ++member)
        {
            const std::uint32_t token = block * kQsaPoolSize + static_cast<std::uint32_t>(member);
            const float raw = token < prefix
                ? partial[static_cast<std::size_t>(token - partial_origin) * kQsaIndexDim + d]
                : p.raw_keys[static_cast<std::size_t>(row_base + static_cast<int>(token - prefix)) * kQsaIndexDim + d];
            pooled = member == 0 ? raw : pooled + raw;
        }
        float *dst = p.section.indexRow(seat, block);
        prepareIndexHead(pooled * 0.25f, p.key_norm, static_cast<int>(block * kQsaPoolSize),
            p.norm_epsilon, p.inverse_frequencies, dst, shared);
        return;
    }

    const int row_head = cta - pool_ctas;
    const int row = row_head / kQsaIndexHeads;
    const int live = liveRowsOf(p.decode, p.piece);
    if (row >= live) return;
    const Row r = rowOf(p.decode, p.piece, row);
    if ((r.position + 1u) / kQsaPoolSize <= kQsaKeepPools) return;
    prepareIndexHead(p.index_query[static_cast<std::size_t>(row_head) * kQsaIndexDim + d],
        p.query_norm, static_cast<int>(r.position), p.norm_epsilon, p.inverse_frequencies,
        p.prepared_query + static_cast<std::size_t>(row_head) * kQsaIndexDim, shared);
}

__device__ __forceinline__ float reduce32ExactLane0(float v) noexcept
{
    v += __shfl_down_sync(0xffffffffu, v, 16, 32);
    v += __shfl_down_sync(0xffffffffu, v, 8, 32);
    v += __shfl_down_sync(0xffffffffu, v, 4, 32);
    v += __shfl_down_sync(0xffffffffu, v, 2, 32);
    v += __shfl_down_sync(0xffffffffu, v, 1, 32);
    return v;
}

/** @brief Step 2: Score all complete pools for rows that exceed the 2051-token budget (exact 4-head ReLU dot). */
__global__ __launch_bounds__(256, 4) void pagedQsaScorePools(const __grid_constant__ IndexerKernelArgs p)
{
    const int row = static_cast<int>(blockIdx.y);
    if (row >= liveRowsOf(p.decode, p.piece)) return;
    const Row r = rowOf(p.decode, p.piece, row);
    const int num_pools = static_cast<int>((r.position + 1u) / kQsaPoolSize);
    if (num_pools <= kQsaKeepPools) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subgroup = tid >> 5;
    const int lane = tid & 31;
    const float *q_base = p.prepared_query + static_cast<std::size_t>(row) * (kQsaIndexHeads * kQsaIndexDim) + lane;
    const float q00 = q_base[0],   q01 = q_base[32],  q02 = q_base[64],  q03 = q_base[96];
    const float q10 = q_base[128], q11 = q_base[160], q12 = q_base[192], q13 = q_base[224];
    const float q20 = q_base[256], q21 = q_base[288], q22 = q_base[320], q23 = q_base[352];
    const float q30 = q_base[384], q31 = q_base[416], q32 = q_base[448], q33 = q_base[480];

    float *row_scores = p.scores + static_cast<std::size_t>(row) * static_cast<std::size_t>(p.block_capacity);
    const int stride = static_cast<int>(gridDim.x) * 8;
    for (int blk = static_cast<int>(blockIdx.x) * 8 + subgroup; blk < num_pools; blk += stride)
    {
        const float *k_ptr = p.section.indexRow(r.request, static_cast<std::uint32_t>(blk)) + lane;
        const float k0 = k_ptr[0], k1 = k_ptr[32], k2 = k_ptr[64], k3 = k_ptr[96];
        float v0 = fmaf(q03, k3, fmaf(q02, k2, fmaf(q01, k1, fmaf(q00, k0, 0.0f))));
        float v1 = fmaf(q13, k3, fmaf(q12, k2, fmaf(q11, k1, fmaf(q10, k0, 0.0f))));
        float v2 = fmaf(q23, k3, fmaf(q22, k2, fmaf(q21, k1, fmaf(q20, k0, 0.0f))));
        float v3 = fmaf(q33, k3, fmaf(q32, k2, fmaf(q31, k1, fmaf(q30, k0, 0.0f))));
        v0 = reduce32ExactLane0(v0);
        v1 = reduce32ExactLane0(v1);
        v2 = reduce32ExactLane0(v2);
        v3 = reduce32ExactLane0(v3);
        if (lane == 0)
        {
            float score = 0.0f;
            score += fmaxf(0.0f, v0);
            score += fmaxf(0.0f, v1);
            score += fmaxf(0.0f, v2);
            score += fmaxf(0.0f, v3);
            score *= kQsaScoreScale;
            if (!isfinite(score)) __trap();
            row_scores[blk] = score;
        }
    }
}

__device__ __forceinline__ int sumWarp32(int value)
{
    for (int mask = 16; mask > 0; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask);
    return value;
}

__device__ __forceinline__ int sumWide256(int local, int *warps)
{
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    local = sumWarp32(local);
    if (lane == 0) warps[warp] = local;
    __syncthreads();
    int total = 0;
    for (int i = 0; i < 8; ++i) total += warps[i];
    __syncthreads();
    return total;
}

/**
 * @brief Step 3: Exact deterministic top-512 selection per row + partial-key bank update (or verifier trace copy).
 *
 * CTAs `[0, rows)` select tokens for each row; CTAs `[rows, rows + max_requests)` update `partial_keys_bank`
 * in-place (non-draft) or copy `raw_keys` into `partial_keys_trace` (verifier). Runs strictly after Step 1.
 */
__global__ __launch_bounds__(256, 2) void pagedQsaSelectAndUpdatePartial(const __grid_constant__ IndexerKernelArgs p)
{
    __shared__ int counts[8], equals[8], chosen[8];
    const int cta = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (cta >= p.rows)
    {
        if (tid >= kQsaIndexDim) return;
        const int req = cta - p.rows;
        if (req >= requestCountOf(p.decode, p.piece, p.width)) return;
        std::uint32_t seat = 0u, prefix = 0u;
        int row_base = 0, req_rows = 0;
        requestSpanOf(p.decode, p.piece, p.width, req, seat, prefix, row_base, req_rows);
        if (p.partial_keys_trace)
        {
            for (int r = 0; r < req_rows; ++r)
                p.partial_keys_trace[static_cast<std::size_t>(row_base + r) * kQsaIndexDim + tid] =
                    p.raw_keys[static_cast<std::size_t>(row_base + r) * kQsaIndexDim + tid];
            return;
        }
        float *dst = p.partial_keys_bank + static_cast<std::size_t>(seat) * (kQsaPoolSize * kQsaIndexDim);
        const int old_count = static_cast<int>(prefix & 3u);
        const int total = old_count + req_rows;
        const int keep_from = total & ~3;
        const int new_count = total - keep_from;
        for (int i = 0; i < kQsaPoolSize; ++i)
        {
            if (i < new_count)
            {
                const int idx = keep_from + i;
                if (idx >= old_count)
                    dst[static_cast<std::size_t>(i) * kQsaIndexDim + tid] =
                        p.raw_keys[static_cast<std::size_t>(row_base + (idx - old_count)) * kQsaIndexDim + tid];
            }
            else
            {
                dst[static_cast<std::size_t>(i) * kQsaIndexDim + tid] = 0.0f;
            }
        }
        return;
    }

    const int row = cta;
    if (row >= liveRowsOf(p.decode, p.piece))
    {
        if (tid == 0) p.selected_count[row] = 0;
        return;
    }
    const Row r = rowOf(p.decode, p.piece, row);
    const int visible = static_cast<int>(r.position + 1u);
    const int num_pools = visible / kQsaPoolSize;
    if (num_pools <= kQsaKeepPools)
    {
        if (tid == 0) p.selected_count[row] = visible;
        return;
    }

    const float *scores = p.scores + static_cast<std::size_t>(row) * static_cast<std::size_t>(p.block_capacity);
    std::int32_t *output = p.selected + static_cast<std::size_t>(row) * kQsaSelectedCap;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    std::uint32_t threshold = 0u;
    for (int bit = 30; bit >= 0; --bit)
    {
        const std::uint32_t candidate = threshold | (std::uint32_t{1} << bit);
        int local = 0;
        for (int blk = tid; blk < num_pools; blk += 256)
            local += qwen4exp::bounded_selection::canonicalScoreBits(__float_as_uint(scores[blk])) >= candidate;
        if (sumWide256(local, counts) >= kQsaKeepPools) threshold = candidate;
    }
    int greater = 0;
    for (int blk = tid; blk < num_pools; blk += 256)
        greater += qwen4exp::bounded_selection::canonicalScoreBits(__float_as_uint(scores[blk])) > threshold;
    const int tie_budget = kQsaKeepPools - sumWide256(greater, counts);

    int tie_seen = 0, written = 0;
    const std::uint32_t prior_lanes = (std::uint32_t{1} << lane) - 1u;
    for (int base = 0; base < num_pools; base += 256)
    {
        const int blk = base + tid;
        const std::uint32_t bits = blk < num_pools
            ? qwen4exp::bounded_selection::canonicalScoreBits(__float_as_uint(scores[blk])) : 0xffffffffu;
        const bool equal = blk < num_pools && bits == threshold;
        const std::uint32_t equal_mask = __ballot_sync(0xffffffffu, equal);
        if (lane == 0) equals[warp] = __popc(equal_mask);
        __syncthreads();
        int equal_before = __popc(equal_mask & prior_lanes);
        for (int w = 0; w < warp; ++w) equal_before += equals[w];
        const bool keep = blk < num_pools && (bits > threshold || (equal && tie_seen + equal_before < tie_budget));
        const std::uint32_t kept_mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) chosen[warp] = __popc(kept_mask);
        __syncthreads();
        int index = written + __popc(kept_mask & prior_lanes);
        for (int w = 0; w < warp; ++w) index += chosen[w];
        if (keep)
            for (int member = 0; member < kQsaPoolSize; ++member)
                output[index * kQsaPoolSize + member] = blk * kQsaPoolSize + member;
        for (int w = 0; w < 8; ++w) { tie_seen += equals[w]; written += chosen[w]; }
        __syncthreads();
    }
    if (written != kQsaKeepPools) __trap();
    const int tail = visible & 3;
    if (tid < tail) output[kQsaKeepPools * kQsaPoolSize + tid] = num_pools * kQsaPoolSize + tid;
    if (tid == 0) p.selected_count[row] = kQsaKeepPools * kQsaPoolSize + tail;
}

/** @brief Reads 16-row KV tiles gathered from selected logical token indices across arbitrary pages. */
template <Codec C, int Width>
struct SelectedPageReader
{
    const Section &section;
    const CodecTables &tables;
    const serving_pages::PageEntry *entries;
    const std::int32_t *selected; ///< Null when identity (0..visible-1).
    int head, width;

    __device__ __forceinline__ void load(Tiles<C, Width> &tiles, int stage, int first, int end) const
    {
        constexpr int kVectors = Width / 8, kRows = kLanes / kVectors;
        const int lane = static_cast<int>(threadIdx.x), column = (lane % kVectors) * 8;
#pragma unroll (Operand<C>::kDirect ? kTileKeys / kRows : 1)
        for (int turn = 0; turn < kTileKeys / kRows; ++turn)
        {
            const int r = lane / kVectors + turn * kRows;
            const bool live = first + r < end && column < width;
            std::uint32_t tok = 0u;
            const std::uint8_t *k = nullptr, *v = nullptr;
            const float *basis = nullptr;
            if (live)
            {
                tok = selected ? static_cast<std::uint32_t>(selected[first + r]) : static_cast<std::uint32_t>(first + r);
                const std::uint32_t page = tok / section.page_rows;
                const std::uint32_t in_page = tok - page * section.page_rows;
                const serving_pages::PageEntry entry = entries[page];
                k = section.rowOf(entry, in_page);
                v = k + section.value_offset;
                if constexpr (isAnchored(C)) basis = section.basisOf(entry) + head * width;
            }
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
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dk), "l"(section.pool) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dv), "l"(section.pool) : "memory");
                }
#else
                (void)dk; (void)dv;
#endif
            }
            else
            {
                PageReader<C, Width> reader{section, tables, entries, head, width};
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
                    put(tiles.key[stage], [&](int at) { return reader.key(k, basis, tok, at); });
                    put(tiles.value[stage], [&](int at) { return reader.value(v, at); });
                }
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Operand<C>::kDirect) asm volatile("cp.async.commit_group;\n" ::);
#endif
    }
};

/**
 * @brief Compute 64-token part summaries over `[begin, end)` for one row's query-head group.
 *
 * Shared by both decode (`end - begin <= 64`, 1 part) and prefill (`begin = 0, end = visible`, up to 33 parts),
 * guaranteeing identical arithmetic per 64-token part across all batch shapes.
 */
template <Codec C, int Width, bool HighQueries, class Close>
__device__ __forceinline__ void summarizeSelectedRange(const SelectedPageReader<C, Width> &reader,
    const float *query_first, int query_count, float scale, int begin, int end, Tiles<C, Width> &tiles, Close &&close)
{
    constexpr bool BF = Operand<C>::kBF16, Split = Operand<C>::kSplit;
    constexpr int kWarpWidth = Width / 4, kSteps = kWarpWidth / 16, kColumns = kWarpWidth / 8, kStages = Tiles<C, Width>::kStages;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2, t4 = lane & 3;

    const float *source = query_first;
    if constexpr (C == Codec::Q8_1)
    {
        float *rotated = vectorsIn(tiles);
        for (int i = static_cast<int>(threadIdx.x); i < query_count * reader.width; i += kLanes)
            rotated[i] = source[i];
        hadamard(rotated, query_count, reader.width, false);
        source = rotated;
    }

    std::uint32_t q[kSteps][4], q_low[kSteps][4];
    repeat<kSteps>([&]<int S>() {
        const int k = warp * kWarpWidth + S * 16 + t4 * 2;
        const auto fetch = [&](int query, int at, std::uint32_t &high, std::uint32_t &low) {
            const float *from = source + static_cast<std::size_t>(query) * reader.width;
            const bool live = query < query_count;
            splitPair<BF>(live && at < reader.width ? from[at] : 0.0f,
                          live && at + 1 < reader.width ? from[at + 1] : 0.0f, high, low);
        };
        fetch(gid, k, q[S][0], q_low[S][0]);
        fetch(gid, k + 8, q[S][2], q_low[S][2]);
        if constexpr (HighQueries)
        {
            fetch(gid + 8, k, q[S][1], q_low[S][1]);
            fetch(gid + 8, k + 8, q[S][3], q_low[S][3]);
        }
        else q[S][1] = q[S][3] = q_low[S][1] = q_low[S][3] = 0u;
    });
    if constexpr (C == Codec::Q8_1) __syncthreads();

    for (int part_begin = begin; part_begin < end; part_begin += kQsaPartKeys)
    {
        const int part_end = part_begin + kQsaPartKeys < end ? part_begin + kQsaPartKeys : end;
        float sum[kColumns][4];
        repeat<kColumns>([&]<int N>() { sum[N][0] = sum[N][1] = sum[N][2] = sum[N][3] = 0.0f; });
        float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;

        reader.load(tiles, 0, part_begin, part_end);
        if constexpr (kStages == 2) reader.load(tiles, 1, part_begin + kTileKeys, part_end);
        int stage = 0;

        for (int first = part_begin; first < part_end; first += kTileKeys)
        {
            PageReader<C, Width>::template arrived<kStages - 1>();
            __syncthreads();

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

            const auto weigh = [&](int query, float &m, float &l, std::uint32_t &h0, std::uint32_t &h1,
                                   std::uint32_t &w0, std::uint32_t &w1) -> float {
                const auto at = [&](int c) {
                    if (first + c >= part_end) return -FLT_MAX;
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
            const float keep0 = weigh(gid, m0, l0, p0, p2, r0, r2);
            float keep1 = 1.0f;
            if constexpr (HighQueries) keep1 = weigh(gid + 8, m1, l1, p1, p3, r1, r3);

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
            __syncthreads();

            reader.load(tiles, stage, first + kStages * kTileKeys, part_end);
            if constexpr (kStages == 2) stage ^= 1;
        }
        PageReader<C, Width>::template arrived<0>();
        close(sum, m0, l0, m1, l1);
    }
}

/** @brief Step 4a (Decode): One CTA computes one 64-token part of one row and head group into SummaryBank. */
template <Codec C, bool HighQueries>
__global__ __launch_bounds__(kLanes, kBlocksPerSM) void summarizeSparseDecode(Section section, CodecTables tables, Heads heads,
    const DecodeWork *__restrict__ work, const float *__restrict__ Q, const std::int32_t *__restrict__ selected,
    const std::int32_t *__restrict__ selected_count, SummaryBank bank, float scale)
{
    __shared__ Tiles<C, kQsaHeadDim> tiles;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int groups = heads.groups(), per_key = groups / heads.keys;

    const int part_idx = static_cast<int>(blockIdx.x);
    const int group = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.z);
    if (row >= work->rows) return;
    const int visible = selected_count[row];
    const int part_begin = part_idx * kQsaPartKeys;
    if (part_begin >= visible) return;
    const int part_end = part_begin + kQsaPartKeys < visible ? part_begin + kQsaPartKeys : visible;

    const Row r = work->row[row];
    const int key_head = group / per_key, in_key = (group % per_key) * heads.group();
    const int first_head = key_head * heads.per_key + in_key;
    const int count = min(heads.group(), heads.per_key - in_key);
    const float *q_ptr = Q + (static_cast<std::size_t>(row) * heads.queries + first_head) * heads.width;
    const std::int32_t *sel = ((r.position + 1u) / kQsaPoolSize > kQsaKeepPools)
        ? (selected + static_cast<std::size_t>(row) * kQsaSelectedCap) : nullptr;
    const SelectedPageReader<C, kQsaHeadDim> reader{section, tables, section.entries(r.request), sel, key_head, heads.width};

    summarizeSelectedRange<C, kQsaHeadDim, HighQueries>(reader, q_ptr, count, scale, part_begin, part_end, tiles,
        [&](const auto &sum, float m0, float l0, float m1, float l1) {
            const auto store = [&](int query, int column, float m, float l) {
                if (query >= count) return;
                const std::size_t at = (static_cast<std::size_t>(row) * kQsaMaxParts + static_cast<std::size_t>(part_idx)) * heads.queries
                    + static_cast<std::size_t>(first_head + query);
                if (warp == 0 && t4 == 0) { bank.highest[at] = m; bank.total[at] = l; }
                repeat<kQsaHeadDim / 32>([&]<int N>() {
                    const int d = warp * (kQsaHeadDim / 4) + N * 8 + t4 * 2;
                    bank.sum[at * kQsaHeadDim + d] = sum[N][column];
                    bank.sum[at * kQsaHeadDim + d + 1] = sum[N][column + 1];
                });
            };
            store(gid, 0, m0, l0);
            if constexpr (HighQueries) store(gid + 8, 2, m1, l1);
        });
}

/** @brief Step 4b (Decode): One CTA folds all 64-token parts of one `(row, head)` in ascending order. */
template <Codec C>
__global__ __launch_bounds__(kQsaHeadDim, kBlocksPerSM) void foldSparseDecode(CodecTables tables, Heads heads,
    const DecodeWork *__restrict__ work, const std::int32_t *__restrict__ selected_count, SummaryBank bank, float *__restrict__ out)
{
    __shared__ float vector[kQsaHeadDim];
    const int d = static_cast<int>(threadIdx.x);
    const int unit = static_cast<int>(blockIdx.x);
    const int row = unit / heads.queries;
    const int head = unit % heads.queries;
    if (row >= work->rows) return;

    const int parts = (selected_count[row] + kQsaPartKeys - 1) / kQsaPartKeys;
    float m = -FLT_MAX, l = 0.0f, value = 0.0f;
    const std::size_t row_base = static_cast<std::size_t>(row) * kQsaMaxParts;
    for (int p = 0; p < parts; ++p)
    {
        const std::size_t at = (row_base + static_cast<std::size_t>(p)) * heads.queries + static_cast<std::size_t>(head);
        float keep, take;
        foldScales(m, l, bank.highest[at], bank.total[at], keep, take);
        value = foldValue(value, bank.sum[at * kQsaHeadDim + d], keep, take);
    }
    vector[d] = value * (1.0f / l);
    __syncthreads();
    writeOutputs<C>(vector, 1, kQsaHeadDim, tables, head / heads.per_key,
        out + static_cast<std::size_t>(unit) * kQsaHeadDim, 0);
}

/** @brief Step 4 (Prefill): One CTA owns one `(row, head_group)` and folds all 64-token parts on the fly. */
template <Codec C, bool HighQueries>
__global__ __launch_bounds__(kLanes, kBlocksPerSM) void attendSparsePrefill(Section section, CodecTables tables, Heads heads,
    const PrefillWork *__restrict__ work, const float *__restrict__ Q, const std::int32_t *__restrict__ selected,
    const std::int32_t *__restrict__ selected_count, float *__restrict__ out, float scale)
{
    __shared__ Tiles<C, kQsaHeadDim> tiles;
    constexpr int kColumns = kQsaHeadDim / 32;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int groups = heads.groups(), per_key = groups / heads.keys;

    const int group = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= work->rows) return;
    const int visible = selected_count[row];
    const Row r = work->at(row);
    const int key_head = group / per_key, in_key = (group % per_key) * heads.group();
    const int first_head = key_head * heads.per_key + in_key;
    const int count = min(heads.group(), heads.per_key - in_key);
    const std::size_t row_head_offset = (static_cast<std::size_t>(row) * heads.queries + first_head) * kQsaHeadDim;
    const std::int32_t *sel = ((r.position + 1u) / kQsaPoolSize > kQsaKeepPools)
        ? (selected + static_cast<std::size_t>(row) * kQsaSelectedCap) : nullptr;
    const SelectedPageReader<C, kQsaHeadDim> reader{section, tables, section.entries(r.request), sel, key_head, kQsaHeadDim};

    float value[kColumns][4];
    repeat<kColumns>([&]<int N>() { value[N][0] = value[N][1] = value[N][2] = value[N][3] = 0.0f; });
    float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;

    summarizeSelectedRange<C, kQsaHeadDim, HighQueries>(reader, Q + row_head_offset, count, scale, 0, visible, tiles,
        [&](const auto &sum, float part_m0, float part_l0, float part_m1, float part_l1) {
            float keep0, take0;
            foldScales(m0, l0, part_m0, part_l0, keep0, take0);
            repeat<kColumns>([&]<int N>() {
                value[N][0] = foldValue(value[N][0], sum[N][0], keep0, take0);
                value[N][1] = foldValue(value[N][1], sum[N][1], keep0, take0);
            });
            if constexpr (HighQueries)
            {
                float keep1, take1;
                foldScales(m1, l1, part_m1, part_l1, keep1, take1);
                repeat<kColumns>([&]<int N>() {
                    value[N][2] = foldValue(value[N][2], sum[N][2], keep1, take1);
                    value[N][3] = foldValue(value[N][3], sum[N][3], keep1, take1);
                });
            }
        });
    __syncthreads();
    float *vectors = vectorsIn(tiles);
    const auto put = [&](int query, int column, float total) {
        if (query >= count) return;
        const float normal = 1.0f / total;
        repeat<kColumns>([&]<int N>() {
            const int d = warp * (kQsaHeadDim / 4) + N * 8 + t4 * 2;
            vectors[query * kQsaHeadDim + d] = value[N][column] * normal;
            vectors[query * kQsaHeadDim + d + 1] = value[N][column + 1] * normal;
        });
    };
    put(gid, 0, l0);
    if constexpr (HighQueries) put(gid + 8, 2, l1);
    __syncthreads();
    writeOutputs<C>(vectors, count, kQsaHeadDim, tables, key_head, out + row_head_offset, kQsaHeadDim);
}

template <class Run>
cudaError_t dispatchSparseCodec(Codec codec, Run &&run)
{
    switch (codec)
    {
    case Codec::FP32: run.template operator()<Codec::FP32>(); return cudaGetLastError();
    case Codec::FP16: run.template operator()<Codec::FP16>(); return cudaGetLastError();
    case Codec::BF16: run.template operator()<Codec::BF16>(); return cudaGetLastError();
    case Codec::Q8_1: run.template operator()<Codec::Q8_1>(); return cudaGetLastError();
    case Codec::AnchoredQ8_1: run.template operator()<Codec::AnchoredQ8_1>(); return cudaGetLastError();
    case Codec::AnchoredTQ4: run.template operator()<Codec::AnchoredTQ4>(); return cudaGetLastError();
    case Codec::AnchoredTQ8: run.template operator()<Codec::AnchoredTQ8>(); return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}
} // namespace

bool supportedSparse(const Layer &layer)
{
    return supported(layer) && layer.heads.width == kQsaHeadDim &&
           layer.section.index_row_bytes == kQsaIndexDim * sizeof(float) &&
           layer.section.index_row_tokens == kQsaPoolSize &&
           layer.section.page_rows % kQsaPoolSize == 0;
}

cudaError_t launchPagedQSA(const PagedQSAParams &p, cudaStream_t stream)
{
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread) return cudaErrorInvalidValue;
    if (!supportedSparse(p.layer) || (p.decode == nullptr) == (p.piece == nullptr) || p.rows <= 0 || p.width <= 0 ||
        (p.decode && p.rows % p.width != 0) || p.block_capacity <= 0 || !p.Q || !p.index_query || !p.raw_keys ||
        !p.query_norm || !p.key_norm || !p.partial_keys_bank || !p.prepared_query || !p.scores || !p.selected ||
        !p.selected_count || !p.output)
        return cudaErrorInvalidValue;
    if (p.decode && (!p.summaries.sum || !p.summaries.highest || !p.summaries.total))
        return cudaErrorInvalidValue;
    if (p.decode && p.width > 1 && !p.partial_keys_trace)
        return cudaErrorInvalidValue;

    IndexerKernelArgs args{};
    args.section = p.layer.section;
    args.decode = p.decode;
    args.piece = p.piece;
    args.rows = p.rows;
    args.width = p.width;
    args.block_capacity = p.block_capacity;
    args.index_query = p.index_query;
    args.raw_keys = p.raw_keys;
    args.query_norm = p.query_norm;
    args.key_norm = p.key_norm;
    args.norm_epsilon = p.norm_epsilon;
    for (int i = 0; i < 32; ++i) args.inverse_frequencies[i] = p.inverse_frequencies[static_cast<std::size_t>(i)];
    args.partial_keys_bank = p.partial_keys_bank;
    args.partial_keys_trace = p.partial_keys_trace;
    args.prepared_query = p.prepared_query;
    args.scores = p.scores;
    args.selected = p.selected;
    args.selected_count = p.selected_count;

    const int max_requests = p.decode ? (p.rows / p.width) : 1;
    const int req_cap_rows = p.decode ? p.width : p.rows;
    const int pools_per_req = (req_cap_rows + kQsaPoolSize - 1) / kQsaPoolSize;
    const int pool_ctas = max_requests * pools_per_req;
    const int query_ctas = p.rows * kQsaIndexHeads;

    pagedQsaPrepareAndPool<<<static_cast<unsigned>(pool_ctas + query_ctas), kQsaIndexDim, 0, stream>>>(args, pools_per_req, pool_ctas);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;

    if (p.block_capacity > kQsaKeepPools)
    {
        const int score_x = std::min((p.block_capacity + 7) / 8, 128);
        pagedQsaScorePools<<<dim3(static_cast<unsigned>(score_x), static_cast<unsigned>(p.rows)), 256, 0, stream>>>(args);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    }

    pagedQsaSelectAndUpdatePartial<<<static_cast<unsigned>(p.rows + max_requests), 256, 0, stream>>>(args);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;

    const bool high_queries = p.layer.heads.group() > 8;
    const int groups = p.layer.heads.groups();
    if (p.decode)
    {
        return dispatchSparseCodec(p.layer.codec, [&]<Codec C>() {
            const dim3 grid(static_cast<unsigned>(kQsaMaxParts), static_cast<unsigned>(groups), static_cast<unsigned>(p.rows));
            if (high_queries)
                summarizeSparseDecode<C, true><<<grid, kLanes, 0, stream>>>(p.layer.section, p.layer.tables, p.layer.heads,
                    p.decode, p.Q, p.selected, p.selected_count, p.summaries, p.layer.scale);
            else
                summarizeSparseDecode<C, false><<<grid, kLanes, 0, stream>>>(p.layer.section, p.layer.tables, p.layer.heads,
                    p.decode, p.Q, p.selected, p.selected_count, p.summaries, p.layer.scale);
            if (cudaGetLastError() == cudaSuccess)
                foldSparseDecode<C><<<static_cast<unsigned>(p.rows * p.layer.heads.queries), kQsaHeadDim, 0, stream>>>(
                    p.layer.tables, p.layer.heads, p.decode, p.selected_count, p.summaries, p.output);
        });
    }
    return dispatchSparseCodec(p.layer.codec, [&]<Codec C>() {
        const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(p.rows));
        if (high_queries)
            attendSparsePrefill<C, true><<<grid, kLanes, 0, stream>>>(p.layer.section, p.layer.tables, p.layer.heads,
                p.piece, p.Q, p.selected, p.selected_count, p.output, p.layer.scale);
        else
            attendSparsePrefill<C, false><<<grid, kLanes, 0, stream>>>(p.layer.section, p.layer.tables, p.layer.heads,
                p.piece, p.Q, p.selected, p.selected_count, p.output, p.layer.scale);
    });
}
} // namespace llaminar2::cuda::paged
