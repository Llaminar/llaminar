/**
 * @file CUDAPagedAttentionKernels.cuh
 * @brief The three attention kernels over the page pool: decode parts, their fold, and prefill tiles.
 *
 * A grid never has more blocks than units. If it has fewer, a block goes on with the
 * next unit. Live work is device data; the kernels read it when they start.
 */
#pragma once

#include "kernels/cuda/paged/CUDAPagedAttention.h"
#include "kernels/cuda/paged/CUDAPagedAttentionBody.cuh"

namespace llaminar2::cuda::paged
{
/** @brief Decode, step 1. A unit is one part of one row, for one group of heads that share a KV head. */
template <Codec C, int Width, bool HighQueries>
__global__ __launch_bounds__(kLanes, kBlocksPerSM) void summarizeDecode(Section section, CodecTables tables, Heads heads,
    const DecodeWork *__restrict__ work, const float *__restrict__ Q, SummaryBank bank, float scale)
{
    __shared__ Tiles<C, Width> tiles;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
    const int groups = heads.groups(), per_key = groups / heads.keys, units = work->parts * groups;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        const int part_of_step = unit / groups, group = unit % groups;
        int i = 0;
        while (work->first_part[i + 1] <= part_of_step) ++i;
        const Row row = work->row[i];
        const int keys = partKeys(row.position), begin = (part_of_step - work->first_part[i]) * keys;
        const int key_head = group / per_key, in_key = group % per_key * heads.group();
        const int first_head = key_head * heads.per_key + in_key;
        const Queries queries{Q + (static_cast<std::size_t>(i) * heads.queries + first_head) * heads.width,
            static_cast<std::size_t>(heads.width), min(heads.group(), heads.per_key - in_key), static_cast<int>(row.position), 0};
        PageReader<C, Width> pages{section, tables, section.entries(row.request), key_head, heads.width};
        summarizeParts<C, Width, HighQueries>(pages, queries, scale, begin, min(begin + keys, static_cast<int>(row.position) + 1), tiles,
            [&](bool, bool, const auto &sum, float m0, float l0, float m1, float l1) {
                const auto store = [&](int query, int column, float m, float l) {
                    if (query >= queries.count) return;
                    const std::size_t at = static_cast<std::size_t>(part_of_step) * heads.queries + first_head + query;
                    if (warp == 0 && t4 == 0) { bank.highest[at] = m; bank.total[at] = l; }
                    repeat<Width / 32>([&]<int N>() {
                        const int d = warp * (Width / 4) + N * 8 + t4 * 2;
                        if (d < heads.width) bank.sum[at * heads.width + d] = sum[N][column];
                        if (d + 1 < heads.width) bank.sum[at * heads.width + d + 1] = sum[N][column + 1];
                    });
                };
                store(gid, 0, m0, l0);
                if constexpr (HighQueries) store(gid + 8, 2, m1, l1);
            });
        __syncthreads(); // The next unit reuses the tiles.
    }
}

/** @brief Decode, step 2. A unit is one head of one row; it folds that row's parts in key order. One lane per coordinate. */
template <Codec C, int Width>
__global__ __launch_bounds__(Width, kBlocksPerSM) void foldDecode(CodecTables tables, Heads heads, const DecodeWork *__restrict__ work,
    SummaryBank bank, float *__restrict__ out)
{
    __shared__ float vector[Width];
    constexpr int kAhead = 8; // Parts loaded together. Loading one after another costs a memory latency for each.
    const int units = work->rows * heads.queries, d = threadIdx.x;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        const int i = unit / heads.queries, head = unit % heads.queries, parts = work->first_part[i + 1];
        float m = -FLT_MAX, l = 0.0f, value = 0.0f;
        for (int first = work->first_part[i]; first < parts; first += kAhead)
        {
            float highest[kAhead], total[kAhead], sum[kAhead];
            repeat<kAhead>([&]<int P>() {
                const bool live = first + P < parts;
                const std::size_t at = static_cast<std::size_t>(first + P) * heads.queries + head;
                highest[P] = live ? bank.highest[at] : 0.0f;
                total[P] = live ? bank.total[at] : 0.0f;
                sum[P] = live && d < heads.width ? bank.sum[at * heads.width + d] : 0.0f;
            });
            repeat<kAhead>([&]<int P>() {
                float keep, take;
                foldScales(m, l, highest[P], total[P], keep, take);
                value = foldValue(value, sum[P], keep, take);
            });
        }
        if (d < heads.width) vector[d] = value * (1.0f / l);
        __syncthreads();
        writeOutputs<C>(vector, 1, heads.width, tables, head / heads.per_key, out + static_cast<std::size_t>(unit) * heads.width, 0);
        __syncthreads();
    }
}

/** @brief Prefill. A unit is one query head of up to 16 rows; its block walks the whole history and folds on the way. */
template <Codec C, int Width>
__global__ __launch_bounds__(kLanes, kBlocksPerSM) void attendPrefill(Section section, CodecTables tables, Heads heads,
    const PrefillWork *__restrict__ work, const float *__restrict__ Q, float *__restrict__ out, float scale)
{
    __shared__ Tiles<C, Width> tiles;
    constexpr int kColumns = Width / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
    const int units = prefillTiles(work->rows) * heads.queries;
    const std::size_t row_floats = static_cast<std::size_t>(heads.queries) * heads.width;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        const int first_row = unit / heads.queries * kTileQueries, head = unit % heads.queries, key_head = head / heads.per_key;
        const std::size_t at = first_row * row_floats + static_cast<std::size_t>(head) * heads.width;
        const Queries queries{Q + at, row_floats, min(kTileQueries, work->rows - first_row),
            static_cast<int>(work->first.position) + first_row, 1};
        PageReader<C, Width> pages{section, tables, section.entries(work->first.request), key_head, heads.width};
        float value[kColumns][4], m[2] = {-FLT_MAX, -FLT_MAX}, l[2] = {0.0f, 0.0f};
        repeat<kColumns>([&]<int N>() { value[N][0] = value[N][1] = value[N][2] = value[N][3] = 0.0f; });
        summarizeParts<C, Width, true>(pages, queries, scale, 0, queries.position + queries.count, tiles,
            [&](bool ends0, bool ends1, const auto &sum, float m0, float l0, float m1, float l1) {
                const auto take_part = [&](int half, float part_m, float part_l) {
                    float keep, take;
                    foldScales(m[half], l[half], part_m, part_l, keep, take);
                    repeat<kColumns>([&]<int N>() {
                        value[N][2 * half] = foldValue(value[N][2 * half], sum[N][2 * half], keep, take);
                        value[N][2 * half + 1] = foldValue(value[N][2 * half + 1], sum[N][2 * half + 1], keep, take);
                    });
                };
                if (ends0) take_part(0, m0, l0);
                if (ends1) take_part(1, m1, l1);
            });
        __syncthreads(); // The finished vectors take the place of the tiles.
        float *vectors = vectorsIn(tiles);
        const auto put = [&](int query, int column, float total) {
            if (query >= queries.count) return;
            const float normal = 1.0f / total;
            repeat<kColumns>([&]<int N>() {
                const int d = warp * (Width / 4) + N * 8 + t4 * 2;
                if (d < heads.width) vectors[query * heads.width + d] = value[N][column] * normal;
                if (d + 1 < heads.width) vectors[query * heads.width + d + 1] = value[N][column + 1] * normal;
            });
        };
        put(gid, 0, l[0]);
        put(gid + 8, 2, l[1]);
        __syncthreads();
        writeOutputs<C>(vectors, queries.count, heads.width, tables, key_head, out + at, row_floats);
        __syncthreads();
    }
}
} // namespace llaminar2::cuda::paged
