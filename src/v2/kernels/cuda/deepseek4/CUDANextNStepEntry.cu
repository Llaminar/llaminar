/**
 * @file CUDANextNStepEntry.cu
 * @brief One cooperative kernel from the predecessor token to the trunk of a NextN draft layer.
 */
#include <cuda_fp16.h>
#include "CUDANextNStepEntry.h"
#include "CUDADeepSeekV4DraftHead.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    using Program = CUDANextNStepEntryProgram;
    constexpr int kThreads = 256, kWarps = kThreads / 32, kResidents = 2, kHidden = CUDADraftHeadPlane::kMaxWidth, kOwn = kHidden / kThreads;
    constexpr int kRows = Program::kStreams + 1, kEmbedding = Program::kStreams; ///< Held rows: the residual streams, then the embedding.
    constexpr int kSegment = draft_head::kBlocks / (kWarps / 2);                ///< Blocks of 32 values that one warp projects: a quarter of the embedding or of a stream.
    static_assert(kSegment % draft_head::kAhead == 0);

    struct Args
    {
        CUDANextNStepSource source;
        CUDANextNJoin join;
        CUDADraftHeadPlane joint;
        uint2 *codes;  ///< [128 blocks, kRows, 4 lanes], the live lanes of draft_head::Rows.
        float *scales; ///< [128 blocks, kRows].
        float *output;
    };
    struct Scratch
    {
        draft_head::Rows rows;
        float parts[kWarps][16][Program::kStreams]; ///< Chains of the eight warps. An embedding warp uses the first stream only.
        float slots[kWarps];
    };

    /** @return Reciprocal root mean square of the values of all threads: each thread adds its own in ascending order, then pairs of lanes, then the warps in order. */
    __device__ __forceinline__ float inverseRms(const float (&x)[kOwn], float eps, float *slots)
    {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < kOwn; ++i) sum = fmaf(x[i], x[i], sum);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, stride);
        if (!(threadIdx.x & 31u)) slots[threadIdx.x >> 5] = sum;
        __syncthreads();
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += slots[w];
        __syncthreads();
        return __fdiv_rn(1.f, __fsqrt_rn(__fdiv_rn(sum, static_cast<float>(kHidden)) + eps));
    }
    __device__ __forceinline__ float issueFloat(const float *from)
    {
        float v;
        asm volatile("ld.global.f32 %0,[%1];" : "=f"(v) : "l"(from));
        return v;
    }

    /** @brief Normalize, scale and round one row; publish it in the order of the held rows. */
    __device__ __forceinline__ void publishRow(const Args &a, int token, int row, float *slots)
    {
        const int t = threadIdx.x, k = t & 31, warp = t >> 5;
        const bool embedded = row == kEmbedding;
        const float *const stream = (a.source.step ? a.join.residuals : a.join.leading) + static_cast<std::size_t>(embedded ? 0 : row) * kHidden;
        const std::size_t first = static_cast<std::size_t>(token) * kHidden;
        const float *const gain = embedded ? a.join.embeddingGain : a.join.hiddenGain;
        float x[kOwn], g[kOwn];
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            const int d = t + i * kThreads;
            if (embedded && a.join.sourceType == TensorType::BF16) x[i] = __uint_as_float(static_cast<unsigned>(static_cast<const std::uint16_t *>(a.join.embeddingSource)[first + d]) << 16);
            else x[i] = issueFloat(embedded ? static_cast<const float *>(a.join.embeddingSource) + first + d : stream + d);
            g[i] = issueFloat(gain + d);
        }
        const float inverse = inverseRms(x, a.join.normEps, slots);
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            const int block = warp + i * kWarps;
            float scale;
            const int code = draft_head::roundBlock(x[i] * inverse * g[i], scale);
            reinterpret_cast<std::int8_t *>(a.codes + (block * kRows + row) * 4 + (k & 15) / 4)[(k & 3) + (k >> 4) * 4] = static_cast<std::int8_t>(code);
            if (!k) a.scales[block * kRows + row] = scale * draft_head::kPerScaleUnit;
        }
    }

    /** @brief Bring all rounded rows into shared memory. All loads leave together. */
    __device__ __forceinline__ void holdRows(const Args &a, draft_head::Rows &rows)
    {
        constexpr int kPairs = draft_head::kBlocks * kRows * 4 / 2, kEach = kPairs / kThreads, kQuads = draft_head::kBlocks * kRows / 4;
        static_assert(kPairs % kThreads == 0 && kQuads <= kThreads);
        const int t = threadIdx.x;
        uint4 codes[kEach], scales{};
#pragma unroll
        for (int i = 0; i < kEach; ++i) codes[i] = draft_head::issue(a.codes + 2 * (t + i * kThreads));
        if (t < kQuads) scales = draft_head::issue(a.scales + 4 * t);
#pragma unroll
        for (int i = 0; i < kEach; ++i)
        {
            const int at = 2 * (t + i * kThreads); // The two operands of a pair belong to the same row and block.
            uint2 *const to = &rows.codes[at / (4 * kRows)][at % (4 * kRows)];
            to[0] = make_uint2(codes[i].x, codes[i].y);
            to[1] = make_uint2(codes[i].z, codes[i].w);
        }
        if (t < kQuads)
        {
            const float v[4] = {__uint_as_float(scales.x), __uint_as_float(scales.y), __uint_as_float(scales.z), __uint_as_float(scales.w)};
#pragma unroll
            for (int i = 0; i < 4; ++i) rows.scales[(4 * t + i) / kRows][(4 * t + i) % kRows] = v[i];
        }
        __syncthreads();
    }

    __global__ __launch_bounds__(kThreads, kResidents) void nextNStepEntryKernel(const __grid_constant__ Args a)
    {
        __shared__ Scratch s;
        const auto grid = cooperative_groups::this_grid();
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, pair = lane & 3;
        if (blockIdx.x < static_cast<unsigned>(kRows))
        {
            const int step = a.source.step, frontier = *a.source.frontier, token = step ? a.source.proposals[step - 1] : *a.source.anchor;
            if (frontier <= 0 || step > a.source.contextLimit - frontier || token < 0 || token >= a.source.vocab) __trap();
            if (!blockIdx.x && !t) // As nextNStepRowKernel().
            {
                a.join.rows.tokens[0] = token;
                a.join.rows.positions[0] = frontier - 1 + step;
                a.join.rows.residuals[0] = step ? 0 : -1;
                a.join.rows.counts[0] = 1;
                a.join.rows.counts[1] = a.join.hc;
            }
            publishRow(a, token, static_cast<int>(blockIdx.x), s.slots);
        }
        // The projection can begin on its way: the matrix does not depend on the rows.
        const bool ofStreams = warp >= kWarps / 2;
        const int first = warp * kSegment;
        draft_head::Chunk arriving;
        draft_head::request(a.joint, static_cast<int>(blockIdx.x), first, arriving);
        grid.sync(); // The streams have been read, so their storage may take the output.
        holdRows(a, s.rows);
#pragma unroll 1
        for (int group = blockIdx.x; group * CUDADraftHeadPlane::kGroup < kHidden; group += gridDim.x)
        {
            float sum[4] = {};
#pragma unroll 1
            for (int block = 0; block < kSegment; block += draft_head::kAhead)
            {
                const draft_head::Chunk now = arriving;
                const bool last = block + draft_head::kAhead == kSegment;
                draft_head::request(a.joint, last ? group + static_cast<int>(gridDim.x) : group, first + (last ? 0 : block + draft_head::kAhead), arriving);
                draft_head::accumulate(now, s.rows, first % draft_head::kBlocks + block, sum);
            }
            // Lanes with pair p have the rows 2 p and 2 p + 1: the streams lie in pairs 0 and 1, the embedding is the first row of pair 2.
            if (ofStreams && pair < 2)
#pragma unroll
                for (int i = 0; i < 4; ++i) s.parts[warp][g + 8 * (i >> 1)][2 * pair + (i & 1)] = sum[i];
            if (!ofStreams && 2 * pair == kEmbedding)
#pragma unroll
                for (int i = 0; i < 4; i += 2) s.parts[warp][g + 8 * (i >> 1)][0] = sum[i];
            __syncthreads();
            if (t < 16 * Program::kStreams)
            {
                const int column = t >> 2, stream = t & 3;
                const float embedding = (s.parts[0][column][0] + s.parts[1][column][0]) + (s.parts[2][column][0] + s.parts[3][column][0]);
                const float residual = (s.parts[4][column][stream] + s.parts[5][column][stream]) + (s.parts[6][column][stream] + s.parts[7][column][stream]);
                a.output[static_cast<std::size_t>(stream) * kHidden + group * CUDADraftHeadPlane::kGroup + column] = embedding + residual;
            }
            __syncthreads();
        }
    }
}

struct CUDANextNStepEntryProgram::Impl
{
    Args args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

CUDANextNStepEntryProgram::CUDANextNStepEntryProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

CUDANextNStepEntryProgram CUDANextNStepEntryProgram::prepare(DeviceId device, const CUDANextNStepEntryBinding &b, std::uint64_t generation)
{
    const auto &j = b.join;
    const auto &s = b.source;
    if (!device.is_cuda() || !admits(j.hidden, j.hc, j.sourceType) || j.capacity != 1 || j.counted || !s.frontier || !s.anchor || !s.proposals || s.step < 0 || s.contextLimit <= s.step ||
        s.vocab <= 0 || s.vocab != j.vocab || !j.rows.counts || !j.rows.tokens || !j.rows.positions || !j.rows.residuals || !std::isfinite(j.normEps) || j.normEps <= 0.f ||
        !j.embeddingSource || !j.leading || !j.residuals || !j.embeddingGain || !j.hiddenGain || !b.output || b.output == j.leading || !b.joint.codes || !b.joint.scales ||
        b.joint.first || b.joint.columns != j.hidden || b.joint.width != 2 * j.hidden || b.exchange.size() < exchangeBytes() || reinterpret_cast<std::uintptr_t>(b.exchange.data()) % 16u)
        throw std::invalid_argument("NextN step entry has incomplete operands or a shape that it does not admit");
    auto *const codes = reinterpret_cast<uint2 *>(b.exchange.data());
    auto *const scales = reinterpret_cast<float *>(b.exchange.data() + static_cast<std::size_t>(draft_head::kBlocks) * kRows * CUDADraftHeadPlane::kBlock);
    const auto native = Boundary::prepare(device, reinterpret_cast<const void *>(nextNStepEntryKernel), kThreads, 0u, generation);
    const auto blocks = std::min(static_cast<unsigned>(CUDADraftHeadPlane::groups(j.hidden)), static_cast<unsigned>(native.maximumGrid()));
    if (blocks < static_cast<unsigned>(kRows)) throw std::invalid_argument("NextN step entry has no resident grid");
    return CUDANextNStepEntryProgram(std::make_shared<const Impl>(Impl{Args{s, j, b.joint, codes, scales, b.output}, native, blocks}));
}

void CUDANextNStepEntryProgram::record(void *stream, std::uint64_t generation) const
{
    auto args = impl_->args;
    void *parameters[]{&args};
    Boundary::launch(impl_->native, parameters, impl_->blocks, stream, generation);
}
} // namespace llaminar2::deepseek4
