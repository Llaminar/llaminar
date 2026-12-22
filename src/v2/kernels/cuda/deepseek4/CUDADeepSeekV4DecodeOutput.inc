/**
 * @file CUDADeepSeekV4DecodeOutput.inc
 * @brief Participant-local fixed-row CUDA output/HC tile program.
 *
 * Included by the native DeepSeek-V4 compilation unit after the original tile
 * definitions. Each phase consumes only the preceding live publication. The
 * original FP32 intermediate remains visible, including the final projection
 * rounding boundary before the ordered in-place HC column write.
 */
#include "CUDADeepSeekV4DecodeOutput.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.cuh"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"

#include <cooperative_groups.h>
#include <limits>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace floating = ::llaminar2::cuda::floating_projection;
    namespace native_projection = ::llaminar2::cuda::retained_projection;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    using cuda_detail::kThreads;
    using cuda_detail::publishHCColumn;
    using cuda_detail::executeGroupedProjectionTile;
    using cuda_detail::kProjectionOutputsPerCTA;
    using cuda_detail::kProjectionColumns;

    /** @brief Exact by-value addresses and geometry supplied by the already admitted graph. */
    struct DecodeOutputArgs
    {
        GroupedProjectionArgs a;
        HCWriteArgs hc;
        float *projection;
        DeviceNativeQuantisedMatrixDesc native;
        const void *floatingWeights;
        std::int8_t *codes;
        float *scales;
        int columns;
        unsigned groupsTiles;
        unsigned partitions;
        unsigned blocksPerPartition;
        RawStoreArgs raw;
        PeerPushBinding sum; ///< A pre-sum sends its partial through this; the reduced post receives through it.

        /** @return The epoch tag for the 512-column lane of `column`. Read it before the projection, not after. */
        __device__ __forceinline__ unsigned openSum(unsigned column) const
        { return sum.endpoints ? ::llaminar2::cuda::inline_rank_sum::epochOf(sum, column) : 0u; }
        /** @brief Store one finished column of the local partial and push it when the sum is declared inline. */
        __device__ __forceinline__ void publish(unsigned column, float value, unsigned epoch) const
        {
            projection[column] = value;
            if (sum.endpoints) ::llaminar2::cuda::inline_rank_sum::send(sum, column, value, epoch);
        }
    };

    /** @brief Reuse CTA backing only after the preceding role's resident phase has joined. */
    union DecodeOutputScratch
    {
        float grouped[1][kProjectionColumns];
        float native[native_projection::kPartitionChunk][32];
        float floating[kThreads];
        cuda_detail::RawRingPackScratch raw;
    };

    /** @brief One physical compiled body per encoding family, with no runtime dispatch of child kernels. */
    using Program = native_projection::DecodeKind;

    /** @brief Shared fixed-row Wo-A leaf for TP. Read the live input directly
     * and preserve each original lane's FMA chain and XOR fold. */
    __device__ __forceinline__ void publishDecodeWoA(const GroupedProjectionArgs &a)
    {
            constexpr unsigned warps = kThreads / 32u;
            const unsigned lane = threadIdx.x % 32u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            // SM120 and SM121 spill with dispatch outside the column loop (20 B stores / 28 B loads).
            const auto project = [&]<WeightFormat Format>()
            {
                for (auto col = blockIdx.x * warps + threadIdx.x / 32u;
                     col < static_cast<unsigned>(a.groups * a.rank); col += gridDim.x * warps)
                {
                    const auto *x = a.input + static_cast<std::size_t>(col / a.rank) * a.groupWidth;
                    const auto base = static_cast<std::size_t>(col) * a.groupWidth;
                    float acc = 0.0f;
                    const auto load = [&](unsigned k) {
                        if constexpr (Format == WeightFormat::Q8_0) {
                            const auto *b = static_cast<const std::uint8_t *>(a.weight) +
                                ((base + k) / 32u) * math::kQ8BlockBytes;
                            return math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                        } else if constexpr (Format == WeightFormat::BF16)
                            return math::bf16ToFloat(static_cast<const std::uint16_t *>(a.weight)[base+k]);
                        else return static_cast<const float *>(a.weight)[base+k];
                    };
                    const auto input = [&](unsigned k) {
                        if constexpr (Format == WeightFormat::Q8_0) {
                            const auto *b = static_cast<const std::uint8_t *>(a.weight) +
                                ((base + k) / 32u) * math::kQ8BlockBytes;
                            return static_cast<float>(static_cast<std::int8_t>(b[2+lane])) * x[k];
                        } else return x[k];
                    };
                    const unsigned width = a.groupWidth;
                    const unsigned main = width & ~127u;
                    unsigned k = lane;
                    for (; k < main; k += 128u) {
                        const float w0=load(k), w1=load(k+32), w2=load(k+64), w3=load(k+96);
                        acc=fmaf(w0,input(k),acc);
                        acc=fmaf(w1,input(k+32),acc);
                        acc=fmaf(w2,input(k+64),acc);
                        acc=fmaf(w3,input(k+96),acc);
                    }
                    for (; k < width; k += 32u) acc=fmaf(load(k),input(k),acc);
                    const float sum = cuda_detail::warpSum(acc);
                    if (lane == 0u) a.output[col] = sum;
                }
            };
            switch (a.format) {
            case WeightFormat::Q8_0: project.template operator()<WeightFormat::Q8_0>(); break;
            case WeightFormat::BF16: project.template operator()<WeightFormat::BF16>(); break;
            case WeightFormat::FP32: project.template operator()<WeightFormat::FP32>(); break;
            default: __trap();
            }
#else
            for (auto col = blockIdx.x * warps + threadIdx.x / 32u;
                 col < static_cast<unsigned>(a.groups * a.rank); col += gridDim.x * warps)
            {
                const auto *x = a.input + static_cast<std::size_t>(col / a.rank) * a.groupWidth;
                const auto base = static_cast<std::size_t>(col) * a.groupWidth;
                float acc = 0.0f;
                if (a.format == WeightFormat::BF16 && a.groupWidth == 4096)
                {
                    // Expose independent weight loads without reassociating the lane's FMA chain.
                    const auto *w = static_cast<const std::uint16_t *>(a.weight) + base;
                    for (unsigned k = lane; k < 4096; k += 128)
                    {
                        const float w0 = math::bf16ToFloat(w[k]);
                        const float w1 = math::bf16ToFloat(w[k + 32]);
                        const float w2 = math::bf16ToFloat(w[k + 64]);
                        const float w3 = math::bf16ToFloat(w[k + 96]);
                        acc = fmaf(w0, x[k], acc);
                        acc = fmaf(w1, x[k + 32], acc);
                        acc = fmaf(w2, x[k + 64], acc);
                        acc = fmaf(w3, x[k + 96], acc);
                    }
                }
                else for (auto k = lane; k < static_cast<unsigned>(a.groupWidth); k += 32u)
                {
                    if (a.format == WeightFormat::Q8_0)
                    {
                        const auto *b = static_cast<const std::uint8_t *>(a.weight) +
                            ((base + k) / 32u) * math::kQ8BlockBytes;
                        const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                        acc = fmaf(d, static_cast<float>(static_cast<std::int8_t>(b[2 + lane])) * x[k], acc);
                    }
                    else
                    {
                        const float w = a.format == WeightFormat::BF16
                            ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.weight)[base + k])
                            : static_cast<const float *>(a.weight)[base + k];
                        acc = fmaf(w, x[k], acc);
                    }
                }
                const float sum = cuda_detail::warpSum(acc);
                if (lane == 0u) a.output[col] = sum;
            }
#endif
    }

    /**
     * @brief Publish the original local projections on the caller's timeline.
     * @tparam Kind Compiled arithmetic inventory selected cold from the prepared source.
     * @tparam WriteHC True only when the projection requires no intervening sum.
     * @param args Original exact-row operands and original partition schedule.
     * @param scratch CTA-exclusive backing reused only after the preceding role's join.
     * @param grid Parent grid. Callers with an FFN reader join this output before using the trunk.
     */
    template <Program Kind, bool WriteHC = true>
    __device__ __forceinline__ void publishDecodeAttentionOutput(const DecodeOutputArgs &args,
        DecodeOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        static_assert(kThreads == floating::kOriginalBlockThreads);
        if constexpr (!WriteHC && (Kind == Program::Q8 || Kind == Program::Native))
        {
            if (args.raw.ring && blockIdx.x == 0u)
            {
                cuda_detail::packRawRingRow(args.raw, 0, cuda_detail::contiguousStart(args.raw.positions, 0), scratch.raw);
                __syncthreads(); // This CTA can now reuse its raw scratch for the first projection.
            }
        }
        if constexpr (WriteHC)
        {
            for (auto tile = blockIdx.x; tile < args.groupsTiles; tile += gridDim.x)
                executeGroupedProjectionTile(args.a, static_cast<int>(tile), 0, 1, scratch.grouped);
        }
        else publishDecodeWoA(args.a);
        // Every low-rank stripe is complete before any K32 packet, or any
        // floating native reader, consumes the original FP32 intermediate.
        grid.sync();

        if constexpr (Kind == Program::Q8 || Kind == Program::Native)
        {
            const unsigned lane = threadIdx.x & 31u;
            const unsigned warp = threadIdx.x >> 5;
            for (auto block = blockIdx.x * (kThreads / 32u) + warp;
                 block < args.native.blocks_per_row; block += gridDim.x * (kThreads / 32u))
                native_projection::quantizeDenseK32Warp(args.a.output[block * 32u + lane],
                    args.codes + block * 32u, args.scales + block, lane);
            grid.sync();

            const auto columns = static_cast<unsigned>(args.columns);
            const auto tiles = (columns + 31u) / 32u;
            for (auto tile = blockIdx.x; tile < tiles; tile += gridDim.x)
            {
                const auto col = tile * 32u + lane;
                const auto value = native_projection::foldTile32<Kind == Program::Native>(args.native,
                    args.partitions, args.blocksPerPartition, tile * 32u, args.codes, args.scales, scratch.native);
                if (warp == 0u && col < columns)
                {
                    args.publish(col, value, args.openSum(col));
                    if constexpr (WriteHC) publishHCColumn(args.hc, 0u, static_cast<int>(col), value);
                }
            }
        }
        else
        {
            constexpr auto encoding = Kind == Program::F32 ? floating::NativeWeight::FP32 :
                Kind == Program::F16 ? floating::NativeWeight::FP16 : floating::NativeWeight::BF16;
            const int reduction = args.a.rank * args.a.groups;
            for (auto col = blockIdx.x; col < static_cast<unsigned>(args.columns); col += gridDim.x)
            {
                const std::size_t base = static_cast<std::size_t>(col) * reduction;
                const float value = floating::originalBlockDot(reduction,
                    [&](int k) { return args.a.output[k]; },
                    [&](int k) { return floating::readWeight<encoding>(args.floatingWeights, base + k); },
                    scratch.floating);
                if (threadIdx.x == 0u)
                {
                    args.publish(col, value, args.openSum(col));
                    if constexpr (WriteHC) publishHCColumn(args.hc, 0u, static_cast<int>(col), value);
                }
                // The next column must not replace cross-warp partials under
                // this column's first warp before its publication completes.
                __syncthreads();
            }
        }
    }

    /** @brief Native projection producer, with an HC epilogue only for an unpartitioned operand. */
    template <Program Kind, bool WriteHC>
    __global__ __launch_bounds__(kThreads, Kind == Program::Native ? 2 : 4)
    void decodeAttentionOutputKernel(const __grid_constant__ DecodeOutputArgs args)
    {
        __shared__ DecodeOutputScratch scratch;
        publishDecodeAttentionOutput<Kind, WriteHC>(args, scratch, cooperative_groups::this_grid());
        if constexpr (!WriteHC && Kind != Program::Q8 && Kind != Program::Native)
        {
            // Raw retirement consumes the preceding attention's KV/position,
            // not the projection. In the floating leaf, the final column's
            // CTA join already releases scratch. Pack at the end so these
            // temporaries do not cross a projection grid join or require a
            // second barrier. Both publications have the same captured owner.
            if (args.raw.ring && blockIdx.x == 0u)
                cuda_detail::packRawRingRow(args.raw, 0, cuda_detail::contiguousStart(args.raw.positions, 0), scratch.raw);
        }
    }

    /** @return The compiled entry for the original arithmetic and explicit graph output role. */
    template <bool WriteHC>
    const void *decodeOutputEntry(Program kind)
    {
        switch (kind)
        {
            case Program::Q8: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Q8, WriteHC>);
            case Program::Native: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Native, WriteHC>);
            case Program::F32: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F32, WriteHC>);
            case Program::F16: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F16, WriteHC>);
            case Program::BF16: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::BF16, WriteHC>);
        }
        throw std::invalid_argument("DeepSeek-V4 decode output requires a known native encoding");
    }

    /** @brief Count original grouped output tiles, including a partial tile per owned group. */
    unsigned groupedTiles(const GroupedProjectionArgs &a)
    {
        return static_cast<unsigned>(a.groups) * (1u + (static_cast<unsigned>(a.rank) - 1u) / kProjectionOutputsPerCTA);
    }

    /** @brief Return true only for the sealed fixed row, never for a bucket with mutable live state. */
    bool originalSingleRow(RowExtent rows) { return rows.rows == 1 && !rows.liveRows; }

    /** @brief Resolve the exact prepared output program without choosing a kernel entry. */
    struct PreparedDecodeOutput
    {
        DecodeOutputArgs arguments;
        Program arithmetic;
        unsigned usefulTiles;
    };

    /** @brief Form the immutable native arguments of the shared projection arithmetic. */
    DecodeOutputArgs decodeOutputArguments(const AttentionOutputPartialBinding &binding, unsigned partitions,
        unsigned blocksPerPartition, const HCWriteArgs &trunk = {})
    {
        DecodeOutputArgs args{.a = binding.lowRank, .hc = trunk, .projection = binding.partial.data(),
            .native = {}, .floatingWeights = nullptr, .codes = nullptr, .scales = nullptr, .columns = binding.columns,
            .groupsTiles = groupedTiles(binding.lowRank), .partitions = partitions, .blocksPerPartition = blocksPerPartition,
            .raw = binding.raw.value_or(RawStoreArgs{}), .sum = binding.sum};
        if (const auto *const d = std::get_if<NativeDecodeProjection>(&binding.outputWeights))
        {
            args.native = d->weights;
            args.codes = binding.codes.data();
            args.scales = binding.scales.data();
        }
        else args.floatingWeights = std::get<FloatingDecodeProjection>(binding.outputWeights).weights;
        return args;
    }

    /** @return Projection coordinates shared by an unpartitioned output and a collective producer. */
    AttentionOutputPartialBinding projectionRole(const DecodeOutputBinding &binding)
    {
        const auto columns = binding.trunk.hidden;
        return {binding.lowRank, binding.outputWeights,
            binding.projection && columns > 0 ? std::span{binding.projection, static_cast<std::size_t>(columns)} : std::span<float>{},
            columns, binding.codes, binding.scales};
    }

    /** @brief Authenticate the original partial projection and derive its canonical Wo-B schedule. */
    native_projection::DecodeProjection validateDecodePartial(DeviceId device, const AttentionOutputPartialBinding &binding)
    {
        const auto &a = binding.lowRank;
        if (!device.is_cuda() || !originalSingleRow(a.extent) ||
            a.groups <= 0 || a.rank <= 0 || a.groupWidth <= 0 || a.rank > std::numeric_limits<int>::max() / a.groups ||
            !a.weight || !a.input || !a.output || a.input == a.output || a.output == binding.partial.data() ||
            a.input == binding.partial.data() || !binding.partial.data() || binding.columns <= 0 ||
            binding.partial.size() != static_cast<std::size_t>(binding.columns) ||
            (a.format != WeightFormat::Q8_0 && a.format != WeightFormat::FP32 && a.format != WeightFormat::BF16) ||
            (a.format == WeightFormat::Q8_0 && a.groupWidth % 32) ||
            (binding.raw && (!originalSingleRow(binding.raw->extent) || !binding.raw->positions || !binding.raw->kv ||
                !binding.raw->ring || binding.raw->window <= 0 || !binding.raw->format.valid() ||
                binding.raw->format.headDim > kMaxHeadDim)))
            throw std::invalid_argument("DeepSeek-V4 decode projection requires one exact FP32 partial and distinct operands");
        const int reduction = a.groups * a.rank;
        const bool nativeWeight = std::holds_alternative<NativeDecodeProjection>(binding.outputWeights);
        if (nativeWeight ? (reduction % 32 || binding.codes.size() != static_cast<std::size_t>(reduction) ||
                            binding.scales.size() != static_cast<std::size_t>(reduction / 32) ||
                            !binding.codes.data() || !binding.scales.data() ||
                            (reinterpret_cast<std::uintptr_t>(binding.codes.data()) & 15u) != 0u)
                         : (!binding.codes.empty() || !binding.scales.empty()))
            throw std::invalid_argument("DeepSeek-V4 decode output has no exact original K32 workspace views");

        return native_projection::prepareDecodeProjection(
            device, binding.outputWeights, binding.columns, reduction, binding.partial.data());
    }

    /** @brief Choose useful work for the standalone or post-attention owner. */
    PreparedDecodeOutput prepareDecodePartial(DeviceId device, const AttentionOutputPartialBinding &binding)
    {
        const auto projection = validateDecodePartial(device, binding);
        constexpr unsigned warps = kThreads / 32u;
        const auto packTiles = (projection.native.blocks_per_row + warps - 1u) / warps;
        return {decodeOutputArguments(binding, projection.partitions, projection.blocksPerPartition), projection.kind,
            std::max({groupedTiles(binding.lowRank), projection.tiles, packTiles})};
    }

    /** @brief Authenticate the local HC epilogue when the projection is already complete. */
    PreparedDecodeOutput prepareDecodeOutput(DeviceId device, const DecodeOutputBinding &binding)
    {
        const auto &hc = binding.trunk;
        if (!originalSingleRow(hc.extent) || !binding.projection || binding.projection != hc.block ||
            hc.hidden <= 0 || hc.hc <= 0 || hc.hc > 4 || !hc.post || !hc.comb || !hc.trunk || !hc.output)
            throw std::invalid_argument("DeepSeek-V4 decode output requires the original HC epilogue");
        auto prepared = prepareDecodePartial(device, projectionRole(binding));
        prepared.arguments.hc = hc;
        return prepared;
    }
}

#if !defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
DecodeOutputProgram DecodeOutputProgram::prepare(DeviceId device, DecodeOutputBinding binding,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    return prepareRole(device, binding, workspaceGeneration, reserve);
}

DecodeOutputProgram DecodeOutputProgram::preparePartial(DeviceId device, AttentionOutputPartialBinding binding,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    return prepareRole(device, binding, workspaceGeneration, reserve);
}

DecodeOutputProgram DecodeOutputProgram::prepareRole(DeviceId device, Binding binding,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto *const complete = std::get_if<DecodeOutputBinding>(&binding);
    const auto output = complete ? prepareDecodeOutput(device, *complete)
        : prepareDecodePartial(device, std::get<AttentionOutputPartialBinding>(binding));
    const auto *const fn = complete ? decodeOutputEntry<true>(output.arithmetic) : decodeOutputEntry<false>(output.arithmetic);
    const auto native = Boundary::prepare(device, fn, kThreads, 0u, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    return {binding, native, std::min(output.usefulTiles, native.maximumGrid()),
        output.arguments.partitions, output.arguments.blocksPerPartition};
}

void DecodeOutputProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    const auto *const complete = std::get_if<DecodeOutputBinding>(&binding_);
    auto args = complete ? decodeOutputArguments(projectionRole(*complete), partitions_, blocks_per_partition_, complete->trunk)
        : decodeOutputArguments(std::get<AttentionOutputPartialBinding>(binding_), partitions_, blocks_per_partition_);
    void *params[] = {&args};
    Boundary::launch(native_, params, blocks_, stream, workspaceGeneration);
}
std::uint64_t DecodeOutputProgram::captureIdentity() const noexcept
{
    auto h = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(native_.function()));
    for (const auto word : {native_.generation(), static_cast<std::uint64_t>(blocks_),
                            static_cast<std::uint64_t>(partitions_), static_cast<std::uint64_t>(blocks_per_partition_)})
        h = (h ^ word) * 1099511628211ull;
    return h;
}
#endif // !LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
} // namespace llaminar2::deepseek4::cuda
