/**
 * @file ROCmDeepSeekV4DecodeOutput.inc
 * @brief Participant-local fixed-row ROCm output/HC tile program.
 *
 * Included by the native DeepSeek-V4 compilation unit after the original tile
 * definitions. Each phase consumes only the preceding live publication. The
 * original FP32 intermediate remains visible, including the final projection
 * rounding boundary before the ordered in-place HC column write.
 */
#include "ROCmDeepSeekV4DecodeOutput.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/rocm/gemm/ROCmOriginalDecodeProjection.cuh"

#include <hip/hip_cooperative_groups.h>
#include <limits>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace floating = ::llaminar2::rocm::floating_projection;
    namespace native_projection = ::llaminar2::rocm::retained_projection;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>;
    using rocm_detail::kThreads;
    using rocm_detail::publishHCColumn;
    using rocm_detail::executeGroupedProjectionTile;
    using rocm_detail::kProjectionOutputsPerCTA;
    using rocm_detail::kProjectionColumns;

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
        unsigned groupsTiles;
        unsigned partitions;
        unsigned blocksPerPartition;
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Reuse CTA backing only after the preceding role's resident phase has joined. */
    union DecodeOutputScratch
    {
        float grouped[1][kProjectionColumns];
        float native[native_projection::kPartitionChunk][32];
        float floating[kThreads];
    };

    /** @brief One physical compiled body per encoding family, with no runtime dispatch of child kernels. */
    using Program = native_projection::DecodeKind;

    /**
     * @brief Publish the original local projections and HC trunk on the caller's timeline.
     * @tparam Kind Compiled arithmetic inventory selected cold from the prepared source.
     */
        /** @brief Publish the original quantized projection tiles and HC trunk.
     * @tparam Kind One of Q8 or Native.
     */
    template <Program Kind>
    __device__ __forceinline__ void publishDecodeQuantizedOutput(const DecodeOutputArgs &args,
        DecodeOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        #pragma unroll 1
        for (auto block = blockIdx.x * (kThreads / 32u) + warp;
             block < args.native.blocks_per_row; block += gridDim.x * (kThreads / 32u))
            native_projection::quantizeDenseK32Warp(args.a.output[block * 32u + lane],
                args.codes + block * 32u, args.scales + block, lane);
        grid.sync();

        const auto columns = static_cast<unsigned>(args.hc.hidden);
        const auto tiles = (columns + 31u) / 32u;
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(args.tables);
        #pragma unroll 1
        for (auto tile = blockIdx.x; tile < tiles; tile += gridDim.x)
        {
            const auto col = tile * 32u + lane;
            const auto value = native_projection::foldTile32<Kind == Program::Native>(args.native,
                args.partitions, args.blocksPerPartition, tile * 32u, args.codes, args.scales, scratch.native,
                decoder);
            if (warp == 0u && col < columns)
            {
                args.projection[col] = value;
                publishHCColumn(args.hc, 0u, static_cast<int>(col), value);
            }
        }
    }

    /** @brief Publish the original floating projection tiles and HC trunk.
     * @tparam Kind One of F32, F16 or BF16.
     */
    template <Program Kind>
    __device__ __forceinline__ void publishDecodeFloatingOutput(const DecodeOutputArgs &args,
        DecodeOutputScratch &scratch)
    {
        constexpr auto encoding = Kind == Program::F32 ? floating::NativeWeight::FP32 :
            Kind == Program::F16 ? floating::NativeWeight::FP16 : floating::NativeWeight::BF16;
        const int reduction = args.a.rank * args.a.groups;
        #pragma unroll 1
        for (auto col = blockIdx.x; col < static_cast<unsigned>(args.hc.hidden); col += gridDim.x)
        {
            const std::size_t base = static_cast<std::size_t>(col) * reduction;
            const float value = floating::originalBlockDot(reduction,
                [&](int k) { return args.a.output[k]; },
                [&](int k) { return floating::readWeight<encoding>(args.floatingWeights, base + k); },
                scratch.floating);
            if (threadIdx.x == 0u)
            {
                args.projection[col] = value;
                publishHCColumn(args.hc, 0u, static_cast<int>(col), value);
            }
            // The next column must not replace cross-warp partials under
            // this column's first warp before its publication completes.
            __syncthreads();
        }
    }

    /** @brief Publish the original local projections and HC trunk on the caller's timeline.
     * @tparam Kind Compiled arithmetic inventory selected cold from the prepared source.
     */
    template <Program Kind>
    __device__ __forceinline__ void publishDecodeAttentionOutput(const DecodeOutputArgs &args,
        DecodeOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        static_assert(kThreads == floating::kOriginalBlockThreads);
        #pragma unroll 1
        for (auto tile = blockIdx.x; tile < args.groupsTiles; tile += gridDim.x)
            executeGroupedProjectionTile(args.a, static_cast<int>(tile), 0, 1, scratch.grouped);
        // Every low-rank stripe is complete before any K32 packet, or any
        // floating native reader, consumes the original FP32 intermediate.
        grid.sync();

        if constexpr (Kind == Program::Q8 || Kind == Program::Native)
            publishDecodeQuantizedOutput<Kind>(args, scratch, grid);
        else
            publishDecodeFloatingOutput<Kind>(args, scratch);
    }

    /** @brief Native standalone replay owner of the same original output publications. */
    template <Program Kind>
    __global__ __launch_bounds__(kThreads)
    void decodeAttentionOutputKernel(DecodeOutputArgs args)
    {
        __shared__ DecodeOutputScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        // Only a native cooperative dispatch supplies the grid barrier state.
        // Never let an ordinary or incorrectly imported node publish results.
        if (!grid.is_valid()) rocm_detail::invalidDeviceState();
        publishDecodeAttentionOutput<Kind>(args, scratch, grid);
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

    /** @brief Form the immutable native arguments shared by standalone and resident post attention. */
    DecodeOutputArgs decodeOutputArguments(const DecodeOutputBinding &binding, unsigned partitions, unsigned blocksPerPartition)
    {
        DecodeOutputArgs args{.a = binding.lowRank, .hc = binding.trunk, .projection = binding.projection,
            .native = {}, .floatingWeights = nullptr, .codes = nullptr, .scales = nullptr,
            .groupsTiles = groupedTiles(binding.lowRank), .partitions = partitions, .blocksPerPartition = blocksPerPartition,
            .tables = binding.tables};
        if (const auto *const d = std::get_if<NativeDecodeProjection>(&binding.outputWeights))
        {
            args.native = d->weights;
            args.codes = binding.codes.data();
            args.scales = binding.scales.data();
        }
        else args.floatingWeights = std::get<FloatingDecodeProjection>(binding.outputWeights).weights;
        return args;
    }

    /** @brief Validate original formats, artifact geometry and useful roles before native residency admission. */
    PreparedDecodeOutput prepareDecodeOutput(DeviceId device, const DecodeOutputBinding &binding)
    {
        const auto &a = binding.lowRank;
        const auto &hc = binding.trunk;
        if (!device.is_rocm() || !originalSingleRow(a.extent) || !originalSingleRow(hc.extent) ||
            a.groups <= 0 || a.rank <= 0 || a.groupWidth <= 0 || a.rank > std::numeric_limits<int>::max() / a.groups ||
            !a.weight || !a.input || !a.output || a.input == a.output || a.output == binding.projection ||
            !binding.projection || binding.projection != hc.block ||
            hc.hidden <= 0 || hc.hc <= 0 || hc.hc > 4 || !hc.post || !hc.comb || !hc.trunk || !hc.output ||
            (a.format != WeightFormat::Q8_0 && a.format != WeightFormat::FP32 && a.format != WeightFormat::BF16) ||
            (a.format == WeightFormat::Q8_0 && a.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 decode output requires original exact row and distinct phase operands");
        const int reduction = a.groups * a.rank;
        const bool nativeWeight = std::holds_alternative<NativeDecodeProjection>(binding.outputWeights);
        if (nativeWeight ? (reduction % 32 || binding.codes.size() != static_cast<std::size_t>(reduction) ||
                            binding.scales.size() != static_cast<std::size_t>(reduction / 32) ||
                            !binding.codes.data() || !binding.scales.data() ||
                            (reinterpret_cast<std::uintptr_t>(binding.codes.data()) & 15u) != 0u)
                         : (!binding.codes.empty() || !binding.scales.empty()))
            throw std::invalid_argument("DeepSeek-V4 decode output has no exact original K32 workspace views");

        const auto projection = native_projection::prepareDecodeProjection(
            device, binding.outputWeights, hc.hidden, reduction, binding.projection);
        constexpr unsigned warps = kThreads / 32u;
        const auto packTiles = nativeWeight ? (static_cast<unsigned>(reduction / 32) + warps - 1u) / warps : 0u;
        return {decodeOutputArguments(binding, projection.partitions, projection.blocksPerPartition), projection.kind,
            std::max({groupedTiles(a), projection.tiles, packTiles})};
    }
}

DecodeOutputProgram DecodeOutputProgram::prepare(DeviceId device, DecodeOutputBinding binding,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto output = prepareDecodeOutput(device, binding);
    const void *fn = nullptr;
    switch (output.arithmetic)
    {
        case Program::Q8: fn = reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Q8>); break;
        case Program::Native: fn = reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Native>); break;
        case Program::F32: fn = reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F32>); break;
        case Program::F16: fn = reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F16>); break;
        case Program::BF16: fn = reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::BF16>); break;
    }
    const auto native = Boundary::prepare(device, fn, kThreads, 0u, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    return {binding, native, std::min(output.usefulTiles, native.maximumGrid()),
        output.arguments.partitions, output.arguments.blocksPerPartition};
}

void DecodeOutputProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto args = decodeOutputArguments(binding_, partitions_, blocks_per_partition_);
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
} // namespace llaminar2::deepseek4::rocm
