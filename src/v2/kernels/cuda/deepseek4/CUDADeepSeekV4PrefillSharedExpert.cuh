/**
 * @file CUDADeepSeekV4PrefillSharedExpert.cuh
 * @brief Original dense shared-expert prefill, within the resident DeepSeek-V4 layer.
 *
 * The shared branch does not have a router or an expert grouping directory.
 * It uses the original dense projection packets and fast-math SwiGLU, not
 * the separate expert-route K32 numerical contract. The original FP32 gate
 * and up scratch remain observable after the model-authored clamp.
 */
#pragma once

#include "CUDADeepSeekV4GroupedPostExperts.cuh"
#include "CUDADeepSeekV4VerifierRowTile.cuh"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/cuda/moe/CUDAOriginalFloatingExpertDot.cuh"

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace wave = ::llaminar2::cuda::resident_projection;

    /** @brief The dense shared triplet and its original serialized dense workspace. */
    struct NativeDenseSharedPrefill
    {
        wave::ResidentProjectionWave<2u> gateUp; ///< Original normalized FP32 input, two separately prepared weights.
        wave::ResidentProjectionWave<1u> down;   ///< Gate/up expression or its exact K32 publication.
        wave::ResidentDenseK32Bank bank;         ///< Reused after all consumers of each previous phase have joined.
        float operandLimit;                     ///< Model-authored FP32 gate ceiling and symmetric up limit.
    };

    /**
     * @brief Original shared-expert preparation and its physically disjoint FP32 publication.
     *
     * Every resident post kernel receives this block in its arguments, so a floating triplet reuses the packed fields.
     */
    struct NativeSharedVerifier
    {
        union { DeviceNativeQuantisedMatrixDesc gate{}; DeviceMoEFloatingMatrixDesc floatingGate; };
        union { DeviceNativeQuantisedMatrixDesc up{}; DeviceMoEFloatingMatrixDesc floatingUp; };
        union { DeviceNativeQuantisedMatrixDesc down{}; DeviceMoEFloatingMatrixDesc floatingDown; };
        int gateParts = 0, downParts = 0;
        float operandLimit = 0.f;
        DeviceMoEWeightFormat format = DeviceMoEWeightFormat::NativeQuantised; ///< Selects the live member of each union.
        std::int8_t *codes = nullptr;                                          ///< Packed K32 SwiGLU codes; unused when floating.
        union { float *scales = nullptr; float *middle; };                     ///< Packed K32 scales, or [rows, F] FP32 SwiGLU rows.
        float *output = nullptr;
        MoEGroupedSourceRows sourceRows = MoEGroupedSourceRows::contiguous(1);

        /** @return Whether this verifier reads original FP32 activations instead of K32 packets. */
        __host__ __device__ bool floating() const { return format != DeviceMoEWeightFormat::NativeQuantised; }
        __host__ __device__ int intermediate() const { return floating() ? floatingUp.n : up.n; }
        __host__ __device__ int width() const { return floating() ? floatingDown.n : down.n; }
    };
    static_assert(sizeof(NativeSharedVerifier) == 3u * sizeof(DeviceNativeQuantisedMatrixDesc) + 4u * sizeof(int) +
        3u * sizeof(void *) + sizeof(MoEGroupedSourceRows), "the floating triplet must not grow the resident post arguments");

    /**
     * @brief Run the serial decode's original floating shared expert on every exact verifier row.
     *
     * One warp owns one (row, column): the same 256 ordered K partitions, FMA order and reduction tree as serial
     * decode, so a row's bytes do not depend on how many rows are verified together.
     */
    template<DeviceMoEWeightFormat Format, bool RowTiles>
    __device__ __forceinline__ void publishFloatingVerifierShared(const NativeSharedVerifier &a,
        const float *hidden, unsigned rows, cooperative_groups::grid_group grid)
    {
        namespace warp = device_moe_floating_warp;
        using expert::original_floating::projectWarp;
        const auto first = blockIdx.x * warp::columns_per_block + threadIdx.x / warp::width;
        const auto stride = gridDim.x * warp::columns_per_block;
        const bool owner = threadIdx.x % warp::width == 0u;
        const auto f = static_cast<unsigned>(a.floatingUp.n), width = static_cast<unsigned>(a.floatingDown.n);
        if constexpr (RowTiles && Format == DeviceMoEWeightFormat::BF16)
            if (verifier_rows::fits(hidden, a.floatingGate.data, width) && verifier_rows::fits(hidden, a.floatingUp.data, width) &&
                verifier_rows::fits(a.middle, a.floatingDown.data, f))
            {
                // The same dots, but up to four rows share one read of each weight column.
                constexpr auto kRows = verifier_rows::kRows;
                const auto passes = (rows + kRows - 1u) / kRows;
                const auto column = [](const DeviceMoEFloatingMatrixDesc &m, unsigned c, unsigned k) {
                    return static_cast<const std::uint16_t *>(m.data) + static_cast<std::size_t>(c) * k;
                };
                for (auto work = first; work < f * passes; work += stride)
                {
                    const unsigned c = work / passes, row = work % passes * kRows, live = min(rows - row, kRows);
                    const auto *const x = hidden + static_cast<std::size_t>(row) * width;
                    float gate[kRows];
                    verifier_rows::projectColumn(x, column(a.floatingGate, c, width), width, live, [&](unsigned r, float v) { gate[r] = v; });
                    verifier_rows::projectColumn(x, column(a.floatingUp, c, width), width, live, [&](unsigned r, float v) {
                        a.middle[static_cast<std::size_t>(row + r) * f + c] = device_swiglu_contract::swigluValue(gate[r], v, a.operandLimit);
                    });
                }
                grid.sync();
                for (auto work = first; work < width * passes; work += stride)
                {
                    const unsigned c = work / passes, row = work % passes * kRows, live = min(rows - row, kRows);
                    verifier_rows::projectColumn(a.middle + static_cast<std::size_t>(row) * f, column(a.floatingDown, c, f), f, live,
                        [&](unsigned r, float v) {
                            a.output[static_cast<std::size_t>(row + r) * width + c] = device_fp32_contract::add(0.0f, device_fp32_contract::multiply(1.0f, v));
                        });
                }
                grid.sync();
                return;
            }
        for (auto work = first; work < rows * f; work += stride)
        {
            const auto *const row = hidden + static_cast<std::size_t>(work / f) * width;
            const auto v = projectWarp<true>(a.floatingGate, a.floatingUp, static_cast<int>(work % f), Format,
                [&](int k) { return row[k]; });
            if (owner) a.middle[work] = device_swiglu_contract::swigluValue(v.first, v.second, a.operandLimit);
        }
        grid.sync();
        for (auto work = first; work < rows * width; work += stride)
        {
            const auto *const row = a.middle + static_cast<std::size_t>(work / width) * f;
            const auto v = projectWarp<false>(a.floatingDown, {}, static_cast<int>(work % width), Format,
                [&](int k) { return row[k]; });
            // The serial floating call folds one route of weight 1 from zero.
            if (owner) a.output[work] = device_fp32_contract::add(0.0f, device_fp32_contract::multiply(1.0f, v.first));
        }
        grid.sync();
    }

    /**
     * @brief Resolve the immutable storage format once, outside the projection loops.
     * @tparam RowTiles Whether the enclosing entry has the registers for the tiles that share weight reads between rows.
     */
    template<bool RowTiles>
    __device__ __forceinline__ void publishFloatingVerifierShared(const NativeSharedVerifier &a,
        const float *hidden, unsigned rows, cooperative_groups::grid_group grid)
    {
        switch (a.format)
        {
        case DeviceMoEWeightFormat::BF16: return publishFloatingVerifierShared<DeviceMoEWeightFormat::BF16, RowTiles>(a, hidden, rows, grid);
        case DeviceMoEWeightFormat::FP16: return publishFloatingVerifierShared<DeviceMoEWeightFormat::FP16, false>(a, hidden, rows, grid);
        case DeviceMoEWeightFormat::FP32: return publishFloatingVerifierShared<DeviceMoEWeightFormat::FP32, false>(a, hidden, rows, grid);
        default: __trap();
        }
    }

    /** @brief One CTA reuses its native argument storage after the Gate/Up grid join. */
    struct VerifierSharedTileScratch
    {
        alignas(expert::ResidentExpertGroups) std::byte group[sizeof(expert::ResidentExpertGroups)];
        union
        {
            alignas(expert::ResidentExpertGateUp) std::byte gate[sizeof(expert::ResidentExpertGateUp)];
            alignas(expert::ResidentExpertDown) std::byte down[sizeof(expert::ResidentExpertDown)];
        } args;
        expert::ResidentExpertIMMAScratch tile;
    };

    /** @brief Run the original one-expert grouped K32/SwiGLU and ordered Down arithmetic on all exact rows. */
    __device__ __forceinline__ void publishVerifierShared(const NativeSharedVerifier &a,
        const std::int8_t *hiddenCodes, const float *hiddenScales, int width, unsigned rows,
        VerifierSharedTileScratch &scratch, cooperative_groups::grid_group grid)
    {
        const auto rowTiles = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, expert::kGroupedImmaTileRows);
        const auto gateCols = ::llaminar2::cuda::prefill::residentBK64Tiles(a.up.n, expert::kResidentGroupedGateUpColumns);
        const auto downCols = ::llaminar2::cuda::prefill::residentBK64Tiles(width, expert::kResidentGroupedDownColumns);
        if (threadIdx.x == 0u)
        {
            ::new (static_cast<void *>(scratch.group)) expert::ResidentExpertGroups{
                nullptr, nullptr, nullptr, 1, static_cast<int>(rows), expert::ResidentExpertRows::ContiguousShared};
            ::new (static_cast<void *>(scratch.args.gate)) expert::ResidentExpertGateUp{
                hiddenCodes, hiddenScales, a.sourceRows, &a.gate, &a.up, a.codes, a.scales,
                a.up.n, width, a.gateParts, a.operandLimit};
        }
        __syncthreads();
        const auto &group = *reinterpret_cast<const expert::ResidentExpertGroups *>(scratch.group);
        const auto &gate = *reinterpret_cast<const expert::ResidentExpertGateUp *>(scratch.args.gate);
        for (auto work = blockIdx.x; work < rowTiles * gateCols; work += gridDim.x)
            expert::publishResidentExpertGateUp(gate, group, work / gateCols, work % gateCols, scratch.tile);
        grid.sync(); // Every tile consumed its arguments and published its shared-expert K32 prefix.
        if (threadIdx.x == 0u)
            ::new (static_cast<void *>(scratch.args.down)) expert::ResidentExpertDown{
                a.codes, a.scales, &a.down, nullptr, a.output, width, a.up.n, a.downParts};
        __syncthreads();
        const auto &down = *reinterpret_cast<const expert::ResidentExpertDown *>(scratch.args.down);
        for (auto work = blockIdx.x; work < rowTiles * downCols; work += gridDim.x)
            expert::publishResidentExpertDown(down, group, work / downCols, work % downCols, scratch.tile);
        grid.sync();
    }

    namespace fixed = ::llaminar2::cuda::resident_fixed_k_double;

    /** @brief Paired scheduling is qualified only for the counted aligned TP shared triplet. */
    __host__ __device__ __forceinline__ bool usesPairedSharedTiles(const NativeDenseSharedPrefill &a)
    {
        const auto &g = a.gateUp.projections[0], &u = a.gateUp.projections[1], &d = a.down.projections[0];
        if (!a.gateUp.fixedKDouble || !a.down.fixedKDouble || a.gateUp.packs || a.down.packs ||
            a.gateUp.count != 2u || a.down.count != 1u || a.gateUp.reduction != 4096u || a.down.reduction != 1024u ||
            g.columns != 1024u || u.columns != 1024u || d.columns != 4096u ||
            g.kind != wave::ResidentProjectionEncoding::BF16 || u.kind != g.kind || d.kind != g.kind)
            return false;
        return (reinterpret_cast<std::uintptr_t>(a.gateUp.input) | reinterpret_cast<std::uintptr_t>(g.output) |
                reinterpret_cast<std::uintptr_t>(g.floating) | reinterpret_cast<std::uintptr_t>(u.floating) |
                reinterpret_cast<std::uintptr_t>(d.floating)) % 16u == 0u;
    }

    enum class SharedPostEntry { General, Paired };

    /** @brief Resolve only the schedule; all other admitted shapes retain the complete entry. */
    inline SharedPostEntry resolveSharedPostEntry(const NativeDenseSharedPrefill &a, bool hasShared,
        int major, int minor)
    {
        return hasShared && major == 9 && minor == 0 && usesPairedSharedTiles(a)
            ? SharedPostEntry::Paired : SharedPostEntry::General;
    }

    /** @brief Reuse A across GU, or across adjacent Down panels, without crossing the existing grid join. */
    template<bool GateUp, class Phase = void>
    __device__ __forceinline__ void publishPairedSharedWave(const NativeDenseSharedPrefill &a, unsigned rows,
        fixed::wide::PairedScratch &scratch, cooperative_groups::grid_group grid)
    {
        constexpr unsigned kColumns = GateUp ? 64u : 128u;
        constexpr unsigned kPanels = GateUp ? 16u : 32u;
        const auto &g = a.gateUp.projections[0];
        const auto &w = GateUp ? g : a.down.projections[0];
        const auto &v = GateUp ? a.gateUp.projections[1] : w;
        const auto reduction = GateUp ? a.gateUp.reduction : a.down.reduction;
        const auto *input = GateUp ? a.gateUp.input : g.output;
        const fixed::Projection p{input, w.floating, w.output, w.columns, reduction, reduction, w.columns};
        const fixed::Projection q{input, v.floating, v.output, v.columns, reduction, reduction, v.columns};
        const auto rowTiles = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, fixed::wide::rows);
        for (auto work = blockIdx.x; work < rowTiles * kPanels; work += gridDim.x)
        {
            const unsigned r = work / kPanels * fixed::wide::rows, c = work % kPanels * kColumns;
            if constexpr (!std::is_void_v<Phase>)
            {
                if (!Phase::participates()) break;
            }
            fixed::wide::pairedBF16Tile<Phase>(p, q, r, min(rows - r, fixed::wide::rows), c, c + (GateUp ? 0u : 64u), scratch);
        }
        grid.sync();
    }

    /** @brief Produce the original dense shared expert, without synthetic local routing. */
    template<::llaminar2::cuda::prefill::ResidentBK64TileDomain Domain, bool Paired = false, class Phase = void>
    __device__ __forceinline__ void publishDenseSharedPrefill(const NativeDenseSharedPrefill &a, unsigned rows,
        wave::ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid)
    {
        // Only the Hopper counted inline member admits the paired geometry;
        // other supported formats and shapes keep their own existing leaf.
        // Pairing changes only delivery and ticket order, not the numerical
        // policy or prefix identity: every output retains its FP64 K chain,
        // ordered FP32 fold, and original SwiGLU/publication.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if constexpr (Paired) publishPairedSharedWave<true, Phase>(a, rows, scratch.doublePaired, grid);
        else
#endif
        wave::publishResidentProjectionWave<Domain>(a.gateUp, a.bank, rows, scratch, grid);
        auto *const gate = a.gateUp.projections[0].output;
        auto *const up = a.gateUp.projections[1].output;
        const auto first = blockIdx.x * blockDim.x + threadIdx.x;
        const auto stride = gridDim.x * blockDim.x;
        const auto cells = rows * a.down.reduction;
        const auto swiglu = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if constexpr (Paired)
        {
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f) device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = swiglu(g, u);
            }
            grid.sync();
            publishPairedSharedWave<false, Phase>(a, rows, scratch.doublePaired, grid);
        }
        else
#endif
        {
        if (a.down.packs)
        {
            // Exactly one warp owns each dense K32 packet and optionally its
            // clamped operands. No other warp reads those scratch locations.
            const auto lane = threadIdx.x & 31u;
            for (auto k = first >> 5u; k < cells / 32u; k += stride >> 5u)
            {
                const auto i = static_cast<std::size_t>(k) * 32u + lane;
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f)
                {
                    device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                    gate[i] = g;
                    up[i] = u;
                }
                wave::dense::quantizeDenseK32Warp(swiglu(g, u), a.bank.codes + i - lane, a.bank.scales + k, lane);
            }
            grid.sync();
        }
        else if (a.down.fixedKDouble)
        {
            // Same clamp and SwiGLU expression, evaluated once per (row, k)
            // instead of once per output column. The FP64 Down leaf stages
            // this FP32 bank; gate is consumed by no later reader.
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f) device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = swiglu(g, u);
            }
            grid.sync();
        }
        else if (a.operandLimit > 0.0f)
        {
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = g;
                up[i] = u;
            }
            grid.sync();
        }
        wave::publishResidentProjectionWaveTiles<Domain>(a.down, a.bank, rows, scratch, grid, [&](unsigned r, unsigned k) {
            const auto i = static_cast<std::size_t>(r) * a.down.reduction + k;
            return swiglu(gate[i], up[i]);
        }, a.down.fixedKDouble ? gate : nullptr);
        }
    }
}
