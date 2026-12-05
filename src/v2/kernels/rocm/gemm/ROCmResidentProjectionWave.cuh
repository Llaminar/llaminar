/**
 * @file ROCmResidentProjectionWave.cuh
 * @brief Participant-local projection work shared by cooperative ROCm programs.
 *
 * A wave joins all producers of one live K32 bank before preserving the
 * original ordered output tile contracts. It neither owns an allocation nor
 * records a launch, so its work can be composed inside a retained program.
 * The canonical decoder table view is threaded from the enclosing sealed
 * argument image (same generation-bound immutability as ordinary ROCm launch).
 */
#pragma once

#include "ROCmNativeQuantisedResidentBK64.cuh"
#include "ROCmDenseK32Activation.cuh"
#include "ROCmOriginalDecodeProjection.h"
#include "ROCmOriginalFloatingProjectionTile.cuh"

#include <hip/hip_cooperative_groups.h>
#include <limits>
#include <stdexcept>

namespace llaminar2::rocm::resident_projection
{
    namespace bk = ::llaminar2::rocm::prefill;
    namespace fp = ::llaminar2::rocm::floating_projection;
    namespace dense = ::llaminar2::rocm::retained_projection;
    using ProjectionEncoding = ::llaminar2::rocm::FloatingDecodeProjection::Encoding;

    constexpr unsigned kResidentProjectionThreads = bk::ResidentBK64Geometry::threads;
    constexpr unsigned kResidentProjectionWarps = kResidentProjectionThreads / 32u;
    static_assert(kResidentProjectionThreads == fp::kOriginalBlockThreads);

    /** @brief Borrowed arena bank for the active wave; lifetime is bounded by the surrounding grid joins. */
    struct ResidentDenseK32Bank { std::int8_t *codes; float *scales; };

    /** @brief Exclusive scratch reused only after all threads finish the preceding tile. */
    union ResidentProjectionScratch
    {
        bk::ResidentBK64Scratch packed;
        float floating[kResidentProjectionThreads];
    };

    /** @brief Four legal representations of an original prepared output. */
    enum class ResidentProjectionEncoding : std::uint8_t { Packed, F32, F16, BF16 };

    /** @brief One immutable projection tile source in a same-input wave. */
    struct ResidentProjection
    {
        bk::ResidentBK64Projection packed{};
        const void *floating = nullptr;
        float *output = nullptr;
        unsigned columns = 0;
        ResidentProjectionEncoding kind = ResidentProjectionEncoding::Packed;
    };

    /** @brief The fixed architectural roles may share only a common original input. */
    template<unsigned Slots> struct ResidentProjectionWave
    {
        ResidentProjection projections[Slots]{};
        const float *input = nullptr;
        unsigned count = 0;
        unsigned reduction = 0;
        bool packs = false;
    };

    /** @return Positive live output tiles for the exact prepared representation. */
    __device__ __host__ inline unsigned residentProjectionTiles(const ResidentProjection &p, unsigned rows)
    {
        if (p.kind == ResidentProjectionEncoding::Packed)
            return bk::residentBK64Tiles(rows, bk::ResidentBK64Geometry::rows) *
                bk::residentBK64Tiles(p.columns, bk::ResidentBK64Geometry::columns);
        return rows * p.columns;
    }

    /** @return Live task count whose wider role limits a useful resident launch. */
    template<unsigned Slots>
    __device__ __host__ unsigned residentProjectionWavePeak(const ResidentProjectionWave<Slots> &wave, unsigned rows)
    {
        unsigned work = 0;
        for (unsigned i = 0; i < wave.count; ++i) work += residentProjectionTiles(wave.projections[i], rows);
        const auto packCTAs = wave.packs ? bk::residentBK64Tiles(rows * (wave.reduction / 32u), kResidentProjectionWarps) : 0u;
        return work > packCTAs ? work : packCTAs;
    }

    /** @brief One native floating projection column, with the original input expression and reduction tree. */
    template<fp::NativeWeight Format, class Input>
    __device__ __forceinline__ void publishResidentFloatingColumn(const ResidentProjection &p, Input input,
        unsigned reduction, unsigned column, unsigned r, float (&scratch)[kResidentProjectionThreads])
    {
        const auto weight = static_cast<std::size_t>(column) * reduction;
        const float value = fp::originalBlockDot(static_cast<int>(reduction),
            [&](int k) { return input(r, k); }, [&](int k) { return fp::readWeight<Format>(p.floating, weight + k); }, scratch);
        if (!threadIdx.x) p.output[static_cast<std::size_t>(r) * p.columns + column] = value;
        __syncthreads();
    }

    /** @return Whether every bound dense projection admits the direct Q8-0 resident tile copy. */
    template<unsigned Slots>
    [[nodiscard]] inline bool waveUsesOnlyQ8PackedTiles(const ResidentProjectionWave<Slots> &wave) noexcept
    {
        if (wave.count > Slots) return false;
        for (unsigned i = 0; i < wave.count; ++i)
        {
            const auto &p = wave.projections[i];
            if (p.kind == ResidentProjectionEncoding::Packed && !bk::canUseResidentQ8Tile(p.packed.weights))
                return false;
        }
        return true;
    }

    /** @brief Publish original dense projections with an already joined K32 bank when packed. */
    template<bk::ResidentBK64TileDomain Domain = bk::ResidentBK64TileDomain::AllCodebooks, unsigned Slots, class Input>
    __device__ __forceinline__ void publishResidentProjectionWaveTiles(const ResidentProjectionWave<Slots> &wave,
        ResidentDenseK32Bank bank, unsigned rows, ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid,
        Input input, ::llaminar2::rocm_q8_residual::NativeDecoder decoder)
    {
        unsigned begin = 0;
        for (unsigned i = 0u; i < wave.count; ++i)
        {
            const auto &p = wave.projections[i];
            const unsigned total = residentProjectionTiles(p, rows), end = begin + total;
            const unsigned first = (blockIdx.x + gridDim.x - begin % gridDim.x) % gridDim.x;
            for (unsigned task = begin + first; task < end; task += gridDim.x)
            {
                const unsigned tile = task - begin;
                if (p.kind == ResidentProjectionEncoding::Packed)
                {
                    const auto cols = bk::residentBK64Tiles(p.columns, bk::ResidentBK64Geometry::columns);
                    bk::publishResidentBK64Tile<Domain>(p.packed, bank.codes, bank.scales, static_cast<int>(rows), tile / cols,
                        tile % cols, scratch.packed, decoder);
                }
                else
                {
                    const auto row = tile / p.columns, col = tile % p.columns;
                    switch (p.kind)
                    {
                    case ResidentProjectionEncoding::F32: publishResidentFloatingColumn<fp::NativeWeight::FP32>(p, input, wave.reduction, col, row, scratch.floating); break;
                    case ResidentProjectionEncoding::F16: publishResidentFloatingColumn<fp::NativeWeight::FP16>(p, input, wave.reduction, col, row, scratch.floating); break;
                    case ResidentProjectionEncoding::BF16: publishResidentFloatingColumn<fp::NativeWeight::BF16>(p, input, wave.reduction, col, row, scratch.floating); break;
                    default: __builtin_trap();
                    }
                }
            }
            begin = end;
        }
        grid.sync();
    }

    /** @brief Publish the original common K32 bank and disjoint output tiles of one regular dense wave. */
    template<bk::ResidentBK64TileDomain Domain = bk::ResidentBK64TileDomain::AllCodebooks, unsigned Slots>
    __device__ __forceinline__ void publishResidentProjectionWave(const ResidentProjectionWave<Slots> &wave,
        ResidentDenseK32Bank bank, unsigned rows, ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid,
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder)
    {
        if (wave.packs)
        {
            const auto packets = rows * (wave.reduction / 32u);
            const auto lane = threadIdx.x & 31u;
            for (auto k = blockIdx.x * kResidentProjectionWarps + threadIdx.x / 32u;
                 k < packets; k += gridDim.x * kResidentProjectionWarps)
            {
                const auto offset = static_cast<std::size_t>(k) * 32u;
                dense::quantizeDenseK32Warp(wave.input[offset + lane], bank.codes + offset, bank.scales + k, lane);
            }
            grid.sync();
        }
        publishResidentProjectionWaveTiles<Domain>(wave, bank, rows, scratch, grid,
            [&](unsigned r, unsigned k) { return wave.input[static_cast<std::size_t>(r) * wave.reduction + k]; },
            decoder);
    }

    /** @brief Bind a prepared projection and reject inconsistent wave ownership and flattened extent. */
    template<unsigned Slots> void bindResidentProjection(ResidentProjectionWave<Slots> &wave, DeviceId device,
        const DecodeProjectionWeights &weights, float *output, int columns, unsigned rows,
        ::llaminar2::NativeEmbeddingIQTables tables)
    {
        // Bound the complete flattened work domain, not only the newest leaf.
        std::uint64_t width = static_cast<unsigned>(columns);
        for (unsigned i = 0u; i < wave.count && i < Slots; ++i) width += wave.projections[i].columns;
        if (wave.count >= Slots || !wave.input || !wave.reduction || !output || output == wave.input || columns <= 0 ||
            !rows || width > static_cast<unsigned>(std::numeric_limits<int>::max()) / rows)
            throw std::invalid_argument("ROCm resident prefill projection cannot represent its original positive matrix geometry");
        auto &target = wave.projections[wave.count++];
        target.output = output;
        target.columns = static_cast<unsigned>(columns);
        if (const auto *w = std::get_if<::llaminar2::rocm::NativeDecodeProjection>(&weights))
        {
            if (w->weights.n != columns || w->weights.k != static_cast<int>(wave.reduction))
                throw std::invalid_argument("ROCm resident prefill packed matrix disagrees with its original wave");
            target.packed = bk::prepareResidentBK64Projection(device, w->weights, output, tables);
            wave.packs = true;
            return;
        }
        const auto &w = std::get<::llaminar2::rocm::FloatingDecodeProjection>(weights);
        if (!w.weights || w.columns != columns || w.reduction != static_cast<int>(wave.reduction))
            throw std::invalid_argument("ROCm resident prefill floating matrix disagrees with its original wave");
        target.floating = w.weights;
        switch (w.encoding)
        {
        case ProjectionEncoding::FP32: target.kind = ResidentProjectionEncoding::F32; break;
        case ProjectionEncoding::FP16: target.kind = ResidentProjectionEncoding::F16; break;
        case ProjectionEncoding::BF16: target.kind = ResidentProjectionEncoding::BF16; break;
        default: throw std::invalid_argument("ROCm resident prefill requires an explicit original floating projection encoding");
        }
    }
} // namespace llaminar2::rocm::resident_projection
