/** @file DeepSeekV4GridObservation.h
 * @brief Authenticate a participant's ordinary forward count against the terminal
 * commit ledger and publish only completed work, never captured definitions.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include "utils/PerfStatsCollector.h"
#include <optional>
#include <string>

namespace llaminar2::deepseek4
{
    /** @brief Validated host view of the existing terminal result. No live controller access. */
    class GridObservation final
    {
    public:
        /** @brief Decode can legitimately be empty if the only output was the prefill sample.
         * Prefill rows must be reconciled with independently supplied uncached prompt lengths:
         * neither cache hits nor an empty prompt suffix can be inferred from the response. */
        static std::optional<GridObservation> read(const int *control, int layers, int offset,
            std::optional<int> ordinaryCommits)
        {
            GridTotals prefill, decode;
            if (offset < 0 || !GridVisit::read(control, GridPhase::Prefill, layers, prefill) ||
                !GridVisit::read(control, GridPhase::Decode, layers, decode) ||
                (ordinaryCommits && decode.forwards != *ordinaryCommits)) return std::nullopt;
            return GridObservation(prefill, decode, layers, offset);
        }

        /** @brief Called after parent retirement. Benchmark warmup preserves gpu_graph_inventory,
         * so actual visits must use a distinct, measured-only domain. */
        void publish(const std::string &device) const
        {
            const auto emit = [&](const char *phase, const GridTotals &total) {
                const std::uint64_t values[]{static_cast<unsigned>(total.forwards), static_cast<unsigned>(total.rows),
                    total.pre, total.post, total.preBlocks, total.postBlocks};
                constexpr const char *names[]{"forwards", "live_rows", "pre_sum_grids", "post_grids", "pre_sum_blocks", "post_blocks"};
                static_assert(std::size(values) == std::size(names));
                for (std::size_t i = 0; i < std::size(values); ++i)
                    PerfStatsCollector::addCounterWithSequence("gpu_graph_execution", names[i], static_cast<double>(values[i]),
                        {values[i]}, phase, device, {{"authority", "dsv4_cooperative_grid"},
                        {"local_layers", std::to_string(layers_)}, {"layer_offset", std::to_string(offset_)}});
            };
            emit("prefill", prefill_);
            emit("decode", decode_);
        }

    private:
        GridObservation(GridTotals prefill, GridTotals decode, int layers, int offset)
            : prefill_(prefill), decode_(decode), layers_(layers), offset_(offset) {}
        GridTotals prefill_, decode_;
        int layers_, offset_;
    };
}
