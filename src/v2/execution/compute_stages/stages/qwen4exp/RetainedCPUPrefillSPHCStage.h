/**
 * @file RetainedCPUPrefillSPHCStage.h
 * @brief Sequence-Parallel HyperConnections lowering for multi-rank CPU prefill.
 *
 * Replaces replicated HyperConnections + FP32 AllReduce across arbitrary CPU
 * TP participants (`P >= 2`) during multi-row QFN prefill (`M >= 64`) with:
 *   ReduceScatterRowSlice(block) -> Row-Local HC (ceil(M/P) rows)
 *     -> AllGatherRowSlices(mixed)
 *
 * Preserves strict 0-ULP bit-identity across all codebooks, zero extra arena
 * allocations, and zero extra cross-socket bytes while cutting replicated HC
 * prefill compute by `1/P`.
 */
#pragma once

#include "backends/DeviceId.h"

#include <string>

namespace llaminar2
{
    class ComputeGraph;
    class ITPContext;
    class IMPIContext;
    class TensorBase;

    /** @brief Immutable parameters for one cold CPU Sequence-Parallel HC lowering pass. */
    struct CPUPrefillSPHCConfig
    {
        DeviceId device{};
        ITPContext *tp_ctx = nullptr;
        int participant_index = -1;
        int bucket_rows = 0;
        int batch_size = 0;
        int hidden = 0;
        int n_layers = 0;
        int first_layer = 0;
        int last_layer_exclusive = 0;
        int ple_layer = -1; ///< Layer index owning PLE on this participant, or -1 if none.
        bool has_live_rows_scalar = false;
        TensorBase *hidden_state = nullptr;
        TensorBase *hc_write_logits = nullptr;
        IMPIContext *mpi_ctx = nullptr;
    };

    /**
     * @brief Lower eligible multi-row CPU TP QFN prefill graphs into Sequence-Parallel HC.
     *
     * Respects `LLAMINAR_QFN_SP_HC` (`auto`/`on`/`off`). Validates complete
     * dataflow and buffer closure before performing any graph mutation; leaves
     * @p graph untouched and returns `false` if prerequisites decline SP-HC.
     */
    bool lowerCPUPrefillSequenceParallelHC(
        ComputeGraph &graph,
        const CPUPrefillSPHCConfig &cfg);

    /**
     * @brief Lower multi-row CPU TP QFN prefill PLE projections/norms/gate/conv into Sequence-Parallel PLE.
     *
     * Distributes `ple_key`, `ple_value`, `ple_key_norm`, `ple_query_norm`, `ple_gate`,
     * `ple_conv_norm`, and `ple_convolution` across TP participants (`ceil(M/P)` rows/rank)
     * with `allgatherRowSlicesFloats` on `normalized` and `trunk`. Preserves 0-ULP bit-identity
     * across BF16, FP16, FP32, and all NativeQuantised codebooks.
     */
    bool lowerCPUPrefillSequenceParallelPLE(
        ComputeGraph &graph,
        const std::string &ple_prefix,
        const CPUPrefillSPHCConfig &cfg);
} // namespace llaminar2
