/**
 * @file RetainedPrefillSPHCStage.h
 * @brief Persistent row-local Sequence-Parallel HyperConnections stage and cold prefill graph lowering.
 *
 * Replaces replicated HyperConnections + AllReduce across LocalTP ranks during
 * multi-row QFN prefill with:
 *   PeerPushReduceScatterRows -> RetainedPrefillSPHCStage (ceil(L/P) rows)
 *     -> PeerPushAllGatherRowsFP32 -> RetainedPrefill{GDN,QSA,HCFFN}(skip_hc_prefix=true)
 *
 * Zero extra VRAM is allocated: each rank's `[M_local, 4H]` trunk shard,
 * `[M_local, H]` reduced block slice, and `[M_local, H]` local mixed output
 * overlay cleanly inside the existing `[M, 4H]` `QFN_HC_NORMALIZED` arena buffer
 * (`M_local * 6H <= M * 4H` for all `M >= 2, P >= 2`).
 */
#pragma once

#include "backends/DeviceId.h"
#include "collective/ILocalTPContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/qwen4exp/PrefillSPHCContract.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "memory/BufferId.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
    class IMPIContext;
    class TensorBase;

    /** @brief Immutable parameters for one cold QFN Sequence-Parallel HC lowering pass. */
    struct SequenceParallelPrefillHCConfig
    {
        DeviceId device{};
        ILocalTPContext *local_tp = nullptr;
        int participant_index = -1;
        int bucket_rows = 0;
        int batch_size = 0;
        int hidden = 0;
        int n_layers = 0;
        int first_layer = 0;
        int last_layer_exclusive = 0;
        int ple_layer = -1; ///< Layer index owning PLE on this participant, or -1 if none.
        bool high_bandwidth_p2p = false;
        bool reserve_coresidency = false;

        TensorBase *hidden_state = nullptr;
        TensorBase *hc_normalized = nullptr;
        TensorBase *hc_read_logits = nullptr;
        TensorBase *hc_write_logits = nullptr;
        const std::int32_t *live_rows_device = nullptr;
        IMPIContext *mpi_ctx = nullptr;
    };

    /**
     * @brief Lower eligible multi-row LocalTP QFN prefill sites into Sequence-Parallel HC.
     *
     * Respects `LLAMINAR_QFN_SP_HC` (`auto`/`on`/`off`) and @ref shouldUseQwen4ExpSequenceParallelHC.
     * Validates complete dataflow/buffer closure before performing any graph mutation;
     * leaves @p graph untouched and returns `false` if prerequisites or crossover policy
     * decline SP-HC.
     *
     * @return True iff the graph was lowered into Sequence-Parallel HC.
     */
    bool lowerSequenceParallelPrefillHC(
        ComputeGraph &graph,
        const SequenceParallelPrefillHCConfig &cfg);
} // namespace llaminar2
