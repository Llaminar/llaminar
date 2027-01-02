#pragma once

#include "backends/DeviceId.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "utils/DebugEnv.h"

#include <algorithm>

namespace llaminar2
{

    /**
     * @brief Resolve the bounded prefill-chunk activation sequence capacity.
     *
     * Bounds transient activation/scratch allocations to the largest prefill
     * chunk bucket rather than full KV context length. Used for GPU graphs and
     * for CPU SSD-backed MoE streaming where transient scratch competes directly
     * with routed-expert RAM cache residency.
     */
    inline int resolveBucketedActivationBufferSeqLen(int max_seq_len)
    {
        if (max_seq_len <= 0)
            return max_seq_len;

        auto buckets = normalizePrefillGraphBuckets(debugEnv().execution.prefill_graph_bucket_sizes);
        if (buckets.empty())
            buckets = defaultPrefillGraphBuckets();
        if (buckets.empty())
            return max_seq_len;

        return std::max(1, std::min(max_seq_len, buckets.back()));
    }

    /**
     * @brief Resolve the transient graph/activation arena sequence capacity.
     *
     * Long-context runners need full-context KV/state capacity, but GPU graph
     * activations only need to cover the largest prefill chunk that may execute
     * as one graph shape. Ordinary resident CPU keeps the historical
     * full-context arena because there is no GPU graph bucket pressure there.
     *
     * @param chunks_on_cpu ModelCapabilities::prefill_in_chunks: a CPU participant then runs the same chunks.
     */
    inline int resolveActivationBufferSeqLen(int max_seq_len, DeviceId device, bool chunks_on_cpu = false)
    {
        if (max_seq_len <= 0 || (!device.is_gpu() && !chunks_on_cpu))
            return max_seq_len;

        return resolveBucketedActivationBufferSeqLen(max_seq_len);
    }

} // namespace llaminar2
