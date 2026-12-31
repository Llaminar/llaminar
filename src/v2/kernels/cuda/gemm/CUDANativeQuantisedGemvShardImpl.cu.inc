/**
 * @file CUDANativeQuantisedGemvShardImpl.cu.inc
 * @brief Physical CUDA NativeQuantised GEMV shard implementation.
 *
 * Three shape-specific kernel families:
 *   - **Wide**:     N >> K (LM_Head only, N/K >= 44) — TILE_N columns per CTA,
 *                    cache-broadcast activation loads without CTA barriers
 *   - **KPar**:     default (Attention, FFN_Up, FFN_Down) — K-split across CTAs,
 *                    two-phase reduction via partials buffer (no atomicAdd contention)
 *   - **Direct**:   Small N ≤ 512 (KV projections) — one thread per column, smem A broadcast
 *
 *   KPar Ordered Reduction:
 *   Every CTA writes `d_partials[split_idx * N + n]`, then one ordered reducer
 *   publishes `d_C[n]`. Serial M=1 and grouped verifier calls inherit the same
 *   generated K-partition boundaries and increasing-partition FP32 fold. There
 *   is no completion-order publication regime.
 *
 * All kernels decode the compact native payload inline and use dp4a for INT8 dot products.
 * WIDE and KPAR read each activation block through the device caches, allowing
 * their warps to advance independently. Cooperative families use explicit
 * shared-memory staging only where their intra-CTA data exchange requires it.
 *
 * Dispatch is tuned from the automated native-quantised sweep harness across all supported
 * codebooks and representative Qwen decode shapes.
 * Q6_K ROWPAR engines use the shared source-tuple scale decoder, so the
 * explicit row-major diagnostic layout cannot reintroduce half-product loss.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 *
 * Projection work admission is copied independently of arithmetic dispatch.
 * Borrowed original request intervals guard native operand/partial/output
 * accesses; physical matrix strides and each row's reduction order stay fixed.
 */

#include "kernels/common/ProjectionWorkLaunch.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDirectPublishFast.cuh"
#include "kernels/cuda/gemm/CUDACooperativeWeightDecode.cuh"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDACanonicalKpartFold.h"
#include "kernels/cuda/gemm/GroupedDp4aLaunchGeometry.h"
#include "kernels/common/NativeQuantisedDispatchCache.h"
#include "kernels/common/DeviceRowRange.h"
#include "backends/BackendManager.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDANativeQuantisedArchitecture.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedGemvDispatchHeuristic.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "utils/PrefillGraphBucketDefaults.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <type_traits>

#ifndef LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD
#error "CUDANativeQuantisedGemvShardImpl.cu.inc requires a physical shard index"
#endif

#if LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD < 0 || \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD > 17
#error "CUDA NativeQuantised GEMV shard index must be in [0, 17]"
#endif

#ifndef LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL
#error "CUDA NativeQuantised GEMV shard must define its external symbol mapper"
#endif

#ifndef LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK
#error "CUDA NativeQuantised GEMV shard must declare its owned codebooks"
#endif

/*
 * Every physical shard compiles the same implementation surface but exports a
 * disjoint internal ABI. The thin dispatcher is the sole owner of the public
 * names. Keeping this mapping here means a policy include refresh can change
 * decisions without changing, regenerating, or collapsing the build topology.
 */
#define cudaNativeQuantisedGemvTuned_supportsCodebook \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_supportsCodebook)
#define cudaNativeQuantisedGemvTuned_queryGeneratedDispatch \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_queryGeneratedDispatch)
#define cudaNativeQuantisedGemvTuned_queryCompleteGeneratedDispatch \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_queryCompleteGeneratedDispatch)
#define cudaNativeQuantisedGemvTuned_queryGeneratedGroupedDispatch \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_queryGeneratedGroupedDispatch)
#define cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule)
#define cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs)
#define cudaNativeQuantisedGemvTuned_fp32 \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_fp32)
#define cudaNativeQuantisedGemvTuned_fusedKpar_fp32 \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_fusedKpar_fp32)
#define cudaNativeQuantisedGemvTuned_fusedKpar_resources \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_fusedKpar_resources)
#define cudaNativeQuantisedGemvTuned_fp32_withPolicy \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_fp32_withPolicy)
#define cudaNativeQuantisedGemvTuned_small_m_fp32 \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_small_m_fp32)
#define cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy)
#define cudaNativeQuantisedInitIQGridTables_tuned \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedInitIQGridTables_tuned)
#define cudaNativeQuantisedGemvSweep_setConfig \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvSweep_setConfig)
#define cudaNativeQuantisedGemvSweep_clearConfig \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvSweep_clearConfig)
#define cudaNativeQuantisedGemvSweep_setGroupedRows \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvSweep_setGroupedRows)
#define cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride)
#define cudaNativeQuantisedGemvSweep_isActive \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvSweep_isActive)
#define cudaNativeQuantisedGemvTuned_clearStaticState \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_clearStaticState)
#define cudaGemvContext_create \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaGemvContext_create)
#define cudaGemvContext_destroy \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaGemvContext_destroy)
#define cudaGemvContext_bindWorkspace \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaGemvContext_bindWorkspace)
#define cudaRowMajorWeights_create \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaRowMajorWeights_create)
#define cudaRowMajorWeights_createForCodebook \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaRowMajorWeights_createForCodebook)
#define cudaNativeQuantisedGemvTuned_policyRequiresRowMajor \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_policyRequiresRowMajor)
#define cudaRowMajorWeights_destroy \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaRowMajorWeights_destroy)
#define cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config)
#define cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config)
#define cudaNativeQuantisedGemvTuned_setSerialPartitionN \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_setSerialPartitionN)
#define cudaNativeQuantisedGemvTuned_getSerialPartitionN \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(cudaNativeQuantisedGemvTuned_getSerialPartitionN)

extern "C"
{
    /** Resolve a source codebook through its owning policy shard. */
    bool cudaNativeQuantisedGemvTuned_resolveArithmeticPolicy(
        uint8_t codebook_id,
        int graph_captured,
        int m,
        int n,
        int k,
        int *shape_id,
        int *tile_n,
        int *cpt,
        int *target_waves,
        int *mkg,
        int *max_kb,
        int *force_two_phase,
        int *exact_kb);

    /** Resolve source-codebook grouped row reuse through its policy shard. */
    bool cudaNativeQuantisedGemvTuned_resolveGroupedArithmeticPolicy(
        const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
        uint8_t codebook_id,
        int graph_captured,
        int m,
        int n,
        int k,
        int *kernel,
        int *grouped_rows);
}

static thread_local int g_cuda_native_quantised_decode_equivalent_m1_config = 0;
static thread_local int g_cuda_native_quantised_serial_partition_n = 0;

static bool decodeEquivalentM1ConfigActive()
{
    return g_cuda_native_quantised_decode_equivalent_m1_config != 0;
}

static int serialEquivalentPolicyN(int actual_n)
{
    return g_cuda_native_quantised_serial_partition_n > 0
               ? g_cuda_native_quantised_serial_partition_n
               : actual_n;
}

/**
 * @brief Resolve the trained policy identity for one execution codebook.
 *
 */
template <uint8_t ExecutionCodebook>
inline constexpr uint8_t trainedPolicyCodebook()
{
    if constexpr (ExecutionCodebook == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook ||
                  ExecutionCodebook == llaminar2::kNativeQuantisedMXFP4Codebook)
        return 4; // Exact source4 schedule; physical template/cache remains 24/25.
    if constexpr (ExecutionCodebook == llaminar2::kNativeQuantisedQ2_0Codebook)
        return 0; // Exact Q4_0-family schedule; physical template/cache remains 26.
    return ExecutionCodebook;
}

// =====================================================================
// Per-device GEMV context — replaces static getSmCount() and
// getKparPartials(). Owned by KernelFactory, one per CUDA device.
// =====================================================================
struct CUDAGemvContext_
{
    int device_id = -1;

    // KPAR two-phase reduction partials buffer
    float *kpar_partials = nullptr;
    size_t kpar_capacity = 0; // in floats
};

/**
 * @brief Borrow the admitted participant's physical SM count without a second cache.
 * @param ctx Prepared projection owner whose ordinal is exact, not a default device.
 * @return The immutable hardware count used by the unchanged serial partition policy.
 * @throws std::invalid_argument On an absent projection owner.
 */
static int querySmCount(const CUDAGemvContext_ *ctx)
{
    if (!ctx)
        throw std::invalid_argument("CUDA GEMV requires its prepared device owner");
    return llaminar2::cudaHardwareMetadata().at(ctx->device_id).sm_count;
}

static float *getKparPartials(CUDAGemvContext_ *ctx, size_t num_floats)
{
    if (ctx->kpar_partials && ctx->kpar_capacity >= num_floats)
        return ctx->kpar_partials;
    return nullptr;
}

/**
 * @brief Clamp a grouped K-part tile to the persistent bound workspace.
 *
 * Workspace planning deliberately reserves a stable verifier tile rather than
 * scaling scratch with prompt M. Extended verifier depths remain total by
 * launching multiple grouped tiles against that arena. A multi-row operation
 * must retain room for at least two rows; returning zero hard-fails an
 * under-provisioned binding instead of degenerating into production row replay.
 */
static int workspaceBoundedKparTileRows(
    const CUDAGemvContext_ *ctx,
    int requested_rows,
    int k_partitions,
    int n)
{
    if (!ctx || !ctx->kpar_partials || requested_rows <= 0 ||
        k_partitions <= 0 || n <= 0)
    {
        return 0;
    }

    const size_t floats_per_row =
        static_cast<size_t>(k_partitions) * static_cast<size_t>(n);
    if (floats_per_row == 0)
        return 0;

    const size_t capacity_rows = ctx->kpar_capacity / floats_per_row;
    const size_t required_group_rows = requested_rows > 1 ? size_t{2} : size_t{1};
    if (capacity_rows < required_group_rows)
        return 0;

    return std::min(
        requested_rows,
        static_cast<int>(std::min(
            capacity_rows,
            static_cast<size_t>(std::numeric_limits<int>::max()))));
}

// =====================================================================
// Row-major weight layout for row-parallel GEMV
//
// Column-major layout (current) is coalesced for column-parallel KPAR,
// but row-parallel (grid=N, one block per output row) needs row-major
// for coalesced K-dimension reads. This representation is created only by an
// explicitly forced diagnostic ROWPAR candidate and stored on CUDAPackedWeights
// until the weight tensor is destroyed. Production dispatch must not allocate
// it or override a generated policy decision implicitly.
//
// Memory cost: ~1× the weight data (about 1.4 GB for 7B Q4_0).
// =====================================================================
struct CUDARowMajorWeights_
{
    uint8_t *d_payload = nullptr;
    void *d_primary = nullptr;   ///< Transposed primary words or block codes.
    void *d_secondary = nullptr; ///< Transposed secondary words or [N, S] superblock words.
    uint32_t *d_emins = nullptr;
    /** Row-major view of the planes above; the phase is the source matrix's. */
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta{};
    int N = 0;
    int K_blocks = 0;
    int device_id = -1;
};

namespace
{
    static constexpr int BLOCK_K = 32;

    // =====================================================================
    // Sweep override — when active, dispatchCodebook uses these params
    // instead of classifyShape / selectKparTuning
    // =====================================================================
    struct SweepOverride
    {
        bool active = false;
        int kernel_family = -1; // 0=WIDE, 1=KPAR, 2=DIRECT
        int tile_n = 0;
        int cpt = 0;
        int target_waves = 0;
        int mkg = 0;
        int max_kb = 0;
        int exact_kb = 0;
        int force_two_phase = 1; // Corpus ABI: 1 for ordered KPAR, 0 otherwise.
    };
    static SweepOverride g_sweep;
    /** Trainer-only grouped row-reuse override; zero selects production policy. */
    static int g_grouped_rows_override = 0;
    /** Trainer-only integer tensor-core grouped candidate selector. */
    static thread_local bool g_grouped_tensor_core_override = false;
    static thread_local int g_last_effective_kb = 1;

    // =====================================================================
    // Shape classifier & generated launch policy (compiled out-of-line in
    // CUDANativeQuantisedGemvDispatchHeuristic.cpp so shards skip 76K lines).
    // =====================================================================
    using namespace llaminar2::cuda::native_quantised_dispatch;

    /** Complete host identity for one generated CUDA decode lookup. */
    using CUDAGeneratedDispatchCacheKey = std::array<uint64_t, 4>;

    /** Cached generated result; selector misses remain explicit in the cache. */
    struct CUDAGeneratedDispatchSelection
    {
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
    };

    /**
     * @brief Resolve immutable CUDA decode policy through a thread-local cache.
     *
     * Keep the untruncated M/N/K values in the key. The generated exact ABI
     * packs M into seven bits, but an unsupported M outside that range must not
     * alias a supported exact overlay. The codebook is a template parameter,
     * so each physical format owns an independent cache without a runtime
     * branch in the production launcher.
     */
    template <uint8_t CB>
    bool selectCachedGeneratedDispatch(
        bool graph_captured,
        int m,
        int n,
        int k,
        NativeGemvShape &shape,
        GeneratedDispatchTuning &tuning)
    {
        const int policy_n = serialEquivalentPolicyN(n);
        const CUDAGeneratedDispatchCacheKey key = {
            graph_captured ? 1ULL : 0ULL,
            static_cast<uint64_t>(static_cast<uint32_t>(m)),
            static_cast<uint64_t>(static_cast<uint32_t>(policy_n)),
            static_cast<uint64_t>(static_cast<uint32_t>(k)),
        };
        using Cache = llaminar2::native_quantised::FixedDispatchCache<
            CUDAGeneratedDispatchCacheKey,
            CUDAGeneratedDispatchSelection,
            64,
            llaminar2::native_quantised::DispatchCacheArrayHasher<4>>;
        static thread_local Cache cache;

        bool selected = false;
        if (const CUDAGeneratedDispatchSelection *cached =
                cache.lookupValue(key, selected))
        {
            shape = cached->shape;
            tuning = cached->tuning;
            return selected;
        }

        CUDAGeneratedDispatchSelection cached{};
        selected = selectGeneratedDispatch<trainedPolicyCodebook<CB>()>(
            graph_captured, m, policy_n, k, cached.shape, cached.tuning);
        cache.insert(key, selected, cached);
        shape = cached.shape;
        tuning = cached.tuning;
        return selected;
    }

    /**
     * @brief Resolve launch arithmetic independently from physical decoding.
     * @tparam ExecutionCodebook Codebook compiled into the launched kernel.
     * @param policy_codebook Source-format identity whose reduction tree must
     *        be preserved.
     * @return Whether the source policy has an exact generated entry.
     *
     * Explicit expanded INT8 weights can use physical 19 while retaining the
     * original source partition policy. Only that shard needs extra policy
     * instantiations.
     */
    template <uint8_t ExecutionCodebook>
    bool selectCachedGeneratedDispatchForPolicy(
        uint8_t policy_codebook,
        bool graph_captured,
        int m,
        int n,
        int k,
        NativeGemvShape &shape,
        GeneratedDispatchTuning &tuning)
    {
        if (llaminar2::nativeQuantisedPolicyCodebook(policy_codebook) ==
            trainedPolicyCodebook<ExecutionCodebook>())
        {
            return selectCachedGeneratedDispatch<ExecutionCodebook>(
                graph_captured, m, n, k, shape, tuning);
        }

        if constexpr (ExecutionCodebook == 19)
        {
            int shape_id = -1;
            if (!cudaNativeQuantisedGemvTuned_resolveArithmeticPolicy(
                    policy_codebook,
                    graph_captured ? 1 : 0,
                    m,
                    n,
                    k,
                    &shape_id,
                    &tuning.tile_n,
                    &tuning.cpt,
                    &tuning.target_waves,
                    &tuning.mkg,
                    &tuning.max_kb,
                    &tuning.force_two_phase,
                    &tuning.exact_kb))
            {
                return false;
            }
            if (shape_id < static_cast<int>(NativeGemvShape::WIDE) ||
                shape_id > static_cast<int>(NativeGemvShape::FUSED_KPAR))
            {
                return false;
            }
            shape = static_cast<NativeGemvShape>(shape_id);
            return true;
        }
        return false;
    }

#if defined(LLAMINAR_CUDA_GROUPED_DISPATCH_POLICY_V2)
    /**
     * @brief Resolve the grouped-verifier policy with the same cache contract.
     */
    template <uint8_t CB>
    bool selectCachedGeneratedGroupedTuning(
        const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
        bool graph_captured,
        int m,
        int n,
        int k,
        GeneratedGroupedTuning &tuning)
    {
        const int policy_n = serialEquivalentPolicyN(n);
        if (architecture != llaminar2::native_quantised::NativeQuantisedArchitecture::cuda(8, 6))
            return false;
        using GroupedKey = std::array<uint64_t, 8>;
        const auto isa = architecture.scalars();
        const GroupedKey key = {
            graph_captured ? 1ULL : 0ULL,
            static_cast<uint64_t>(static_cast<uint32_t>(m)),
            static_cast<uint64_t>(static_cast<uint32_t>(policy_n)),
            static_cast<uint64_t>(static_cast<uint32_t>(k)),
            isa[0], isa[1], isa[2], isa[3],
        };
        using Cache = llaminar2::native_quantised::FixedDispatchCache<
            GroupedKey, GeneratedGroupedTuning, 64,
            llaminar2::native_quantised::DispatchCacheArrayHasher<8>>;
        static thread_local Cache cache;

        bool selected = false;
        GeneratedGroupedTuning cached{};
        if (cache.lookup(key, selected, cached))
        {
            tuning = cached;
            return selected;
        }

        selected = selectGeneratedGroupedTuning<trainedPolicyCodebook<CB>()>(
            graph_captured, m, policy_n, k, cached);
        cache.insert(key, selected, cached);
        tuning = cached;
        return selected;
    }

    /** Resolve grouped row reuse from source arithmetic identity. */
    template <uint8_t ExecutionCodebook>
    bool selectCachedGeneratedGroupedTuningForPolicy(
        const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
        uint8_t policy_codebook,
        bool graph_captured,
        int m,
        int n,
        int k,
        GeneratedGroupedTuning &tuning)
    {
        if (llaminar2::nativeQuantisedPolicyCodebook(policy_codebook) ==
            trainedPolicyCodebook<ExecutionCodebook>())
        {
            return selectCachedGeneratedGroupedTuning<ExecutionCodebook>(
                architecture, graph_captured, m, n, k, tuning);
        }

        if constexpr (ExecutionCodebook == 19)
        {
            int kernel = 0;
            if (!cudaNativeQuantisedGemvTuned_resolveGroupedArithmeticPolicy(
                    architecture, policy_codebook,
                    graph_captured ? 1 : 0,
                    m,
                    n,
                    k,
                    &kernel,
                    &tuning.grouped_rows))
            {
                return false;
            }
            if (kernel < static_cast<int>(GeneratedGroupedKernel::Invalid) ||
                kernel >
                    static_cast<int>(GeneratedGroupedKernel::TensorCoreMma16))
            {
                return false;
            }
            tuning.kernel = static_cast<GeneratedGroupedKernel>(kernel);
            return tuning.kernel != GeneratedGroupedKernel::Invalid;
        }
        return false;
    }

    /** Runtime adapter for the grouped policy query exported by each shard. */
    bool queryCachedGeneratedGroupedTuning(
        const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
        uint8_t codebook_id,
        bool graph_captured,
        int m,
        int n,
        int k,
        GeneratedGroupedTuning &tuning)
    {
#define LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_GROUPED_CODEBOOK(CODEBOOK)            \
        case CODEBOOK:                                                  \
            return selectCachedGeneratedGroupedTuning<CODEBOOK>(        \
                architecture, graph_captured, m, n, k, tuning)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_GROUPED_CODEBOOK);
        default:
            return false;
        }
#undef LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_GROUPED_CODEBOOK
    }
#endif

    /** @brief Runtime-codebook adapter used by host-only cache perf tests. */
    bool queryCachedGeneratedDispatch(
        uint8_t codebook_id,
        bool graph_captured,
        int m,
        int n,
        int k,
        NativeGemvShape &shape,
        GeneratedDispatchTuning &tuning)
    {
#define LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_CODEBOOK(CODEBOOK) \
        case CODEBOOK: \
            return selectCachedGeneratedDispatch<CODEBOOK>( \
                graph_captured, m, n, k, shape, tuning)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_CODEBOOK);
        default:
            return false;
        }
#undef LLAMINAR_QUERY_CUDA_NATIVE_QUANTISED_CODEBOOK
    }

    /**
     * @brief Accumulate one 32-element native-quantised weight block exactly once.
     *
     * MTP verifier publication compares grouped runtime-M rows against serial
     * M=1 decode route bit-for-bit. CUDA may otherwise choose subtly different
     * multiply/add contraction when the same expression lives in the larger
     * grouped kernel body. This helper gives both the M=1 KPAR kernel and the
     * grouped small-M KPAR kernel one shared, explicit round-to-nearest sequence
     * for the per-block FP32 contribution.
     */
    template <uint8_t CB>
    __device__ __forceinline__ float native_quantised_block_contribution_from_dots_rn(
        const int32_t *__restrict__ a_vals,
        int dot_lo,
        int dot_hi,
        const uint8_t *__restrict__ payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        ::llaminar2::native_quantised_scale::BlockAddress address,
        float scale_a)
    {
        using Traits =
            llaminar2::cuda_native_quantised::CodebookTraits<CB>;

        int sum_a = 0;
        int sum_lo = 0;
        int sum_hi = 0;
        int subgroup_sums[4] = {0, 0, 0, 0};

        if constexpr (Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m)
        {
            subgroup_sums[0] = __dp4a(a_vals[1], 0x01010101, __dp4a(a_vals[0], 0x01010101, 0));
            subgroup_sums[1] = __dp4a(a_vals[3], 0x01010101, __dp4a(a_vals[2], 0x01010101, 0));
            subgroup_sums[2] = __dp4a(a_vals[5], 0x01010101, __dp4a(a_vals[4], 0x01010101, 0));
            subgroup_sums[3] = __dp4a(a_vals[7], 0x01010101, __dp4a(a_vals[6], 0x01010101, 0));
            sum_lo = subgroup_sums[0] + subgroup_sums[1];
            sum_hi = subgroup_sums[2] + subgroup_sums[3];
            sum_a = sum_lo + sum_hi;
        }

        // One authority reconstructs the staged words for either metadata
        // representation; the contribution arithmetic below is unchanged.
        const auto metadata =
            ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(d_meta, address);
        const uint16_t iq1m_qh =
            Traits::is_iq1_m
                ? static_cast<uint16_t>(payload[4]) |
                      (static_cast<uint16_t>(payload[5]) << 8)
                : uint16_t{0};

        return llaminar2::cuda_native_quantised::
            native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot_lo,
                dot_hi,
                scale_a,
                metadata.primary,
                metadata.secondary,
                metadata.emin,
                sum_a,
                sum_lo,
                sum_hi,
                iq1m_qh,
                subgroup_sums[0],
                subgroup_sums[1],
                subgroup_sums[2],
                subgroup_sums[3]);
    }

    /**
     * @brief Decode one block with DP4A, then publish through the shared exact
     *        FP32 contribution contract.
     *
     * The grouped tensor-core candidate below supplies mathematically equal
     * integer dot products to the same helper. Keeping scale, asymmetric-min,
     * and IQ1 delta arithmetic here prevents the two execution engines from
     * acquiring different compiler contraction or operand-order behavior.
     */
    template <uint8_t CB>
    __device__ __forceinline__ float native_quantised_block_contribution_rn(
        const int32_t *__restrict__ a_vals,
        const int32_t *__restrict__ packed_groups,
        const uint8_t *__restrict__ payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        ::llaminar2::native_quantised_scale::BlockAddress address,
        float scale_a)
    {
        int dot_lo = 0;
        int dot_hi = 0;
        if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_dual_scale)
        {
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                dot_lo = __dp4a(a_vals[g], packed_groups[g], dot_lo);
                dot_hi = __dp4a(a_vals[g + 4], packed_groups[g + 4], dot_hi);
            }
        }
        else
        {
#pragma unroll
            for (int g = 0; g < 8; ++g)
                dot_lo = __dp4a(a_vals[g], packed_groups[g], dot_lo);
        }

        return native_quantised_block_contribution_from_dots_rn<CB>(
            a_vals,
            dot_lo,
            dot_hi,
            payload,
            d_meta,
            address,
            scale_a);
    }

    [[maybe_unused]] static __host__ NativeGemvShape classifyShape(int N, int K)
    {
        if (N <= 512)
            return NativeGemvShape::DIRECT;
        if (N >= 44 * K)
            return NativeGemvShape::WIDE;
        return NativeGemvShape::KPAR;
    }

    // =====================================================================
    // Row-major weight layout for row-parallel GEMV
    /**
     * @brief Transpose a bit-packed code plane from block-major to row-major.
     * @param src Block-major codes starting at bit @p src_shift.
     * @param dst Row-major destination (4-byte aligned, starting at bit 0).
     * @param bits Code width; each thread moves one code with disjoint-bit atomics.
     */
    __global__ void transpose_codes_kernel(
        const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
        int N, int K_blocks, uint32_t bits, uint32_t src_shift)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N * K_blocks)
            return;
        const int n = idx / K_blocks;
        const int blk = idx % K_blocks;
        namespace sb = ::llaminar2::native_quantised_superblock;
        const uint32_t code = sb::loadPackedBits(
            src, src_shift + (static_cast<size_t>(blk) * N + n) * bits, bits);
        sb::storePackedBits(dst, (static_cast<size_t>(n) * K_blocks + blk) * bits, bits, code);
    }

    /** @brief Allocate and fill a row-major bit-packed code plane (padded like the source). */
    static uint8_t *transposeCodes(const uint8_t *d_col, int N, int K_blocks, uint32_t bits, uint32_t shift,
                                   int cuda_device_id, cudaStream_t stream)
    {
        auto *const backend = llaminar2::getCUDABackend();
        if (!backend)
            return nullptr;
        const size_t bytes = (static_cast<size_t>(N) * K_blocks * bits + 7u) / 8u +
                             ::llaminar2::native_quantised_superblock::kSuperblockCodePlanePadBytes;
        auto *d_row = static_cast<uint8_t *>(backend->allocate(bytes, cuda_device_id));
        if (!d_row)
            return nullptr;
        const int total = N * K_blocks, threads = 256;
        transpose_codes_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            d_col, d_row, N, K_blocks, bits, shift);
        if (cudaGetLastError() != cudaSuccess)
        {
            backend->free(d_row, cuda_device_id);
            return nullptr;
        }
        return d_row;
    }

    // col_major[blk * N + n] → row_major[n * K_blocks + blk]
    // Each thread transposes one (n, blk) block by copying PB bytes.
    template <int PB>
    __global__ void transpose_blocks_kernel(
        const uint8_t *__restrict__ src,
        uint8_t *__restrict__ dst,
        int N, int K_blocks)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = N * K_blocks;
        if (idx >= total)
            return;

        const int n = idx / K_blocks;
        const int blk = idx % K_blocks;

        const uint8_t *s = src + (static_cast<size_t>(blk) * N + n) * PB;
        uint8_t *d = dst + (static_cast<size_t>(n) * K_blocks + blk) * PB;

        // Use typed copies for common payload sizes
        if constexpr (PB == 16)
        {
            *reinterpret_cast<int4 *>(d) = *reinterpret_cast<const int4 *>(s);
        }
        else if constexpr (PB == 2)
        {
            *reinterpret_cast<uint16_t *>(d) = *reinterpret_cast<const uint16_t *>(s);
        }
        else if constexpr (PB == 4)
        {
            *reinterpret_cast<uint32_t *>(d) = *reinterpret_cast<const uint32_t *>(s);
        }
        else
        {
            for (int i = 0; i < PB; ++i)
                d[i] = s[i];
        }
    }

    // Transpose a column-major buffer to row-major and return device pointer.
    // Returns nullptr on failure.
    template <typename T, int ELEM_BYTES>
    static T *transposeBuffer(
        const T *d_col,
        int N,
        int K_blocks,
        int cuda_device_id,
        cudaStream_t stream)
    {
        const size_t total_elements = static_cast<size_t>(N) * K_blocks;
        const size_t total_bytes = total_elements * ELEM_BYTES;

        auto *const backend = llaminar2::getCUDABackend();
        if (!backend)
            return nullptr;
        T *d_row = static_cast<T *>(
            backend->allocate(total_bytes, cuda_device_id));
        if (!d_row)
            return nullptr;

        const int threads = 256;
        const int blocks = (static_cast<int>(total_elements) + threads - 1) / threads;
        transpose_blocks_kernel<ELEM_BYTES><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(d_col),
            reinterpret_cast<uint8_t *>(d_row),
            N, K_blocks);

        if (cudaGetLastError() != cudaSuccess)
        {
            backend->free(d_row, cuda_device_id);
            return nullptr;
        }
        return d_row;
    }

    static const char *shapeName(NativeGemvShape shape)
    {
        switch (shape)
        {
        case NativeGemvShape::WIDE:
            return "wide";
        case NativeGemvShape::KPAR:
            return "kpar";
        case NativeGemvShape::FUSED_KPAR:
            return "fused_kpar";
        case NativeGemvShape::DIRECT:
            return "direct";
        case NativeGemvShape::ROWPAR:
            return "rowpar";
        }
        return "unknown";
    }

    static int resolveKparKBlocks(
        int grid_n,
        int k_groups,
        int num_sms,
        int target_waves,
        int min_kgroups_per_cta,
        int max_kb,
        int exact_kb);

    /**
     * @brief Resolve the execution surface represented by the active stream.
     * @param stream CUDA stream on which the NativeQuantised launch will be issued.
     * @param graph_captured Receives true while the stream is being captured.
     * @return true when CUDA reported a trustworthy capture state.
     *
     * Policy ABI v2 treats eager launch gaps and graph-captured replay as
     * distinct economical surfaces. A failed runtime query therefore cannot be
     * interpreted as eager execution: doing so could select a different exact
     * K partition and break the verifier's serial-M1 arithmetic identity.
     */
    static bool queryGraphCapturedExecution(
        cudaStream_t stream,
        bool &graph_captured)
    {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        const cudaError_t error = cudaStreamIsCapturing(stream, &status);
        if (error != cudaSuccess)
            return false;
        graph_captured = status != cudaStreamCaptureStatusNone;
        return true;
    }

    /**
     * @brief Canonical generated-policy surface for production decode.
     *
     * The decode graph state machine necessarily executes a new shape once as
     * an eager warmup before recording and replaying its CUDA graph. Dispatch
     * mode therefore cannot be allowed to change the reduction tree: otherwise
     * an MTP verifier warmup can use a different K partition from an already
     * captured serial M=1 oracle. The graph-captured policy is the steady-state
     * performance authority, so eager warmup deliberately selects that same
     * family, tile, and exact K partition.
     */
    static constexpr bool kCanonicalDecodePolicyGraphCaptured = true;

    /**
     * @brief Build the stable common-trainer identity for an observed launch.
     *
     * KPAR identity includes the effective partition count because changing KB
     * changes FP32 parenthesization. Grouped verifier rows remain one semantic
     * candidate: they inherit the complete frozen public-M1 schedule, including
     * family, tile, and KB. Keeping this identity in production telemetry stops
     * a trainer from treating target-wave spellings that resolve to the same
     * launch as independent evidence.
     */
    static std::string effectiveCandidateName(
        NativeGemvShape shape,
        const GeneratedDispatchTuning &tuning,
        int effective_kb,
        int M,
        bool verifier_serial_m1,
        int grouped_rows)
    {
        if (verifier_serial_m1 && M >= 2)
        {
            const int effective_grouped_rows = g_grouped_rows_override > 0
                                                   ? g_grouped_rows_override
                                                   : grouped_rows;
            std::string candidate;
            if (g_sweep.active)
            {
                /*
                 * A joint trainer candidate varies the frozen serial-M1
                 * schedule and row reuse together. Keep that diagnostic
                 * identity distinct from the production grouped-policy ID so
                 * corpus evidence cannot accidentally promote one axis while
                 * labelling it as the other.
                 */
                candidate =
                    "cuda.native_quantised.decode.verifier.serial_m1." +
                    std::string(shapeName(shape)) +
                    ".tn" + std::to_string(tuning.tile_n) +
                    ".cpt" + std::to_string(tuning.cpt);
                if (usesOrderedKpartTree(shape))
                    candidate += ".kb" + std::to_string(effective_kb);
            }
            else
            {
                candidate =
                    "cuda.native_quantised.decode.verifier.inherit_serial_m1";
            }
            if (effective_grouped_rows > 0)
            {
                candidate += ".r" +
                             std::to_string(effective_grouped_rows);
            }
            return candidate;
        }

        if (M == 1 &&
            (shape == NativeGemvShape::WIDE ||
             shape == NativeGemvShape::DIRECT ||
             usesOrderedKpartTree(shape)))
        {
            std::string candidate =
                "cuda.native_quantised.decode.fast_m1." +
                std::string(shapeName(shape)) +
                ".tn" + std::to_string(tuning.tile_n) +
                ".cpt" + std::to_string(tuning.cpt);
            if (usesOrderedKpartTree(shape))
                candidate += ".kb" + std::to_string(effective_kb);
            return candidate;
        }

        return "unsupported:" + std::string(shapeName(shape));
    }

    template <uint8_t CB>
    static void recordGemvDispatch(
        NativeGemvShape shape,
        const GeneratedDispatchTuning &tuning,
        uint8_t arithmetic_policy_codebook_id,
        int M,
        int N,
        int K,
        bool rowmajor_available,
        int cuda_device_id,
        bool graph_captured,
        bool verifier_serial_m1,
        CUDAGemvContext_ *gemv_ctx,
        int grouped_rows = 0,
        int policy_graph_captured = -1,
        const char *verifier_table = "not-applicable")
    {
        if (!llaminar2::PerfStatsCollector::isDomainEnabled("kernel"))
            return;

        int effective_kb = 1;
        if (usesOrderedKpartTree(shape))
        {
            effective_kb = resolveKparKBlocks(
                (N + tuning.tile_n - 1) / tuning.tile_n,
                K / BLOCK_K,
                querySmCount(gemv_ctx),
                tuning.target_waves,
                tuning.mkg,
                tuning.max_kb,
                tuning.exact_kb);
        }

        llaminar2::PerfStatsCollector::addCounter(
            "kernel",
            "cuda_native_quantised_gemv_dispatch",
            1.0,
            "decode",
            "cuda:" + std::to_string(cuda_device_id),
            llaminar2::PerfStatsCollector::Tags{
                {"codebook", std::to_string(static_cast<int>(CB))},
                {"arithmetic_policy_codebook",
                 std::to_string(
                     static_cast<int>(arithmetic_policy_codebook_id))},
                {"m", std::to_string(M)},
                {"n", std::to_string(N)},
                {"k", std::to_string(K)},
                {"execution_mode", graph_captured
                                       ? "graph_captured"
                                       : "eager"},
                {"policy_execution_mode",
                 (policy_graph_captured < 0
                      ? graph_captured
                      : policy_graph_captured != 0)
                     ? "graph_captured"
                     : "eager"},
                {"verifier_dispatch_table", verifier_table},
                {"semantic_contract", verifier_serial_m1
                                             ? "verifier_serial_m1_bitwise"
                                             : "fast"},
                {"effective_candidate_id",
                 effectiveCandidateName(
                     shape, tuning, effective_kb, M, verifier_serial_m1,
                     grouped_rows)},
                {"route", shapeName(shape)},
                {"tile_n", std::to_string(tuning.tile_n)},
                {"cpt", std::to_string(tuning.cpt)},
                {"effective_kb", std::to_string(effective_kb)},
                {"target_waves", std::to_string(tuning.target_waves)},
                {"mkg", std::to_string(tuning.mkg)},
                {"max_kb", std::to_string(tuning.max_kb)},
                {"exact_kb", std::to_string(tuning.exact_kb)},
                {"force_two_phase", std::to_string(tuning.force_two_phase)},
                {"rowmajor_available", rowmajor_available ? "true" : "false"}});
    }

    /** @brief Publication schedule used by an admitted tensor-core verifier launch. */
    enum class TensorCoreVerifierPublication : uint8_t
    {
        OrderedPartials,               ///< Split scratch and independent ordered reduction.
        OrderedSinglePartition,        ///< Direct publication for a fixed row tile.
        OrderedCountedSinglePartition, ///< Live conditional tile with direct publication.
    };

    /** Record one byte-gated tensor-core verifier candidate invocation. */
    template <uint8_t CB>
    static void recordTensorCoreVerifierDispatch(
        const GeneratedDispatchTuning &serial_tuning,
        uint8_t arithmetic_policy_codebook_id,
        int M,
        int N,
        int K,
        int effective_kb,
        int cuda_device_id,
        bool graph_captured,
        const char *verifier_table,
        TensorCoreVerifierPublication publication)
    {
        if (!llaminar2::PerfStatsCollector::isDomainEnabled("kernel"))
            return;

        const char *publication_name = "ordered_partials";
        switch (publication)
        {
            case TensorCoreVerifierPublication::OrderedPartials:
                break;
            case TensorCoreVerifierPublication::OrderedSinglePartition:
                publication_name = "ordered_single_partition";
                break;
            case TensorCoreVerifierPublication::OrderedCountedSinglePartition:
                publication_name = "ordered_counted_single_partition";
                break;
        }
        llaminar2::PerfStatsCollector::addCounter(
            "kernel",
            "cuda_native_quantised_gemv_dispatch",
            1.0,
            "decode",
            "cuda:" + std::to_string(cuda_device_id),
            llaminar2::PerfStatsCollector::Tags{
                {"codebook", std::to_string(static_cast<int>(CB))},
                {"arithmetic_policy_codebook",
                 std::to_string(
                     static_cast<int>(arithmetic_policy_codebook_id))},
                {"m", std::to_string(M)},
                {"n", std::to_string(N)},
                {"k", std::to_string(K)},
                {"execution_mode", graph_captured
                                       ? "graph_captured"
                                       : "eager"},
                {"verifier_dispatch_table", verifier_table},
                {"semantic_contract", "verifier_serial_m1_bitwise"},
                {"effective_candidate_id",
                 "cuda.native_quantised.decode.verifier.tensor_core_mma16"},
                {"route", "tensor_core"},
                {"tile_n", "8"},
                {"cpt", "0"},
                {"effective_kb", std::to_string(effective_kb)},
                {"target_waves", std::to_string(serial_tuning.target_waves)},
                {"mkg", std::to_string(serial_tuning.mkg)},
                {"max_kb", std::to_string(serial_tuning.max_kb)},
                {"exact_kb", std::to_string(serial_tuning.exact_kb)},
                {"force_two_phase",
                 publication == TensorCoreVerifierPublication::OrderedPartials ? "1" : "0"},
                {"publication", publication_name},
                {"rowmajor_available", "false"}});
    }

    // =====================================================================
    // K-split heuristic for KPar path
    // =====================================================================
    static int selectKSplit(int grid_n, int k_groups, int num_sms,
                            int target_waves, int min_kgroups_per_cta)
    {
        if (min_kgroups_per_cta <= 0)
            min_kgroups_per_cta = 2;
        int target_blocks = target_waves * num_sms;
        int kb = std::max(2, (target_blocks + grid_n - 1) / grid_n);
        int kb_max = std::max(2, k_groups / min_kgroups_per_cta);
        kb = std::min(kb, kb_max);

        // Snap to nearest factor of k_groups for even splits.
        // Find both nearest factor below and above, then pick the one
        // whose total block count is closer to the target.
        if (k_groups % kb != 0)
        {
            int best_lo = -1, best_hi = -1;
            for (int d = 1; d < kb; ++d)
                if (kb - d >= 2 && k_groups % (kb - d) == 0)
                {
                    best_lo = kb - d;
                    break;
                }
            for (int d = 1; kb + d <= kb_max; ++d)
                if (k_groups % (kb + d) == 0)
                {
                    best_hi = kb + d;
                    break;
                }

            if (best_lo > 0 && best_hi > 0)
            {
                int lo_dist = std::abs(grid_n * best_lo - target_blocks);
                int hi_dist = std::abs(grid_n * best_hi - target_blocks);
                kb = (hi_dist < lo_dist) ? best_hi : best_lo;
            }
            else if (best_lo > 0)
                kb = best_lo;
            else if (best_hi > 0)
                kb = best_hi;
        }
        return std::max(1, kb);
    }

    /**
     * @brief Resolve the effective K-partition count for one launch.
     *
     * Generated production policies carry the exact KB selected by the common
     * trainer so every installed candidate has one unambiguous reduction tree.
     * Legacy generated rows may leave exact KB at zero, in which case the old
     * occupancy target and cap remain sufficient to read the transition table.
     * Values larger than the number of 32-element K groups are rejected rather
     * than silently clamped and mislabeled.
     */
    static int resolveKparKBlocks(
        int grid_n,
        int k_groups,
        int num_sms,
        int target_waves,
        int min_kgroups_per_cta,
        int max_kb,
        int exact_kb)
    {
        if (grid_n <= 0 || k_groups <= 0 || num_sms <= 0)
            return 0;

        int kb = 0;
        if (exact_kb > 0)
        {
            if (exact_kb > k_groups)
                return 0;
            kb = exact_kb;
        }
        else
        {
            kb = selectKSplit(
                grid_n, k_groups, num_sms,
                target_waves, min_kgroups_per_cta);
            if (max_kb > 0)
                kb = std::min(kb, max_kb);
        }

        return std::max(1, kb);
    }

    // =====================================================================
    // Kernel family 1: WIDE — N >> K (LM_Head, FFN_Up)
    //
    // Each CTA processes TILE_N output columns.
    // Each thread owns CPT consecutive columns.
    // Each warp reads the same activation block through the device caches;
    // no shared per-iteration state forces different warps to rendezvous.
    // =====================================================================
    /**
     * @brief Evaluate independent output columns in ascending canonical K order.
     *
     * Activation reads use the same aligned int4 loads as KPAR. Eliminating
     * the previous shared activation slot removes two CTA barriers per block
     * without changing payload decoding, contributions, or the FP32 fold.
     *
     * @tparam TILE_N Output columns owned by one CTA.
     * @tparam CPT Consecutive output columns owned by one thread.
     * @tparam CB Canonical execution codebook of the prepared payload.
     * @param d_A_int8 Immutable 16-byte-aligned activation row, K elements.
     * @param d_payload Prepared block-major packed weights.
     * @param d_scales Canonical FP16 primary scale bits for each weight block.
     * @param d_mins Optional asymmetric minimum or secondary scale bits.
     * @param d_emins Optional packed low/high minimum bits for Q2_K.
     * @param d_C Destination FP32 row, with exactly N writable elements.
     * @param d_scales_A Per-32-element FP32 activation scales.
     * @param N Positive output width, including partially populated CTA tails.
     * @param K Positive input width divisible by the 32-element block size.
     * @param alpha Scale applied after the ascending block-contribution fold.
     * @param beta Scale applied to the optional existing output.
     * @param d_C_existing Optional existing output used when beta is nonzero.
     * @param d_bias Optional final per-column bias.
     */
    template <int TILE_N, int CPT, uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_wide(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int N, int K,
        float alpha, float beta,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias, Rows work)
    {
        if constexpr (std::is_same_v<Rows,llaminar2::ProjectionRowWork>)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work,0)) return; // Original M1 arithmetic; skip before any operand or partial access.

        const int n_base = blockIdx.x * TILE_N + threadIdx.x * CPT;

        const int blocks_per_row = K / BLOCK_K;

        float acc[CPT];
#pragma unroll
        for (int c = 0; c < CPT; ++c)
            acc[c] = 0.0f;

        for (int blk = 0; blk < blocks_per_row; ++blk)
        {
            // Every lane consumes identical activation bytes. The L1 cache
            // services those broadcast reads while warps independently fetch
            // their weights; a shared slot would serialize both ends of every
            // iteration. K remains block-aligned even on a partial N tile.
            const int4 *a = reinterpret_cast<const int4 *>(
                d_A_int8 + blk * BLOCK_K);
            const int4 lo = a[0];
            const int4 hi = a[1];
            const int32_t a_vals[8] = {
                lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};

            const float scale_a = d_scales_A[blk];

// Process CPT columns
#pragma unroll
            for (int c = 0; c < CPT; ++c)
            {
                const int n = n_base + c;
                if (n >= N)
                    break;

                const size_t linear = static_cast<size_t>(blk) * N + n;
                const uint8_t *payload = d_payload + linear *
                                                         llaminar2::cuda_native_quantised::payload_bytes_for_codebook<CB>();

                int32_t packed_groups[8];
                llaminar2::cuda_native_quantised::decode_groups<CB>(payload, packed_groups);

                const float contribution = native_quantised_block_contribution_rn<CB>(
                    a_vals,
                    packed_groups,
                    payload,
                    d_meta,
                    ::llaminar2::native_quantised_scale::blockMajorAddress(d_meta, blk, n, N),
                    scale_a);
                acc[c] = __fadd_rn(acc[c], contribution);
            }

        }

// Write output with alpha/beta/bias
#pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n < N)
            {
                float out = alpha * acc[c];
                if (beta != 0.0f && d_C_existing)
                    out += beta * d_C_existing[n];
                if (d_bias)
                    out += d_bias[n];
                d_C[n] = out;
            }
        }
    }

    /**
     * @brief 2-lanes-per-column coalesced int4 Q8_0 M=1 GEMV (512B contiguous per warp).
     *
     * Adjacent lane pairs (2*c, 2*c+1) load the two 16-byte halves of each 32-byte
     * Q8_0 payload block in one 100%-sector-efficient LDG.E.128 transaction per warp,
     * combine their exact INT32 partial dots via one __shfl_xor_sync(1), and commit
     * FP32 block contributions on the even lane in the exact ascending K-block order.
     */
    template <int TILE_N, class Rows = llaminar2::DeviceRowRange>
    __global__ __launch_bounds__(TILE_N * 2) void nativeQuantisedGemv_wide_q8_pair(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        const uint16_t *__restrict__ d_scales,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int N, int K,
        float alpha, float beta,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias, Rows work)
    {
        if constexpr (std::is_same_v<Rows, llaminar2::ProjectionRowWork>)
            if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

        const int col_local = static_cast<int>(threadIdx.x >> 1);
        const int half = static_cast<int>(threadIdx.x & 1u);
        const int n = static_cast<int>(blockIdx.x) * TILE_N + col_local;
        const bool active = (n < N);
        const int blocks_per_row = K / BLOCK_K;

        auto ld_cs_i4 = [](const int4 *ptr) __attribute__((always_inline)) -> int4 {
            int4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
            return v;
        };
        auto ld_cs_u16 = [](const uint16_t *ptr) __attribute__((always_inline)) -> uint16_t {
            uint16_t v;
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
            return v;
        };

        int4 cur_w{};
        uint16_t cur_s = 0u;
        if (active && blocks_per_row > 0)
        {
            const size_t linear0 = static_cast<size_t>(n);
            cur_w = ld_cs_i4(reinterpret_cast<const int4 *>(d_payload + linear0 * 32u + half * 16));
            if (half == 0)
                cur_s = ld_cs_u16(d_scales + linear0);
        }

        float acc = 0.0f;
#pragma unroll 1
        for (int blk = 0; blk < blocks_per_row; ++blk)
        {
            int4 next_w{};
            uint16_t next_s = 0u;
            const int next_blk = blk + 1;
            if (active && next_blk < blocks_per_row)
            {
                const size_t linear_n = static_cast<size_t>(next_blk) * static_cast<size_t>(N) + static_cast<size_t>(n);
                next_w = ld_cs_i4(reinterpret_cast<const int4 *>(d_payload + linear_n * 32u + half * 16));
                if (half == 0)
                    next_s = ld_cs_u16(d_scales + linear_n);
            }

            const int4 a4 = __ldg(reinterpret_cast<const int4 *>(d_A_int8 + blk * BLOCK_K) + half);
            int32_t dot = 0;
            if (active)
            {
                dot = __dp4a(a4.x, cur_w.x, 0);
                dot = __dp4a(a4.y, cur_w.y, dot);
                dot = __dp4a(a4.z, cur_w.z, dot);
                dot = __dp4a(a4.w, cur_w.w, dot);
            }
            const int32_t peer = __shfl_xor_sync(0xffffffffu, dot, 1);
            if (active && half == 0)
            {
                const float ws = __half2float(__ushort_as_half(cur_s));
                const float contribution = llaminar2::device_native_quantised_contract::singleScaleBlock(
                    dot + peer, ws, __ldg(d_scales_A + blk));
                acc = __fadd_rn(acc, contribution);
            }
            cur_w = next_w;
            cur_s = next_s;
        }
        if (active && half == 0)
        {
            float out = alpha * acc;
            if (beta != 0.0f && d_C_existing)
                out += beta * d_C_existing[n];
            if (d_bias)
                out += d_bias[n];
            d_C[n] = out;
        }
    }

    // =====================================================================
    // Kernel family 2: KPAR — K ≥ N (Attention, FFN_Down)
    //
    // K-dimension split across gridDim.y CTAs.
    // Each CTA processes a slice of K-blocks for CPT columns.
    // A vector cached in shared memory per K-block.
    //
    // Every partition writes its disjoint persistent partial row. The ordered
    // reducer below is the sole owner of final output publication.
    // =====================================================================
    template <int TILE_N, int CPT, uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_kpar(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int N, int K, int kb,
        float alpha, Rows work)
    {
        if constexpr (std::is_same_v<Rows,llaminar2::ProjectionRowWork>)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work,0)) return; // Original M1 arithmetic; skip before any operand or partial access.

        const int n_base = blockIdx.x * TILE_N + threadIdx.x * CPT;
        const int split_idx = blockIdx.y;
        if (n_base >= N)
            return;

        const int blocks_per_row = K / BLOCK_K;
        const int blocks_per_split = (blocks_per_row + kb - 1) / kb;
        const int blk_begin = split_idx * blocks_per_split;
        const int blk_end = min(blocks_per_row, blk_begin + blocks_per_split);

        float acc[CPT];
#pragma unroll
        for (int c = 0; c < CPT; ++c)
            acc[c] = 0.0f;

        /*
         * Some exact KB values do not divide the K-block count and therefore
         * create trailing empty partitions. Those partitions must still write
         * explicit zero partials: returning here would leave reusable graph
         * workspace stale and make the ordered reducer nondeterministic.
         */

        for (int blk = blk_begin; blk < blk_end; ++blk)
        {
            // Load A vector directly from global memory.  All threads in the
            // block read the same 32-byte activation chunk; the L1 cache
            // broadcasts it after the first warp's miss.  This eliminates the
            // previous __shared__ smem_A[8] + two __syncthreads() barriers per
            // k-block iteration, allowing warps to pipeline across iterations
            // independently — critical for low-work-per-CTA shapes (e.g. 3584×3584
            // attn with only 4 k-blocks/CTA where barriers were 78% L1TEX-stalled).
            //
            // Use 2 × int4 (128-bit) loads instead of 8 × int32 (32-bit) to
            // reduce instruction count from 8 LDG.E to 2 LDG.E.128 and let the
            // compiler allocate into consecutive register quads for ILP.
            int32_t a_vals[8];
            {
                const int4 *a_ptr128 = reinterpret_cast<const int4 *>(
                    d_A_int8 + blk * BLOCK_K);
                const int4 a_lo = a_ptr128[0];
                const int4 a_hi = a_ptr128[1];
                a_vals[0] = a_lo.x;
                a_vals[1] = a_lo.y;
                a_vals[2] = a_lo.z;
                a_vals[3] = a_lo.w;
                a_vals[4] = a_hi.x;
                a_vals[5] = a_hi.y;
                a_vals[6] = a_hi.z;
                a_vals[7] = a_hi.w;
            }

            const float scale_a = d_scales_A[blk];

#pragma unroll
            for (int c = 0; c < CPT; ++c)
            {
                const int n = n_base + c;
                if (n >= N)
                    break;

                const size_t linear = static_cast<size_t>(blk) * N + n;
                const uint8_t *payload = d_payload + linear *
                                                         llaminar2::cuda_native_quantised::payload_bytes_for_codebook<CB>();

                int32_t packed_groups[8];
                // Always use vectorized decode: fewer instructions (for
                // example, two int4 loads instead of eight int32 loads for
                // Q8_0) with the same DRAM traffic.
                llaminar2::cuda_native_quantised::decode_groups_vec<CB>(payload, packed_groups);

                const float contribution = native_quantised_block_contribution_rn<CB>(
                    a_vals,
                    packed_groups,
                    payload,
                    d_meta,
                    ::llaminar2::native_quantised_scale::blockMajorAddress(d_meta, blk, n, N),
                    scale_a);
                acc[c] = __fadd_rn(acc[c], contribution);
            }
        }

// Output: one disjoint row in the persistent K-partition workspace.
#pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n < N)
            {
                d_C[split_idx * N + n] = alpha * acc[c];
            }
        }
    }

    /**
     * @brief Publish one canonical KPAR row without a global intermediate/reducer.
     * @tparam CB Physical packed codebook owned by this translation-unit shard.
     * @tparam Columns Compiled output-column width, independent of arithmetic KB.
     *
     * Thread x owns a column and thread y owns its unchanged K partition. The
     * block contribution helper and ascending FP32 fold are exactly those of
     * the two-dispatch implementation. Only the location of partials changes.
     * Every lane reaches the single barrier, including tails and empty splits.
     * Output and existing may alias: each column has exactly one final writer.
     * All other storage is persistent, caller-owned, and immutable during replay.
     * @param activations One aligned quantized activation row [K].
     * @param payload Packed production weight blocks, unchanged by this candidate.
     * @param scales Primary metadata for [K/32,N].
     * @param secondary Required asymmetric/dual-scale metadata, otherwise optional.
     * @param extended_minima Required dual-asymmetric correction metadata.
     * @param output Final FP32 row [N], with one unique writer per column.
     * @param activation_scales FP32 activation block scales [K/32].
     * @param n Positive output-column count.
     * @param k Positive reduction length in multiples of BLOCK_K.
     * @param kb Unchanged canonical partition count, equal to blockDim.y.
     * @param alpha Coefficient applied to each partial before folding.
     * @param beta Coefficient applied to the existing row after folding.
     * @param existing Previous output, required when beta is nonzero.
     * @param bias Optional per-column bias applied last.
     */
    template <uint8_t CB, int Columns, class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_fusedKpar(
        const int8_t *activations, const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes metadata, float *output,
        const float *activation_scales, int n, int k, int kb, float alpha,
        float beta, const float *existing, const float *bias, Rows work)
    {
        if constexpr (std::is_same_v<Rows,llaminar2::ProjectionRowWork>)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work,0)) return; // Original M1 arithmetic; skip before any operand or partial access.

        extern __shared__ float partials[];
        const int lane = threadIdx.x;
        const int partition = threadIdx.y;
        const int column = blockIdx.x * Columns + lane;
        const int span = (k / BLOCK_K + kb - 1) / kb;
        const int begin = partition * span;
        const int end = min(k / BLOCK_K, begin + span);
        float accumulator = 0.0f;
        // Returning for a tail column would strand its peers at the barrier.
        // Empty partitions also publish alpha*0, including signed-zero policy.
        if (column < n)
            for (int block = begin; block < end; ++block)
            {
                const auto *a = reinterpret_cast<const int4 *>(activations + block * BLOCK_K);
                const int4 low = a[0], high = a[1];
                const int32_t values[8] = {
                    low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
                const size_t linear = static_cast<size_t>(block) * n + column;
                const auto *packed = payload + linear *
                    llaminar2::cuda_native_quantised::payload_bytes_for_codebook<CB>();
                int32_t groups[8];
                llaminar2::cuda_native_quantised::decode_groups_vec<CB>(packed, groups);
                accumulator = __fadd_rn(accumulator, native_quantised_block_contribution_rn<CB>(
                    values, groups, packed, metadata,
                    ::llaminar2::native_quantised_scale::blockMajorAddress(metadata, block, column, n), activation_scales[block]));
            }
        partials[partition * Columns + lane] = alpha * accumulator;
        __syncthreads();
        if (partition == 0 && column < n)
        {
            // Fold, alpha placement, beta, and bias match nativeQuantisedGemv_reduce.
            float value = 0.0f;
            for (int part = 0; part < kb; ++part)
                value += partials[part * Columns + lane];
            if (beta != 0.0f)
                value += beta * existing[column];
            if (bias)
                value += bias[column];
            output[column] = value;
        }
    }

    /** @brief Query one exact compiled fold, before capture/timing eligibility. */
    template <uint8_t CB, int Columns>
    bool fusedKparResources(const llaminar2::CUDACanonicalKpartFoldPlan &plan,
                            llaminar2::CUDACanonicalKpartFoldResources &resources)
    {
        cudaFuncAttributes attributes{};
        int active_blocks = 0;
        return llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
        using Rows=decltype(work);
        if (cudaFuncGetAttributes(&attributes, nativeQuantisedGemv_fusedKpar<CB, Columns, Rows>) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks, nativeQuantisedGemv_fusedKpar<CB, Columns, Rows>,
                plan.threads(), plan.sharedBytes()) != cudaSuccess)
            return false;
        resources = {attributes.numRegs, attributes.localSizeBytes, attributes.sharedSizeBytes,
                     attributes.maxThreadsPerBlock, active_blocks};
        return true;
        });
    }

    /** @brief Submit one admitted candidate; never alter its arithmetic partition tree. */
    template <uint8_t CB>
    bool launchFusedKpar(
        const int8_t *activations, const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes metadata, float *output,
        const float *activation_scales, int n, float alpha, float beta,
        const float *existing, const float *bias, cudaStream_t stream,
        const llaminar2::CUDACanonicalKpartFoldPlan &plan)
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CB>;
        if constexpr (Traits::requires_secondary_metadata)
            if (!metadata.secondary) return false;
        if constexpr (Traits::is_dual_scale_asym)
            if (!metadata.coded() && !metadata.emins) return false;
        const auto launch = [&]<int Columns>() {
            // Division without n+Columns-1 avoids overflow near the ABI limit.
            llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
            nativeQuantisedGemv_fusedKpar<CB, Columns><<<
                1 + (n - 1) / Columns, dim3(Columns, plan.partitions()),
                plan.sharedBytes(), stream>>>(
                activations, payload, metadata, output,
                activation_scales, n, plan.reductionElements(), plan.partitions(),
                alpha, beta, existing, bias, work);
            });
            return cudaGetLastError() == cudaSuccess;
        };
        switch (plan.columns())
        {
        case llaminar2::CUDACanonicalKpartColumns::Sixteen:
            return launch.template operator()<16>();
        case llaminar2::CUDACanonicalKpartColumns::ThirtyTwo:
            return launch.template operator()<32>();
        }
        return false;
    }

    // Kernel family 5: ROWPAR (Row-Parallel) — GEMV with one block per output row.
    //
    // Grid = N blocks, each block processes one output row with NWARPS warps.
    // Uses ROW-MAJOR weight layout: d_payload_rm[n * K_blocks + blk]
    // so that threads scanning K-blocks for the same row get coalesced reads.
    //
    // Eliminates inter-CTA reduction overhead (no partials buffer, no
    // memset, no epilogue kernel). Single kernel launch.
    //
    // NOTE: Q8_0 (CB==19) is excluded from ROWPAR because its 32-byte
    // payloads would require ~6.7 GB for the row-major cache, nearly
    // doubling VRAM. Q8_0 stays on KPAR which has naturally coalesced
    // column-major access.
    // =====================================================================
    /**
     * @brief Project one activation row through an explicitly prepared ROWPAR layout.
     *
     * Weight layout changes only address order. Q6_K scales are reconstructed
     * through the shared source-tuple decoder before the existing dot tree.
     * @tparam NWARPS Number of cooperating warps per output-column owner.
     * @tparam CB NativeQuantised codebook identifier.
     * @param d_A_int8 Canonically quantized activation rows.
     * @param d_payload_rm Immutable row-major native weight payload.
     * @param d_scales_rm Primary metadata, including original Q6_K base words.
     * @param d_mins_rm Secondary metadata, including raw Q6_K coefficients.
     * @param d_emins_rm Extended minima for codebooks requiring corrections.
     * @param d_C FP32 output rows.
     * @param d_scales_A Canonical FP32 activation scales per 32-value block.
     * @param N Live output-column count.
     * @param K Reduction width, divisible by the quantization block size.
     * @param alpha Output multiplier.
     * @param beta Existing-output multiplier.
     * @param d_C_existing Optional existing output consumed when beta is nonzero.
     * @param d_bias Optional output-column bias.
     */
    template <int NWARPS, uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_rowpar(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload_rm,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta_rm,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int N, int K,
        float alpha, float beta,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias, Rows work)
    {
        if constexpr (std::is_same_v<Rows,llaminar2::ProjectionRowWork>)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work,0)) return; // Original M1 arithmetic; skip before any operand or partial access.

        constexpr int PB = llaminar2::cuda_native_quantised::CodebookTraits<CB>::payload_bytes;
        const int n = blockIdx.x;
        if (n >= N)
            return;

        const int k_blocks = K / BLOCK_K;
        const int tid = threadIdx.x;
        const int lane_id = tid & 31;
        const int warp_id = tid >> 5;

        float acc = 0.0f;

        // Each thread processes K-blocks at stride blockDim.x
        for (int blk = tid; blk < k_blocks; blk += NWARPS * 32)
        {
            const float scale_a = d_scales_A[blk];

            // Load A data for this K-block from global memory (L2-cached across blocks)
            int32_t a_vals[8];
            {
                const int4 *a_ptr128 = reinterpret_cast<const int4 *>(
                    d_A_int8 + blk * BLOCK_K);
                const int4 a_lo = a_ptr128[0];
                const int4 a_hi = a_ptr128[1];
                a_vals[0] = a_lo.x;
                a_vals[1] = a_lo.y;
                a_vals[2] = a_lo.z;
                a_vals[3] = a_lo.w;
                a_vals[4] = a_hi.x;
                a_vals[5] = a_hi.y;
                a_vals[6] = a_hi.z;
                a_vals[7] = a_hi.w;
            }

            // Row-major indexing: [n, blk]
            const size_t linear = static_cast<size_t>(n) * k_blocks + blk;
            const auto rm_meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(
                d_meta_rm, ::llaminar2::native_quantised_scale::rowMajorAddress(d_meta_rm, blk, n, k_blocks));
            const uint8_t *payload = d_payload_rm + linear * PB;

            int32_t packed_groups[8];
            llaminar2::cuda_native_quantised::decode_groups<CB>(payload, packed_groups);

            if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_dual_scale)
            {
                int dot_lo = 0, dot_hi = 0;
                int sum_lo = 0, sum_hi = 0;
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    dot_lo = __dp4a(a_vals[g], packed_groups[g], dot_lo);
                    dot_hi = __dp4a(a_vals[g + 4], packed_groups[g + 4], dot_hi);
                    sum_lo += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[g]);
                    sum_hi += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[g + 4]);
                }

                const auto scales = llaminar2::cuda_native_quantised::native_quantised_dual_scales_rn<CB>(
                    rm_meta.primary, rm_meta.secondary);
                const float scale_lo = scales.low;
                const float scale_hi = scales.high;
                acc += scale_a * (scale_lo * static_cast<float>(dot_lo) + scale_hi * static_cast<float>(dot_hi));

                if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_dual_scale_asym)
                {
                    const uint32_t emin = rm_meta.emin;
                    const float min_lo = llaminar2::cuda_native_quantised::fp16_bits_to_float(static_cast<uint16_t>(emin));
                    const float min_hi = llaminar2::cuda_native_quantised::fp16_bits_to_float(static_cast<uint16_t>(emin >> 16));
                    acc += scale_a * (min_lo * static_cast<float>(sum_lo) + min_hi * static_cast<float>(sum_hi));
                }

                if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_iq1_m)
                {
                    constexpr float IQ1S_DELTA = 0.125f;
                    const uint8_t qh0 = payload[4];
                    const uint8_t qh1 = payload[5];
                    const int sg0 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[0]) + llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[1]);
                    const int sg1 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[2]) + llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[3]);
                    const int sg2 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[4]) + llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[5]);
                    const int sg3 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[6]) + llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[7]);
                    const float d0 = (qh0 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d1 = (qh0 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d2 = (qh1 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d3 = (qh1 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    acc += scale_a * ((d0 * static_cast<float>(sg0) + d1 * static_cast<float>(sg1)) * scale_lo +
                                      (d2 * static_cast<float>(sg2) + d3 * static_cast<float>(sg3)) * scale_hi);
                }
            }
            else
            {
                int dot = 0;
                int sum_a = 0;
#pragma unroll
                for (int g = 0; g < 8; ++g)
                {
                    dot = __dp4a(a_vals[g], packed_groups[g], dot);
                    sum_a += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[g]);
                }

                const float scale_b = llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<CB>(
                    rm_meta.primary, rm_meta.secondary);
                acc += scale_a * scale_b * static_cast<float>(dot);

                if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_asymmetric)
                {
                    const float min_b = d_meta_rm.secondary ? llaminar2::cuda_native_quantised::fp16_bits_to_float(rm_meta.secondary) : 0.0f;
                    acc += scale_a * min_b * static_cast<float>(sum_a);
                }
            }
        }

        // Intra-warp reduction
        for (int mask = 16; mask > 0; mask >>= 1)
            acc += __shfl_xor_sync(0xFFFFFFFF, acc, mask);

        // Cross-warp reduction via shared memory
        __shared__ float reduce_smem[NWARPS];
        if (lane_id == 0)
            reduce_smem[warp_id] = acc;
        __syncthreads();

        if (tid == 0)
        {
            float sum = reduce_smem[0];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w)
                sum += reduce_smem[w];

            float out = alpha * sum;
            if (beta != 0.0f && d_C_existing)
                out += beta * d_C_existing[n];
            if (d_bias)
                out += d_bias[n];
            d_C[n] = out;
        }
    }

    /**
     * @brief Runtime-row ROWPAR verifier kernel with pairwise weight reuse.
     *
     * Grid Y selects a fixed-size row tile. Every CTA owns one output column
     * and performs the serial ROWPAR reduction order for each active row while
     * reusing each decoded weight block across the rows in the tile. Runtime M
     * only changes the number of independent row tiles in the grid.
     *
     * @tparam ROWS_PER_TILE Number of activation rows sharing each decoded block.
     * @tparam NWARPS Number of cooperating warps per output-column owner.
     * @tparam CB NativeQuantised codebook identifier.
     * @param d_A_int8 Canonically quantized activation rows.
     * @param d_payload_rm Immutable row-major native weight payload.
     * @param d_scales_rm Primary metadata, including original Q6_K base words.
     * @param d_mins_rm Secondary metadata, including raw Q6_K coefficients.
     * @param d_emins_rm Extended minima for codebooks requiring corrections.
     * @param d_C FP32 output rows.
     * @param d_scales_A Canonical FP32 activation scales per 32-value block.
     * @param N Live output-column count.
     * @param K Reduction width, divisible by the quantization block size.
     * @param alpha Output multiplier.
     * @param beta Existing-output multiplier.
     * @param d_C_existing Optional existing output consumed when beta is nonzero.
     * @param d_bias Optional output-column bias.
     * @param M Physical activation-row stride.
     * @param rows Device-resident active-row extent within the physical stride.
     */
    template <int ROWS_PER_TILE, int NWARPS, uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_rowpar_small_m(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload_rm,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta_rm,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int M, int N, int K,
        float alpha, float beta,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias, Rows rows)
    {
        static_assert(ROWS_PER_TILE > 0, "Verifier row tiles must contain at least one row");
        constexpr int PB = llaminar2::cuda_native_quantised::CodebookTraits<CB>::payload_bytes;
        const int n = blockIdx.x;
        // The controller count is uniform across the CTA; exit before any
        // weight load or block barrier, keeping physical row strides intact.
        llaminar2::ProjectionWorkCursor rowWork(rows,int(blockIdx.y),int(gridDim.y),ROWS_PER_TILE);
        int row_base,active_m;
        while(rowWork.next(row_base,active_m))
        {
        if (n >= N)
            return;

        const int k_blocks = K / BLOCK_K;
        const int tid = threadIdx.x;
        const int lane_id = tid & 31;
        const int warp_id = tid >> 5;

        float acc[ROWS_PER_TILE];
#pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            acc[tile_row] = 0.0f;

        for (int blk = tid; blk < k_blocks; blk += NWARPS * 32)
        {
            int32_t a_vals[ROWS_PER_TILE][8];
#pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            {
                const int row = row_base + tile_row;
                if (row >= active_m)
                    continue;
                const int4 *a_ptr128 = reinterpret_cast<const int4 *>(
                    d_A_int8 + static_cast<size_t>(row) * K + blk * BLOCK_K);
                const int4 a_lo = a_ptr128[0];
                const int4 a_hi = a_ptr128[1];
                a_vals[tile_row][0] = a_lo.x;
                a_vals[tile_row][1] = a_lo.y;
                a_vals[tile_row][2] = a_lo.z;
                a_vals[tile_row][3] = a_lo.w;
                a_vals[tile_row][4] = a_hi.x;
                a_vals[tile_row][5] = a_hi.y;
                a_vals[tile_row][6] = a_hi.z;
                a_vals[tile_row][7] = a_hi.w;
            }

            const size_t linear = static_cast<size_t>(n) * k_blocks + blk;
            const auto rm_meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(
                d_meta_rm, ::llaminar2::native_quantised_scale::rowMajorAddress(d_meta_rm, blk, n, k_blocks));
            const uint8_t *payload = d_payload_rm + linear * PB;

            int32_t packed_groups[8];
            llaminar2::cuda_native_quantised::decode_groups<CB>(payload, packed_groups);

            if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_dual_scale)
            {
                const auto scales = llaminar2::cuda_native_quantised::native_quantised_dual_scales_rn<CB>(
                    rm_meta.primary, rm_meta.secondary);
                const float scale_lo = scales.low;
                const float scale_hi = scales.high;
                const uint32_t emin = rm_meta.emin;
                const float min_lo = llaminar2::cuda_native_quantised::fp16_bits_to_float(static_cast<uint16_t>(emin));
                const float min_hi = llaminar2::cuda_native_quantised::fp16_bits_to_float(static_cast<uint16_t>(emin >> 16));

#pragma unroll
                for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                {
                    const int row = row_base + tile_row;
                    if (row >= active_m)
                        continue;
                    int dot_lo = 0;
                    int dot_hi = 0;
                    int sum_lo = 0;
                    int sum_hi = 0;
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        dot_lo = __dp4a(a_vals[tile_row][g], packed_groups[g], dot_lo);
                        dot_hi = __dp4a(a_vals[tile_row][g + 4], packed_groups[g + 4], dot_hi);
                        sum_lo += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][g]);
                        sum_hi += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][g + 4]);
                    }

                    const float scale_a = d_scales_A[static_cast<size_t>(row) * k_blocks + blk];
                    acc[tile_row] += scale_a * (scale_lo * static_cast<float>(dot_lo) +
                                                scale_hi * static_cast<float>(dot_hi));

                    if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_dual_scale_asym)
                    {
                        acc[tile_row] += scale_a * (min_lo * static_cast<float>(sum_lo) +
                                                    min_hi * static_cast<float>(sum_hi));
                    }

                    if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_iq1_m)
                    {
                        constexpr float IQ1S_DELTA = 0.125f;
                        const uint8_t qh0 = payload[4];
                        const uint8_t qh1 = payload[5];
                        const float d0 = (qh0 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                        const float d1 = (qh0 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                        const float d2 = (qh1 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                        const float d3 = (qh1 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                        const int sg0 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][0]) +
                                        llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][1]);
                        const int sg1 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][2]) +
                                        llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][3]);
                        const int sg2 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][4]) +
                                        llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][5]);
                        const int sg3 = llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][6]) +
                                        llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][7]);
                        acc[tile_row] += scale_a * ((d0 * static_cast<float>(sg0) + d1 * static_cast<float>(sg1)) * scale_lo +
                                                    (d2 * static_cast<float>(sg2) + d3 * static_cast<float>(sg3)) * scale_hi);
                    }
                }
            }
            else
            {
                const float scale_b = llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<CB>(
                    rm_meta.primary, rm_meta.secondary);
                const float min_b = d_meta_rm.secondary ? llaminar2::cuda_native_quantised::fp16_bits_to_float(rm_meta.secondary) : 0.0f;

#pragma unroll
                for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                {
                    const int row = row_base + tile_row;
                    if (row >= active_m)
                        continue;
                    int dot = 0;
                    int sum_a = 0;
#pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        dot = __dp4a(a_vals[tile_row][g], packed_groups[g], dot);
                        sum_a += llaminar2::cuda_native_quantised::sum_packed_i8(a_vals[tile_row][g]);
                    }

                    const float scale_a = d_scales_A[static_cast<size_t>(row) * k_blocks + blk];
                    acc[tile_row] += scale_a * scale_b * static_cast<float>(dot);

                    if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CB>::is_asymmetric)
                    {
                        acc[tile_row] += scale_a * min_b * static_cast<float>(sum_a);
                    }
                }
            }
        }

#pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
        {
            for (int mask = 16; mask > 0; mask >>= 1)
                acc[tile_row] += __shfl_xor_sync(0xFFFFFFFF, acc[tile_row], mask);
        }

        __shared__ float reduce[ROWS_PER_TILE][NWARPS];
        if (lane_id == 0)
        {
#pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                reduce[tile_row][warp_id] = acc[tile_row];
        }
        __syncthreads();

        if (tid == 0)
        {
#pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            {
                const int row = row_base + tile_row;
                if (row >= active_m)
                    continue;
                float sum = reduce[tile_row][0];
#pragma unroll
                for (int w = 1; w < NWARPS; ++w)
                    sum += reduce[tile_row][w];

                const size_t out_idx = static_cast<size_t>(row) * N + n;
                float out = alpha * sum;
                if (beta != 0.0f && d_C_existing)
                    out += beta * d_C_existing[out_idx];
                if (d_bias)
                    out += d_bias[n];
                d_C[out_idx] = out;
            }
        }
            } // Original-row interval tiles.
}

    // =====================================================================
    // Reduce kernel: sum kb partials per column + apply beta/bias
    //
    // Replaces both cudaMemsetAsync (no need to zero d_C) and the separate
    // epilogue kernel — 3 launches → 2 launches.
    //
    // Layout: d_partials[k * N + n] for k=0..kb-1
    // Adjacent threads read adjacent n values → coalesced for each k.
    // =====================================================================
    template<class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_reduce(
        const float *__restrict__ d_partials,
        float *__restrict__ d_C,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int N, int kb, float beta, Rows work)
    {
        if constexpr (std::is_same_v<Rows,llaminar2::ProjectionRowWork>)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work,0)) return; // Original M1 arithmetic; skip before any operand or partial access.

        const int n = blockIdx.x * blockDim.x + threadIdx.x;
        if (n >= N)
            return;

        float sum = 0.0f;
        for (int k = 0; k < kb; ++k)
            sum += d_partials[k * N + n];

        if (beta != 0.0f && d_C_existing)
            sum += beta * d_C_existing[n];
        if (d_bias)
            sum += d_bias[n];
        d_C[n] = sum;
    }

    /** Return the row owned by one `m16n8k32` accumulator element. */
    __device__ __forceinline__ int verifierMmaFragmentRow(int lane, int element)
    {
        return (element >> 1) * 8 + (lane >> 2);
    }

    /** Return the column owned by one `m16n8k32` accumulator element. */
    __device__ __forceinline__ int verifierMmaFragmentColumn(
        int lane,
        int element)
    {
        return (lane & 3) * 2 + (element & 1);
    }

    /** Load one row-major 16x32 signed-int8 A fragment from shared memory. */
    __device__ __forceinline__ void loadVerifierMmaA(
        uint32_t fragment[4],
        const int *shared_base,
        int lane)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kStrideWords = 8;
        const int *address = shared_base +
                             (lane % 16) * kStrideWords +
                             (lane / 16) * 4;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
            : "=r"(fragment[0]), "=r"(fragment[1]),
              "=r"(fragment[2]), "=r"(fragment[3])
            : "l"(address));
#else
        (void)fragment;
        (void)shared_base;
        (void)lane;
#endif
    }

    /** Load one column-major 32x8 signed-int8 B fragment from shared memory. */
    __device__ __forceinline__ void loadVerifierMmaB(
        uint32_t fragment[2],
        const int *shared_base,
        int lane)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kStrideWords = 8;
        const int *address = shared_base +
                             (lane % 8) * kStrideWords +
                             ((lane / 8) * 4) % 8;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
            : "=r"(fragment[0]), "=r"(fragment[1])
            : "l"(address));
#else
        (void)fragment;
        (void)shared_base;
        (void)lane;
#endif
    }

    /** Execute one exact signed-int8 `m16n8k32` integer MMA. */
    __device__ __forceinline__ void verifierMmaM16N8K32(
        int32_t accumulator[4],
        const uint32_t a_fragment[4],
        const uint32_t b_fragment[2])
    {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3},"
            "{%4, %5, %6, %7},"
            "{%8, %9},"
            "{%0, %1, %2, %3};\n"
            : "+r"(accumulator[0]), "+r"(accumulator[1]),
              "+r"(accumulator[2]), "+r"(accumulator[3])
            : "r"(a_fragment[0]), "r"(a_fragment[1]),
              "r"(a_fragment[2]), "r"(a_fragment[3]),
              "r"(b_fragment[0]), "r"(b_fragment[1]));
#else
        (void)accumulator;
        (void)a_fragment;
        (void)b_fragment;
#endif
    }

    constexpr int kQFNVocabularyColumns = 248320;
    constexpr int kQFNVocabularyReduction = 2560;
    constexpr int kQFNVocabularyTileRows = 16;

#if CUDART_VERSION >= 12030
    /**
     * @brief Select one fixed-width vocabulary tile from its device row owner.
     * @tparam CB Physical normalized INT8 codebook in the owning CUDA shard.
     * @param condition CUDA-owned predicate reset by the retained graph.
     * @param rows Ordered live-prefix authority for this invocation.
     */
    template <uint8_t CB>
    __global__ void publishQFNVocabularyVerifierPredicate(
        cudaGraphConditionalHandle condition, llaminar2::DeviceRowRange rows)
    {
        static_assert(CB == 19);
        if (rows.activeRows() > 0)
            cudaGraphSetConditional(condition, 1u);
    }
#endif

    /**
     * @brief Project and publish one live QFN vocabulary tile.
     *
     * The prepared Q8 weight and activation planes already contain the four
     * signed bytes of each MMA operand register. Each lane loads the same
     * words produced by the general reader's shared-memory matrix loads.
     * The original one-partition FP32 fold is performed before the final store.
     *
     * @tparam CB Physical normalized INT8 codebook in the owning CUDA shard.
     * @tparam LiveRows Immutable row count or its ordered device range.
     * @param activations Aligned Q8 activation codes in original row order.
     * @param payload Aligned prepared weight packets in [K32][column] order.
     * @param weight_scales Original FP16 weight scale per packet.
     * @param activation_scales Original K32 activation scales.
     * @param output Final FP32 logits owned by this graph stage.
     * @param live_rows Exact active rows, resolved from the row owner before the dot loop.
     * @param alpha Original output multiplier.
     * @pre The SM86 capture admits the complete vocabulary rectangle, one
     *      ordered K partition, zero beta, and no bias. A counted tile is
     *      submitted by the parent only when its live prefix is nonempty.
     */
    template <uint8_t CB, class LiveRows>
    __global__ __launch_bounds__(128, 8) void nativeQuantisedGemvQ8TensorCorePublish(
        const int8_t *__restrict__ activations,
        const uint8_t *__restrict__ payload,
        const uint16_t *__restrict__ weight_scales,
        const float *__restrict__ activation_scales,
        float *__restrict__ output, LiveRows live_rows, float alpha)
    {
        static_assert(CB == 19);
#if __CUDA_ARCH__ >= 800
        constexpr int kColumns = kQFNVocabularyColumns;
        constexpr int kReduction = kQFNVocabularyReduction;
        constexpr int kPackets = kReduction / BLOCK_K;
        constexpr int kWords = BLOCK_K / sizeof(uint32_t);
        const int rows = [&]() {
            if constexpr (std::is_same_v<LiveRows, int>)
                return live_rows;
            else
                return live_rows.activeRows();
        }();
        const int warp = threadIdx.x / 32;
        const int lane = threadIdx.x & 31;
        const int lane_row = lane >> 2;
        const int kword = lane & 3;
        const int column_base = blockIdx.x * 32 + warp * 8;
        // Fill unused native MMA lanes from one valid operand row. Each
        // live row retains its original source address and the epilogue
        // publishes only the live prefix. The packet loop needs no row tests.
        const int row0 = min(lane_row, rows - 1);
        const int row1 = min(lane_row + 8, rows - 1);
        const int source_column = column_base + lane_row;
        const int output_column = column_base + kword * 2;
        const auto *activation_words = reinterpret_cast<const uint32_t *>(activations);
        const auto *weight_words = reinterpret_cast<const uint32_t *>(payload);
        const int activation_base0 = row0 * (kReduction / 4) + kword;
        const int activation_base1 = row1 * (kReduction / 4) + kword;
        const int weight_base = source_column * kWords + kword;
        const int activation_scale_base0 = row0 * kPackets;
        const int activation_scale_base1 = row1 * kPackets;
        float acc[4] = {};
        for (int packet = 0; packet < kPackets; ++packet)
        {
            const int activation_offset = packet * kWords;
            const int weight_offset = packet * kColumns * kWords;
            const uint32_t a[] = {
                activation_words[activation_base0 + activation_offset],
                activation_words[activation_base1 + activation_offset],
                activation_words[activation_base0 + activation_offset + 4],
                activation_words[activation_base1 + activation_offset + 4],
            };
            const uint32_t b[] = {
                weight_words[weight_base + weight_offset],
                weight_words[weight_base + weight_offset + 4],
            };
            int32_t dot[4] = {};
            verifierMmaM16N8K32(dot, a, b);

            const int scale_offset = packet * kColumns + output_column;
            const float w0 = llaminar2::cuda_native_quantised::fp16_bits_to_float(weight_scales[scale_offset]);
            const float w1 = llaminar2::cuda_native_quantised::fp16_bits_to_float(weight_scales[scale_offset + 1]);
            using llaminar2::device_native_quantised_contract::singleScaleBlock;
            const float scale0 = activation_scales[activation_scale_base0 + packet];
            const float scale1 = activation_scales[activation_scale_base1 + packet];
            acc[0] = __fadd_rn(acc[0], singleScaleBlock(dot[0], w0, scale0));
            acc[1] = __fadd_rn(acc[1], singleScaleBlock(dot[1], w1, scale0));
            acc[2] = __fadd_rn(acc[2], singleScaleBlock(dot[2], w0, scale1));
            acc[3] = __fadd_rn(acc[3], singleScaleBlock(dot[3], w1, scale1));
        }

#pragma unroll
        for (int element = 0; element < 4; ++element)
        {
            const int row = verifierMmaFragmentRow(lane, element);
            if (row < rows)
            {
                const int column = column_base + verifierMmaFragmentColumn(lane, element);
                // The ordered reducer starts with +0 even for one partition.
                output[static_cast<size_t>(row) * kColumns + column] =
                    __fadd_rn(0.0f, __fmul_rn(alpha, acc[element]));
            }
        }
#elif defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
    }

    /**
     * @brief Batch-invariant grouped verifier kernel using integer tensor cores.
     *
     * One warp owns a 16-row by 8-column output tile and one public-M1 K
     * partition. Every 32-value NativeQuantised block is decoded once per output
     * column, multiplied as exact INT8xINT8->INT32 MMA, and then converted into
     * FP32 by `native_quantised_block_contribution_from_dots_rn`. Four independent
     * warps share one CTA only to avoid Ampere's low blocks-per-SM occupancy
     * ceiling; each warp owns private shared-memory slices and performs no
     * cross-warp arithmetic or synchronization. That is the same
     * explicit scale/min/delta and ascending block accumulation contract used
     * by serial DP4A decode. Runtime M only changes the independent Y-grid tile
     * count; it cannot alter an accepted row's arithmetic.
     */
    template <uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ __launch_bounds__(128, 8) void nativeQuantisedGemvTensorCoreSmallM(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_partials,
        const float *__restrict__ d_scales_A,
        int M,
        int N,
        int K,
        int kb,
        float alpha, Rows rows)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kRows = 16;
        constexpr int kColumns = 8;
        constexpr int kWarpsPerBlock = 4;
        const int warp = threadIdx.x / warpSize;
        const int lane = threadIdx.x % warpSize;
        const int column_base =
            (blockIdx.x * kWarpsPerBlock + warp) * kColumns;
        llaminar2::ProjectionWorkCursor rowWork(rows,int(blockIdx.y),int(gridDim.y),kRows);
        int row_base,active_m;
        while(rowWork.next(row_base,active_m))
        {
        // Whole inactive MMA tiles leave before warp-cooperative work.
        if (column_base >= N)
            return;
        const int split_index = blockIdx.z;
        const int blocks_per_row = K / BLOCK_K;
        const int blocks_per_split =
            (blocks_per_row + kb - 1) / kb;
        const int block_begin = split_index * blocks_per_split;
        const int block_end = min(
            blocks_per_row,
            block_begin + blocks_per_split);

        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CB>;
        constexpr bool kStageMetadata = (CB != 19);
        constexpr bool kNeedsSums =
            Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        __shared__ __align__(16) int8_t
            shared_a[kWarpsPerBlock][kRows * BLOCK_K];
        __shared__ __align__(16) int8_t
            shared_b[kWarpsPerBlock][kColumns * BLOCK_K];
        __shared__ float shared_scale_a[kWarpsPerBlock][kStageMetadata ? kRows : 1];
        __shared__ uint16_t shared_primary[kWarpsPerBlock][kStageMetadata ? kColumns : 1];
        __shared__ uint16_t shared_secondary[kWarpsPerBlock][(kStageMetadata && Traits::requires_secondary_metadata) ? kColumns : 1];
        __shared__ uint32_t shared_emin[kWarpsPerBlock][Traits::is_dual_scale_asym ? kColumns : 1];
        __shared__ uint16_t shared_iq1m_qh[kWarpsPerBlock][Traits::is_iq1_m ? kColumns : 1];
        __shared__ int shared_sub_sums[kWarpsPerBlock][kNeedsSums ? (kRows * 4) : 1];
        int8_t *warp_a = shared_a[warp];
        int8_t *warp_b = shared_b[warp];

        float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int block = block_begin; block < block_end; ++block)
        {
            /* Exactly one 16-byte A vector load per lane fills 16x32 bytes. */
            const int local_row = lane >> 1;
            const int half = lane & 1;
            const int global_row = row_base + local_row;
            int4 activation = make_int4(0, 0, 0, 0);
            if (global_row < active_m)
            {
                activation = *reinterpret_cast<const int4 *>(
                    d_A_int8 + static_cast<size_t>(global_row) * K +
                    block * BLOCK_K + half * sizeof(int4));
            }
            *reinterpret_cast<int4 *>(
                warp_a + local_row * BLOCK_K + half * sizeof(int4)) =
                activation;
            if constexpr (kNeedsSums)
            {
                const int s0 = __dp4a(activation.y, 0x01010101, __dp4a(activation.x, 0x01010101, 0));
                const int s1 = __dp4a(activation.w, 0x01010101, __dp4a(activation.z, 0x01010101, 0));
                shared_sub_sums[warp][local_row * 4 + half * 2] = s0;
                shared_sub_sums[warp][local_row * 4 + half * 2 + 1] = s1;
            }
            if constexpr (kStageMetadata)
            {
                if (half == 0)
                {
                    shared_scale_a[warp][local_row] = (global_row < active_m)
                        ? d_scales_A[static_cast<size_t>(global_row) * blocks_per_row + block]
                        : 0.0f;
                }
            }

            /* Cooperatively decode/load the 8 output columns (16-lane int4 for Q8_0, 32-lane decode for others). */
            llaminar2::cuda_native_quantised::decodeMmaBFragment32Lane<CB>(
                d_payload, warp_b, block, N, column_base, lane);

            /* Stage weight metadata once per warp for non-Q8_0 codebooks (Q8_0 reads L1-resident scales directly). */
            if constexpr (kStageMetadata)
            {
                if (lane < kColumns)
                {
                    const int col = column_base + lane;
                    uint16_t prim = 0u, sec = 0u, qh = 0u;
                    uint32_t emin = 0u;
                    if (col < N)
                    {
                        const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(
                            d_meta, ::llaminar2::native_quantised_scale::blockMajorAddress(d_meta, block, col, N));
                        prim = words.primary;
                        sec = words.secondary;
                        emin = words.emin;
                        if constexpr (Traits::is_iq1_m)
                        {
                            const uint8_t *pay = d_payload +
                                (static_cast<size_t>(block) * N + col) * Traits::payload_bytes;
                            qh = static_cast<uint16_t>(pay[4]) | (static_cast<uint16_t>(pay[5]) << 8);
                        }
                    }
                    shared_primary[warp][lane] = prim;
                    if constexpr (Traits::requires_secondary_metadata)
                        shared_secondary[warp][lane] = sec;
                    if constexpr (Traits::is_dual_scale_asym)
                        shared_emin[warp][lane] = emin;
                    if constexpr (Traits::is_iq1_m)
                        shared_iq1m_qh[warp][lane] = qh;
                }
            }
            __syncwarp();

            uint32_t a_fragment[4];
            uint32_t b_fragment[2];
            loadVerifierMmaA(
                a_fragment,
                reinterpret_cast<const int *>(warp_a),
                lane);
            loadVerifierMmaB(
                b_fragment,
                reinterpret_cast<const int *>(warp_b),
                lane);

            int32_t dot_lo[4] = {0, 0, 0, 0};
            int32_t dot_hi[4] = {0, 0, 0, 0};
            if constexpr (Traits::is_dual_scale)
            {
                const uint32_t b_lo[2] = {b_fragment[0], 0u};
                const uint32_t b_hi[2] = {0u, b_fragment[1]};
                verifierMmaM16N8K32(dot_lo, a_fragment, b_lo);
                verifierMmaM16N8K32(dot_hi, a_fragment, b_hi);
            }
            else
            {
                verifierMmaM16N8K32(dot_lo, a_fragment, b_fragment);
            }

#pragma unroll
            for (int element = 0; element < 4; ++element)
            {
                const int local_row_f = verifierMmaFragmentRow(lane, element);
                const int local_col_f = verifierMmaFragmentColumn(lane, element);
                const int row = row_base + local_row_f;
                const int column = column_base + local_col_f;
                if (row >= active_m || column >= N)
                    continue;

                if constexpr (!kStageMetadata)
                {
                    const float scale_a = d_scales_A[static_cast<size_t>(row) * blocks_per_row + block];
                    const uint16_t prim = d_meta.primary[static_cast<size_t>(block) * N + column];
                    const float ws = llaminar2::cuda_native_quantised::fp16_bits_to_float(prim);
                    const float contribution =
                        llaminar2::device_native_quantised_contract::singleScaleBlock(
                            dot_lo[element], ws, scale_a);
                    accumulator[element] = __fadd_rn(accumulator[element], contribution);
                }
                else
                {
                    int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0, sum_lo = 0, sum_hi = 0, sum_a = 0;
                    if constexpr (kNeedsSums)
                    {
                        sg0 = shared_sub_sums[warp][local_row_f * 4 + 0];
                        sg1 = shared_sub_sums[warp][local_row_f * 4 + 1];
                        sg2 = shared_sub_sums[warp][local_row_f * 4 + 2];
                        sg3 = shared_sub_sums[warp][local_row_f * 4 + 3];
                        sum_lo = sg0 + sg1;
                        sum_hi = sg2 + sg3;
                        sum_a = sum_lo + sum_hi;
                    }
                    const uint16_t sec_bits = Traits::requires_secondary_metadata ? shared_secondary[warp][local_col_f] : uint16_t{0};
                    const uint32_t emin_bits = Traits::is_dual_scale_asym ? shared_emin[warp][local_col_f] : 0u;
                    const uint16_t iq1m_qh = Traits::is_iq1_m ? shared_iq1m_qh[warp][local_col_f] : uint16_t{0};
                    const float contribution =
                        llaminar2::cuda_native_quantised::
                            native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                                dot_lo[element],
                                dot_hi[element],
                                shared_scale_a[warp][local_row_f],
                                shared_primary[warp][local_col_f],
                                sec_bits,
                                emin_bits,
                                sum_a,
                                sum_lo,
                                sum_hi,
                                iq1m_qh,
                                sg0,
                                sg1,
                                sg2,
                                sg3);
                    accumulator[element] = __fadd_rn(
                        accumulator[element],
                        contribution);
                }
            }
            __syncwarp();
        }

#pragma unroll
        for (int element = 0; element < 4; ++element)
        {
            const int row = row_base +
                verifierMmaFragmentRow(lane, element);
            const int column = column_base +
                verifierMmaFragmentColumn(lane, element);
            if (row < active_m && column < N)
            {
                d_partials[
                    (static_cast<size_t>(split_index) * M + row) * N +
                    column] = __fmul_rn(alpha, accumulator[element]);
            }
        }
        } // Original-row interval tiles.
#else
        (void)d_A_int8;
        (void)d_payload;
        (void)d_meta;
        (void)d_partials;
        (void)d_scales_A;
        (void)M;
        (void)N;
        (void)K;
        (void)kb;
        (void)alpha;
#endif
    }

    /**
     * @brief Single-launch direct-publish tensor-core verifier kernel for large M.
     *
     * When M is large enough (e.g., M=256..1024 shifted prefill) that the (N, M)
     * tile grid alone saturates every SM with >= 4 waves, each warp executes all
     * `kb` serial-M1 K-partitions in exact ascending order in registers and writes
     * directly to `d_C`. This is bitwise identical (0-ULP) to splitting across
     * `grid.z = kb` into `d_partials` + `nativeQuantisedGemv_reduce_small_m`, while
     * eliminating partial-buffer HBM traffic, multi-tile row loops, and reducer launches.
     */
    template <uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    __global__ __launch_bounds__(128, 4) void nativeQuantisedGemvTensorCoreDirectPublish(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int M,
        int N,
        int K,
        int kb,
        float alpha,
        float beta,
        Rows rows)
    {
#if __CUDA_ARCH__ >= 800
        if constexpr (CB == 8 || CB == 19 || CB == 7)
        {
            llaminar2::cuda_native_quantised_dp_fast::runDirectPublishFast<CB>(
                d_A_int8, d_payload, d_meta, d_C, d_scales_A, d_C_existing, d_bias,
                N, K, kb, alpha, beta, rows);
            return;
        }
        else
        {
        constexpr int kRows = 16;
        constexpr int kColumns = 8;
        constexpr int kWarpsPerBlock = 4;
        const int warp = threadIdx.x / warpSize;
        const int lane = threadIdx.x % warpSize;
        const int column_base = (blockIdx.x * kWarpsPerBlock + warp) * kColumns;
        llaminar2::ProjectionWorkCursor rowWork(rows, int(blockIdx.y), int(gridDim.y), kRows);
        int row_base, active_m;
        while (rowWork.next(row_base, active_m))
        {
            if (column_base >= N)
                return;
            const int blocks_per_row = K / BLOCK_K;
            const int blocks_per_split = (blocks_per_row + kb - 1) / kb;

            using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CB>;
            constexpr bool kStageMetadata = (CB != 19);
            constexpr bool kNeedsSums =
                Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
            __shared__ __align__(16) int8_t shared_a[kWarpsPerBlock][kRows * BLOCK_K];
            __shared__ __align__(16) int8_t shared_b[kWarpsPerBlock][kColumns * BLOCK_K];
            __shared__ float shared_scale_a[kWarpsPerBlock][kStageMetadata ? kRows : 1];
            __shared__ uint16_t shared_primary[kWarpsPerBlock][kStageMetadata ? kColumns : 1];
            __shared__ uint16_t shared_secondary[kWarpsPerBlock][(kStageMetadata && Traits::requires_secondary_metadata) ? kColumns : 1];
            __shared__ uint32_t shared_emin[kWarpsPerBlock][Traits::is_dual_scale_asym ? kColumns : 1];
            __shared__ uint16_t shared_iq1m_qh[kWarpsPerBlock][Traits::is_iq1_m ? kColumns : 1];
            __shared__ int shared_sub_sums[kWarpsPerBlock][kNeedsSums ? (kRows * 4) : 1];
            int8_t *warp_a = shared_a[warp];
            int8_t *warp_b = shared_b[warp];

            float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int split_index = 0; split_index < kb; ++split_index)
            {
                const int block_begin = split_index * blocks_per_split;
                const int block_end = min(blocks_per_row, block_begin + blocks_per_split);
                float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int block = block_begin; block < block_end; ++block)
                {
                    const int local_row = lane >> 1;
                    const int half = lane & 1;
                    const int global_row = row_base + local_row;
                    int4 activation = make_int4(0, 0, 0, 0);
                    if (global_row < active_m)
                    {
                        activation = *reinterpret_cast<const int4 *>(
                            d_A_int8 + static_cast<size_t>(global_row) * K +
                            block * BLOCK_K + half * sizeof(int4));
                    }
                    *reinterpret_cast<int4 *>(
                        warp_a + local_row * BLOCK_K + half * sizeof(int4)) = activation;
                    if constexpr (kNeedsSums)
                    {
                        const int s0 = __dp4a(activation.y, 0x01010101, __dp4a(activation.x, 0x01010101, 0));
                        const int s1 = __dp4a(activation.w, 0x01010101, __dp4a(activation.z, 0x01010101, 0));
                        shared_sub_sums[warp][local_row * 4 + half * 2] = s0;
                        shared_sub_sums[warp][local_row * 4 + half * 2 + 1] = s1;
                    }
                    if constexpr (kStageMetadata)
                    {
                        if (half == 0)
                        {
                            shared_scale_a[warp][local_row] = (global_row < active_m)
                                ? d_scales_A[static_cast<size_t>(global_row) * blocks_per_row + block]
                                : 0.0f;
                        }
                    }

                    llaminar2::cuda_native_quantised::decodeMmaBFragment32Lane<CB>(
                        d_payload, warp_b, block, N, column_base, lane);

                    if constexpr (kStageMetadata)
                    {
                        if (lane < kColumns)
                        {
                            const int col = column_base + lane;
                            uint16_t prim = 0u, sec = 0u, qh = 0u;
                            uint32_t emin = 0u;
                            if (col < N)
                            {
                                const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(
                                    d_meta, ::llaminar2::native_quantised_scale::blockMajorAddress(d_meta, block, col, N));
                                prim = words.primary;
                                sec = words.secondary;
                                emin = words.emin;
                                if constexpr (Traits::is_iq1_m)
                                {
                                    const uint8_t *pay = d_payload +
                                        (static_cast<size_t>(block) * N + col) * Traits::payload_bytes;
                                    qh = static_cast<uint16_t>(pay[4]) | (static_cast<uint16_t>(pay[5]) << 8);
                                }
                            }
                            shared_primary[warp][lane] = prim;
                            if constexpr (Traits::requires_secondary_metadata)
                                shared_secondary[warp][lane] = sec;
                            if constexpr (Traits::is_dual_scale_asym)
                                shared_emin[warp][lane] = emin;
                            if constexpr (Traits::is_iq1_m)
                                shared_iq1m_qh[warp][lane] = qh;
                        }
                    }
                    __syncwarp();

                    uint32_t a_fragment[4];
                    uint32_t b_fragment[2];
                    loadVerifierMmaA(
                        a_fragment,
                        reinterpret_cast<const int *>(warp_a),
                        lane);
                    loadVerifierMmaB(
                        b_fragment,
                        reinterpret_cast<const int *>(warp_b),
                        lane);

                    int dot_lo[4] = {0, 0, 0, 0};
                    int dot_hi[4] = {0, 0, 0, 0};
                    if constexpr (Traits::is_dual_scale)
                    {
                        const uint32_t b_lo[2] = {b_fragment[0], 0u};
                        const uint32_t b_hi[2] = {0u, b_fragment[1]};
                        verifierMmaM16N8K32(dot_lo, a_fragment, b_lo);
                        verifierMmaM16N8K32(dot_hi, a_fragment, b_hi);
                    }
                    else
                    {
                        verifierMmaM16N8K32(dot_lo, a_fragment, b_fragment);
                    }

#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        const int local_row_f = verifierMmaFragmentRow(lane, element);
                        const int local_col_f = verifierMmaFragmentColumn(lane, element);
                        const int row = row_base + local_row_f;
                        const int column = column_base + local_col_f;
                        if (row >= active_m || column >= N)
                            continue;

                        if constexpr (!kStageMetadata)
                        {
                            const float scale_a = d_scales_A[static_cast<size_t>(row) * blocks_per_row + block];
                            const uint16_t prim = d_meta.primary[static_cast<size_t>(block) * N + column];
                            const float ws = llaminar2::cuda_native_quantised::fp16_bits_to_float(prim);
                            const float contribution =
                                llaminar2::device_native_quantised_contract::singleScaleBlock(
                                    dot_lo[element], ws, scale_a);
                            accumulator[element] = __fadd_rn(accumulator[element], contribution);
                        }
                        else
                        {
                            int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0, sum_lo = 0, sum_hi = 0, sum_a = 0;
                            if constexpr (kNeedsSums)
                            {
                                sg0 = shared_sub_sums[warp][local_row_f * 4 + 0];
                                sg1 = shared_sub_sums[warp][local_row_f * 4 + 1];
                                sg2 = shared_sub_sums[warp][local_row_f * 4 + 2];
                                sg3 = shared_sub_sums[warp][local_row_f * 4 + 3];
                                sum_lo = sg0 + sg1;
                                sum_hi = sg2 + sg3;
                                sum_a = sum_lo + sum_hi;
                            }
                            const uint16_t sec_bits = Traits::requires_secondary_metadata ? shared_secondary[warp][local_col_f] : uint16_t{0};
                            const uint32_t emin_bits = Traits::is_dual_scale_asym ? shared_emin[warp][local_col_f] : 0u;
                            const uint16_t iq1m_qh = Traits::is_iq1_m ? shared_iq1m_qh[warp][local_col_f] : uint16_t{0};
                            const float contribution =
                                llaminar2::cuda_native_quantised::
                                    native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                                        dot_lo[element],
                                        dot_hi[element],
                                        shared_scale_a[warp][local_row_f],
                                        shared_primary[warp][local_col_f],
                                        sec_bits,
                                        emin_bits,
                                        sum_a,
                                        sum_lo,
                                        sum_hi,
                                        iq1m_qh,
                                        sg0,
                                        sg1,
                                        sg2,
                                        sg3);
                            accumulator[element] = __fadd_rn(accumulator[element], contribution);
                        }
                    }
                    __syncwarp();
                }

#pragma unroll
                for (int element = 0; element < 4; ++element)
                {
                    total_acc[element] = __fadd_rn(total_acc[element], __fmul_rn(alpha, accumulator[element]));
                }
            }

#pragma unroll
            for (int element = 0; element < 4; ++element)
            {
                const int row = row_base + verifierMmaFragmentRow(lane, element);
                const int column = column_base + verifierMmaFragmentColumn(lane, element);
                if (row < active_m && column < N)
                {
                    float sum = total_acc[element];
                    const size_t out_idx = static_cast<size_t>(row) * N + column;
                    if (beta != 0.0f && d_C_existing)
                        sum = __fadd_rn(sum, __fmul_rn(beta, d_C_existing[out_idx]));
                    if (d_bias)
                        sum = __fadd_rn(sum, d_bias[column]);
                    d_C[out_idx] = sum;
                }
            }
        }
        }
#else
        (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
        (void)d_C_existing; (void)d_bias; (void)M; (void)N; (void)K; (void)kb;
        (void)alpha; (void)beta; (void)rows;
#endif
    }

    /**
     * @brief 0-ULP High-Throughput BM=64, BN=128 double-buffered cp.async DirectPublish for Q8_0 (CB=19) at M >= 64.
     *
     * Preserves the exact ascending `split_index = 0..kb-1` K-partition reduction order and
     * `__fadd_rn` / `__fmul_rn` / `singleScaleBlock` contract of `nativeQuantisedGemvTensorCoreDirectPublish<19>`
     * while achieving 16x higher B reuse and full `cp.async` latency hiding (MTP fc: 3.65 ms -> ~0.18 ms!).
     */
    template <class Rows = llaminar2::DeviceRowRange>
    __global__ __launch_bounds__(256, 2) void nativeQuantisedGemvTensorCoreDirectPublishLargeM19(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int M,
        int N,
        int K,
        int kb,
        float alpha,
        float beta,
        Rows rows)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kBM = 64;
        constexpr int kBN = 128;
        constexpr int kStride = 12; // 48 B/row (bank-free ldmatrix)
        __shared__ __align__(16) int32_t s_a[2][kBM][kStride]; // 6,144 B
        __shared__ __align__(16) int8_t  s_b[2][kBN * 32];     // 8,192 B
        __shared__ __align__(16) float   s_sa[2][kBM];         //   512 B
        __shared__ __align__(16) uint16_t s_sb[2][kBN];        //   512 B (Total = 15,360 B <= 16 KB!)

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm = warp >> 1; // 0..3 -> 16 rows/warp
        const int wn = warp & 1;  // 0..1 -> 64 cols/warp
        const int col_base = static_cast<int>(blockIdx.x) * kBN;
        if (col_base >= N)
            return;

        const int blocks_per_row = K / BLOCK_K;
        const int blocks_per_split = (blocks_per_row + kb - 1) / kb;
        const int r0_local = wm * 16 + (lane >> 2);
        const int r1_local = r0_local + 8;
        const int lc = lane >> 2;
        const int grp = lane & 3;
        const int c_off0 = grp * 2;
        const int c_off1 = c_off0 + 1;
        const bool b_aligned16 = ((N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(d_payload) & 15u) == 0u);
        const bool s_aligned16 = ((N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(d_meta.primary) & 15u) == 0u);

        auto cp16 = [](void *dst, const void *src, int bytes) __attribute__((always_inline)) {
            const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(bytes));
        };
        auto cp4 = [](void *dst, const void *src, int bytes) __attribute__((always_inline)) {
            const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "r"(bytes));
        };

        llaminar2::ProjectionWorkCursor rowWork(rows, int(blockIdx.y), int(gridDim.y), kBM);
        int row_base, active_m;
        while (rowWork.next(row_base, active_m))
        {
            auto issue_blk = [&](int stg, int blk) __attribute__((always_inline)) {
                // B: 256 chunks of 16B = 4,096 B -> 1 chunk/thread
                {
                    const int bo = tid * 16;
                    const int valid_bytes = min(kBN, N - col_base) * 32;
                    const size_t base_off = (static_cast<size_t>(blk) * N + col_base) * 32u;
                    if (b_aligned16)
                    {
                        const bool vc = bo < valid_bytes;
                        cp16(&s_b[stg][bo], vc ? (d_payload + base_off + bo) : d_payload, vc ? 16 : 0);
                    }
                    else
                    {
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int b0 = bo + wi * 4;
                            *reinterpret_cast<uint32_t *>(&s_b[stg][b0]) =
                                (b0 < valid_bytes) ? __ldg(reinterpret_cast<const uint32_t *>(d_payload + base_off + b0)) : 0u;
                        }
                    }
                }
                // A: 64 rows x 2 halves = 128 chunks (threads 0..127)
                if (tid < 128)
                {
                    const int r = tid >> 1, h = tid & 1;
                    const int gr = row_base + r;
                    const bool vr = gr < active_m;
                    cp16(&s_a[stg][r][h * 4], vr ? (d_A_int8 + (static_cast<size_t>(gr) * blocks_per_row + blk) * 32u + h * 16) : d_A_int8, vr ? 16 : 0);
                    if (h == 0)
                        cp4(&s_sa[stg][r], vr ? (d_scales_A + static_cast<size_t>(gr) * blocks_per_row + blk) : d_scales_A, vr ? 4 : 0);
                }
                // B scales: 16 chunks of 16B = 128 fp16 scales (threads 128..143)
                if (tid >= 128 && tid < 144)
                {
                    const int q = tid - 128;
                    const int gc = col_base + q * 8;
                    if (s_aligned16 && gc + 7 < N)
                    {
                        cp16(&s_sb[stg][q * 8], d_meta.primary + static_cast<size_t>(blk) * N + gc, 16);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            s_sb[stg][q * 8 + j] = (gc + j < N) ? __ldg(d_meta.primary + static_cast<size_t>(blk) * N + gc + j) : uint16_t{0};
                    }
                }
                asm volatile("cp.async.commit_group;\n" ::);
            };

            float total_acc[8][4] = {};
            for (int split_index = 0; split_index < kb; ++split_index)
            {
                const int block_begin = split_index * blocks_per_split;
                const int block_end = min(blocks_per_row, block_begin + blocks_per_split);
                if (block_begin >= block_end)
                    continue;

                float acc[8][4] = {};
                issue_blk(0, block_begin);
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();

#pragma unroll 1
                for (int blk = block_begin; blk < block_end; ++blk)
                {
                    const int cur = (blk - block_begin) & 1;
                    const int nxt = cur ^ 1;
                    const bool has_nxt = (blk + 1 < block_end);
                    if (has_nxt)
                        issue_blk(nxt, blk + 1);

                    uint32_t af[4];
                    {
                        const int row_in_tile = lane & 15;
                        const int half_k = lane >> 4;
                        const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][wm * 16 + row_in_tile][half_k * 4]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                    }
                    const float sa0 = s_sa[cur][r0_local];
                    const float sa1 = s_sa[cur][r1_local];

#pragma unroll
                    for (int nf = 0; nf < 8; ++nf)
                    {
                        const int col_off = wn * 64 + nf * 8;
                        const auto *p32 = reinterpret_cast<const uint32_t *>(&s_b[cur][(col_off + lc) * 32]);
                        const uint32_t bf0 = p32[grp], bf1 = p32[grp + 4];
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0), "r"(bf1));
                        const float ws0 = llaminar2::cuda_native_quantised::fp16_bits_to_float(s_sb[cur][col_off + c_off0]);
                        const float ws1 = llaminar2::cuda_native_quantised::fp16_bits_to_float(s_sb[cur][col_off + c_off1]);
                        acc[nf][0] = __fadd_rn(acc[nf][0], llaminar2::device_native_quantised_contract::singleScaleBlock(d0, ws0, sa0));
                        acc[nf][1] = __fadd_rn(acc[nf][1], llaminar2::device_native_quantised_contract::singleScaleBlock(d1, ws1, sa0));
                        acc[nf][2] = __fadd_rn(acc[nf][2], llaminar2::device_native_quantised_contract::singleScaleBlock(d2, ws0, sa1));
                        acc[nf][3] = __fadd_rn(acc[nf][3], llaminar2::device_native_quantised_contract::singleScaleBlock(d3, ws1, sa1));
                    }
                    if (has_nxt)
                    {
                        asm volatile("cp.async.wait_group 0;\n" ::);
                        __syncthreads();
                    }
                }
#pragma unroll
                for (int nf = 0; nf < 8; ++nf)
                {
                    total_acc[nf][0] = __fadd_rn(total_acc[nf][0], __fmul_rn(alpha, acc[nf][0]));
                    total_acc[nf][1] = __fadd_rn(total_acc[nf][1], __fmul_rn(alpha, acc[nf][1]));
                    total_acc[nf][2] = __fadd_rn(total_acc[nf][2], __fmul_rn(alpha, acc[nf][2]));
                    total_acc[nf][3] = __fadd_rn(total_acc[nf][3], __fmul_rn(alpha, acc[nf][3]));
                }
                __syncthreads();
            }

            const int gr0 = row_base + r0_local;
            const int gr1 = row_base + r1_local;
#pragma unroll
            for (int nf = 0; nf < 8; ++nf)
            {
                const int gc0 = col_base + wn * 64 + nf * 8 + c_off0;
                const int gc1 = col_base + wn * 64 + nf * 8 + c_off1;
                auto publish = [&](int gr, int gc, float val) __attribute__((always_inline)) {
                    if (gr < active_m && gc < N)
                    {
                        const size_t out_idx = static_cast<size_t>(gr) * N + gc;
                        float s = val;
                        if (beta != 0.0f && d_C_existing)
                            s = __fadd_rn(s, __fmul_rn(beta, d_C_existing[out_idx]));
                        if (d_bias)
                            s = __fadd_rn(s, d_bias[gc]);
                        d_C[out_idx] = s;
                    }
                };
                publish(gr0, gc0, total_acc[nf][0]);
                publish(gr0, gc1, total_acc[nf][1]);
                publish(gr1, gc0, total_acc[nf][2]);
                publish(gr1, gc1, total_acc[nf][3]);
            }
            __syncthreads();
        }
#else
        (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
        (void)d_C_existing; (void)d_bias; (void)M; (void)N; (void)K; (void)kb;
        (void)alpha; (void)beta; (void)rows;
#endif
    }

    using llaminar2::cuda::GroupedDp4aLaunchGeometry;

    /**
     * @brief Runtime-row K-parallel verifier kernel with bounded register use.
     *
     * Each CTA owns one K partition, one output-column tile, and a fixed-size
     * row tile. The fixed row tile lets the CTA decode a weight block once and
     * reuse it across verifier rows without making register pressure grow with
     * the requested speculative depth. Increasing runtime @p M therefore adds
     * independent Z-grid tiles instead of compiling another kernel or changing
     * the arithmetic performed for an existing row.
     */
    template <
        int ROWS_PER_TILE,
        int TILE_N,
        int CPT,
        uint8_t CB,
        bool PUBLISH_SINGLE_PARTITION = false, class Rows = llaminar2::DeviceRowRange>
    // The geometry bounds live row accumulators directly. Do not tighten ptxas's
    // maximum-CTA hint to the actual launch width: for these memory-bound tiles
    // that lets it inflate registers even at shallow depths, reducing occupancy.
    // The compile-time spill guard still rejects every memory-spilling variant.
    __global__ void nativeQuantisedGemv_kpar_small_m(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        int M, int N, int K, int kb,
        float alpha,
        float beta,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias, Rows rows)
    {
        static_assert(ROWS_PER_TILE > 0, "Verifier row tiles must contain at least one row");
        static_assert(
            !PUBLISH_SINGLE_PARTITION || ROWS_PER_TILE >= 2,
            "Direct grouped publication requires a grouped row tile");
        using Geometry = GroupedDp4aLaunchGeometry<ROWS_PER_TILE, TILE_N, CPT>;
        constexpr int ROWS_PER_LANE = Geometry::rows_per_lane;
        const int n_base = Geometry::columnBase(blockIdx.x, threadIdx.x);
        const int split_idx = blockIdx.y;
        // Register bounds can split one logical row policy across Z CTAs.
        // The cursor must step by the same physical width used by the launcher.
        llaminar2::ProjectionWorkCursor rowWork(
            rows, int(blockIdx.z), int(gridDim.z), Geometry::rows_per_block);
        int tile_first,active_m;
        while(rowWork.next(tile_first,active_m))
        {
        const int row_base=tile_first+Geometry::rowBase(0,threadIdx.x);
        if(row_base>=active_m)continue;
        // Admission is logical; partial indexing below must keep physical M.
        if (n_base >= N)
            return;

        const int blocks_per_row = K / BLOCK_K;
        const int blocks_per_split = (blocks_per_row + kb - 1) / kb;
        const int blk_begin = split_idx * blocks_per_split;
        const int blk_end = min(blocks_per_row, blk_begin + blocks_per_split);

        float acc[ROWS_PER_LANE][CPT];
#pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_LANE; ++tile_row)
        {
#pragma unroll
            for (int c = 0; c < CPT; ++c)
                acc[tile_row][c] = 0.0f;
        }

        /*
         * Keep trailing empty K partitions in the publication tree by writing
         * zero for every owned verifier row/column. This is required because
         * the partials arena survives graph replay and may contain an older
         * launch's bytes when the current exact KB has empty tail partitions.
         */

        for (int blk = blk_begin; blk < blk_end; ++blk)
        {
            /*
             * Decode each owned output column once, then stream verifier rows
             * through those decoded weights. The previous implementation kept
             * eight packed activation words for every row live at once. That
             * consumed 130 registers/thread at eight-row reuse and 231 at
             * sixteen-row reuse on SM86, collapsing occupancy even though no
             * values spilled. This transposition keeps only one row's eight
             * activation words live while retaining weight reuse across every
             * row and activation reuse across every CPT column.
             */
            int32_t packed_groups[CPT][8];
            const uint8_t *payloads[CPT];
#pragma unroll
            for (int c = 0; c < CPT; ++c)
            {
                const int n = n_base + c;
                if (n >= N)
                    break;
                const size_t linear = static_cast<size_t>(blk) * N + n;
                const uint8_t *payload =
                    d_payload + linear *
                                    llaminar2::cuda_native_quantised::
                                        payload_bytes_for_codebook<CB>();
                payloads[c] = payload;
                llaminar2::cuda_native_quantised::decode_groups_vec<CB>(
                    payload,
                    packed_groups[c]);
            }

#pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_LANE; ++tile_row)
            {
                const int row = row_base + tile_row;
                if (row >= active_m)
                    continue;

                int32_t a_vals[8];
                const int4 *a_ptr128 = reinterpret_cast<const int4 *>(
                    d_A_int8 + static_cast<size_t>(row) * K + blk * BLOCK_K);
                const int4 a_lo = a_ptr128[0];
                const int4 a_hi = a_ptr128[1];
                a_vals[0] = a_lo.x;
                a_vals[1] = a_lo.y;
                a_vals[2] = a_lo.z;
                a_vals[3] = a_lo.w;
                a_vals[4] = a_hi.x;
                a_vals[5] = a_hi.y;
                a_vals[6] = a_hi.z;
                a_vals[7] = a_hi.w;

                const float scale_a =
                    d_scales_A[static_cast<size_t>(row) *
                                   blocks_per_row +
                               blk];

#pragma unroll
                for (int c = 0; c < CPT; ++c)
                {
                    const int n = n_base + c;
                    if (n >= N)
                        break;
                    const float contribution = native_quantised_block_contribution_rn<CB>(
                        a_vals,
                        packed_groups[c],
                        payloads[c],
                        d_meta,
                        ::llaminar2::native_quantised_scale::blockMajorAddress(d_meta, blk, n, N),
                        scale_a);
                    acc[tile_row][c] = __fadd_rn(acc[tile_row][c], contribution);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n < N)
            {
#pragma unroll
                for (int tile_row = 0; tile_row < ROWS_PER_LANE; ++tile_row)
                {
                    const int row = row_base + tile_row;
                    if (row >= active_m)
                        continue;
                    if constexpr (PUBLISH_SINGLE_PARTITION)
                    {
                        /*
                         * WIDE/DIRECT serial decode owns one K partition. The
                         * old grouped path first stored this rounded product in
                         * the persistent partials arena and then launched a
                         * second kernel to load it and apply beta/bias. Spell
                         * out those same rounding points here so direct
                         * publication removes a launch and a global-memory
                         * round trip without changing any output byte.
                         */
                        const size_t out_idx =
                            static_cast<size_t>(row) * N + n;
                        float out = __fmul_rn(alpha, acc[tile_row][c]);
                        if (beta != 0.0f && d_C_existing)
                        {
                            out = __fadd_rn(
                                out,
                                __fmul_rn(beta, d_C_existing[out_idx]));
                        }
                        if (d_bias)
                            out = __fadd_rn(out, d_bias[n]);
                        d_C[out_idx] = out;
                    }
                    else
                    {
                        d_C[(static_cast<size_t>(split_idx) * M + row) * N + n] =
                            alpha * acc[tile_row][c];
                    }
                }
            }
        }
            } // Original-row interval tiles.
}

    /**
     * @brief Publish one runtime verifier row from ordered K-partition partials.
     *
     * Grid Y owns the row, so reduction order and register state are independent
     * of the total verifier depth. This is the same ascending-partition loop as
     * serial M=1 publication, applied to the row's disjoint partial slice.
     */
    template<class Rows = llaminar2::DeviceRowRange>
    __global__ void nativeQuantisedGemv_reduce_small_m(
        const float *__restrict__ d_partials,
        float *__restrict__ d_C,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int M, int N, int kb, float beta, Rows rows)
    {
        llaminar2::ProjectionWorkCursor rowWork(rows,int(blockIdx.y),int(gridDim.y),1);
        int row,active_m;
        while(rowWork.next(row,active_m))
        {
        const int n = blockIdx.x * blockDim.x + threadIdx.x;
        // Do not consume scratch left by a previous, wider transaction.
        if (n >= N)
            return;

        float sum = 0.0f;
        for (int k = 0; k < kb; ++k)
        {
            sum += d_partials[(static_cast<size_t>(k) * M + row) * N + n];
        }

        const size_t out_idx = static_cast<size_t>(row) * N + n;
        if (beta != 0.0f && d_C_existing)
            sum += beta * d_C_existing[out_idx];
        if (d_bias)
            sum += d_bias[n];
        d_C[out_idx] = sum;
            } // Original-row partials only.
}

    // =====================================================================
    // KPAR tile profiles — different TILE_N × CPT × K-split combinations
    // =====================================================================
    template <int TILE_N, int CPT, uint8_t CB>
    bool sweepLaunchKpar(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int target_waves, int min_kgroups_per_cta, int max_kb,
        int exact_kb,
        int force_two_phase,
        CUDAGemvContext_ *gemv_ctx,
        int device_id, cudaStream_t stream);

    template <
        int TILE_N,
        int CPT,
        uint8_t CB,
        int ROWS_PER_TILE = 2,
        bool MATCH_WIDE_SERIAL = false, class Rows = llaminar2::DeviceRowRange>
    bool launchKparSmallMImpl(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int target_waves, int min_kgroups_per_cta, int max_kb,
        int exact_kb,
        int force_two_phase,
        int device_id, cudaStream_t stream,
        CUDAGemvContext_ *gemv_ctx, Rows rows)
    {
        static_assert(
            ROWS_PER_TILE == 2 || ROWS_PER_TILE == 4 ||
                ROWS_PER_TILE == 8 || ROWS_PER_TILE == 16 ||
                ROWS_PER_TILE == 32 || ROWS_PER_TILE == 64,
            "Grouped NativeQuantised row reuse must be a trained instantiation");
        using Geometry = GroupedDp4aLaunchGeometry<ROWS_PER_TILE, TILE_N, CPT>;
        constexpr int THREADS = Geometry::threads_per_block;

        const int serial_grid_n = (N + TILE_N - 1) / TILE_N;
        const int launch_grid_n =
            (N + Geometry::columns_per_block - 1) /
            Geometry::columns_per_block;
        const int k_groups = K / BLOCK_K;
        const int num_sms = querySmCount(gemv_ctx);
        const int kb_capped = MATCH_WIDE_SERIAL
                                  ? 1
                                  : resolveKparKBlocks(
                                        serial_grid_n, k_groups, num_sms,
                                        target_waves, min_kgroups_per_cta,
                                        max_kb, exact_kb);
        if (kb_capped <= 0)
            return false;
        g_last_effective_kb = kb_capped;

        /*
         * The generated serial-M1 policy owns the arithmetic contract that the
         * grouped verifier must reproduce. KPAR candidates publish an ordered
         * sum of several K partitions and therefore require the explicit
         * two-phase reducer encoded by `force_two_phase == 1`.
         *
         * WIDE and DIRECT candidates are different: serial M=1 owns exactly one
         * K partition (`force_two_phase == 0`). Their grouped specialization
         * publishes the rounded product and beta/bias directly from the weight-
         * reuse CTA. Rejecting this contract as though it were KPAR made every
         * generated WIDE/DIRECT verifier policy an unlaunchable production
         * state; materializing its sole partial before publication needlessly
         * added another launch and global-memory round trip.
         */
        if constexpr (MATCH_WIDE_SERIAL)
        {
            if (force_two_phase != 0)
                return false;
        }
        else if (force_two_phase != 1)
        {
            return false;
        }

        /*
         * The reduction arena is a reusable row tile, not a semantic M limit.
         * A configured verifier wider than the default graph capacity records
         * several grouped kernel/reducer pairs in the same graph. Each pair
         * still owns multiple rows and reuses one packed-weight traversal; no
         * row is replayed through the scalar public API.
         */
        /*
         * A direct/wide serial policy has one K partition and writes its final
         * FP32 rows straight from the producer CTA.  It owns no K-partial
         * arena, so constraining its row tile with the KPAR scratch formula can
         * make a four-row vocabulary head stream the complete weights twice.
         * Only true KPAR policies need the geometry-derived scratch bound.
         */
        const int workspace_tile_rows = [&]
        {
            if constexpr (MATCH_WIDE_SERIAL)
                return llaminar2::nativeQuantisedScratchlessBatchInvariantTileRows(M);
            // Bound the grouped row tile by the actual bound KPAR partials capacity
            // for the exact active k-partition count (not the worst-case K/32 cap).
            return workspaceBoundedKparTileRows(
                gemv_ctx,
                M,
                kb_capped,
                N);
        }();
        if (workspace_tile_rows <= 0)
            return false;
        float *d_partials = nullptr;
        if constexpr (!MATCH_WIDE_SERIAL)
        {
            d_partials = getKparPartials(
                gemv_ctx,
                static_cast<size_t>(kb_capped) * workspace_tile_rows * N);
            if (!d_partials)
                return false;
        }

        const int activation_blocks_per_row = K / BLOCK_K;
        for (int row_base = 0; row_base < M; row_base += workspace_tile_rows)
        {
            const int tile_m = std::min(workspace_tile_rows, M - row_base);
            const auto tile_rows = rows.slice(row_base, tile_m);
            const int row_tiles =
                (tile_m + Geometry::rows_per_block - 1) / Geometry::rows_per_block;
            const dim3 grid(launch_grid_n, kb_capped, row_tiles);

            const int8_t *tile_a =
                d_A_int8 + static_cast<size_t>(row_base) * K;
            const float *tile_scales =
                d_scales_A +
                static_cast<size_t>(row_base) * activation_blocks_per_row;
            float *tile_c =
                d_C + static_cast<size_t>(row_base) * N;
            const float *tile_existing =
                d_C_existing
                    ? d_C_existing + static_cast<size_t>(row_base) * N
                    : nullptr;

            float *producer_output = MATCH_WIDE_SERIAL ? tile_c : d_partials;
            nativeQuantisedGemv_kpar_small_m<
                ROWS_PER_TILE,
                TILE_N,
                CPT,
                CB,
                MATCH_WIDE_SERIAL>
                <<<grid, THREADS, 0, stream>>>(
                    tile_a, d_payload, d_meta,
                    producer_output, tile_scales, tile_m, N, K, kb_capped,
                    alpha, beta, tile_existing, d_bias, tile_rows);
            const cudaError_t launch_error = cudaGetLastError();
            if (launch_error != cudaSuccess)
                return false;

            if constexpr (!MATCH_WIDE_SERIAL)
            {
                const int reduction_blocks = (N + 255) / 256;
                nativeQuantisedGemv_reduce_small_m<<<
                    dim3(reduction_blocks, tile_m), 256, 0, stream>>>(
                    d_partials,
                    tile_c,
                    tile_existing,
                    d_bias,
                    tile_m,
                    N,
                    kb_capped,
                    beta, tile_rows);
                if (cudaGetLastError() != cudaSuccess)
                    return false;
            }
        }

        return true;
    }

    /**
     * @brief Record the serial-equivalent tensor-core verifier and its publication.
     * @return The recorded publication schedule, or no schedule on launch error.
     */
    template <uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    std::optional<TensorCoreVerifierPublication> launchTensorCoreSmallMGenerated(
        NativeGemvShape serial_shape,
        const GeneratedDispatchTuning &serial_tuning,
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C,
        const float *d_scales_A,
        int M,
        int N,
        int K,
        float alpha,
        float beta,
        const float *d_C_existing,
        const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        int cuda_device_id, cudaStream_t stream, Rows rows)
    {
        int kb = 1;
        if (usesOrderedKpartTree(serial_shape))
        {
            const int serial_grid_n =
                (N + serial_tuning.tile_n - 1) / serial_tuning.tile_n;
            kb = resolveKparKBlocks(
                serial_grid_n,
                K / BLOCK_K,
                querySmCount(gemv_ctx),
                serial_tuning.target_waves,
                serial_tuning.mkg,
                serial_tuning.max_kb,
                serial_tuning.exact_kb);
        }
        if (kb <= 0)
            return std::nullopt;
        g_last_effective_kb = kb;

        if constexpr (CB == 19 && std::is_same_v<Rows, llaminar2::DeviceRowRange>)
        {
            const uint16_t *d_scales = static_cast<const uint16_t *>(d_meta.primary);
            const auto &hardware = llaminar2::cudaHardwareMetadata().at(cuda_device_id);
            if (hardware.sm_major == 8 && hardware.sm_minor == 6 &&
                N == kQFNVocabularyColumns && K == kQFNVocabularyReduction &&
                M <= kQFNVocabularyTileRows && rows.physicalRows() == M &&
                kb == 1 && beta == 0.0f && !d_bias)
            {
                static_assert(kQFNVocabularyColumns % 32 == 0);
                const dim3 grid(N / 32);
                const dim3 block(128);
                if (!rows.countOwner())
                {
                    nativeQuantisedGemvQ8TensorCorePublish<CB><<<grid, block, 0, stream>>>(
                        d_A_int8, d_payload, d_scales, d_scales_A, d_C, M, alpha);
                    if (cudaGetLastError() != cudaSuccess)
                        return std::nullopt;
                    return TensorCoreVerifierPublication::OrderedSinglePartition;
                }
#if CUDART_VERSION >= 12030
                if (llaminar2::ScopedCUDAFinalTimelineRecording::admitsConditionalOn(stream))
                {
                    // A nonempty prefix shares the same single MMA tile. Every
                    // CTA then owns live columns. The zero prefix never enters
                    // the arithmetic graph and leaves logits untouched.
                    llaminar2::CUDAActiveCaptureConditional transaction(
                        stream, llaminar2::CUDAActiveCaptureConditionalKind::IfOnly);
                    void *arguments[] = {
                        &d_A_int8, &d_payload, &d_scales, &d_scales_A, &d_C, &rows, &alpha,
                    };
                    const cudaKernelNodeParams node{
                        .func = reinterpret_cast<void *>(nativeQuantisedGemvQ8TensorCorePublish<CB, Rows>),
                        .gridDim = grid,
                        .blockDim = block,
                        .sharedMemBytes = 0,
                        .kernelParams = arguments,
                        .extra = nullptr,
                    };
                    if (!transaction.publishPredicate([&](cudaGraphConditionalHandle condition) {
                            publishQFNVocabularyVerifierPredicate<CB><<<1, 1, 0, stream>>>(condition, rows);
                            return cudaGetLastError() == cudaSuccess;
                        }) ||
                        !transaction.beginBranches() ||
                        !transaction.appendKernel(
                            llaminar2::CUDAActiveCaptureConditionalBranch::IfNonZero,
                            node, "QFN counted vocabulary projection") ||
                        !transaction.commit())
                    {
                        throw std::runtime_error("CUDA QFN vocabulary verifier failed to record its live-row conditional: " +
                                                 transaction.error());
                    }
                    return TensorCoreVerifierPublication::OrderedCountedSinglePartition;
                }
#endif
            }
        }

        // When M >= 2 and the (N, M) tile grid already saturates the GPU with >= 4 waves
        // (e.g., wide LMHead N=124160 at M=2..16 or shifted prefill M>16), accumulate the
        // exact ascending kb K-partitions in registers and publish directly to d_C in one
        // launch (0-ULP identical, zero KPAR partials, zero reduce kernel).
        const int sm_count = querySmCount(gemv_ctx);
        if constexpr (CB == 19)
        {
            const int large_gx = (N + 127) / 128;
            const int large_gy = (M + 63) / 64;
            if (M >= 64 && static_cast<size_t>(large_gx) * static_cast<size_t>(large_gy) >=
                               static_cast<size_t>(std::max(1, sm_count)))
            {
                nativeQuantisedGemvTensorCoreDirectPublishLargeM19<<<
                    dim3(large_gx, large_gy, 1),
                    256,
                    0,
                    stream>>>(
                    d_A_int8,
                    d_payload,
                    d_meta,
                    d_C,
                    d_scales_A,
                    d_C_existing,
                    d_bias,
                    M,
                    N,
                    K,
                    kb,
                    alpha,
                    beta,
                    rows);
                if (cudaGetLastError() != cudaSuccess)
                    return std::nullopt;
                return TensorCoreVerifierPublication::OrderedSinglePartition;
            }
        }
        if constexpr (CB == 8)
        {
            const int q6_row_tiles = (M + 7) / 8;
            const int q6_col_tiles = (N + 127) / 128;
            if (M >= 2 && (K >= 2048 || M >= 64) && q6_col_tiles <= 65535 &&
                static_cast<size_t>(q6_col_tiles) * static_cast<size_t>(q6_row_tiles) >=
                    static_cast<size_t>(std::max(1, sm_count)) * 4u)
            {
                llaminar2::cuda_native_quantised_dp_fast::nativeQuantisedGemvDirectPublishQ6Dp4a<<<
                    dim3(q6_row_tiles, q6_col_tiles, 1),
                    128,
                    0,
                    stream>>>(
                    d_A_int8,
                    d_payload,
                    d_meta,
                    d_C,
                    d_scales_A,
                    d_C_existing,
                    d_bias,
                    M,
                    N,
                    K,
                    kb,
                    alpha,
                    beta,
                    rows);
                if (cudaGetLastError() != cudaSuccess)
                    return std::nullopt;
                return TensorCoreVerifierPublication::OrderedSinglePartition;
            }
        }
        const int direct_grid_x = (N + 31) / 32;
        const int direct_grid_y = (M + 15) / 16;
        bool bypass_counted_q8_verifier = false;
        if constexpr (CB == 19 && std::is_same_v<Rows, llaminar2::DeviceRowRange>)
            bypass_counted_q8_verifier = (M <= kQFNVocabularyTileRows) && (rows.countOwner() != nullptr);
        // Size the grouped row tile directly from the bound KPAR partials capacity
        // for the exact active k-partition count (kb). When KPAR would have to
        // fragment M across multiple sequential (producer + reducer) tile launches
        // (e.g. M=64..256 shifted MTP prefill on narrow projections), prefer the
        // 0-ULP single-launch DirectPublish kernel instead of exploding graph nodes.
        const int workspace_tile_rows = workspaceBoundedKparTileRows(
            gemv_ctx,
            M,
            kb,
            N);
        const bool kpar_would_fragment_tiles =
            (workspace_tile_rows > 0 && workspace_tile_rows < M);
        if (M >= 2 && (K >= 2048 || M >= 64) && !bypass_counted_q8_verifier &&
            (kpar_would_fragment_tiles ||
             static_cast<size_t>(direct_grid_x) * static_cast<size_t>(direct_grid_y) >=
                 static_cast<size_t>(std::max(1, sm_count)) * 4u))
        {
            nativeQuantisedGemvTensorCoreDirectPublish<CB><<<
                dim3(direct_grid_x, direct_grid_y, 1),
                128,
                0,
                stream>>>(
                d_A_int8,
                d_payload,
                d_meta,
                d_C,
                d_scales_A,
                d_C_existing,
                d_bias,
                M,
                N,
                K,
                kb,
                alpha,
                beta,
                rows);
            if (cudaGetLastError() != cudaSuccess)
                return std::nullopt;
            return TensorCoreVerifierPublication::OrderedSinglePartition;
        }

        if (workspace_tile_rows <= 0)
            return std::nullopt;
        float *partials = getKparPartials(
            gemv_ctx,
            static_cast<size_t>(kb) * workspace_tile_rows * N);
        if (!partials)
            return std::nullopt;

        const int activation_blocks_per_row = K / BLOCK_K;
        for (int row_base = 0; row_base < M;
             row_base += workspace_tile_rows)
        {
            const int tile_m = std::min(
                workspace_tile_rows,
                M - row_base);
            const auto tile_rows = rows.slice(row_base, tile_m);
            const int8_t *tile_a = d_A_int8 +
                static_cast<size_t>(row_base) * K;
            const float *tile_scales = d_scales_A +
                static_cast<size_t>(row_base) *
                    activation_blocks_per_row;
            float *tile_c = d_C +
                static_cast<size_t>(row_base) * N;
            const float *tile_existing = d_C_existing
                ? d_C_existing + static_cast<size_t>(row_base) * N
                : nullptr;

            nativeQuantisedGemvTensorCoreSmallM<CB><<<
                dim3((N + 31) / 32, (tile_m + 15) / 16, kb),
                128,
                0,
                stream>>>(
                tile_a,
                d_payload,
                d_meta,
                partials,
                tile_scales,
                tile_m,
                N,
                K,
                kb,
                alpha, tile_rows);
            if (cudaGetLastError() != cudaSuccess)
                return std::nullopt;

            nativeQuantisedGemv_reduce_small_m<<<
                dim3((N + 255) / 256, tile_m),
                256,
                0,
                stream>>>(
                partials,
                tile_c,
                tile_existing,
                d_bias,
                tile_m,
                N,
                kb,
                beta, tile_rows);
            if (cudaGetLastError() != cudaSuccess)
                return std::nullopt;
        }
        return TensorCoreVerifierPublication::OrderedPartials;
    }

    // =====================================================================
    // Row-parallel launch — grid = N blocks, NWARPS warps per block.
    // Requires row-major weight layout (from row-major cache).
    // =====================================================================
    template <uint8_t CB>
    bool launchRowPar(
        const int8_t *d_A_int8,
        const uint8_t *d_payload_rm,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta_rm,
        float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int nwarps,
        cudaStream_t stream)
    {
        switch (nwarps)
        {
        case 2:
            llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
            nativeQuantisedGemv_rowpar<2, CB><<<N, 64, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
            });
            break;
        case 4:
            llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
            nativeQuantisedGemv_rowpar<4, CB><<<N, 128, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
            });
            break;
        case 8:
            llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
            nativeQuantisedGemv_rowpar<8, CB><<<N, 256, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
            });
            break;
        default:
            llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
            nativeQuantisedGemv_rowpar<4, CB><<<N, 128, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
            });
            break;
        }

        return cudaGetLastError() == cudaSuccess;
    }

    template <uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    bool launchRowParSmallM(
        const int8_t *d_A_int8,
        const uint8_t *d_payload_rm,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta_rm,
        float *d_C,
        const float *d_scales_A, int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int nwarps,
        cudaStream_t stream, Rows rows)
    {
        constexpr int ROWS_PER_TILE = 2;
        const dim3 grid(N, (M + ROWS_PER_TILE - 1) / ROWS_PER_TILE);
        switch (nwarps)
        {
        case 2:
            nativeQuantisedGemv_rowpar_small_m<ROWS_PER_TILE, 2, CB><<<grid, 64, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias, rows);
            break;
        case 4:
            nativeQuantisedGemv_rowpar_small_m<ROWS_PER_TILE, 4, CB><<<grid, 128, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias, rows);
            break;
        case 8:
            nativeQuantisedGemv_rowpar_small_m<ROWS_PER_TILE, 8, CB><<<grid, 256, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias, rows);
            break;
        default:
            nativeQuantisedGemv_rowpar_small_m<ROWS_PER_TILE, 4, CB><<<grid, 128, 0, stream>>>(
                d_A_int8, d_payload_rm, d_meta_rm, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias, rows);
            break;
        }

        return cudaGetLastError() == cudaSuccess;
    }

    // =====================================================================
    template <uint8_t CB>
    bool dispatchGeneratedTuning(
        NativeGemvShape shape,
        const GeneratedDispatchTuning &tuning,
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        CUDARowMajorWeights_ *rowmajor,
        int cuda_device_id, cudaStream_t stream)
    {
        g_last_effective_kb = 1;
        const int tile_key = tuning.tile_n * 100 + tuning.cpt;

        if (shape == NativeGemvShape::FUSED_KPAR)
        {
            // The candidate owns an exact partition identity, not an occupancy
            // request. Never round it to fit a CTA or silently use another family.
            if ((tuning.tile_n != 16 && tuning.tile_n != 32) ||
                tuning.cpt != 1 || tuning.force_two_phase != 1 ||
                tuning.target_waves != 0 || tuning.mkg != 0 || tuning.max_kb != 0)
                return false;
            const auto plan = llaminar2::CUDACanonicalKpartFoldPlan::create(
                static_cast<llaminar2::CUDACanonicalKpartColumns>(tuning.tile_n),
                tuning.exact_kb, K);
            if (!plan) return false;
            g_last_effective_kb = plan->partitions();
            return launchFusedKpar<CB>(
                d_A_int8, d_payload, d_meta, d_C,
                d_scales_A, N, alpha, beta, d_C_existing, d_bias, stream, *plan);
        }

        if (shape == NativeGemvShape::WIDE || shape == NativeGemvShape::DIRECT)
        {
            switch (tile_key)
            {
            case 32 * 100 + 1:
            {
                if constexpr (CB == 19)
                {
                    if (!g_sweep.active && N >= 16384 && ((reinterpret_cast<uintptr_t>(d_payload) & 15u) == 0u))
                    {
                        const int pair_grid = (N + 64 - 1) / 64;
                        llaminar2::dispatchProjectionRows(1, nullptr, [&](auto work) {
                            nativeQuantisedGemv_wide_q8_pair<64><<<pair_grid, 128, 0, stream>>>(
                                d_A_int8, d_payload, static_cast<const uint16_t *>(d_meta.primary), d_C,
                                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                        });
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
                const int grid_n = (N + 32 - 1) / 32;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<32, 1, CB><<<grid_n, 32, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 64 * 100 + 1:
            {
                const int grid_n = (N + 64 - 1) / 64;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                if constexpr (CB == 19)
                {
                    if (N >= 16384)
                    {
                        nativeQuantisedGemv_wide_q8_pair<64><<<grid_n, 128, 0, stream>>>(
                            d_A_int8, d_payload, static_cast<const uint16_t *>(d_meta.primary), d_C,
                            d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                        return;
                    }
                }
                nativeQuantisedGemv_wide<64, 1, CB><<<grid_n, 64, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 64 * 100 + 2:
            {
                const int grid_n = (N + 64 - 1) / 64;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<64, 2, CB><<<grid_n, 32, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 128 * 100 + 1:
            {
                const int grid_n = (N + 128 - 1) / 128;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                if constexpr (CB == 19)
                {
                    if (N >= 16384)
                    {
                        nativeQuantisedGemv_wide_q8_pair<128><<<grid_n, 256, 0, stream>>>(
                            d_A_int8, d_payload, static_cast<const uint16_t *>(d_meta.primary), d_C,
                            d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                        return;
                    }
                }
                nativeQuantisedGemv_wide<128, 1, CB><<<grid_n, 128, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 128 * 100 + 2:
            {
                const int grid_n = (N + 128 - 1) / 128;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<128, 2, CB><<<grid_n, 64, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 256 * 100 + 2:
            {
                const int grid_n = (N + 256 - 1) / 256;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<256, 2, CB><<<grid_n, 128, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 256 * 100 + 4:
            {
                const int grid_n = (N + 256 - 1) / 256;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<256, 4, CB><<<grid_n, 64, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            case 512 * 100 + 4:
            {
                const int grid_n = (N + 512 - 1) / 512;
                llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
                nativeQuantisedGemv_wide<512, 4, CB><<<grid_n, 128, 0, stream>>>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            default:
                return false;
            }
        }

        if (shape == NativeGemvShape::KPAR)
        {
            switch (tile_key)
            {
            case 32 * 100 + 1:
                return sweepLaunchKpar<32, 1, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 64 * 100 + 1:
                return sweepLaunchKpar<64, 1, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 64 * 100 + 2:
                return sweepLaunchKpar<64, 2, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 128 * 100 + 1:
                return sweepLaunchKpar<128, 1, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 128 * 100 + 2:
                return sweepLaunchKpar<128, 2, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 256 * 100 + 2:
                return sweepLaunchKpar<256, 2, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            case 256 * 100 + 4:
                return sweepLaunchKpar<256, 4, CB>(
                    d_A_int8, d_payload, d_meta, d_C,
                    d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                    tuning.target_waves, tuning.mkg, tuning.max_kb,
                    tuning.exact_kb,
                    tuning.force_two_phase, gemv_ctx, cuda_device_id, stream);
            default:
                return false;
            }
        }

        if (shape == NativeGemvShape::ROWPAR)
        {
            if (!rowmajor || !rowmajor->d_payload || !rowmajor->d_primary)
                return false;

            // tile_n encodes NWARPS for ROWPAR (2, 4, 8)
            return launchRowPar<CB>(
                d_A_int8, rowmajor->d_payload, rowmajor->meta, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.tile_n, stream);
        }

        return false;
    }

    template <int TILE_N, int CPT, uint8_t CB>
    bool sweepLaunchKpar(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int target_waves, int min_kgroups_per_cta, int max_kb,
        int exact_kb,
        int force_two_phase,
        CUDAGemvContext_ *gemv_ctx,
        int device_id, cudaStream_t stream);

    template <int ROWS_PER_TILE, uint8_t CB, bool MATCH_WIDE_SERIAL = false, class Rows = llaminar2::DeviceRowRange>
    bool dispatchKparSmallMGeneratedRows(
        const GeneratedDispatchTuning &tuning,
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        int cuda_device_id, cudaStream_t stream, Rows rows)
    {
        switch (tuning.tile_n * 100 + tuning.cpt)
        {
        case 32 * 100 + 1:
            return launchKparSmallMImpl<32, 1, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 64 * 100 + 1:
            return launchKparSmallMImpl<64, 1, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 64 * 100 + 2:
            return launchKparSmallMImpl<64, 2, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 128 * 100 + 1:
            return launchKparSmallMImpl<128, 1, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 128 * 100 + 2:
            return launchKparSmallMImpl<128, 2, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 256 * 100 + 2:
            return launchKparSmallMImpl<256, 2, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 256 * 100 + 4:
            /*
             * Several large-K generated M=1 policies, including IQ2_S and
             * IQ2_XXS at `N=1024, K=5120`, use 256 output columns with four
             * columns per thread.  The grouped kernel supports the same
             * 64-thread tile natively; omitting this dispatch case forced an
             * otherwise valid decode-equivalent projection to fail.
             */
            return launchKparSmallMImpl<256, 4, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        case 512 * 100 + 4:
            return launchKparSmallMImpl<512, 4, CB, ROWS_PER_TILE, MATCH_WIDE_SERIAL>(
                d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                tuning.target_waves, tuning.mkg, tuning.max_kb,
                tuning.exact_kb,
                tuning.force_two_phase, cuda_device_id, stream, gemv_ctx, rows);
        default:
            return false;
        }
    }

    /**
     * @brief Dispatch one trained grouped row-reuse instantiation.
     *
     * The row count only controls how many verifier rows share a decoded
     * weight block inside one CTA. Each row retains the generated public-M1
     * tile and exact K-partition schedule, so this parameter cannot alter that
     * row's reduction tree or publication bytes.
     */
    template <uint8_t CB, bool MATCH_WIDE_SERIAL = false, class Rows = llaminar2::DeviceRowRange>
    bool dispatchKparSmallMGenerated(
        const GeneratedDispatchTuning &tuning,
        int grouped_rows,
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        int cuda_device_id, cudaStream_t stream, Rows rows)
    {
        switch (grouped_rows)
        {
        case 4:
            return dispatchKparSmallMGeneratedRows<4, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        case 8:
            return dispatchKparSmallMGeneratedRows<8, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        case 16:
            return dispatchKparSmallMGeneratedRows<16, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        case 32:
            return dispatchKparSmallMGeneratedRows<32, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        case 64:
            return dispatchKparSmallMGeneratedRows<64, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        case 2:
            return dispatchKparSmallMGeneratedRows<2, CB, MATCH_WIDE_SERIAL>(
                tuning, d_A_int8, d_payload, d_meta,
                d_C, d_scales_A, M, N, K, alpha, beta,
                d_C_existing, d_bias, gemv_ctx, cuda_device_id, stream, rows);
        default:
            return false;
        }
    }

    // =====================================================================
    // Per-codebook dispatcher — selects kernel family based on shape
    // When g_sweep.active, routes to sweepLaunchKpar / wide with overridden params.
    // =====================================================================
    template <uint8_t CB>
    bool dispatchCodebook(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        CUDARowMajorWeights_ **rm_slot,
        uint8_t arithmetic_policy_codebook_id,
        int cuda_device_id, cudaStream_t stream)
    {
        bool graph_captured = false;
        if (!queryGraphCapturedExecution(stream, graph_captured))
            return false;

        // Sweep override — bypass heuristics, use explicit params
        if (g_sweep.active)
        {
            NativeGemvShape shape = NativeGemvShape::KPAR;
            switch (g_sweep.kernel_family)
            {
            case 0:
                shape = NativeGemvShape::WIDE;
                break;
            case 1:
                shape = NativeGemvShape::KPAR;
                break;
            case 2:
                shape = NativeGemvShape::DIRECT;
                break;
            case 3:
                shape = NativeGemvShape::ROWPAR;
                break;
            case 6:
                shape = NativeGemvShape::FUSED_KPAR;
                break;
            default:
                return false;
            }

            const GeneratedDispatchTuning tuning{
                g_sweep.tile_n,
                g_sweep.cpt,
                g_sweep.target_waves,
                g_sweep.mkg,
                g_sweep.max_kb,
                g_sweep.force_two_phase,
                g_sweep.exact_kb,
            };

            // ROWPAR preparation is a setup transaction. The timed dispatch
            // path may consume an existing representation but cannot allocate
            // or transpose one.
            if (shape == NativeGemvShape::ROWPAR)
            {
                if (!rm_slot || !*rm_slot)
                    return false;
            }

            recordGemvDispatch<CB>(
                shape,
                tuning,
                arithmetic_policy_codebook_id,
                1,
                N,
                K,
                rm_slot && *rm_slot && (*rm_slot)->d_payload,
                cuda_device_id,
                graph_captured,
                false,
                gemv_ctx);

            return dispatchGeneratedTuning<CB>(
                shape, tuning,
                d_A_int8, d_payload, d_meta, d_C,
                d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
                gemv_ctx, rm_slot ? *rm_slot : nullptr,
                cuda_device_id, stream);
        }

        /*
         * The generated policy is the complete production authority. A miss is
         * an unsupported shape, not permission to manufacture a default KPAR
         * route or lazily promote to an unmeasured ROWPAR representation.
         */
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        if (!selectCachedGeneratedDispatchForPolicy<CB>(
                arithmetic_policy_codebook_id,
                kCanonicalDecodePolicyGraphCaptured,
                1,
                N,
                K,
                shape,
                tuning))
            return false;

        recordGemvDispatch<CB>(
            shape,
            tuning,
            arithmetic_policy_codebook_id,
            1,
            N,
            K,
            rm_slot && *rm_slot && (*rm_slot)->d_payload,
            cuda_device_id,
            graph_captured,
            false,
            gemv_ctx,
            0,
            kCanonicalDecodePolicyGraphCaptured ? 1 : 0);

        return dispatchGeneratedTuning<CB>(
            shape, tuning,
            d_A_int8, d_payload, d_meta, d_C,
            d_scales_A, N, K, alpha, beta, d_C_existing, d_bias,
            gemv_ctx, rm_slot ? *rm_slot : nullptr,
            cuda_device_id, stream);
    }

    template <uint8_t CB, class Rows = llaminar2::DeviceRowRange>
    bool dispatchCodebookSmallMRowPar(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        CUDAGemvContext_ *gemv_ctx,
        CUDARowMajorWeights_ **rm_slot,
        uint8_t arithmetic_policy_codebook_id,
        int cuda_device_id, cudaStream_t stream, Rows rows)
    {
        bool graph_captured = false;
        if (!queryGraphCapturedExecution(stream, graph_captured))
            return false;

        g_last_effective_kb = 1;
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        int grouped_rows = 0;
        bool grouped_tensor_core = false;
        const char *verifier_table = "not-applicable";
        const bool decode_equivalent_m1 = decodeEquivalentM1ConfigActive();

        if (g_sweep.active)
        {
            if (decode_equivalent_m1) verifier_table = "diagnostic";
            /**
             * The generated-dispatch trainer drives this path for verifier
             * runtime-M buckets. Keep the sweep override local to backend
             * tuning: production dispatch still comes from the generated
             * policy below, while the perf harness can time real KPAR
             * small-M candidates instead of accidentally timing the current
             * generated route and labelling it as every candidate.
             */
            switch (g_sweep.kernel_family)
            {
            case 0:
                shape = NativeGemvShape::WIDE;
                break;
            case 1:
                shape = NativeGemvShape::KPAR;
                break;
            case 2:
                shape = NativeGemvShape::DIRECT;
                break;
            case 3:
                shape = NativeGemvShape::ROWPAR;
                break;
            case 6:
                shape = NativeGemvShape::FUSED_KPAR;
                break;
            default:
                return false;
            }

            tuning = GeneratedDispatchTuning{
                g_sweep.tile_n,
                g_sweep.cpt,
                g_sweep.target_waves,
                g_sweep.mkg,
                g_sweep.max_kb,
                g_sweep.force_two_phase,
                g_sweep.exact_kb,
            };
            if (decode_equivalent_m1)
            {
                /*
                 * The diagnostic controller may train the serial schedule and
                 * verifier row reuse as one captured transaction. Both values
                 * are compile-time dispatch selectors embedded during graph
                 * recording; no mutable tuning state reaches replay.
                 */
                grouped_rows = g_grouped_rows_override;
                if (grouped_rows <= 0)
                    return false;
            }
        }
        else
        {
            /**
             * Decode-equivalent verifier publication is stricter than ordinary
             * small-M GEMV parity.  When the scoped M=1 verifier flag is active,
             * classify by the serial M=1 route and launch a grouped row-dimension
             * kernel for that family.  This preserves the target architecture
             * (one grouped production operation) while matching the family that
             * serial decode uses for each accepted row.
             */
            const int dispatch_m = decode_equivalent_m1 ? 1 : M;
            const bool dispatch_policy_graph_captured =
                decode_equivalent_m1
                    ? kCanonicalDecodePolicyGraphCaptured
                    : graph_captured;
            if (!selectCachedGeneratedDispatchForPolicy<CB>(
                    arithmetic_policy_codebook_id,
                    dispatch_policy_graph_captured,
                    dispatch_m,
                    N,
                    K,
                    shape,
                    tuning))
            {
                return false;
            }
            if (decode_equivalent_m1)
            {
                /*
                 * Row reuse changes launch economy while preserving the
                 * public-M1 family, output tile and exact K partitions
                 * selected above. The actual GPU admits either its measured
                 * SM86 schedule or the portable grouped schedule. A missing
                 * entry in the selected measured table remains a hard error.
                 */
                if (g_grouped_tensor_core_override)
                {
                    verifier_table = "diagnostic";
                    grouped_tensor_core = true;
                }
                else if (g_grouped_rows_override > 0)
                {
                    /* Trainer-only candidate forcing; M1 arithmetic remains generated. */
                    verifier_table = "diagnostic";
                    grouped_rows = g_grouped_rows_override;
                }
                else
                {
                    using llaminar2::native_quantised::VerifierDispatchTable;
                    const auto hardware = llaminar2::cuda::nativeQuantisedHardwareForDevice(cuda_device_id);
                    const auto table = llaminar2::native_quantised::selectVerifierDispatchTable(hardware);
                    verifier_table = llaminar2::native_quantised::verifierDispatchTableName(table);
                    if (table == VerifierDispatchTable::Portable)
                    {
                        grouped_rows = llaminar2::cuda::portableGroupedVerifierRows;
                    }
                    else
                    {
#if defined(LLAMINAR_CUDA_GROUPED_DISPATCH_POLICY_V2)
                        GeneratedGroupedTuning grouped_tuning{};
                        if (!selectCachedGeneratedGroupedTuningForPolicy<CB>(
                                hardware.architecture, arithmetic_policy_codebook_id,
                                dispatch_policy_graph_captured,
                                M,
                                N,
                                K,
                                grouped_tuning))
                            return false;
                        switch (grouped_tuning.kernel)
                        {
                        case GeneratedGroupedKernel::Dp4aRows:
                            grouped_rows = grouped_tuning.grouped_rows;
                            if (grouped_rows <= 0)
                                return false;
                            break;
                        case GeneratedGroupedKernel::TensorCoreMma16:
                            grouped_tensor_core = true;
                            break;
                        default:
                            return false;
                        }
#else
                        return false;
#endif
                    }
                    // Wide vocabulary / LMHead projections (Q6_K/Q8_0 with N >= 32768, K >= 2048,
                    // or M >= 64 shifted prefill) saturate all SMs with >= 4 waves on DirectPublish
                    // (0-ULP, zero KPAR partials, zero reduce) without overriding smaller-K generated tables.
                    if (!grouped_tensor_core && (CB == 8 || CB == 19 || M >= 64) &&
                        M >= 2 && N >= 32768 && (K >= 2048 || M >= 64) && (K % BLOCK_K) == 0 &&
                        static_cast<size_t>((N + 31) / 32) >=
                            static_cast<size_t>(std::max(1, querySmCount(gemv_ctx))) * 4u)
                    {
                        grouped_tensor_core = true;
                    }
                }
            }
        }

        if (grouped_tensor_core)
        {
            if (!decode_equivalent_m1 || g_sweep.active)
                return false;
            const auto publication = launchTensorCoreSmallMGenerated<CB>(
                shape,
                tuning,
                d_A_int8,
                d_payload,
                d_meta,
                d_C,
                d_scales_A,
                M,
                N,
                K,
                alpha,
                beta,
                d_C_existing,
                d_bias,
                gemv_ctx,
                cuda_device_id, stream, rows);
            if (!publication)
                return false;
            recordTensorCoreVerifierDispatch<CB>(
                tuning,
                arithmetic_policy_codebook_id,
                M,
                N,
                K,
                g_last_effective_kb,
                cuda_device_id,
                graph_captured,
                verifier_table,
                *publication);
            return true;
        }
        recordGemvDispatch<CB>(
            shape,
            tuning,
            arithmetic_policy_codebook_id,
            M,
            N,
            K,
            rm_slot && *rm_slot && (*rm_slot)->d_payload,
            cuda_device_id,
            graph_captured,
            decode_equivalent_m1,
            gemv_ctx,
            grouped_rows,
            decode_equivalent_m1
                ? (kCanonicalDecodePolicyGraphCaptured ? 1 : 0)
                : (graph_captured ? 1 : 0),
            verifier_table);
        if (shape == NativeGemvShape::WIDE || shape == NativeGemvShape::DIRECT)
        {
            if (!decode_equivalent_m1)
                return false;
            return dispatchKparSmallMGenerated<CB, true>(
                tuning, grouped_rows,
                d_A_int8, d_payload, d_meta, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                gemv_ctx, cuda_device_id, stream, rows);
        }

        if constexpr (CB != 19)
        {
            /* Explicit diagnostic ROWPAR candidates require setup preparation. */
            if (shape == NativeGemvShape::ROWPAR && rm_slot)
            {
                if (*rm_slot && (*rm_slot)->d_payload && (*rm_slot)->d_primary)
                {
                    return launchRowParSmallM<CB>(
                        d_A_int8, (*rm_slot)->d_payload, (*rm_slot)->meta, d_C,
                        d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                        tuning.tile_n, stream, rows);
                }

                cudaGetLastError();
                return false;
            }
        }

        if (shape == NativeGemvShape::FUSED_KPAR)
        {
            if (tuning.tile_n != 16 && tuning.tile_n != 32) return false;
            const auto plan = llaminar2::CUDACanonicalKpartFoldPlan::create(
                static_cast<llaminar2::CUDACanonicalKpartColumns>(tuning.tile_n),
                tuning.exact_kb, K);
            if (!plan || tuning.cpt != 1 || tuning.force_two_phase != 1)
                return false;
            // Grouped DP4A owns rows jointly and uses its existing ordered
            // producer/reducer. Column ownership is arithmetic-neutral; freeze
            // the exact KB from M1, while using its compiled 32-column tile.
            auto grouped_tuning = tuning;
            grouped_tuning.tile_n = 32;
            return dispatchKparSmallMGenerated<CB>(
                grouped_tuning, grouped_rows,
                d_A_int8, d_payload, d_meta, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                gemv_ctx, cuda_device_id, stream, rows);
        }

        if (shape == NativeGemvShape::KPAR)
        {
            return dispatchKparSmallMGenerated<CB>(
                tuning, grouped_rows,
                d_A_int8, d_payload, d_meta, d_C,
                d_scales_A, M, N, K, alpha, beta, d_C_existing, d_bias,
                gemv_ctx, cuda_device_id, stream, rows);
        }

        return false;
    }

    /**
     * @brief Retain only the metadata planes a codebook's representation owns.
     *
     * Per-block codebooks keep the secondary plane only when they consume it and
     * the Q2_K effective-minimum plane only for dual-scale asymmetric decode.
     * Superblock-coded codebooks always own both their code and superblock
     * planes and never an effective-minimum plane.
     */
    template <uint8_t CB>
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes metadataPlanesForCodebook(
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes planes)
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CB>;
        if (planes.coded())
        {
            planes.emins = nullptr;
            return planes;
        }
        if constexpr (!Traits::requires_secondary_metadata)
            planes.secondary = nullptr;
        if constexpr (!Traits::is_dual_scale_asym)
            planes.emins = nullptr;
        return planes;
    }

    template<class Rows = llaminar2::DeviceRowRange>
    bool dispatchSmallMByCodebook(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int M, int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        uint8_t arithmetic_policy_codebook_id,
        int cuda_device_id,
        cudaStream_t cuda_stream,
        CUDAGemvContext_ *gemv_ctx,
        CUDARowMajorWeights_ **rm_slot, Rows rows)
    {
        switch (codebook_id)
        {
#define LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_SMALL_M(CODEBOOK)                  \
        case CODEBOOK:                                                  \
            return dispatchCodebookSmallMRowPar<CODEBOOK>(              \
                d_A_int8, d_payload, metadataPlanesForCodebook<CODEBOOK>(d_meta),     \
                d_C_fp32, d_scales_A_block, M, N, K, alpha, beta,       \
                d_C_existing, d_bias, gemv_ctx, rm_slot,                \
                arithmetic_policy_codebook_id,                         \
                cuda_device_id, cuda_stream, rows)
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_SMALL_M);
#undef LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_SMALL_M
        default:
            return false;
        }
    }

    // =====================================================================
    // Sweep helper — KPAR launch with explicit tuning params
    // =====================================================================
    template <int TILE_N, int CPT, uint8_t CB>
    bool sweepLaunchKpar(
        const int8_t *d_A_int8, const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta, float *d_C,
        const float *d_scales_A, int N, int K,
        float alpha, float beta,
        const float *d_C_existing, const float *d_bias,
        int target_waves, int min_kgroups_per_cta, int max_kb,
        int exact_kb,
        int force_two_phase,
        CUDAGemvContext_ *gemv_ctx,
        int device_id, cudaStream_t stream)
    {
        constexpr int THREADS = TILE_N / CPT;

        const int grid_n = (N + TILE_N - 1) / TILE_N;
        const int k_groups = K / BLOCK_K;
        const int num_sms = querySmCount(gemv_ctx);
        const int kb_capped = resolveKparKBlocks(
            grid_n, k_groups, num_sms,
            target_waves, min_kgroups_per_cta, max_kb, exact_kb);
        if (kb_capped <= 0)
            return false;
        g_last_effective_kb = kb_capped;

        if (force_two_phase != 1)
            return false;

        if constexpr (CB == 8)
        {
            const int q6_grid_x = (N + 127) / 128;
            if (!g_sweep.active && N >= 32768 && K >= 2048 && (K % BLOCK_K) == 0 &&
                static_cast<size_t>(q6_grid_x) >= static_cast<size_t>(std::max(1, num_sms)) * 4u)
            {
                llaminar2::dispatchProjectionRows(1, nullptr, [&](auto work) {
                    llaminar2::cuda_native_quantised_dp_fast::nativeQuantisedGemvDirectPublishQ6M1Coalesced<<<
                        q6_grid_x, 128, 0, stream>>>(
                        d_A_int8, d_payload, d_meta, d_C, d_scales_A,
                        d_C_existing, d_bias, N, K, kb_capped, alpha, beta, work);
                });
                return cudaGetLastError() == cudaSuccess;
            }
        }

        dim3 grid(grid_n, kb_capped);

        float *d_partials = getKparPartials(
            gemv_ctx, static_cast<size_t>(kb_capped) * N);
        if (!d_partials)
            return false;

        llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
        nativeQuantisedGemv_kpar<TILE_N, CPT, CB><<<grid, THREADS, 0, stream>>>(
            d_A_int8, d_payload, d_meta,
            d_partials, d_scales_A, N, K, kb_capped, alpha, work);
        });
        {
            const cudaError_t launch_error = cudaGetLastError();
            if (launch_error != cudaSuccess)
                return false;
        }

        const int reduction_blocks = (N + 255) / 256;
        llaminar2::dispatchProjectionRows(1,nullptr,[&](auto work) {
        nativeQuantisedGemv_reduce<<<reduction_blocks, 256, 0, stream>>>(
            d_partials, d_C, d_C_existing, d_bias, N, kb_capped, beta, work);
        });

        return cudaGetLastError() == cudaSuccess;
    }
}

// =========================================================================
// Public API — matches original cudaNativeQuantisedGemv_fp32 signature
// =========================================================================

/**
 * @brief Measure the in-TU cached selector used by a production specialization.
 *
 * The public single-query test shim necessarily adds an out-of-line function
 * call, a runtime codebook switch, and four result stores that production's
 * templated launcher does not pay. Keep the timing loop beside the selector so
 * the perf regression measures the inlined path. The loop-only control carries
 * identical query indexing and compiler fences and is subtracted from the
 * selector interval.
 */
template <uint8_t CB>
static double measureCachedGeneratedDispatchNs(
    bool graph_captured,
    int m,
    const int *ns,
    const int *ks,
    int query_count,
    int iterations,
    uint64_t *out_checksum)
{
    if (!ns || !ks || query_count <= 0 || iterations <= 0)
        return -1.0;

    uint64_t checksum = 0;
    const auto baseline_begin = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        const int index = iteration % query_count;
        checksum += static_cast<uint64_t>(ns[index] + ks[index]);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const auto baseline_end = std::chrono::steady_clock::now();

    const auto selector_begin = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        const int index = iteration % query_count;
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        const bool selected = selectCachedGeneratedDispatch<CB>(
            graph_captured,
            m,
            ns[index],
            ks[index],
            shape,
            tuning);
        checksum += static_cast<uint64_t>(selected) |
                    (static_cast<uint64_t>(static_cast<int>(shape) + 1) << 1) |
                    (static_cast<uint64_t>(tuning.tile_n) << 8) |
                    (static_cast<uint64_t>(tuning.cpt) << 20) |
                    (static_cast<uint64_t>(tuning.exact_kb) << 24);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const auto selector_end = std::chrono::steady_clock::now();

    if (out_checksum)
        *out_checksum = checksum;
    const double baseline_ns = std::chrono::duration<double, std::nano>(
        baseline_end - baseline_begin).count();
    const double selector_ns = std::chrono::duration<double, std::nano>(
        selector_end - selector_begin).count();
    return std::max(
        0.0,
        (selector_ns - baseline_ns) / static_cast<double>(iterations));
}

extern "C"
{
    bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(
        const int8_t *, const uint8_t *, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes,
        float *, const float *,
        int, int, float, float, const float *, const float *, uint8_t,
        uint8_t, int, void *, CUDAGemvContext *, CUDARowMajorWeights **);

    bool cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
        const int8_t *, const uint8_t *, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes,
        float *, const float *,
        int, int, int, float, float, const float *, const float *, uint8_t,
        uint8_t, int, void *, CUDAGemvContext *, CUDARowMajorWeights **,
        const llaminar2::DeviceRowRange *row_range = nullptr);

    bool cudaNativeQuantisedGemvTuned_supportsCodebook(uint8_t codebook_id)
    {
        switch (codebook_id)
        {
#define LLAMINAR_SUPPORT_CUDA_NATIVE_QUANTISED_CODEBOOK(CODEBOOK) case CODEBOOK:
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_SUPPORT_CUDA_NATIVE_QUANTISED_CODEBOOK)
#undef LLAMINAR_SUPPORT_CUDA_NATIVE_QUANTISED_CODEBOOK
            return true;
        default:
            return false;
        }
    }

    /**
     * @brief Query cached generated decode policy without touching a device.
     *
     * This host-only surface exists for dispatch latency and totality tests.
     * Production launchers call the same cached template directly.
     */
    bool cudaNativeQuantisedGemvTuned_queryGeneratedDispatch(
        uint8_t codebook_id,
        int graph_captured,
        int m,
        int n,
        int k,
        int *shape_id,
        int *tile_n,
        int *cpt,
        int *exact_kb)
    {
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        if (!queryCachedGeneratedDispatch(
                codebook_id,
                graph_captured != 0,
                m,
                n,
                k,
                shape,
                tuning))
        {
            return false;
        }
        if (shape_id)
            *shape_id = static_cast<int>(shape);
        if (tile_n)
            *tile_n = tuning.tile_n;
        if (cpt)
            *cpt = tuning.cpt;
        if (exact_kb)
            *exact_kb = tuning.exact_kb;
        return true;
    }

    /**
     * @brief Export every field of one generated arithmetic policy.
     *
     * Normalized execution shards use this host-only ABI to obtain the source
     * codebook's exact schedule without compiling another copy of every source
     * decoder or selector into the normalized shard.
     */
    bool cudaNativeQuantisedGemvTuned_queryCompleteGeneratedDispatch(
        uint8_t codebook_id,
        int graph_captured,
        int m,
        int n,
        int k,
        int *shape_id,
        int *tile_n,
        int *cpt,
        int *target_waves,
        int *mkg,
        int *max_kb,
        int *force_two_phase,
        int *exact_kb)
    {
        if (!shape_id || !tile_n || !cpt || !target_waves || !mkg ||
            !max_kb || !force_two_phase || !exact_kb)
        {
            return false;
        }
        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        if (!queryCachedGeneratedDispatch(
                codebook_id,
                graph_captured != 0,
                m,
                n,
                k,
                shape,
                tuning))
        {
            return false;
        }
        *shape_id = static_cast<int>(shape);
        *tile_n = tuning.tile_n;
        *cpt = tuning.cpt;
        *target_waves = tuning.target_waves;
        *mkg = tuning.mkg;
        *max_kb = tuning.max_kb;
        *force_two_phase = tuning.force_two_phase;
        *exact_kb = tuning.exact_kb;
        return true;
    }

    /** Export the source policy's independently trained grouped-row choice. */
    bool cudaNativeQuantisedGemvTuned_queryGeneratedGroupedDispatch(
        const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
        uint8_t codebook_id,
        int graph_captured,
        int m,
        int n,
        int k,
        int *kernel,
        int *grouped_rows)
    {
#if defined(LLAMINAR_CUDA_GROUPED_DISPATCH_POLICY_V2)
        if (!kernel || !grouped_rows)
            return false;
        GeneratedGroupedTuning tuning{};
        if (!queryCachedGeneratedGroupedTuning(
                architecture, codebook_id,
                graph_captured != 0,
                m,
                n,
                k,
                tuning))
        {
            return false;
        }
        *kernel = static_cast<int>(tuning.kernel);
        *grouped_rows = tuning.grouped_rows;
        return true;
#else
        (void)architecture;
        (void)codebook_id;
        (void)graph_captured;
        (void)m;
        (void)n;
        (void)k;
        (void)kernel;
        (void)grouped_rows;
        return false;
#endif
    }

    /**
     * @brief Resolve the immutable production M=1 reduction schedule.
     *
     * Grouped tensor-core GEMM owns several rows economically, but each row
     * must reproduce the exact public serial-decode expression tree. The
     * generated M=1 policy is the authority for whether publication is a
     * single accumulator or an ordered reduction of K-partition partials.
     * This host query exposes only that arithmetic contract; it does not
     * launch work, allocate memory, or permit the prefill dispatcher to invent
     * a replacement policy.
     *
     * @param codebook_id NativeQuantised codebook identifier.
     * @param n Output-column count.
     * @param k Reduction-column count.
     * @param sm_count Physical SM count used by generated KPAR resolution.
     * @param uses_ordered_reducer Receives one for KPAR and zero for a direct
     *        single-accumulator route.
     * @param k_partitions Receives the exact number of serial K partitions.
     * @return true only when the complete production schedule is available.
     */
    bool cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
        uint8_t codebook_id,
        int n,
        int k,
        int sm_count,
        int *uses_ordered_reducer,
        int *k_partitions)
    {
        if (n <= 0 || k <= 0 || (k % BLOCK_K) != 0 || sm_count <= 0 ||
            !uses_ordered_reducer || !k_partitions)
        {
            return false;
        }

        NativeGemvShape shape = NativeGemvShape::KPAR;
        GeneratedDispatchTuning tuning{};
        if (!queryCachedGeneratedDispatch(
                codebook_id,
                kCanonicalDecodePolicyGraphCaptured,
                1,
                n,
                k,
                shape,
                tuning))
        {
            return false;
        }

        switch (shape)
        {
        case NativeGemvShape::WIDE:
        case NativeGemvShape::DIRECT:
            *uses_ordered_reducer = 0;
            *k_partitions = 1;
            return true;
        case NativeGemvShape::KPAR:
        case NativeGemvShape::FUSED_KPAR:
        {
            const int resolved_partitions = resolveKparKBlocks(
                (n + tuning.tile_n - 1) / tuning.tile_n,
                k / BLOCK_K,
                sm_count,
                tuning.target_waves,
                tuning.mkg,
                tuning.max_kb,
                tuning.exact_kb);
            if (resolved_partitions <= 0)
                return false;
            *uses_ordered_reducer = 1;
            *k_partitions = resolved_partitions;
            return true;
        }
        case NativeGemvShape::ROWPAR:
            /*
             * ROWPAR has a warp-shuffle tree rather than an ordered K-partial
             * reducer. It is not currently emitted by the production policy;
             * fail hard if a future policy introduces it without teaching
             * grouped tensor-core publication the corresponding tree.
             */
            return false;
        }
        return false;
    }

    /**
     * @brief Host-only perf surface for the inlined generated selector.
     *
     * No CUDA API, allocation, transfer, synchronization, or kernel launch is
     * performed. This function exists solely for the offline dispatch-latency
     * regression.
     */
    double cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs(
        uint8_t codebook_id,
        int graph_captured,
        int m,
        const int *ns,
        const int *ks,
        int query_count,
        int iterations,
        uint64_t *out_checksum)
    {
#define LLAMINAR_MEASURE_CUDA_NATIVE_QUANTISED_CODEBOOK(CODEBOOK) \
        case CODEBOOK: \
            return measureCachedGeneratedDispatchNs<CODEBOOK>( \
                graph_captured != 0, m, ns, ks, query_count, iterations, \
                out_checksum)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_MEASURE_CUDA_NATIVE_QUANTISED_CODEBOOK);
        default:
            return -1.0;
        }
#undef LLAMINAR_MEASURE_CUDA_NATIVE_QUANTISED_CODEBOOK
    }

    /** @brief Submit the header-declared fold after public stream/buffer validation. */
    bool cudaNativeQuantisedGemvTuned_fusedKpar_fp32(
        const int8_t *activations, const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes metadata, float *output,
        const float *activation_scales, int n, float alpha, float beta,
        const float *existing, const float *bias, uint8_t codebook_id, int device,
        void *raw_stream, const llaminar2::CUDACanonicalKpartFoldPlan &plan)
    {
        // The thin public bridge is the single stream/context admission owner.
        // Shards own only codebook-specific metadata checks and native templates.
        const auto stream = static_cast<cudaStream_t>(raw_stream);
        (void)device;
#define LLAMINAR_LAUNCH_FUSED_KPAR(CB) \
        case CB: return launchFusedKpar<CB>(activations, payload, metadata, output, activation_scales, n, alpha, beta, existing, bias, stream, plan)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(LLAMINAR_LAUNCH_FUSED_KPAR);
        default: return false;
        }
#undef LLAMINAR_LAUNCH_FUSED_KPAR
    }

    /** @brief Query one physical codebook's compiled fold geometry and resources. */
    bool cudaNativeQuantisedGemvTuned_fusedKpar_resources(
        uint8_t codebook_id, const llaminar2::CUDACanonicalKpartFoldPlan &plan,
        llaminar2::CUDACanonicalKpartFoldResources &resources)
    {
#define LLAMINAR_QUERY_FUSED_KPAR(CB) \
        case CB: return plan.columns() == llaminar2::CUDACanonicalKpartColumns::Sixteen \
            ? fusedKparResources<CB, 16>(plan, resources) : fusedKparResources<CB, 32>(plan, resources)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(LLAMINAR_QUERY_FUSED_KPAR);
        default: return false;
        }
#undef LLAMINAR_QUERY_FUSED_KPAR
    }

    bool cudaNativeQuantisedGemvTuned_fp32(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot)
    {
        return cudaNativeQuantisedGemvTuned_fp32_withPolicy(
            d_A_int8,
            d_payload,
            d_meta,
            d_C_fp32,
            d_scales_A_block,
            N,
            K,
            alpha,
            beta,
            d_C_existing,
            d_bias,
            codebook_id,
            llaminar2::nativeQuantisedPolicyCodebook(codebook_id),
            cuda_device_id,
            stream,
            gemv_ctx,
            rm_slot);
    }

    /**
     * @brief Launch physical decode under the source-format reduction policy.
     *
     * Physical decoding and the source partition tree remain independent for
     * explicit expanded INT8 weights.
     */
    bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        uint8_t arithmetic_policy_codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot)
    {
        if (!d_A_int8 || !d_payload || !d_meta.primary || !d_C_fp32 || !d_scales_A_block)
            return false;
        if (N <= 0 || K <= 0 || (K % BLOCK_K) != 0)
            return false;
        if (d_meta.coded() && !::llaminar2::nativeQuantisedSuperblockCodable(codebook_id))
            return false;
        if ((codebook_id == 11 || codebook_id == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook ||
             d_meta.coded()) &&
            !d_meta.secondary)
            return false;
        if (!cudaNativeQuantisedGemvTuned_supportsCodebook(codebook_id))
            return false;
        if (!gemv_ctx)
            return false;

        cudaError_t err = cudaSetDevice(cuda_device_id);
        if (err != cudaSuccess)
            return false;

        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

        switch (codebook_id)
        {
#define LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_M1(CODEBOOK)                       \
        case CODEBOOK:                                                  \
            return dispatchCodebook<CODEBOOK>(                           \
                d_A_int8, d_payload, metadataPlanesForCodebook<CODEBOOK>(d_meta),     \
                d_C_fp32, d_scales_A_block, N, K, alpha, beta,          \
                d_C_existing, d_bias, gemv_ctx, rm_slot,                \
                arithmetic_policy_codebook_id,                         \
                cuda_device_id, cuda_stream)
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_M1);
#undef LLAMINAR_DISPATCH_CUDA_NATIVE_QUANTISED_M1
        default:
            return false;
        }
    }

    bool cudaNativeQuantisedGemvTuned_small_m_fp32(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int M,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot)
    {
        return cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
            d_A_int8,
            d_payload,
            d_meta,
            d_C_fp32,
            d_scales_A_block,
            M,
            N,
            K,
            alpha,
            beta,
            d_C_existing,
            d_bias,
            codebook_id,
            llaminar2::nativeQuantisedPolicyCodebook(codebook_id),
            cuda_device_id,
            stream,
            gemv_ctx,
            rm_slot);
    }

    /** Launch grouped physical decode under source-format arithmetic policy. */
    bool cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int M,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        uint8_t arithmetic_policy_codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot,
        const llaminar2::DeviceRowRange *row_range)
    {
        if (!d_A_int8 || !d_payload || !d_meta.primary || !d_C_fp32 || !d_scales_A_block)
            return false;
        if (M <= 0 || (M == 1 && (!row_range || !row_range->countOwner())) ||
            N <= 0 || K <= 0 || (K % BLOCK_K) != 0)
            return false;
        if (d_meta.coded() && !::llaminar2::nativeQuantisedSuperblockCodable(codebook_id))
            return false;
        if ((codebook_id == 11 || codebook_id == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook ||
             d_meta.coded()) &&
            !d_meta.secondary)
            return false;
        if (!cudaNativeQuantisedGemvTuned_supportsCodebook(codebook_id))
            return false;
        if (!gemv_ctx || !stream ||
            (row_range && row_range->physicalRows() != M))
            return false;

        cudaError_t err = cudaSetDevice(cuda_device_id);
        if (err != cudaSuccess)
            return false;

        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

        return llaminar2::dispatchProjectionRows(M,row_range,[&](auto rows) {
        return dispatchSmallMByCodebook(
            d_A_int8, d_payload, d_meta,
            d_C_fp32, d_scales_A_block, M, N, K, alpha, beta,
            d_C_existing, d_bias, codebook_id,
            arithmetic_policy_codebook_id, cuda_device_id,
            cuda_stream, gemv_ctx, rm_slot, rows);
        });
    }

    bool cudaNativeQuantisedInitIQGridTables_tuned()
    {
        return llaminar2::cuda_native_quantised::initIQGridTables();
    }

    // =====================================================================
    // Sweep config API — set/clear the global override that dispatchCodebook
    // reads to bypass heuristics during automated tuning sweeps.
    //
    // kernel_family: 0=WIDE, 1=KPAR, 2=DIRECT, 3=ROWPAR, 6=FUSED_KPAR
    // exact_kb: 0=generated occupancy policy, >0=one exact trainer schedule
    // force_two_phase is retained in corpus ABI v1 as an authenticated
    // invariant: both KPAR forms require 1 (ordered partials), others use 0.
    // The family, not this historical field, distinguishes shared/global publication.
    // =====================================================================
    void cudaNativeQuantisedGemvSweep_setConfig(
        int kernel_family, int tile_n, int cpt,
        int target_waves, int mkg, int max_kb,
        int exact_kb,
        int force_two_phase)
    {
        const bool kpar = kernel_family == 1 || kernel_family == 6;
        if ((kpar && force_two_phase != 1) ||
            (!kpar && force_two_phase != 0))
        {
            std::terminate();
        }
        g_sweep.active = true;
        g_sweep.kernel_family = kernel_family;
        g_sweep.tile_n = tile_n;
        g_sweep.cpt = cpt;
        g_sweep.target_waves = target_waves;
        g_sweep.mkg = mkg;
        g_sweep.max_kb = max_kb;
        g_sweep.exact_kb = exact_kb;
        g_sweep.force_two_phase = force_two_phase;
    }

    void cudaNativeQuantisedGemvSweep_clearConfig()
    {
        g_sweep.active = false;
        g_grouped_rows_override = 0;
        g_grouped_tensor_core_override = false;
    }

    /**
     * @brief Select one trainer-only grouped row-reuse instantiation.
     * @param rows_per_tile Exact compile-time row tile to benchmark.
     *
     * This does not activate the ordinary M1 sweep override: grouped verifier
     * calls must continue to inherit the generated public-M1 family, tile, and
     * K-partition schedule while varying only weight reuse across rows.
     */
    void cudaNativeQuantisedGemvSweep_setGroupedRows(int rows_per_tile)
    {
        g_grouped_rows_override = rows_per_tile;
    }

    /**
     * @brief Select the integer tensor-core grouped verifier candidate.
     * @param enabled Non-zero only inside the trainer's candidate scope.
     *
     * The low-level dispatcher additionally requires decode-equivalent verifier
     * mode and rejects an ordinary M1 sweep override. This function therefore
     * cannot silently alter the production route if a diagnostic scope leaks.
     */
    void cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride(int enabled)
    {
        g_grouped_tensor_core_override = enabled != 0;
    }

    bool cudaNativeQuantisedGemvSweep_isActive()
    {
        return g_sweep.active;
    }

    void cudaNativeQuantisedGemvTuned_clearStaticState()
    {
        // Row-major weight data is now owned by CUDAQuantisedGemmKernel::Impl
        // (per-weight) and KPAR partials are owned by CUDAGemvContext
        // (per-device).
        // Only sweep override needs clearing here.
        g_sweep.active = false;
        g_grouped_rows_override = 0;
        g_grouped_tensor_core_override = false;
    }

    // =================================================================
    // Context lifecycle — extern "C" create/destroy
    // =================================================================

    CUDAGemvContext *cudaGemvContext_create(int device_id)
    {
        auto *ctx = new (std::nothrow) CUDAGemvContext_();
        if (!ctx)
            return nullptr;
        ctx->device_id = device_id;
        return ctx;
    }

    void cudaGemvContext_destroy(CUDAGemvContext *ctx)
    {
        if (!ctx)
            return;
        delete ctx;
    }

    void cudaGemvContext_bindWorkspace(
        CUDAGemvContext *ctx,
        float *kpar_partials,
        size_t kpar_partials_bytes)
    {
        if (!ctx)
            return;
        ctx->kpar_partials = kpar_partials;
        ctx->kpar_capacity = kpar_partials_bytes / sizeof(float);
    }

    CUDARowMajorWeights *cudaRowMajorWeights_create(
        const uint8_t *d_payload_col,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta_col,
        int N, int K,
        int payload_bytes,
        uint8_t codebook_id,
        int device_id,
        void *stream)
    {
        cudaSetDevice(device_id);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const int K_blocks = K / BLOCK_K;

        auto *rm = new (std::nothrow) CUDARowMajorWeights_();
        if (!rm)
            return nullptr;
        rm->N = N;
        rm->K_blocks = K_blocks;
        rm->device_id = device_id;

        // Transpose payload (PB bytes per block)
        switch (payload_bytes)
        {
        case 6:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 6>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 8:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 8>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 9:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 9>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 12:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 12>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 13:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 13>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 2:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 2>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 4:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 4>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 16:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 16>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 20:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 20>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 24:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 24>(d_payload_col, N, K_blocks, device_id, s));
            break;
        case 32:
            rm->d_payload = reinterpret_cast<uint8_t *>(
                transposeBuffer<uint8_t, 32>(d_payload_col, N, K_blocks, device_id, s));
            break;
        default:
            delete rm;
            return nullptr;
        }
        if (!rm->d_payload)
        {
            delete rm;
            return nullptr;
        }

        namespace sb = ::llaminar2::native_quantised_superblock;
        auto *const backend = llaminar2::getCUDABackend();
        const auto release = [&]() {
            backend->free(rm->d_payload, device_id);
            if (rm->d_primary && rm->d_primary != rm->d_payload) backend->free(rm->d_primary, device_id);
            if (rm->d_secondary) backend->free(rm->d_secondary, device_id);
            if (rm->d_emins) backend->free(rm->d_emins, device_id);
            delete rm;
        };
        if (meta_col.coded() && !::llaminar2::nativeQuantisedSuperblockCodable(codebook_id))
        {
            llaminar2::getCUDABackend()->free(rm->d_payload, device_id);
            delete rm;
            return nullptr;
        }
        const bool coded = meta_col.coded();
        if (coded)
        {
            // Codes transpose like per-block words; the [S, N] superblock
            // plane transposes to [N, S], exactly rowMajorAddress()'s order.
            const int superblocks = static_cast<int>(
                sb::superblocksPerRow(static_cast<uint32_t>(K_blocks), meta_col.superblock_phase));
            // Code-in-payload formats read their codes from the transposed payload.
            rm->d_primary = sb::superblockCodeInPayload(codebook_id) ? static_cast<void *>(rm->d_payload)
                : static_cast<void *>(transposeCodes(reinterpret_cast<const uint8_t *>(meta_col.primary), N,
                      K_blocks, sb::superblockCodePlaneBits(codebook_id), meta_col.code_bit_shift, device_id, s));
            rm->d_secondary = sb::superblockFieldBytes(codebook_id) == 4
                ? static_cast<void *>(transposeBuffer<uint32_t, 4>(
                      static_cast<const uint32_t *>(meta_col.secondary), N, superblocks, device_id, s))
                : static_cast<void *>(transposeBuffer<uint16_t, 2>(
                      static_cast<const uint16_t *>(meta_col.secondary), N, superblocks, device_id, s));
            if (!rm->d_primary || !rm->d_secondary)
            {
                release();
                return nullptr;
            }
        }
        else
        {
            rm->d_primary = transposeBuffer<uint16_t, 2>(meta_col.primary, N, K_blocks, device_id, s);
            if (!rm->d_primary)
            {
                release();
                return nullptr;
            }
            if (meta_col.secondary)
            {
                rm->d_secondary = transposeBuffer<uint16_t, 2>(
                    static_cast<const uint16_t *>(meta_col.secondary), N, K_blocks, device_id, s);
                if (!rm->d_secondary)
                {
                    release();
                    return nullptr;
                }
            }
            if (meta_col.emins)
            {
                rm->d_emins = transposeBuffer<uint32_t, 4>(meta_col.emins, N, K_blocks, device_id, s);
                if (!rm->d_emins)
                {
                    release();
                    return nullptr;
                }
            }
        }
        rm->meta = {static_cast<const uint16_t *>(rm->d_primary), rm->d_secondary, rm->d_emins,
                    meta_col.superblock_phase, meta_col.representation, 0u};

        cudaStreamSynchronize(s);
        return rm;
    }

    CUDARowMajorWeights *cudaRowMajorWeights_createForCodebook(
        const uint8_t *d_payload_col,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta_col,
        int N,
        int K,
        uint8_t codebook_id,
        int device_id,
        void *stream)
    {
#define LLAMINAR_CREATE_CUDA_ROW_MAJOR(CODEBOOK)                         \
        case CODEBOOK:                                                   \
            return cudaRowMajorWeights_create(                           \
                d_payload_col, meta_col, N, K,                          \
                llaminar2::cuda_native_quantised::                       \
                    CodebookTraits<CODEBOOK>::payload_bytes,              \
                CODEBOOK, device_id, stream)
        switch (codebook_id)
        {
            LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(
                LLAMINAR_CREATE_CUDA_ROW_MAJOR);
        default:
            return nullptr;
        }
#undef LLAMINAR_CREATE_CUDA_ROW_MAJOR
    }

    bool cudaNativeQuantisedGemvTuned_policyRequiresRowMajor(
        uint8_t codebook_id,
        int N,
        int K)
    {
        for (const bool graph_captured : {false, true})
        {
            NativeGemvShape shape = NativeGemvShape::KPAR;
            GeneratedDispatchTuning tuning{};
            if (queryCachedGeneratedDispatch(
                    codebook_id,
                    graph_captured,
                    1,
                    N,
                    K,
                    shape,
                    tuning) &&
                shape == NativeGemvShape::ROWPAR)
            {
                return true;
            }
        }
        return false;
    }

    void cudaRowMajorWeights_destroy(CUDARowMajorWeights *rm)
    {
        if (!rm)
            return;
        cudaSetDevice(rm->device_id);
        auto *const backend = llaminar2::getCUDABackend();
        if (!backend)
        {
            /*
             * Releasing only the host handle would leak four device allocations
             * and conceal a broken backend lifetime.  This owner is destroyed
             * before backend teardown by construction; violating that order is
             * a fatal lifecycle defect, not a recoverable cleanup condition.
             */
            std::terminate();
        }
        // A code-in-payload view aliases its primary plane to the payload.
        if (rm->d_primary && rm->d_primary != rm->d_payload)
            backend->free(rm->d_primary, rm->device_id);
        if (rm->d_payload)
            backend->free(rm->d_payload, rm->device_id);
        if (rm->d_secondary)
            backend->free(rm->d_secondary, rm->device_id);
        if (rm->d_emins)
            backend->free(rm->d_emins, rm->device_id);
        delete rm;
    }
}

extern "C" void cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(int enabled)
{
    g_cuda_native_quantised_decode_equivalent_m1_config = enabled ? 1 : 0;
}

extern "C" int cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config()
{
    return g_cuda_native_quantised_decode_equivalent_m1_config;
}

extern "C" void cudaNativeQuantisedGemvTuned_setSerialPartitionN(int n)
{
    g_cuda_native_quantised_serial_partition_n = n;
}

extern "C" int cudaNativeQuantisedGemvTuned_getSerialPartitionN()
{
    return g_cuda_native_quantised_serial_partition_n;
}

#undef cudaNativeQuantisedGemvTuned_supportsCodebook
#undef cudaNativeQuantisedGemvTuned_queryGeneratedDispatch
#undef cudaNativeQuantisedGemvTuned_queryCompleteGeneratedDispatch
#undef cudaNativeQuantisedGemvTuned_queryGeneratedGroupedDispatch
#undef cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule
#undef cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs
#undef cudaNativeQuantisedGemvTuned_fp32
#undef cudaNativeQuantisedGemvTuned_fusedKpar_fp32
#undef cudaNativeQuantisedGemvTuned_fusedKpar_resources
#undef cudaNativeQuantisedGemvTuned_fp32_withPolicy
#undef cudaNativeQuantisedGemvTuned_small_m_fp32
#undef cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy
#undef cudaNativeQuantisedInitIQGridTables_tuned
#undef cudaNativeQuantisedGemvSweep_setConfig
#undef cudaNativeQuantisedGemvSweep_clearConfig
#undef cudaNativeQuantisedGemvSweep_setGroupedRows
#undef cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride
#undef cudaNativeQuantisedGemvSweep_isActive
#undef cudaNativeQuantisedGemvTuned_clearStaticState
#undef cudaGemvContext_create
#undef cudaGemvContext_destroy
#undef cudaGemvContext_bindWorkspace
#undef cudaRowMajorWeights_create
#undef cudaRowMajorWeights_createForCodebook
#undef cudaNativeQuantisedGemvTuned_policyRequiresRowMajor
#undef cudaRowMajorWeights_destroy
#undef cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config
#undef cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config
#undef cudaNativeQuantisedGemvTuned_setSerialPartitionN
#undef cudaNativeQuantisedGemvTuned_getSerialPartitionN
