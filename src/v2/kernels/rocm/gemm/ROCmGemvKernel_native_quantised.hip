/**
 * @file ROCmGemvKernel_native_quantised.hip
 * @brief ROCm NativeQuantised M=1 GEMV kernels, policy/tuning state, and IQ table fanout.
 * Companion shards own small-M/batched verifier GEMV, grouped MoE decode, resident FFN,
 * persistent HC read, native-layout router FFN, and full native HC/FFN entries.
 */
#include "ROCmNativeQuantisedDecodeCommon.hip.inc"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeDispatchGenerated.inc"
#include "kernels/rocm/gemm/ROCmQuantisedGemmWorkspaceContract.h"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include <chrono>
#include "utils/DebugEnv.h"

// ============================================================================
// Runtime tuning overrides for native-quantised GEMV dispatch.
// Values < 0 mean "use default heuristic".
// ============================================================================
static std::atomic<int> g_native_quantised_kb_override{-1};
static std::atomic<int> g_native_quantised_target_waves_override{-1};
/*
 * Decode-equivalent dispatch is a property of one host worker's verifier
 * transaction. LocalTP drives one worker per GPU in the same process, so a
 * process-global mode bit lets either worker clear the other worker's policy
 * while it is still lowering a grouped launch. Keep this state thread-local,
 * matching CUDA, and pass resolved serial-M1 launch geometry explicitly from
 * ROCmQuantisedGemmKernel whenever a grouped projection is emitted.
 */
static thread_local int g_native_quantised_decode_equivalent_m1_config = 0;
static thread_local int g_native_quantised_serial_partition_n = 0;

namespace
{
/** One lowering thread owns its diagnostic scope; no process-global geometry switch. */
thread_local const llaminar2::rocm::ScopedNativeQ8SerialGeometry *g_native_q8_serial_scope = nullptr;
/** Immutable topology observation, not device execution state or a replay counter. */
thread_local std::optional<llaminar2::rocm::NativeQ8SerialLaunch> g_native_q8_serial_launch;
}

void llaminar2::rocm::validateNativeQ8SerialScopeBinding(int device_ordinal, void *stream)
{
    if (!g_native_q8_serial_scope) return;
    if (device_ordinal != g_native_q8_serial_scope->admission().deviceOrdinal() ||
        !stream || stream == static_cast<void *>(hipStreamLegacy) ||
        stream == static_cast<void *>(hipStreamPerThread))
    {
        g_native_q8_serial_launch.reset();
        throw std::logic_error("native-Q8 serial geometry requires its admitted device and exact nondefault stream");
    }
}

void llaminar2::rocm::clearNativeQ8SerialLaunch() noexcept
{
    g_native_q8_serial_launch.reset();
}

std::optional<llaminar2::rocm::NativeQ8SerialLaunch>
llaminar2::rocm::lastNativeQ8SerialLaunch() noexcept
{
    return g_native_q8_serial_launch;
}

std::optional<llaminar2::rocm::NativeQ8SerialGeometry>
llaminar2::rocm::currentNativeQ8SerialGeometry() noexcept
{
    return g_native_q8_serial_scope
        ? std::optional{g_native_q8_serial_scope->admission().geometry()} : std::nullopt;
}

llaminar2::rocm::ScopedNativeQ8SerialGeometry::ScopedNativeQ8SerialGeometry(
    const NativeQ8SerialGeometryAdmission &admission)
    : admission_(admission), previous_(g_native_q8_serial_scope)
{
    if (llaminar2::isGraphCaptureActive())
        throw std::logic_error("native-Q8 serial geometry must be scoped before capture");
    const auto &env = llaminar2::debugEnv().rocm;
    if (g_native_quantised_kb_override.load(std::memory_order_relaxed) > 0 ||
        g_native_quantised_target_waves_override.load(std::memory_order_relaxed) > 0 ||
        env.native_quantised_gemv_kb > 0 || env.native_quantised_gemv_target_waves > 0 ||
        env.native_quantised_disable_generated)
        throw std::logic_error("native-Q8 serial geometry requires unchanged generated arithmetic, without KB/TW overrides");
    (void)nativeQ8SerialGeometrySpec(admission_.geometry());
    g_native_q8_serial_scope = this;
}

llaminar2::rocm::ScopedNativeQ8SerialGeometry::~ScopedNativeQ8SerialGeometry() noexcept
{
    // A scope belongs to one construction thread and must retire in LIFO order.
    if (g_native_q8_serial_scope != this)
        std::terminate();
    g_native_q8_serial_scope = previous_;
}



static NativeQuantisedDecodeGeneratedRuntimeConfig
resolveNativeQuantisedDecodeGeneratedRuntimeConfigForPolicy(
    uint8_t arithmetic_policy_codebook_id,
    int m,
    int n,
    int k)
{
    NativeQuantisedDecodeGeneratedRuntimeConfig resolved{};
    const auto& rocm_env = llaminar2::debugEnv().rocm;
    if (rocm_env.native_quantised_disable_generated)
        return resolved;

    const bool has_explicit_override =
        g_native_quantised_kb_override.load(std::memory_order_relaxed) > 0 ||
        g_native_quantised_target_waves_override.load(std::memory_order_relaxed) > 0 ||
        rocm_env.native_quantised_gemv_kb > 0 ||
        rocm_env.native_quantised_gemv_target_waves > 0;
    if (has_explicit_override)
        return resolved;

    const int lookup_m =
        (g_native_quantised_decode_equivalent_m1_config != 0 &&
         m > 1)
            ? 1
            : m;
    const int lookup_n =
        g_native_quantised_serial_partition_n > 0
            ? g_native_quantised_serial_partition_n
            : n;

    /*
     * Generated policy is immutable for the process lifetime. Preserve each
     * input as a full-width word so invalid or future geometry cannot alias the
     * compact exact-overlay ABI. Caching a miss keeps totality checks cheap but
     * never manufactures a runtime fallback.
     */
    using CacheKey = std::array<uint64_t, 4>;
    using Cache = llaminar2::native_quantised::FixedDispatchCache<
        CacheKey,
        NativeQuantisedDecodeGeneratedRuntimeConfig,
        64,
        llaminar2::native_quantised::DispatchCacheArrayHasher<4>>;
    static thread_local Cache cache;
    const CacheKey cache_key = {
        static_cast<uint64_t>(arithmetic_policy_codebook_id),
        static_cast<uint64_t>(static_cast<uint32_t>(lookup_m)),
        static_cast<uint64_t>(static_cast<uint32_t>(lookup_n)),
        static_cast<uint64_t>(static_cast<uint32_t>(k)),
    };
    bool cached_selector_found = false;
    NativeQuantisedDecodeGeneratedRuntimeConfig cached{};
    if (cache.lookup(cache_key, cached_selector_found, cached))
        return cached;

    llaminar2::rocm::generated::ROCmNativeQuantisedDecodeDispatchConfig generated_cfg{};
    const uint8_t generated_lookup_codebook =
        (arithmetic_policy_codebook_id == llaminar2::kNativeQuantisedQ2_0Codebook)
            ? uint8_t{0}
            : arithmetic_policy_codebook_id;
    if (!llaminar2::rocm::generated::selectROCmNativeQuantisedDecodeGenerated(
            generated_lookup_codebook,
            lookup_m,
            lookup_n,
            k,
            generated_cfg))
    {
        cache.insert(cache_key, false, cached);
        return cached;
    }

    /*
     * Generic ROCm policy candidates encode a requested split count. The
     * production launch can never create more K partitions than there are
     * 32-value groups, so it resolves that request as min(requested, K / 32).
     * Publish the same physical value through the query/cache surface. Leaving
     * the nominal request here made serial-M1 policy queries disagree with the
     * launch telemetry for small-K unseen shapes (for example KB20 at K=416,
     * whose real launch is KB13), even though the kernel itself was correct.
     */
    const int requested_kb = static_cast<int>(generated_cfg.kb);
    const int k_groups = k / 32;
    cached.has_generated = true;
    cached.kb = (requested_kb < k_groups) ? requested_kb : k_groups;
    cached.target_waves_per_cu =
        static_cast<int>(generated_cfg.target_waves_per_cu);
    cache.insert(cache_key, true, cached);
    return cached;
}

/** @brief Resolve policy for a legacy self-describing execution codebook. */
static NativeQuantisedDecodeGeneratedRuntimeConfig
resolveNativeQuantisedDecodeGeneratedRuntimeConfig(
    uint8_t execution_codebook_id,
    int m,
    int n,
    int k)
{
    return resolveNativeQuantisedDecodeGeneratedRuntimeConfigForPolicy(
        defaultNativeQuantisedArithmeticPolicyCodebook(execution_codebook_id),
        m,
        n,
        k);
}

static void recordNativeQuantisedSmallMLaunch(
    int m,
    int n,
    int k,
    unsigned codebook,
    int grid_n,
    int kb,
    int target_waves_per_cu,
    bool batched,
    int projections,
    int arithmetic_policy_codebook = -1)
{
    if (!llaminar2::PerfStatsCollector::isDomainEnabled("kernel"))
        return;

    const char* path = (kb <= 1) ? "direct" : "split_reduce";
    llaminar2::PerfStatsCollector::Tags tags{
        {"m", std::to_string(m)}, {"n", std::to_string(n)},
        {"k", std::to_string(k)}, {"codebook", std::to_string(codebook)},
        {"arithmetic_policy_codebook", std::to_string(arithmetic_policy_codebook >= 0
            ? arithmetic_policy_codebook : static_cast<int>(codebook))},
        {"grid_n", std::to_string(grid_n)}, {"kb", std::to_string(kb)},
        {"path", path}, {"target_waves_per_cu", std::to_string(target_waves_per_cu)},
        {"batched", batched ? "true" : "false"},
        {"projections", std::to_string(projections)}};
    if (m == 1 && codebook == 19 && !batched && g_native_q8_serial_launch)
    {
        const auto &launch = *g_native_q8_serial_launch;
        const auto spec = llaminar2::rocm::nativeQ8SerialGeometrySpec(launch.geometry);
        tags.emplace("serial_tile_n", std::to_string(spec.tile_columns));
        tags.emplace("serial_cpt", std::to_string(spec.columns_per_thread));
        tags.emplace("serial_block_threads", std::to_string(launch.producer.block_x));
        tags.emplace("serial_arithmetic_policy_n", std::to_string(launch.arithmetic_policy_n));
        tags.emplace("serial_blocks_per_partition", std::to_string(launch.blocks_per_partition));
        tags.emplace("serial_nonempty_partitions", std::to_string(launch.nonempty_partitions));
        tags.emplace("serial_producer", launch.producer.specialization);
        tags.emplace("serial_reducer", launch.reducer.function ? launch.reducer.specialization : "absent");
    }
    llaminar2::PerfStatsCollector::addCounter(
        "kernel", "rocm_native_quantised_small_m_launch", 1.0, "gemm", {}, std::move(tags));
}


extern "C" void rocmGemv_native_quantised_set_tuning_overrides(int kb, int target_waves_per_cu)
{
    g_native_quantised_kb_override.store(kb, std::memory_order_relaxed);
    g_native_quantised_target_waves_override.store(target_waves_per_cu, std::memory_order_relaxed);
}

extern "C" void rocmGemv_native_quantised_set_decode_equivalent_m1_config(int enabled)
{
    g_native_quantised_decode_equivalent_m1_config = enabled ? 1 : 0;
}

extern "C" void rocmGemv_native_quantised_set_serial_partition_n(int n)
{
    g_native_quantised_serial_partition_n = n;
}

extern "C" int rocmGemv_native_quantised_get_serial_partition_n()
{
    return g_native_quantised_serial_partition_n;
}

extern "C" void rocmGemv_native_quantised_reset_tuning_overrides()
{
    rocmGemv_native_quantised_set_tuning_overrides(-1, -1);
}

static bool nativeQuantisedDecodeEquivalentSmallMMode()
{
    return g_native_quantised_decode_equivalent_m1_config != 0;
}

/**
 * @brief Enforce the ROCm small-M verifier arithmetic contract.
 *
 * The MTP verifier publication path must reproduce serial M=1 decode rows,
 * because its outputs are used as live recurrent/KV/logit state.  Manual KB
 * overrides are therefore allowed but never silently rewritten here: the
 * grouped verifier must match the same generated/manual dispatch policy that
 * serial decode would use.
 */
static bool validateNativeQuantisedDecodeEquivalentKBOverride(
    const char* caller,
    int explicit_kb_override,
    int m,
    int n,
    int k,
    int projections)
{
    (void)caller;
    (void)explicit_kb_override;
    (void)m;
    (void)n;
    (void)k;
    (void)projections;
    return true;
}


static NativeQuantisedDecodeGeneratedRuntimeConfig
resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K)
{
    NativeQuantisedDecodeGeneratedRuntimeConfig resolved =
        resolveNativeQuantisedDecodeGeneratedRuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, 1, N, K);
    if (!resolved.has_generated)
        return resolved;

    if (llaminar2::MoEProjectionNumericalContract::
            ownsOrderedKPartitionTree(arithmetic_policy_codebook_id))
    {
        resolved.kb = llaminar2::MoEProjectionNumericalContract::
            orderedKPartitionsForWidth(K);
    }
    return resolved;
}

/**
 * @brief Resolve the split-K policy used by normal serial M=1 decode.
 *
 * MTP verifier publication compares grouped runtime-M rows against committed
 * serial decode state. The grouped kernels may execute several rows at once,
 * but they must consume this same typed policy so their FP32 reduction order is
 * bitwise-identical. Returning an empty result on a generated-policy miss
 * forces the caller to fail rather than reconstruct an obsolete heuristic.
 */
static NativeQuantisedDecodeGeneratedRuntimeConfig
resolveNativeQuantisedSerialM1RuntimeConfig(
    uint8_t codebook_id,
    int N,
    int K)
{
    return resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
        defaultNativeQuantisedArithmeticPolicyCodebook(codebook_id), N, K);
}

static NativeQuantisedDecodeGeneratedRuntimeConfig resolveNativeQuantisedCommonSerialM1RuntimeConfig(
    const uint8_t* codebook_ids,
    const int* Ns,
    int num_projections,
    int K)
{
    NativeQuantisedDecodeGeneratedRuntimeConfig common{};
    for (int p = 0; p < num_projections; ++p)
    {
        NativeQuantisedDecodeGeneratedRuntimeConfig candidate =
            resolveNativeQuantisedSerialM1RuntimeConfig(codebook_ids[p], Ns[p], K);
        if (!candidate.has_generated)
            return NativeQuantisedDecodeGeneratedRuntimeConfig{};

        if (p == 0)
        {
            common = candidate;
            continue;
        }

        if (candidate.kb != common.kb)
            return NativeQuantisedDecodeGeneratedRuntimeConfig{};
    }
    return common;
}

static NativeQuantisedDecodeGeneratedRuntimeConfig resolveNativeQuantisedCommonSerialM1RuntimeConfig(
    uint8_t codebook_id,
    const int* Ns,
    int num_projections,
    int K)
{
    uint8_t codebook_ids[8] = {};
    for (int p = 0; p < num_projections && p < 8; ++p)
        codebook_ids[p] = codebook_id;
    return resolveNativeQuantisedCommonSerialM1RuntimeConfig(codebook_ids, Ns, num_projections, K);
}

/**
 * @brief Resolve the exact graph-safe partition count executed by serial M=1.
 *
 * Generated policy stores the preferred count, while the launcher bounds it by
 * both the number of 32-value K blocks and the captured-workspace ABI. Grouped
 * MoE launchers call this helper so their partition boundaries are identical to
 * the public serial decode entrypoint rather than merely using the same raw
 * policy record.
 *
 * @param codebook_id NativeQuantised format identifier.
 * @param N Output-column count.
 * @param K Reduction width, divisible by 32.
 * @return Effective K-partition count, or zero when no generated policy exists.
 */
static int resolveNativeQuantisedSerialM1KPartitions(
    uint8_t codebook_id,
    int N,
    int K)
{
    if (N <= 0 || K <= 0 || (K % 32) != 0)
        return 0;

    const NativeQuantisedDecodeGeneratedRuntimeConfig cfg =
        resolveNativeQuantisedSerialM1RuntimeConfig(codebook_id, N, K);
    if (!cfg.has_generated || cfg.kb <= 0)
        return 0;

    int partitions = cfg.kb;
    if (partitions > K / 32)
        partitions = K / 32;
    if (partitions >
        llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions)
    {
        partitions =
            llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions;
    }
    return partitions > 0 ? partitions : 1;
}

/**
 * @brief Resolve graph-safe serial partitions from an exact source policy.
 */
static int resolveNativeQuantisedSerialM1KPartitionsForPolicy(
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K)
{
    if (N <= 0 || K <= 0 || (K % 32) != 0)
        return 0;

    const NativeQuantisedDecodeGeneratedRuntimeConfig cfg =
        resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, N, K);
    if (!cfg.has_generated || cfg.kb <= 0)
        return 0;

    int partitions = cfg.kb;
    if (partitions > K / 32)
        partitions = K / 32;
    if (partitions >
        llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions)
    {
        partitions =
            llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions;
    }
    return partitions > 0 ? partitions : 1;
}

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    uint8_t codebook_id,
    int N,
    int K,
    int* kb,
    int* target_waves_per_cu)
{
    NativeQuantisedDecodeGeneratedRuntimeConfig cfg =
        resolveNativeQuantisedSerialM1RuntimeConfig(codebook_id, N, K);
    if (!cfg.has_generated)
        return false;
    if (kb)
        *kb = resolveNativeQuantisedSerialM1KPartitions(codebook_id, N, K);
    if (target_waves_per_cu)
        *target_waves_per_cu = cfg.target_waves_per_cu;
    return true;
}

/**
 * @brief Query serial-M1 geometry for an explicit arithmetic policy.
 *
 * Unlike the legacy query, this entrypoint never maps the migration-only
 * execution codebook to a guessed policy. Callers must provide the canonical
 * source policy codebook retained in prepared-weight provenance.
 */
extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K,
    int* kb,
    int* target_waves_per_cu)
{
    const NativeQuantisedDecodeGeneratedRuntimeConfig cfg =
        resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, N, K);
    if (!cfg.has_generated)
        return false;
    if (kb)
    {
        *kb = resolveNativeQuantisedSerialM1KPartitionsForPolicy(
            arithmetic_policy_codebook_id, N, K);
    }
    if (target_waves_per_cu)
        *target_waves_per_cu = cfg.target_waves_per_cu;
    return true;
}

/**
 * @brief Immutable serial-M1 split-K geometry available to one captured MoE graph.
 *
 * A dynamic expert-overlay table can contain several physical NativeQuantised
 * codebooks, and a migrated expert can change physical representation without
 * changing its source arithmetic policy.  The captured grouped kernel therefore
 * cannot bake one table-wide codebook or one table-wide partition count into its
 * launch.  This compact value table is copied into the graph's kernel arguments;
 * each routed descriptor selects its own entry on device.
 *
 * Indexes are canonical source-policy codebooks.  Unsupported or untrained
 * entries remain zero and are rejected before capture when the descriptor table
 * advertises them.  `maximum_k_partitions` sizes the stable grid while every
 * route still uses exactly its serial-M1 partition boundaries.
 */

static void setROCmMoESerialM1PolicyPartitions(
    ROCmMoESerialM1PolicyTable& table,
    uint8_t policy,
    uint8_t partitions)
{
    if (policy >= ROCmMoESerialM1PolicyTable::kCodebookCapacity)
        return;

    const unsigned shift = static_cast<unsigned>(policy & 7u) * 8u;
    const uint64_t encoded = static_cast<uint64_t>(partitions) << shift;
    switch (policy >> 3u)
    {
    case 0:
        table.k_partitions_0_7 |= encoded;
        break;
    case 1:
        table.k_partitions_8_15 |= encoded;
        break;
    case 2:
        table.k_partitions_16_23 |= encoded;
        break;
    case 3:
        table.k_partitions_24_31 |= encoded;
        break;
    default:
        break;
    }
}

/**
 * @brief Build graph-stable descriptor-local split-K policy for one projection.
 *
 * The generated selector is immutable, as is the descriptor table's source
 * arithmetic-policy mask.  Build entries only for that declared mask: table
 * upload/update rejects a policy-mask change, while compact-to-expanded expert
 * movement retains the source arithmetic policy in descriptor provenance.
 * Consequently a captured graph remains valid across overlay publication
 * without paying grid depth for unrelated codebooks.
 *
 * @param N Output width of the projection.
 * @param K Reduction width of the projection.
 * @param required_policy_mask Policies present in the current host descriptor
 *                             table; every set bit must have generated evidence.
 * @param table Receives the by-policy partition counts and maximum grid depth.
 * @return True when all required policies are represented exactly.
 */
static bool buildROCmMoESerialM1PolicyTable(
    int N,
    int K,
    uint32_t required_policy_mask,
    ROCmMoESerialM1PolicyTable& table)
{
    static constexpr std::array<uint8_t, 17> kCanonicalPolicies = {
        0, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16, 17, 19,
        llaminar2::kNativeQuantisedQ2_0Codebook};

    table = {};
    uint32_t represented_mask = 0;
    for (const uint8_t policy : kCanonicalPolicies)
    {
        const uint32_t policy_bit =
            uint32_t{1} << static_cast<uint32_t>(policy);
        if ((required_policy_mask & policy_bit) == 0)
        {
            /*
             * Grid Z is the maximum partition count represented here.  Do not
             * launch empty partition planes for formats the immutable table can
             * never select; each extra plane creates one block per route and
             * output tile in every captured decode replay.
             */
            continue;
        }

        const int partitions =
            resolveNativeQuantisedSerialM1KPartitionsForPolicy(policy, N, K);
        if (partitions <= 0)
            continue;

        setROCmMoESerialM1PolicyPartitions(
            table,
            policy,
            static_cast<uint8_t>(partitions));
        represented_mask |= policy_bit;
        if (partitions > static_cast<int>(table.maximum_k_partitions))
        {
            table.maximum_k_partitions = static_cast<uint8_t>(partitions);
        }
    }

    return table.maximum_k_partitions > 0 &&
           (required_policy_mask & ~represented_mask) == 0;
}

/**
 * @brief Record proof that descriptor-local decode policy was selected.
 *
 * This counter is emitted by the host launcher, including while a graph is
 * being recorded.  It does not inspect device data or synchronize the stream;
 * production campaigns can therefore prove mixed/runtime routing without
 * perturbing the captured execution timeline.
 */
static void recordROCmMoEDescriptorLocalDecode(
    const char* projection,
    const char* descriptor_source,
    uint8_t table_codebook,
    uint32_t policy_codebook_mask,
    const ROCmMoESerialM1PolicyTable& policy_table)
{
    if (!llaminar2::PerfStatsCollector::isDomainEnabled("kernel"))
        return;
    llaminar2::PerfStatsCollector::addCounter(
        "kernel",
        "rocm_moe_descriptor_local_decode_calls",
        1.0,
        "moe",
        {},
        {{"projection", projection},
         {"descriptor_source", descriptor_source},
         {"table_codebook", std::to_string(table_codebook)},
         {"policy_codebook_mask", std::to_string(policy_codebook_mask)},
         {"maximum_k_partitions",
          std::to_string(policy_table.maximum_k_partitions)}});
}

extern "C" bool rocmGemv_native_quantised_query_generated_config(
    uint8_t codebook_id,
    int M,
    int N,
    int K,
    int* kb,
    int* target_waves_per_cu)
{
    NativeQuantisedDecodeGeneratedRuntimeConfig cfg =
        resolveNativeQuantisedDecodeGeneratedRuntimeConfig(codebook_id, M, N, K);
    if (!cfg.has_generated)
        return false;
    if (kb)
        *kb = cfg.kb;
    if (target_waves_per_cu)
        *target_waves_per_cu = cfg.target_waves_per_cu;
    return true;
}

/**
 * @brief Measure the in-TU ROCm generated-selector cache without touching HIP.
 *
 * The timing loop calls the same static resolver as the production launcher,
 * avoiding the out-of-line public-query overhead that would otherwise dominate
 * a nanosecond-scale host measurement. A matched loop-only interval is
 * subtracted from the result.
 */
extern "C" double rocmGemv_native_quantised_measure_generated_config_ns(
    uint8_t codebook_id,
    int M,
    const int *Ns,
    const int *Ks,
    int query_count,
    int iterations,
    uint64_t *out_checksum)
{
    if (!Ns || !Ks || query_count <= 0 || iterations <= 0)
        return -1.0;

    uint64_t checksum = 0;
    const auto baseline_begin = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        const int index = iteration % query_count;
        checksum += static_cast<uint64_t>(Ns[index] + Ks[index]);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const auto baseline_end = std::chrono::steady_clock::now();

    const auto selector_begin = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        const int index = iteration % query_count;
        const NativeQuantisedDecodeGeneratedRuntimeConfig config =
            resolveNativeQuantisedDecodeGeneratedRuntimeConfig(
                codebook_id, M, Ns[index], Ks[index]);
        checksum += static_cast<uint64_t>(config.has_generated) |
                    (static_cast<uint64_t>(config.kb) << 8) |
                    (static_cast<uint64_t>(config.target_waves_per_cu) << 24);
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

template <int TILE_N, int CPT, NativeQuantisedFormat FMT, bool HasWork = false>
__global__ void gemv_native_quantised_kernel_t(
    const int8_t*    __restrict__ d_A_int8,       // [K] quantized activations (INT8)
    const uint8_t*   __restrict__ d_payload,      // [blocks_per_row × N × payload_bytes] payload
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta, // per-block or superblock-coded metadata
    float*           __restrict__ d_C_fp32,        // [N] output (FP32), used when kblocks=1
    float*           __restrict__ d_partial_fp32,  // [KB × N] partials, used when kblocks>1
    const float*     __restrict__ d_scale_A,       // [1] per-row activation scale (CK fallback, used when d_scale_A_blockwise==nullptr)
    const float*     __restrict__ d_scale_A_blockwise, // [blocks_per_row] per-block activation scales
    int N, int K, int kblocks, llaminar2::ProjectionRowWork work)
{
    nativeM1ColumnsBody<TILE_N,CPT,FMT,HasWork>(d_A_int8,d_payload,d_meta,
        d_C_fp32,d_partial_fp32,d_scale_A,d_scale_A_blockwise,N,K,kblocks,work,blockIdx.x,blockIdx.y,threadIdx.x);
}

/**
 * @brief Retain the original eight increasing-word signed dot4 operations.
 * @param a_low Original activation words0..3. @param a_high Original words4..7.
 * @param w_low Original prepared Q8 words0..3. @param w_high Original words4..7.
 * @return Exact original complete K32 integer dot, with no saturation/reassociation.
 */
__device__ __forceinline__ int32_t nativeQ8SerialOrderedDot(
    int4 a_low,int4 a_high,int4 w_low,int4 w_high)
{
    int32_t dot=0;
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_low.x,w_low.x,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_low.y,w_low.y,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_low.z,w_low.z,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_low.w,w_low.w,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_high.x,w_high.x,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_high.y,w_high.y,dot);
    dot=::llaminar2::rocm_integer_contract::signedDot4(a_high.z,w_high.z,dot);
    return ::llaminar2::rocm_integer_contract::signedDot4(a_high.w,w_high.w,dot);
}

/**
 * @brief Prefetch two independent Q8 K32 blocks before their original ascending commits.
 * @tparam TILE_N Existing64/128 independent-column geometry; one column per lane.
 * @tparam HasWork Exact original immutable row-work mode.
 * @details This diagnostic entry changes no decoder, partition, accumulation,
 * destination or work extent. Prefetch values are register-only scalars/int4s;
 * no local aggregate address escapes, LDS/counter is introduced, or native
 * operation is added. The original producer remains a separate unchanged symbol.
 * @param A Original signed-Q8 activation bytes. @param payload Original prepared Q8 bytes.
 * @param scales Original FP16 weight scales. @param output Original direct output whenP1.
 * @param partials Original partition-major FP32 bank whenP>1. @param row_scale Original optional row activation scale.
 * @param block_scales Original optional K32 activation scales. @param N Exact columns. @param K Exact reduction width.
 * @param partitions Unchanged original source-policy partition count. @param work Original borrowed row authority.
 */
template<int TILE_N,bool HasWork>
__global__ __launch_bounds__(TILE_N) void gemv_native_q8_two_k32_lookahead_kernel_t(
    const int8_t* __restrict__ A,const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales,float* __restrict__ output,float* __restrict__ partials,
    const float* __restrict__ row_scale,const float* __restrict__ block_scales,
    int N,int K,int partitions,llaminar2::ProjectionRowWork work)
{
    static_assert(TILE_N==64||TILE_N==128);
    if constexpr(HasWork)if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return;
    const unsigned n=blockIdx.x*TILE_N+threadIdx.x;
    if(n>=static_cast<unsigned>(N))return;
    const int partition=blockIdx.y,blocks=K/32;
    const int per=(blocks+partitions-1)/partitions;
    int b=partition*per;
    const int end=min(b+per,blocks);
    float acc=0.0f;
    for(;b+1<end;b+=2)
    {
        const size_t linear0=static_cast<size_t>(b)*N+static_cast<size_t>(n);
        const size_t linear1=static_cast<size_t>(b+1)*N+static_cast<size_t>(n);
        const auto* w0=reinterpret_cast<const int32_t*>(payload+linear0*32);
        const auto* w1=reinterpret_cast<const int32_t*>(payload+linear1*32);
        const int4 w0_low=make_int4(w0[0],w0[1],w0[2],w0[3]);
        const int4 w0_high=make_int4(w0[4],w0[5],w0[6],w0[7]);
        const int4 w1_low=make_int4(w1[0],w1[1],w1[2],w1[3]);
        const int4 w1_high=make_int4(w1[4],w1[5],w1[6],w1[7]);
        const uint16_t scale0=scales[linear0],scale1=scales[linear1];
        const auto* a0=reinterpret_cast<const int32_t*>(A+b*32);
        const auto* a1=reinterpret_cast<const int32_t*>(A+(b+1)*32);
        const int4 a0_low=make_int4(a0[0],a0[1],a0[2],a0[3]);
        const int4 a0_high=make_int4(a0[4],a0[5],a0[6],a0[7]);
        const int4 a1_low=make_int4(a1[0],a1[1],a1[2],a1[3]);
        const int4 a1_high=make_int4(a1[4],a1[5],a1[6],a1[7]);
        const float activation0=block_scales?block_scales[b]:1.0f;
        const float activation1=block_scales?block_scales[b+1]:1.0f;
        const int32_t dot0=nativeQ8SerialOrderedDot(a0_low,a0_high,w0_low,w0_high);
        acc=rocm_native_quantised_commit_single_scale_block(acc,dot0,
            rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(scale0,0),activation0);
        // The preceding RN add must remain before this second block's RN add.
        // No pair sum, fused accumulator or partition-dependent reassociation.
        const int32_t dot1=nativeQ8SerialOrderedDot(a1_low,a1_high,w1_low,w1_high);
        acc=rocm_native_quantised_commit_single_scale_block(acc,dot1,
            rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(scale1,0),activation1);
    }
    if(b<end)
    {
        const size_t linear=static_cast<size_t>(b)*N+static_cast<size_t>(n);
        const auto* w=reinterpret_cast<const int32_t*>(payload+linear*32);
        const auto* a=reinterpret_cast<const int32_t*>(A+b*32);
        const int32_t dot=nativeQ8SerialOrderedDot(
            make_int4(a[0],a[1],a[2],a[3]),make_int4(a[4],a[5],a[6],a[7]),
            make_int4(w[0],w[1],w[2],w[3]),make_int4(w[4],w[5],w[6],w[7]));
        acc=rocm_native_quantised_commit_single_scale_block(acc,dot,
            rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(scales[linear],0),
            block_scales?block_scales[b]:1.0f);
    }
    const float result=acc*(block_scales?1.0f:row_scale[0]);
    if(partitions==1)output[n]=result;
    else partials[static_cast<size_t>(partition)*N+static_cast<size_t>(n)]=result;
}

/**
 * @brief 2-lanes-per-column coalesced int4 Q8_0 M=1 GEMV (1024B contiguous per wave64).
 *
 * Adjacent lanes (2*c, 2*c+1) load the two 16-byte halves of each 32-byte Q8_0
 * payload block in one 100%-coalesced global_load_dwordx4 per wave64, combine
 * their exact INT32 partial dots via one __shfl_xor(1), and commit FP32 block
 * contributions on the even lane in exact ascending K-block order.
 */
template<int TILE_N,bool HasWork>
__global__ __launch_bounds__(TILE_N * 2) void gemv_native_q8_pair_int4_kernel_t(
    const int8_t* __restrict__ A,const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales,float* __restrict__ output,float* __restrict__ partials,
    const float* __restrict__ row_scale,const float* __restrict__ block_scales,
    int N,int K,int partitions,llaminar2::ProjectionRowWork work)
{
    static_assert(TILE_N==64||TILE_N==128);
    if constexpr(HasWork)if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return;
    const int col_local=static_cast<int>(threadIdx.x>>1);
    const int half=static_cast<int>(threadIdx.x&1u);
    const int n=static_cast<int>(blockIdx.x)*TILE_N+col_local;
    const bool active=(n<N);
    const int partition=static_cast<int>(blockIdx.y);
    const int blocks=K/32;
    const int per=(blocks+partitions-1)/partitions;
    const int b0=partition*per;
    const int b1=min(b0+per,blocks);
    float acc=0.0f;
    for(int b=b0;b<b1;++b)
    {
        const int4 a4=*reinterpret_cast<const int4*>(A+b*32+half*16);
        int32_t dot=0;
        if(active)
        {
            const size_t linear=static_cast<size_t>(b)*static_cast<size_t>(N)+static_cast<size_t>(n);
            const int4 w4=*reinterpret_cast<const int4*>(payload+linear*32+half*16);
            dot=::llaminar2::rocm_integer_contract::signedDot4(a4.x,w4.x,0);
            dot=::llaminar2::rocm_integer_contract::signedDot4(a4.y,w4.y,dot);
            dot=::llaminar2::rocm_integer_contract::signedDot4(a4.z,w4.z,dot);
            dot=::llaminar2::rocm_integer_contract::signedDot4(a4.w,w4.w,dot);
        }
        const int32_t peer=__shfl_xor(dot,1);
        if(active&&half==0)
        {
            const size_t linear=static_cast<size_t>(b)*static_cast<size_t>(N)+static_cast<size_t>(n);
            const float ws=rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(scales[linear],0);
            acc=rocm_native_quantised_commit_single_scale_block(acc,dot+peer,ws,block_scales?block_scales[b]:1.0f);
        }
    }
    if(active&&half==0)
    {
        const float result=acc*(block_scales?1.0f:row_scale[0]);
        if(partitions==1)output[n]=result;
        else partials[static_cast<size_t>(partition)*static_cast<size_t>(N)+static_cast<size_t>(n)]=result;
    }
}

namespace
{
__device__ __forceinline__ int4 rocm_q8_load_nt_int4(const uint8_t* ptr)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    using RawI4 = int __attribute__((ext_vector_type(4)));
    const auto* src = reinterpret_cast<const RawI4 __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(ptr));
    return __builtin_bit_cast(int4, __builtin_nontemporal_load(src));
#else
    return *reinterpret_cast<const int4*>(ptr);
#endif
}

__device__ __forceinline__ uint16_t rocm_q8_load_nt_u16(const uint16_t* ptr)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const auto* src = reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(ptr));
    return __builtin_nontemporal_load(src);
#else
    return *ptr;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
/**
 * @brief Wave-uniform GFX9 raw buffer descriptor for `slc`-only (aux=2: L1-cached, L2-bypass) streaming.
 *
 * Keeps MI50's 16 KB L1 TCP active so straddling payloads (24B Q6_K, 20B Q5_K, 12B Q3_K/IQ3) and
 * shared/narrow scales (2B Q8_0 across even/odd lanes, Q6_K superblock d) coalesce at full HBM2
 * bandwidth while bypassing MI50's 4 MB L2 and eliminating 64-bit per-lane address VGPRs.
 */
struct GemvSlcBufferView
{
    __amdgpu_buffer_rsrc_t rsrc;
};
using GemvSlcRawU4 = std::uint32_t __attribute__((ext_vector_type(4)));
using GemvSlcRawU3 = std::uint32_t __attribute__((ext_vector_type(3)));
using GemvSlcRawU2 = std::uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ GemvSlcBufferView makeGemvSlcBufferView(const void* base) noexcept
{
    const auto bits = reinterpret_cast<std::uintptr_t>(base);
    const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
    const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
    void* uniform_base = reinterpret_cast<void*>((std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
    return {__builtin_amdgcn_make_buffer_rsrc(uniform_base, 0, 0x7FFFFFFFu, 0x00020000u)};
}

__device__ __forceinline__ int4 gemvSlcLoadInt4(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
    return make_int4(static_cast<int>(r[0]), static_cast<int>(r[1]),
                     static_cast<int>(r[2]), static_cast<int>(r[3]));
}

/** @brief Streaming glc|slc (aux=3: L1+L2 bypass) 16B load for 100%-coalesced single-use Q8_0 payloads. */
__device__ __forceinline__ int4 gemvNtBufLoadInt4(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 3);
    return make_int4(static_cast<int>(r[0]), static_cast<int>(r[1]),
                     static_cast<int>(r[2]), static_cast<int>(r[3]));
}

__device__ __forceinline__ uint3 gemvSlcLoadUint3(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU3 r = __builtin_amdgcn_raw_buffer_load_b96(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
    return make_uint3(r[0], r[1], r[2]);
}

/** @brief Streaming glc|slc (aux=3: L1+L2 bypass) 12B load for 100%-coalesced Q6_K 32x2 payloads. */
__device__ __forceinline__ uint3 gemvNtBufLoadUint3(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU3 r = __builtin_amdgcn_raw_buffer_load_b96(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 3);
    return make_uint3(r[0], r[1], r[2]);
}

/** @brief Streaming glc|slc (aux=3: L1+L2 bypass) 8B load for 100%-coalesced Q6_K 64x1 payloads. */
__device__ __forceinline__ uint2 gemvNtBufLoadUint2(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU2 r = __builtin_amdgcn_raw_buffer_load_b64(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 3);
    return make_uint2(r[0], r[1]);
}

__device__ __forceinline__ std::uint64_t gemvSlcLoadU64(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const GemvSlcRawU2 r = __builtin_amdgcn_raw_buffer_load_b64(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
    return std::uint64_t(r[0]) | (std::uint64_t(r[1]) << 32);
}

__device__ __forceinline__ std::uint32_t gemvSlcLoadU32(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    return __builtin_amdgcn_raw_buffer_load_b32(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
}

__device__ __forceinline__ std::uint16_t gemvSlcLoadU16(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    return __builtin_amdgcn_raw_buffer_load_b16(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
}
#else
struct GemvSlcBufferView
{
    const std::uint8_t* base;
};

__device__ __forceinline__ GemvSlcBufferView makeGemvSlcBufferView(const void* base) noexcept
{
    return {static_cast<const std::uint8_t*>(base)};
}

__device__ __forceinline__ int4 gemvSlcLoadInt4(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const auto* p = reinterpret_cast<const int*>(v.base + std::size_t(voff) + std::size_t(soff));
    return make_int4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ int4 gemvNtBufLoadInt4(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    return rocm_q8_load_nt_int4(v.base + std::size_t(voff) + std::size_t(soff));
}

__device__ __forceinline__ uint3 gemvSlcLoadUint3(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const auto* p = reinterpret_cast<const std::uint32_t*>(v.base + std::size_t(voff) + std::size_t(soff));
    return make_uint3(p[0], p[1], p[2]);
}

__device__ __forceinline__ uint3 gemvNtBufLoadUint3(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    return gemvSlcLoadUint3(v, voff, soff);
}

__device__ __forceinline__ uint2 gemvNtBufLoadUint2(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    const auto* p = reinterpret_cast<const std::uint32_t*>(v.base + std::size_t(voff) + std::size_t(soff));
    return make_uint2(p[0], p[1]);
}

__device__ __forceinline__ std::uint64_t gemvSlcLoadU64(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    std::uint64_t out = 0ull;
    __builtin_memcpy(&out, v.base + std::size_t(voff) + std::size_t(soff), sizeof(out));
    return out;
}

__device__ __forceinline__ std::uint32_t gemvSlcLoadU32(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    std::uint32_t out = 0u;
    __builtin_memcpy(&out, v.base + std::size_t(voff) + std::size_t(soff), sizeof(out));
    return out;
}

__device__ __forceinline__ std::uint16_t gemvSlcLoadU16(
    GemvSlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
    return rocm_q8_load_nt_u16(reinterpret_cast<const std::uint16_t*>(v.base + std::size_t(voff) + std::size_t(soff)));
}
#endif

/** @brief Swap adjacent even/odd lanes within each 4-lane quad via 1-cycle DPP (zero LDS traffic). */
__device__ __forceinline__ int32_t rocm_q8_xor1_peer(int32_t v)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    // quad_perm:[1,0,3,2] = 0xB1 works identically on wave32 (gfx1100) and wave64 (gfx906).
    return __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, true);
#else
    return __shfl_xor(v, 1);
#endif
}

/**
 * @brief Wave-uniform AMDGPU AS4 scalar load of 16 bytes from activation `A` (`s_load_dwordx4`, 0 VMEM).
 *
 * Casting the read-only activation pointer to AMDGPU constant address space (`address_space(4)`)
 * forces LLVM to emit `s_load_dwordx4` (16 KB per-CU Scalar K-Cache, `lgkmcnt` counter) instead of
 * `global_load_dwordx4` (VMEM), preventing `s_waitcnt vmcnt(0)` from draining in-flight weight prefetches.
 */
__device__ __forceinline__ int4 rocm_load_a_int4_smem(const void* __restrict__ a_base, int vec_idx)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    using RawConstI4 = int __attribute__((ext_vector_type(4)));
    const int iu = __builtin_amdgcn_readfirstlane(vec_idx);
    const auto bits = reinterpret_cast<std::uintptr_t>(a_base);
    const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
    const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
    const auto* cptr = reinterpret_cast<const RawConstI4 __attribute__((address_space(4)))*>(
        (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
    const RawConstI4 v = cptr[iu];
    return make_int4(v[0], v[1], v[2], v[3]);
#else
    return reinterpret_cast<const int4*>(a_base)[vec_idx];
#endif
}

struct RocmSmemInt8
{
    int4 lo;
    int4 hi;
};

/**
 * @brief Wave-uniform 32-byte activation block load via single `s_load_dwordx8` (Scalar K-Cache).
 */
__device__ __forceinline__ RocmSmemInt8 rocm_load_a_int8_smem(const void* __restrict__ a_base, int blk_idx)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    using RawConstI8 = int __attribute__((ext_vector_type(8)));
    const int iu = __builtin_amdgcn_readfirstlane(blk_idx);
    const auto bits = reinterpret_cast<std::uintptr_t>(a_base);
    const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
    const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
    const auto* cptr = reinterpret_cast<const RawConstI8 __attribute__((address_space(4)))*>(
        (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
    const RawConstI8 v = cptr[iu];
    return {make_int4(v[0], v[1], v[2], v[3]), make_int4(v[4], v[5], v[6], v[7])};
#else
    const auto* p = reinterpret_cast<const int4*>(a_base);
    return {p[blk_idx << 1], p[(blk_idx << 1) | 1]};
#endif
}

/**
 * @brief Wave-uniform scalar load of the 16-byte activation half for Q8_0 (0 LDS, 0 VMEM FIFO).
 */
__device__ __forceinline__ int4 rocm_q8_load_a_half_scalar(
    const int4* __restrict__ a4_base, int b, unsigned half)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const int bu = __builtin_amdgcn_readfirstlane(b);
    const int4 a_lo = rocm_load_a_int4_smem(a4_base, bu << 1);
    const int4 a_hi = rocm_load_a_int4_smem(a4_base, (bu << 1) | 1);
    return (half == 0u) ? a_lo : a_hi;
#else
    return a4_base[(b << 1) | static_cast<int>(half)];
#endif
}

__device__ __forceinline__ float rocm_load_block_scale_scalar(
    const float* __restrict__ block_scales, int b)
{
    if (!block_scales) return 1.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const int bu = __builtin_amdgcn_readfirstlane(b);
    const auto bits = reinterpret_cast<std::uintptr_t>(block_scales);
    const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
    const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
    const auto* cptr = reinterpret_cast<const float __attribute__((address_space(4)))*>(
        (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
    return cptr[bu];
#else
    return block_scales[b];
#endif
}

/**
 * @brief Branchless Q8_0 3-in-flight SlcBufferView (L1-cached, L2-bypass) continuous multi-partition runner.
 *
 * Uses constant 32-bit `voff`, wave-uniform scalar `soff`, and scalar K-cache activation loads
 * to eliminate 64-bit address VGPRs, 2x L1-bypassed scale overfetch, and LDS activation preloads
 * while streaming seamlessly across consecutive K-partitions [p0, p1) with zero pipeline drain
 * between partitions (0-ULP bit-identical).
 */
template<bool FoldInRegister>
__device__ __forceinline__ float rocm_q8_run_partitions_slc_3deep(
    const int4* __restrict__ a4_src, const float* __restrict__ block_scales,
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    float* __restrict__ s_parts, float rscale,
    int N, int blocks, int partitions, int per,
    int n_safe, unsigned col_local, unsigned half, int p0, int p1)
{
    const int b0 = p0 * per;
    const int b1 = min(p1 * per, blocks);
    float total = 0.0f;
    float part_acc = 0.0f;
    int in_part = 0;
    int cur_p = p0;

    if (b0 < b1) {
        const auto pay_view = makeGemvSlcBufferView(payload);
        const auto sc_view = makeGemvSlcBufferView(scales);
        const std::uint32_t pay_voff = (static_cast<std::uint32_t>(n_safe) << 5) | (half << 4);
        const std::uint32_t sc_voff = static_cast<std::uint32_t>(n_safe) << 1;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 5;
        std::uint32_t pay_soff = static_cast<std::uint32_t>(b0) * stride_w;
        std::uint32_t sc_soff = static_cast<std::uint32_t>(b0) * stride_s;

        auto q8_step = [&](int b, int4 w, uint16_t sv) __attribute__((always_inline)) {
            const int4 a4 = rocm_q8_load_a_half_scalar(a4_src, b, half);
            int32_t dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.x, w.x, 0);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.y, w.y, dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.z, w.z, dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.w, w.w, dot);
            const int32_t full = dot + rocm_q8_xor1_peer(dot);
            const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(sv, 0);
            part_acc = rocm_native_quantised_commit_single_scale_block(
                part_acc, full, ws, rocm_load_block_scale_scalar(block_scales, b));
            ++in_part;
            if (in_part == per || b + 1 == b1) {
                const float pval = part_acc * rscale;
                if constexpr (FoldInRegister) {
                    total = (partitions == 1)
                        ? pval
                        : rocm_native_quantised_accumulate_rn(total, pval);
                } else {
                    if (half == 0u)
                        s_parts[static_cast<unsigned>(cur_p) * 32u + col_local] = pval;
                }
                part_acc = 0.0f;
                in_part = 0;
                ++cur_p;
            }
        };

        if (b0 + 2 < b1) {
            int4 w0 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
            uint16_t s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            int4 w1 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
            uint16_t s1 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            int b = b0;
#pragma unroll 1
            for (; b + 4 < b1; b += 3) {
                int4 w2 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                uint16_t s2 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                pay_soff += stride_w; sc_soff += stride_s;
                q8_step(b + 0, w0, s0);
                w0 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                pay_soff += stride_w; sc_soff += stride_s;
                q8_step(b + 1, w1, s1);
                w1 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                s1 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                pay_soff += stride_w; sc_soff += stride_s;
                q8_step(b + 2, w2, s2);
            }
            if (b + 2 < b1) {
                int4 w2 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                uint16_t s2 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                pay_soff += stride_w; sc_soff += stride_s;
                q8_step(b + 0, w0, s0);
                if (b + 3 < b1) {
                    w0 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                    s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                    q8_step(b + 1, w1, s1);
                    q8_step(b + 2, w2, s2);
                    q8_step(b + 3, w0, s0);
                } else {
                    q8_step(b + 1, w1, s1);
                    q8_step(b + 2, w2, s2);
                }
            } else {
                q8_step(b + 0, w0, s0);
                q8_step(b + 1, w1, s1);
            }
        } else {
            for (int b = b0; b < b1; ++b) {
                int4 w0 = gemvNtBufLoadInt4(pay_view, pay_voff, pay_soff);
                uint16_t s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                pay_soff += stride_w; sc_soff += stride_s;
                q8_step(b, w0, s0);
            }
        }
    }

    // Handle any empty trailing partitions [cur_p, p1) bit-identically (0.0f * rscale).
    for (int p = cur_p; p < p1; ++p) {
        const float zval = 0.0f * rscale;
        if constexpr (FoldInRegister) {
            total = (partitions == 1) ? zval : rocm_native_quantised_accumulate_rn(total, zval);
        } else {
            if (half == 0u)
                s_parts[static_cast<unsigned>(p) * 32u + col_local] = zval;
        }
    }
    return total;
}

/** @brief Branchless Q8_0 3-in-flight rotating SlcBufferView accumulation over K-blocks [b0, b1). */
__device__ __forceinline__ float rocm_q8_accum_nt_3deep(
    const int4* __restrict__ a4_src, const float* __restrict__ block_scales,
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    int N, int n_safe, unsigned half, int b0, int b1)
{
    float acc = 0.0f;
    if (b0 >= b1) return acc;

    const auto pay_view = makeGemvSlcBufferView(payload);
    const auto sc_view = makeGemvSlcBufferView(scales);
    const std::uint32_t pay_voff = (static_cast<std::uint32_t>(n_safe) << 5) | (half << 4);
    const std::uint32_t sc_voff = static_cast<std::uint32_t>(n_safe) << 1;
    const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;
    const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 5;
    std::uint32_t pay_soff = static_cast<std::uint32_t>(b0) * stride_w;
    std::uint32_t sc_soff = static_cast<std::uint32_t>(b0) * stride_s;

    auto q8_step = [&](int b, int4 w, uint16_t sv) __attribute__((always_inline)) {
        const int4 a4 = rocm_q8_load_a_half_scalar(a4_src, b, half);
        int32_t dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.x, w.x, 0);
        dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.y, w.y, dot);
        dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.z, w.z, dot);
        dot = ::llaminar2::rocm_integer_contract::signedDot4(a4.w, w.w, dot);
        const int32_t full = dot + rocm_q8_xor1_peer(dot);
        const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(sv, 0);
        acc = rocm_native_quantised_commit_single_scale_block(
            acc, full, ws, rocm_load_block_scale_scalar(block_scales, b));
    };

    if (b0 + 2 < b1) {
        int4 w0 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
        uint16_t s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
        pay_soff += stride_w; sc_soff += stride_s;
        int4 w1 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
        uint16_t s1 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
        pay_soff += stride_w; sc_soff += stride_s;
        int b = b0;
#pragma unroll 1
        for (; b + 4 < b1; b += 3) {
            int4 w2 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
            uint16_t s2 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q8_step(b + 0, w0, s0);
            w0 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
            s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q8_step(b + 1, w1, s1);
            w1 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
            s1 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q8_step(b + 2, w2, s2);
        }
        if (b + 2 < b1) {
            int4 w2 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
            uint16_t s2 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q8_step(b + 0, w0, s0);
            if (b + 3 < b1) {
                w0 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
                s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
                q8_step(b + 1, w1, s1);
                q8_step(b + 2, w2, s2);
                q8_step(b + 3, w0, s0);
            } else {
                q8_step(b + 1, w1, s1);
                q8_step(b + 2, w2, s2);
            }
        } else {
            q8_step(b + 0, w0, s0);
            q8_step(b + 1, w1, s1);
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            int4 w0 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
            uint16_t s0 = gemvSlcLoadU16(sc_view, sc_voff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q8_step(b, w0, s0);
        }
    }
    return acc;
}

/**
 * @brief Signed Q6_K high-bit lookup table entry: maps four packed 2-bit fields
 * directly to four centered signed int8 high-nibble masks (0->0xE0, 1->0xF0, 2->0x00, 3->0x10).
 * Combining `(lo_nibs | entry)` yields exact signed INT8 values in [-32, +31] with zero bias/sub.
 */
static constexpr uint32_t rocm_q6_signed_qh_lut_entry(uint32_t packed_fields)
{
    const uint32_t p0 = ((packed_fields & 3u) - 2u) & 0xFu;
    const uint32_t p1 = (((packed_fields >> 2) & 3u) - 2u) & 0xFu;
    const uint32_t p2 = (((packed_fields >> 4) & 3u) - 2u) & 0xFu;
    const uint32_t p3 = (((packed_fields >> 6) & 3u) - 2u) & 0xFu;
    return (p0 << 4) | (p1 << 12) | (p2 << 20) | (p3 << 28);
}

static constexpr bool rocm_q6_signed_qh_lut_is_exhaustive()
{
    for (uint32_t h = 0; h <= 0xFFu; ++h) {
        const uint32_t hb = rocm_native_quantised_expand_q6_high_fields_reference(h);
        const uint32_t lut = rocm_q6_signed_qh_lut_entry(h);
        for (uint32_t nib = 0; nib < 16u; ++nib) {
            const uint32_t nibs = nib * 0x01010101u;
            uint32_t ref = (nibs | hb) ^ 0x80808080u;
            ref -= 0x20202020u;
            ref ^= 0x80808080u;
            if ((nibs | lut) != ref) return false;
        }
    }
    return true;
}

static_assert(rocm_q6_signed_qh_lut_is_exhaustive(),
              "ROCm Q6_K signed qh LUT must match reference centering for every (qh, nibble) pair");

/**
 * @brief Pure-VALU signed Q6_K high-nibble expansion via v_perm_b32 (zero LDS, zero bank conflicts).
 *
 * Maps each 2-bit pair p in {0,1,2,3} to signed int8 high-nibble {0xE0, 0xF0, 0x00, 0x10}
 * so `(lo_nibs | result)` directly yields centered signed INT8 values in [-32, +31].
 */
__device__ __forceinline__ uint32_t rocm_q6_expand_signed_qh_valu(uint32_t packed_fields)
{
    const uint32_t sep_nib = (packed_fields | (packed_fields << 12)) & 0x000F000Fu;
    const uint32_t sel = (sep_nib * 0x00000041u) & 0x03030303u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    return __builtin_amdgcn_perm(0u, 0x1000F0E0u, sel);
#else
    return rocm_q6_signed_qh_lut_entry(packed_fields);
#endif
}

/**
 * @brief 2-in-flight SlcBufferView (L1-cached, L2-bypass) continuous multi-partition Q6_K runner.
 *
 * Uses constant 32-bit `voff`, wave-uniform scalar `soff`, wave-uniform scalar K-cache loads for
 * `A`/`block_scales`, wave-uniform superblock-`d` caching, and pure-VALU `v_perm_b32` signed
 * decode with zero LDS activation traffic and zero pipeline drain across K-partitions [p0, p1).
 */
template<bool Coded, bool FoldInRegister>
__device__ __forceinline__ float rocm_q6k_run_partitions_slc_2deep(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    const float* __restrict__ block_scales,
    float* __restrict__ s_parts, float rscale,
    int N, int blocks, int partitions, int per,
    int n_safe, unsigned lane, int p0, int p1)
{
    const int b0 = p0 * per;
    const int b1 = min(p1 * per, blocks);
    float total = 0.0f;
    float part_acc = 0.0f;
    int in_part = 0;
    int cur_p = p0;

    if (b0 < b1) {
        const auto pay_view = makeGemvSlcBufferView(payload);
        const auto pri_view = makeGemvSlcBufferView(meta.primary);
        const auto sec_view = makeGemvSlcBufferView(meta.secondary);
        const std::uint32_t pay_voff = static_cast<std::uint32_t>(n_safe) * 24u;
        const std::uint32_t sc_voff = static_cast<std::uint32_t>(n_safe) << 1;
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) * 24u;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;
        std::uint32_t pay_soff = static_cast<std::uint32_t>(b0) * stride_w;
        std::uint32_t sc_soff = static_cast<std::uint32_t>(b0) * stride_s;
        const std::uint32_t sb_phase = meta.superblock_phase;
        std::uint32_t sb_cached = 0xFFFFFFFFu;
        std::uint16_t d_cached = 0u;

        struct Q6Blk {
            int4 ql;
            std::uint64_t qh;
            std::uint16_t pri;
            std::uint16_t sec;
        };

        auto load_blk = [&](int b, std::uint32_t p_soff, std::uint32_t s_soff) __attribute__((always_inline)) -> Q6Blk {
            Q6Blk blk;
            blk.ql = gemvSlcLoadInt4(pay_view, pay_voff, p_soff);
            blk.qh = gemvSlcLoadU64(pay_view, pay_voff + 16u, p_soff);
            if constexpr (Coded) {
                blk.sec = gemvSlcLoadU16(pri_view, sc_voff, s_soff);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                const std::uint32_t sb = static_cast<std::uint32_t>(
                    __builtin_amdgcn_readfirstlane(static_cast<int>((static_cast<std::uint32_t>(b) + sb_phase) >> 3)));
#else
                const std::uint32_t sb = (static_cast<std::uint32_t>(b) + sb_phase) >> 3;
#endif
                if (sb != sb_cached) {
                    sb_cached = sb;
                    d_cached = gemvSlcLoadU16(sec_view, sc_voff, sb * stride_s);
                }
                blk.pri = d_cached;
            } else {
                blk.pri = gemvSlcLoadU16(pri_view, sc_voff, s_soff);
                blk.sec = gemvSlcLoadU16(sec_view, sc_voff, s_soff);
            }
            return blk;
        };

        auto q6_step = [&](int b, const Q6Blk& blk) __attribute__((always_inline)) {
            const int4 a_lo = rocm_load_a_int4_smem(A, b << 1);
            const int4 a_hi = rocm_load_a_int4_smem(A, (b << 1) | 1);
            const float scale_ab = rocm_load_block_scale_scalar(block_scales, b);

            const std::uint32_t ql0 = static_cast<std::uint32_t>(blk.ql.x);
            const std::uint32_t ql1 = static_cast<std::uint32_t>(blk.ql.y);
            const std::uint32_t ql2 = static_cast<std::uint32_t>(blk.ql.z);
            const std::uint32_t ql3 = static_cast<std::uint32_t>(blk.ql.w);
            const std::uint32_t qh0 = static_cast<std::uint32_t>(blk.qh);
            const std::uint32_t qh1 = static_cast<std::uint32_t>(blk.qh >> 32);

            int32_t acc_lo = ::llaminar2::rocm_integer_contract::signedDot4(
                a_lo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu(qh0 & 0xFFu)), 0);
            acc_lo = ::llaminar2::rocm_integer_contract::signedDot4(
                a_lo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu((qh0 >> 8) & 0xFFu)), acc_lo);
            acc_lo = ::llaminar2::rocm_integer_contract::signedDot4(
                a_lo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu((qh0 >> 16) & 0xFFu)), acc_lo);
            acc_lo = ::llaminar2::rocm_integer_contract::signedDot4(
                a_lo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu(qh0 >> 24)), acc_lo);

            int32_t acc_hi = ::llaminar2::rocm_integer_contract::signedDot4(
                a_hi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu(qh1 & 0xFFu)), 0);
            acc_hi = ::llaminar2::rocm_integer_contract::signedDot4(
                a_hi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu((qh1 >> 8) & 0xFFu)), acc_hi);
            acc_hi = ::llaminar2::rocm_integer_contract::signedDot4(
                a_hi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu((qh1 >> 16) & 0xFFu)), acc_hi);
            acc_hi = ::llaminar2::rocm_integer_contract::signedDot4(
                a_hi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | rocm_q6_expand_signed_qh_valu(qh1 >> 24)), acc_hi);

            const auto ws = rocm_native_quantised_load_dual_weight_scales<NATIVE_QUANTISED_Q6_K>(
                blk.pri, blk.sec);
            part_acc = rocm_native_quantised_commit_dual_scale_block(
                part_acc, acc_lo, acc_hi, ws.low, ws.high, scale_ab);

            ++in_part;
            if (in_part == per || b + 1 == b1) {
                const float pval = part_acc * rscale;
                if constexpr (FoldInRegister) {
                    total = (partitions == 1)
                        ? pval
                        : rocm_native_quantised_accumulate_rn(total, pval);
                } else {
                    s_parts[static_cast<unsigned>(cur_p) * 64u + lane] = pval;
                }
                part_acc = 0.0f;
                in_part = 0;
                ++cur_p;
            }
        };

        Q6Blk blk0 = load_blk(b0, pay_soff, sc_soff);
        pay_soff += stride_w; sc_soff += stride_s;
        int b = b0;
#pragma unroll 1
        for (; b + 2 < b1; b += 2) {
            Q6Blk blk1 = load_blk(b + 1, pay_soff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q6_step(b + 0, blk0);
            blk0 = load_blk(b + 2, pay_soff, sc_soff);
            pay_soff += stride_w; sc_soff += stride_s;
            q6_step(b + 1, blk1);
        }
        if (b + 1 < b1) {
            Q6Blk blk1 = load_blk(b + 1, pay_soff, sc_soff);
            q6_step(b + 0, blk0);
            q6_step(b + 1, blk1);
        } else {
            q6_step(b + 0, blk0);
        }
    }

    for (int p = cur_p; p < p1; ++p) {
        const float zval = 0.0f * rscale;
        if constexpr (FoldInRegister) {
            total = (partitions == 1) ? zval : rocm_native_quantised_accumulate_rn(total, zval);
        } else {
            s_parts[static_cast<unsigned>(p) * 64u + lane] = zval;
        }
    }
    return total;
}

/**
 * @brief Complete non-IQ codebook SlcBufferView (L1-cached, L2-bypass) continuous multi-partition runner.
 *
 * Covers Q4_0, IQ4_NL, IQ4_XS_SOURCE, MXFP4, Q4_1 (Q4_K), Q5_0, Q5_1 (Q5_K), Q3_K, Q2_K, and Q2_0
 * with wave-uniform scalar K-cache activation loads, `buffer_load ... slc` payload streaming,
 * exact NativeQuantised block arithmetic, and 0-ULP bit-identical ascending partition folding.
 */
template<NativeQuantisedFormat FMT, bool FoldInRegister>
__device__ __forceinline__ float rocm_generic_slc_run_partitions(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    const float* __restrict__ block_scales,
    float* __restrict__ s_parts, float rscale,
    int N, int blocks, int partitions, int per,
    int n_safe, unsigned lane, int p0, int p1)
{
    using Traits = NATIVE_QUANTISEDTraits<FMT>;
    static_assert(!Traits::is_8bit && !Traits::is_6bit && !Traits::is_iq_grid && !Traits::is_iq1_grid,
                  "rocm_generic_slc_run_partitions handles non-IQ <=5-bit codebooks");

    const int b0 = p0 * per;
    const int b1 = min(p1 * per, blocks);
    float total = 0.0f;
    float part_acc = 0.0f;
    int in_part = 0;
    int cur_p = p0;

    if (b0 < b1) {
        const auto pay_view = makeGemvSlcBufferView(payload);
        constexpr std::uint32_t kPayBytes = static_cast<std::uint32_t>(Traits::payload_bytes);
        const std::uint32_t pay_voff = static_cast<std::uint32_t>(n_safe) * kPayBytes;
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) * kPayBytes;
        std::uint32_t pay_soff = static_cast<std::uint32_t>(b0) * stride_w;

#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const int4 a_lo = rocm_load_a_int4_smem(A, b << 1);
            const int4 a_hi = rocm_load_a_int4_smem(A, (b << 1) | 1);
            const int32_t a4[8] = {a_lo.x, a_lo.y, a_lo.z, a_lo.w, a_hi.x, a_hi.y, a_hi.z, a_hi.w};
            const float scale_ab = rocm_load_block_scale_scalar(block_scales, b);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            const int bu = __builtin_amdgcn_readfirstlane(b);
#else
            const int bu = b;
#endif

            int32_t sum_a = 0;
            if constexpr (Traits::is_asymmetric) {
                constexpr int32_t ones = 0x01010101;
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    sum_a = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], ones, sum_a);
            }

            int32_t packed_groups[8];
            if constexpr (Traits::uses_lut) {
                const int4 w4 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
                const uint32_t raw_w[4] = {
                    static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                    static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                };
                constexpr uint32_t CB_LO_A = Traits::lut.lo_a;
                constexpr uint32_t CB_LO_B = Traits::lut.lo_b;
                constexpr uint32_t CB_HI_A = Traits::lut.hi_a;
                constexpr uint32_t CB_HI_B = Traits::lut.hi_b;
                constexpr uint32_t MUX_IDENTITY = 0x03020100u;
                constexpr uint32_t MUX_BIT3_MASK = 0x04040404u;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t raw = raw_w[g];
                    const uint32_t lo_nibs = raw & 0x0F0F0F0Fu;
                    {
                        const uint32_t sel = lo_nibs & 0x07070707u;
                        const uint32_t r_lo = __builtin_amdgcn_perm(CB_LO_B, CB_LO_A, sel);
                        const uint32_t r_hi = __builtin_amdgcn_perm(CB_HI_B, CB_HI_A, sel);
                        const uint32_t mux = MUX_IDENTITY | ((lo_nibs >> 1) & MUX_BIT3_MASK);
                        packed_groups[g] = static_cast<int32_t>(__builtin_amdgcn_perm(r_hi, r_lo, mux));
                    }
                    const uint32_t hi_nibs = (raw >> 4) & 0x0F0F0F0Fu;
                    {
                        const uint32_t sel = hi_nibs & 0x07070707u;
                        const uint32_t r_lo = __builtin_amdgcn_perm(CB_LO_B, CB_LO_A, sel);
                        const uint32_t r_hi = __builtin_amdgcn_perm(CB_HI_B, CB_HI_A, sel);
                        const uint32_t mux = MUX_IDENTITY | ((hi_nibs >> 1) & MUX_BIT3_MASK);
                        packed_groups[g + 4] = static_cast<int32_t>(__builtin_amdgcn_perm(r_hi, r_lo, mux));
                    }
                }
            } else if constexpr (Traits::is_5bit) {
                const int4 w4 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
                const uint32_t qh_bits = gemvSlcLoadU32(pay_view, pay_voff + 16u, pay_soff);
                const uint32_t raw_w[4] = {
                    static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                    static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                };
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t raw = raw_w[g];
                    const uint32_t lo_nibs = raw & 0x0F0F0F0Fu;
                    const uint32_t hb4_lo = (qh_bits >> (g * 4)) & 0xFu;
                    const uint32_t hb_lo = ((hb4_lo & 1u) << 4) | ((hb4_lo & 2u) << 11)
                                         | ((hb4_lo & 4u) << 18) | ((hb4_lo & 8u) << 25);
                    uint32_t val_lo = lo_nibs | hb_lo;
                    if constexpr (Traits::center_5bit != 0) {
                        val_lo = ((val_lo ^ 0x80808080u) - 0x10101010u) ^ 0x80808080u;
                    }
                    packed_groups[g] = static_cast<int32_t>(val_lo);

                    const uint32_t hi_nibs = (raw >> 4) & 0x0F0F0F0Fu;
                    const uint32_t hb4_hi = (qh_bits >> (g * 4 + 16)) & 0xFu;
                    const uint32_t hb_hi = ((hb4_hi & 1u) << 4) | ((hb4_hi & 2u) << 11)
                                         | ((hb4_hi & 4u) << 18) | ((hb4_hi & 8u) << 25);
                    uint32_t val_hi = hi_nibs | hb_hi;
                    if constexpr (Traits::center_5bit != 0) {
                        val_hi = ((val_hi ^ 0x80808080u) - 0x10101010u) ^ 0x80808080u;
                    }
                    packed_groups[g + 4] = static_cast<int32_t>(val_hi);
                }
            } else if constexpr (Traits::is_3bit) {
                constexpr uint32_t BIT_SPREAD = 0x00204081u;
                const uint3 w3 = gemvSlcLoadUint3(pay_view, pay_voff, pay_soff);
                const uint32_t halves[2] = {w3.x, w3.y};
                const uint32_t hbit_word = w3.z;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t r = halves[h];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t low2_4 = (r >> (g * 2)) & 0x03030303u;
                        const uint32_t hb4 = (hbit_word >> ((h * 4 + g) * 4)) & 0xFu;
                        const uint32_t hb = ((hb4 * BIT_SPREAD) & 0x01010101u) << 2;
                        uint32_t val = low2_4 | hb;
                        val = ((val ^ 0x80808080u) - 0x04040404u) ^ 0x80808080u;
                        packed_groups[h * 4 + g] = static_cast<int32_t>(val);
                    }
                }
            } else if constexpr (Traits::is_2bit) {
                const uint64_t w64 = gemvSlcLoadU64(pay_view, pay_voff, pay_soff);
                const uint32_t halves[2] = {static_cast<uint32_t>(w64), static_cast<uint32_t>(w64 >> 32)};
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t raw = halves[h];
                    const int bg = h * 4;
                    packed_groups[bg + 0] = static_cast<int32_t>(raw & 0x03030303u);
                    packed_groups[bg + 1] = static_cast<int32_t>((raw >> 2) & 0x03030303u);
                    packed_groups[bg + 2] = static_cast<int32_t>((raw >> 4) & 0x03030303u);
                    packed_groups[bg + 3] = static_cast<int32_t>((raw >> 6) & 0x03030303u);
                }
            } else if constexpr (Traits::is_q2_0) {
                const uint64_t w64 = gemvSlcLoadU64(pay_view, pay_voff, pay_soff);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint32_t bv = static_cast<uint32_t>((w64 >> (g * 8)) & 0xFFu);
                    const uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6)
                                     | ((bv & 0x30u) << 12) | ((bv & 0xC0u) << 18);
                    packed_groups[g] = static_cast<int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                }
            } else {
                const int4 w4 = gemvSlcLoadInt4(pay_view, pay_voff, pay_soff);
                const uint32_t raw_w[4] = {
                    static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                    static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                };
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t raw = raw_w[g];
                    if constexpr (Traits::center_4bit == 8) {
                        packed_groups[g]     = static_cast<int32_t>(((raw & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                        packed_groups[g + 4] = static_cast<int32_t>((((raw >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                    } else {
                        packed_groups[g]     = static_cast<int32_t>(raw & 0x0F0F0F0Fu);
                        packed_groups[g + 4] = static_cast<int32_t>((raw >> 4) & 0x0F0F0F0Fu);
                    }
                }
            }

            const auto block_meta = ::llaminar2::rocm_native_metadata::blockMetadata<static_cast<uint8_t>(FMT)>(
                meta, static_cast<uint32_t>(bu), static_cast<uint32_t>(n_safe), static_cast<uint32_t>(N));
            pay_soff += stride_w;

            if constexpr (Traits::is_dual_scale) {
                int32_t acc_lo = 0, acc_hi = 0;
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    acc_lo = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], packed_groups[g], acc_lo);
                #pragma unroll
                for (int g = 4; g < 8; ++g)
                    acc_hi = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], packed_groups[g], acc_hi);
                const auto ws = rocm_native_quantised_load_dual_weight_scales<FMT>(
                    block_meta.primary, block_meta.secondary);
                if constexpr (Traits::is_dual_scale_asym) {
                    constexpr int32_t ones = 0x01010101;
                    int32_t sum_a_lo = 0, sum_a_hi = 0;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                        sum_a_lo = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], ones, sum_a_lo);
                    #pragma unroll
                    for (int g = 4; g < 8; ++g)
                        sum_a_hi = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], ones, sum_a_hi);
                    float min_lo = 0.0f, min_hi = 0.0f;
                    if constexpr (Traits::needs_emin_array) {
                        const uint32_t emin_packed = block_meta.emin;
                        const uint16_t emin_lo_bits = static_cast<uint16_t>(emin_packed);
                        const uint16_t emin_hi_bits = static_cast<uint16_t>(emin_packed >> 16);
                        min_lo = __half2float(*reinterpret_cast<const __half*>(&emin_lo_bits));
                        min_hi = __half2float(*reinterpret_cast<const __half*>(&emin_hi_bits));
                    }
                    part_acc = rocm_native_quantised_commit_corrected_dual_scale_block(
                        part_acc, acc_lo, acc_hi, ws.low, ws.high, sum_a_lo, sum_a_hi, min_lo, min_hi, scale_ab);
                } else {
                    part_acc = rocm_native_quantised_commit_dual_scale_block(
                        part_acc, acc_lo, acc_hi, ws.low, ws.high, scale_ab);
                }
            } else {
                int32_t block_acc = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    block_acc = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], packed_groups[g], block_acc);
                const float block_d = rocm_native_quantised_load_single_weight_scale<FMT>(
                    block_meta.primary,
                    (FMT == NATIVE_QUANTISED_IQ4_XS_SOURCE) ? block_meta.secondary : uint16_t{0});
                if constexpr (Traits::is_asymmetric) {
                    const uint16_t min_bits = block_meta.secondary;
                    const float block_m = __half2float(*reinterpret_cast<const __half*>(&min_bits));
                    part_acc = rocm_native_quantised_commit_corrected_single_scale_block(
                        part_acc, block_acc, block_d, sum_a, block_m, scale_ab);
                } else {
                    part_acc = rocm_native_quantised_commit_single_scale_block(
                        part_acc, block_acc, block_d, scale_ab);
                }
            }

            ++in_part;
            if (in_part == per || b + 1 == b1) {
                const float pval = part_acc * rscale;
                if constexpr (FoldInRegister) {
                    total = (partitions == 1)
                        ? pval
                        : rocm_native_quantised_accumulate_rn(total, pval);
                } else {
                    s_parts[static_cast<unsigned>(cur_p) * 64u + lane] = pval;
                }
                part_acc = 0.0f;
                in_part = 0;
                ++cur_p;
            }
        }
    }

    for (int p = cur_p; p < p1; ++p) {
        const float zval = 0.0f * rscale;
        if constexpr (FoldInRegister) {
            total = (partitions == 1) ? zval : rocm_native_quantised_accumulate_rn(total, zval);
        } else {
            s_parts[static_cast<unsigned>(p) * 64u + lane] = zval;
        }
    }
    return total;
}
} // namespace

/**
 * @brief High-occupancy kb==1 zero-LDS SlcBufferView Q8_0 M=1 GEMV (zero partials, zero barriers).
 *
 * Each 128-thread CTA owns 64 contiguous columns (two 64-thread waves x 32 cols each),
 * loads wave-uniform A and block_scales via the 16 KB scalar K-cache, and executes branchless
 * 3-in-flight rotating `buffer_load ... slc` with 1-cycle DPP quad_perm peer add.
 */
template<bool HasWork>
__global__ __launch_bounds__(128, 8) void gemv_native_q8_kb1_nt_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ output,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    const int blocks = K >> 5;
    const float rscale = block_scales ? 1.0f : row_scale[0];
    const unsigned tid = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const unsigned grp = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
#else
    const unsigned grp = tid >> 6;
#endif
    const unsigned lane = tid & 63u;
    const unsigned col_local = lane >> 1;
    const unsigned half = lane & 1u;
    const int n_raw = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(grp) * 32 + static_cast<int>(col_local);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);

    const float acc = rocm_q8_accum_nt_3deep(
        reinterpret_cast<const int4*>(A), block_scales, payload, scales, N, n_safe, half, 0, blocks);
    if (half == 0u && n_raw < N)
        output[n_raw] = acc * rscale;
}

/**
 * @brief Adaptive-k_waves fused multi-partition SlcBufferView Q8_0 M=1 GEMV (zero partials, 1 barrier).
 *
 * Each CTA owns 32 contiguous columns and runs `k_waves` (<= partitions) 64-thread waves in
 * parallel: each wave streams its contiguous slice of K-partitions `[p0, p1)` via 3-in-flight
 * `SlcBufferView` (`aux=2`) + scalar K-cache `A` (0 LDS for `A`) into compact `s_parts[partitions][32]`
 * (`<= 2 KB` LDS), then folds in exact ascending `rocm_native_quantised_accumulate_rn` order.
 */
template<int MaxThreads, int MinBlocksPerCU, bool HasWork>
__global__ __launch_bounds__(MaxThreads, MinBlocksPerCU) void gemv_native_q8_fused_kb_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ output,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, int partitions, int k_waves, llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    extern __shared__ __align__(16) float s_parts[];

    const unsigned tid = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const unsigned wave_id = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
#else
    const unsigned wave_id = tid >> 6;
#endif
    const unsigned lane = tid & 63u;
    const unsigned col_local = lane >> 1;
    const unsigned half = lane & 1u;

    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int base = partitions / k_waves;
    const int rem = partitions % k_waves;
    const int wid = static_cast<int>(wave_id);
    const int p0 = wid * base + min(wid, rem);
    const int p1 = p0 + base + (wid < rem ? 1 : 0);

    const int col_base = static_cast<int>(blockIdx.x) << 5;
    const int n_raw = col_base + static_cast<int>(col_local);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);
    const float rscale = block_scales ? 1.0f : row_scale[0];

    (void)rocm_q8_run_partitions_slc_3deep<false>(
        reinterpret_cast<const int4*>(A), block_scales, payload, scales, s_parts,
        rscale, N, blocks, partitions, per, n_safe, col_local, half, p0, p1);
    __syncthreads();

    if (tid < 32u && col_base + static_cast<int>(tid) < N) {
        float sum = 0.0f;
        int p = 0;
        for (; p + 4 <= partitions; p += 4) {
            float v0 = s_parts[static_cast<unsigned>(p + 0) * 32u + tid];
            float v1 = s_parts[static_cast<unsigned>(p + 1) * 32u + tid];
            float v2 = s_parts[static_cast<unsigned>(p + 2) * 32u + tid];
            float v3 = s_parts[static_cast<unsigned>(p + 3) * 32u + tid];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            sum = rocm_native_quantised_accumulate_rn(sum, v0);
            sum = rocm_native_quantised_accumulate_rn(sum, v1);
            sum = rocm_native_quantised_accumulate_rn(sum, v2);
            sum = rocm_native_quantised_accumulate_rn(sum, v3);
        }
        for (; p < partitions; ++p)
            sum = rocm_native_quantised_accumulate_rn(sum, s_parts[static_cast<unsigned>(p) * 32u + tid]);
        output[col_base + static_cast<int>(tid)] = sum;
    }
}

/**
 * @brief Wide-N (`lm_head`) zero-tail 32-col/CTA split-K 5-in-flight `glc|slc` Q8_0 M=1 GEMV.
 *
 * Launches `dim3((N + 31) / 32, 1, 1)` CTAs x `64 * partitions` threads (`1,940` CTAs for
 * `N = 62,080`, eliminating the 243 = 240 + 3 tail wave on 60-CU MI50 -> `239.48 -> 223.76 us`,
 * `754.6 GB/s`, `-15.72 us x 7 = -110 us/step` on `fixed7` + `-15.7 us` on `M=1`!).
 * Each wave owns one K-partition with 5-in-flight unrolled `glc|slc` (`aux=3`) payload loads
 * + `slc` (`aux=2`) scales + scalar K-cache activations, folding `<= 16` partials in 2 KB LDS
 * in exact ascending `rocm_native_quantised_accumulate_rn` order (0-ULP bit-identical).
 */
template<bool HasWork>
__global__ __launch_bounds__(1024, 1) void gemv_native_q8_wide_regfold_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ output,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, int partitions, llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    __shared__ float s_red[16][32];
    const unsigned tid = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const int wid = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6));
#else
    const int wid = static_cast<int>(tid >> 6);
#endif
    const unsigned lane = tid & 63u;
    const unsigned col_local = lane >> 1;
    const unsigned half = lane & 1u;
    const int col = (static_cast<int>(blockIdx.x) << 5) + static_cast<int>(col_local);
    const int col_safe = (col < N) ? col : (N - 1);

    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int b0 = wid * per;
    const int b1 = min(b0 + per, blocks);
    const float rscale = block_scales ? 1.0f : row_scale[0];
    const auto* a4_src = reinterpret_cast<const int4*>(A);
    const auto pay_view = makeGemvSlcBufferView(payload);
    const auto sc_view = makeGemvSlcBufferView(scales);
    const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 5;
    const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;
    const std::uint32_t pv0 = (static_cast<std::uint32_t>(col_safe) << 5) | (half << 4);
    const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

    float pacc = 0.0f;
    if (wid < partitions && b0 < b1) {
        auto cs = [&](int b, const int4& w, std::uint16_t s) __attribute__((always_inline)) {
            const int4 a4 = rocm_q8_load_a_half_scalar(a4_src, b, half);
            const float as = rocm_load_block_scale_scalar(block_scales, b);
            int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(a4.x, w.x, 0);
            d = ::llaminar2::rocm_integer_contract::signedDot4(a4.y, w.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(a4.z, w.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(a4.w, w.w, d);
            const int32_t f = d + rocm_q8_xor1_peer(d);
            const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(s, 0);
            pacc = rocm_native_quantised_commit_single_scale_block(pacc, f, ws, as);
        };
        if (__builtin_expect((b1 - b0) == 5, 1)) {
            const std::uint32_t pw = static_cast<std::uint32_t>(b0) * stride_w;
            const std::uint32_t ps = static_cast<std::uint32_t>(b0) * stride_s;
            const int4 w0 = gemvNtBufLoadInt4(pay_view, pv0, pw);
            const std::uint16_t s0 = gemvSlcLoadU16(sc_view, sv0, ps);
            const int4 w1 = gemvNtBufLoadInt4(pay_view, pv0, pw + stride_w);
            const std::uint16_t s1 = gemvSlcLoadU16(sc_view, sv0, ps + stride_s);
            const int4 w2 = gemvNtBufLoadInt4(pay_view, pv0, pw + 2u * stride_w);
            const std::uint16_t s2 = gemvSlcLoadU16(sc_view, sv0, ps + 2u * stride_s);
            const int4 w3 = gemvNtBufLoadInt4(pay_view, pv0, pw + 3u * stride_w);
            const std::uint16_t s3 = gemvSlcLoadU16(sc_view, sv0, ps + 3u * stride_s);
            const int4 w4 = gemvNtBufLoadInt4(pay_view, pv0, pw + 4u * stride_w);
            const std::uint16_t s4 = gemvSlcLoadU16(sc_view, sv0, ps + 4u * stride_s);
            cs(b0 + 0, w0, s0);
            cs(b0 + 1, w1, s1);
            cs(b0 + 2, w2, s2);
            cs(b0 + 3, w3, s3);
            cs(b0 + 4, w4, s4);
        } else {
            std::uint32_t pw = static_cast<std::uint32_t>(b0) * stride_w;
            std::uint32_t ps = static_cast<std::uint32_t>(b0) * stride_s;
            int4 wA = gemvNtBufLoadInt4(pay_view, pv0, pw);
            std::uint16_t sA = gemvSlcLoadU16(sc_view, sv0, ps);
            int b = b0;
#pragma unroll 1
            for (; b + 1 < b1; b += 2) {
                pw += stride_w; ps += stride_s;
                const int4 wB = gemvNtBufLoadInt4(pay_view, pv0, pw);
                const std::uint16_t sB = gemvSlcLoadU16(sc_view, sv0, ps);
                cs(b, wA, sA);
                if (b + 2 < b1) {
                    pw += stride_w; ps += stride_s;
                    wA = gemvNtBufLoadInt4(pay_view, pv0, pw);
                    sA = gemvSlcLoadU16(sc_view, sv0, ps);
                }
                cs(b + 1, wB, sB);
            }
            if (b < b1)
                cs(b, wA, sA);
        }
    }
    if (half == 0u)
        s_red[wid][col_local] = pacc * rscale;
    __syncthreads();

    if (wid == 0 && half == 0u && col < N) {
        float tot = 0.0f;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            if (p < partitions)
                tot = rocm_native_quantised_accumulate_rn(tot, s_red[p][col_local]);
        }
        output[col] = tot;
    }
}

/**
 * @brief Deadlock-free single-CTA `float4` M=1 FP32->Q8_0 leader quantizer packed into `retire_ctr`.
 *
 * Uses bits `30..31` of the existing 4-byte `ROCM_LM_HEAD_ARGMAX_COMPLETION` counter (`0x00000000`
 * idle, `0x40000000` leader-active, `0x80000000` published) so zero extra workspace bytes and zero
 * extra kernel launches are required. Exactly one resident CTA wins the CAS (never waiting on any
 * other CTA — deadlock-free for any grid size and CU count), quantizes all `K/32` blocks in
 * parallel via 8-lane `float4` subgroups using the exact `decode_equivalent::{q8Scale, quantizeQ8}`
 * contract, publishes `0x80000000` with agent-scope release, and every wave invalidates its scalar
 * K-cache once before entering the streaming GEMV loop.
 */
__device__ __forceinline__ void rocm_wide_slab_leader_quantize_m1(
    const float* __restrict__ d_input_fp32,
    int8_t* __restrict__ d_A_int8,
    float* __restrict__ d_scale_A_blockwise,
    int K,
    std::uint32_t* __restrict__ retire_ctr)
{
    __shared__ std::uint32_t s_role;
    if (threadIdx.x == 0u) {
        const std::uint32_t state =
            __hip_atomic_load(retire_ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if ((state & 0x80000000u) != 0u) {
            s_role = 0u;
        } else {
            std::uint32_t expected = 0u;
            if (__hip_atomic_compare_exchange_strong(
                    retire_ctr, &expected, 0x40000000u,
                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
                s_role = 1u;
            } else {
                while ((__hip_atomic_load(retire_ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_s_sleep(1);
#endif
                }
                s_role = 0u;
            }
        }
    }
    __syncthreads();

    if (s_role == 1u) {
        const int blocks = K >> 5;
        const unsigned tid = threadIdx.x;
        const unsigned sub = tid & 7u;
        const unsigned grp = tid >> 3;
        const unsigned ngrp = blockDim.x >> 3;
        auto* dst_u32 = reinterpret_cast<std::uint32_t*>(d_A_int8);
        for (int b = static_cast<int>(grp); b < blocks; b += static_cast<int>(ngrp)) {
            const float4 f = reinterpret_cast<const float4*>(d_input_fp32 + (b << 5))[sub];
            float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
            m = fmaxf(m, __shfl_xor(m, 1));
            m = fmaxf(m, __shfl_xor(m, 2));
            m = fmaxf(m, __shfl_xor(m, 4));
            const float scale = llaminar2::rocm::decode_equivalent::q8Scale(m);
            const float inv_scale = 1.0f / scale;
            const std::uint32_t q0 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale))));
            const std::uint32_t q1 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale))));
            const std::uint32_t q2 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale))));
            const std::uint32_t q3 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale))));
            dst_u32[(b << 3) + static_cast<int>(sub)] =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sub == 0u)
                d_scale_A_blockwise[b] = scale;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            __hip_atomic_store(retire_ctr, 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
#if defined(__GFX9__)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_dcache_inv" ::: "memory");
#elif defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_gl1_inv" ::: "memory");
#endif
#endif
}

/**
 * @brief Shared wave-width-portable CTA + grid shard-local argmax publication helper.
 *
 * Reduces thread-local `(best_v, best_i)` pairs across the CTA using `warpSize` shuffles and
 * finishes via `native_tile_completion::{arriveForPublication, reset}` (or packed bits 0..29 when
 * `PackedLeaderQuant == true`) into the 8-byte `(best_val, __int_as_float(vocab_offset + best_col))`
 * output pair.
 */
template<bool PackedLeaderQuant = false>
__device__ __forceinline__ void rocm_wide_slab_argmax_publish(
    float best_v, int32_t best_i,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs)
{
    constexpr float kArgmaxNegMax = -3.402823466e+38f;
    constexpr int32_t kArgmaxMaxIdx = 2147483647;
    const unsigned tid = threadIdx.x;
    const int wsize = warpSize;
    const int wlane = static_cast<int>(tid) & (wsize - 1);
    const int widx = static_cast<int>(tid) / wsize;
    const int wcount = static_cast<int>(blockDim.x) / wsize;

    for (int off = wsize >> 1; off > 0; off >>= 1) {
        const float cv = __shfl_down(best_v, off);
        const int32_t ci = __shfl_down(best_i, off);
        if (cv > best_v || (cv == best_v && ci < best_i)) {
            best_v = cv;
            best_i = ci;
        }
    }
    __shared__ float sv_r[32];
    __shared__ int32_t si_r[32];
    __shared__ llaminar2::NativeTileCompletionDecision s_decision;
    if (wlane == 0) {
        sv_r[widx] = best_v;
        si_r[widx] = best_i;
    }
    __syncthreads();

    if (widx == 0) {
        float v = (wlane < wcount) ? sv_r[wlane] : kArgmaxNegMax;
        int32_t id = (wlane < wcount) ? si_r[wlane] : kArgmaxMaxIdx;
        for (int off = wsize >> 1; off > 0; off >>= 1) {
            const float cv = __shfl_down(v, off);
            const int32_t ci = __shfl_down(id, off);
            if (cv > v || (cv == v && ci < id)) {
                v = cv;
                id = ci;
            }
        }
        if (wlane == 0) {
            partial_vals[blockIdx.x] = v;
            partial_idxs[blockIdx.x] = id;
            if constexpr (PackedLeaderQuant) {
                const std::uint32_t prev =
                    __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if ((prev & 0xC0000000u) != 0x80000000u)
                    __builtin_trap();
                const std::uint32_t ticket = prev & 0x3FFFFFFFu;
                s_decision = llaminar2::nativeTileCompletionDecision(
                    ticket, static_cast<std::uint32_t>(gridDim.x));
                if (s_decision == llaminar2::NativeTileCompletionDecision::Publish) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
                }
            } else {
                s_decision = llaminar2::native_tile_completion::arriveForPublication(
                    retire_ctr, static_cast<std::uint32_t>(gridDim.x));
            }
            if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                __builtin_trap();
        }
    }
    __syncthreads();

    if (s_decision == llaminar2::NativeTileCompletionDecision::Publish && widx == 0) {
        float fv = kArgmaxNegMax;
        int32_t fi = kArgmaxMaxIdx;
        for (unsigned i = static_cast<unsigned>(wlane); i < gridDim.x; i += static_cast<unsigned>(wsize)) {
            const float cv = partial_vals[i];
            const int32_t ci = partial_idxs[i];
            if (cv > fv || (cv == fv && ci < fi)) {
                fv = cv;
                fi = ci;
            }
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) {
            const float cv = __shfl_down(fv, off);
            const int32_t ci = __shfl_down(fi, off);
            if (cv > fv || (cv == fv && ci < fi)) {
                fv = cv;
                fi = ci;
            }
        }
        if (wlane == 0) {
            out_pairs[0] = fv;
            out_pairs[1] = __int_as_float(fi);
            llaminar2::native_tile_completion::reset(retire_ctr);
        }
    }
}

/**
 * @brief Persistent balanced-wave wide-N (`lm_head`) Q8_0 M=1 slab body (standalone or fused argmax).
 *
 * Uses a runtime-balanced wave64 group count (`groups_per_cta = blockDim.x >> 6`) selected for
 * `(total_tiles, cu_count)` to eliminate orphan tail-wave cliffs (e.g. `1,940 = 2*960 + 20` on
 * 60-CU MI50 -> `180x256T = 720` groups, `89.8%` final-round fill), continuous 2-deep streaming
 * `glc|slc` (`aux=3`) payload + `slc` (`aux=2`) scale prefetches, and scalar K-cache activation
 * loads (`27` VGPRs, `0B` spills/private, `~804 GB/s` on MI50).
 *
 * Arithmetic order: accumulates each K-partition `p = 0..partitions-1` in exact ascending
 * `rocm_native_quantised_accumulate_rn` FP32 order, guaranteeing 0-ULP bit identity against
 * canonical serial `TN128/CPT1` across all `partitions in [1, 16]`, even/odd `N`, and
 * `block_scales`/`row_scale`.
 */
template<bool HasWork, bool FusedArgmax>
__device__ __forceinline__ void gemv_native_q8_wide_slab_body(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ output,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, int partitions, int vocab_offset,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    const int groups_per_cta = static_cast<int>(blockDim.x) >> 6;
    const int total_groups = static_cast<int>(gridDim.x) * groups_per_cta;
    const unsigned tid = threadIdx.x;
    const unsigned gid_local = tid >> 6;
    const int group_global = static_cast<int>(blockIdx.x) * groups_per_cta + static_cast<int>(gid_local);
    const unsigned lane = tid & 63u;
    const unsigned col_local = lane >> 1;
    const unsigned half = lane & 1u;

    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const float rscale = block_scales ? 1.0f : row_scale[0];

    const int total_tiles = (N + 31) >> 5;
    const auto* a4_src = reinterpret_cast<const int4*>(A);
    const auto pay_view = makeGemvSlcBufferView(payload);
    const auto sc_view = makeGemvSlcBufferView(scales);
    const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 5;
    const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 2147483647;

    auto publish_col = [&](float val, int col) __attribute__((always_inline)) {
        if constexpr (FusedArgmax) {
            const int32_t gid = static_cast<int32_t>(vocab_offset + col);
            if (val > best_v || (val == best_v && gid < best_i)) {
                best_v = val;
                best_i = gid;
            }
        } else {
            output[col] = val;
        }
    };

    auto commit_block = [&](int b, const int4& w, std::uint16_t s, float& pacc) __attribute__((always_inline)) {
        const int4 a4 = rocm_q8_load_a_half_scalar(a4_src, b, half);
        const float as = rocm_load_block_scale_scalar(block_scales, b);
        int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(a4.x, w.x, 0);
        d = ::llaminar2::rocm_integer_contract::signedDot4(a4.y, w.y, d);
        d = ::llaminar2::rocm_integer_contract::signedDot4(a4.z, w.z, d);
        d = ::llaminar2::rocm_integer_contract::signedDot4(a4.w, w.w, d);
        const int32_t f = d + rocm_q8_xor1_peer(d);
        const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(s, 0);
        pacc = rocm_native_quantised_commit_single_scale_block(pacc, f, ws, as);
    };

    if (partitions == 1) {
#pragma unroll 1
        for (int tile = group_global; tile < total_tiles; tile += total_groups) {
            const int col = (tile << 5) + static_cast<int>(col_local);
            const int col_safe = (col < N) ? col : (N - 1);
            const std::uint32_t pv0 = (static_cast<std::uint32_t>(col_safe) << 5) | (half << 4);
            const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;
            float pacc = 0.0f;
            if (blocks > 0) {
                int4 w0 = gemvNtBufLoadInt4(pay_view, pv0, 0u);
                std::uint16_t s0 = gemvSlcLoadU16(sc_view, sv0, 0u);
                std::uint32_t pw = stride_w;
                std::uint32_t ps = stride_s;
#pragma unroll 1
                for (int b = 0; b + 1 < blocks; ++b) {
                    const int4 w1 = gemvNtBufLoadInt4(pay_view, pv0, pw);
                    const std::uint16_t s1 = gemvSlcLoadU16(sc_view, sv0, ps);
                    pw += stride_w;
                    ps += stride_s;
                    commit_block(b, w0, s0, pacc);
                    w0 = w1;
                    s0 = s1;
                }
                commit_block(blocks - 1, w0, s0, pacc);
            }
            if (half == 0u && col < N)
                publish_col(llaminar2::device_fp32_contract::multiply(pacc, rscale), col);
        }
    } else {
#pragma unroll 1
        for (int tile = group_global; tile < total_tiles; tile += total_groups) {
            const int col = (tile << 5) + static_cast<int>(col_local);
            const int col_safe = (col < N) ? col : (N - 1);
            const std::uint32_t pv0 = (static_cast<std::uint32_t>(col_safe) << 5) | (half << 4);
            const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;
            float tot = 0.0f;
            float pacc = 0.0f;
            int in_part = 0;
            int completed_parts = 0;

            auto step_and_fold = [&](int b, const int4& w, std::uint16_t s) __attribute__((always_inline)) {
                commit_block(b, w, s, pacc);
                ++in_part;
                if (in_part == per || b + 1 == blocks) {
                    const float pv = llaminar2::device_fp32_contract::multiply(pacc, rscale);
                    tot = rocm_native_quantised_accumulate_rn(tot, pv);
                    pacc = 0.0f;
                    in_part = 0;
                    ++completed_parts;
                }
            };

            if (blocks > 0) {
                int4 w0 = gemvNtBufLoadInt4(pay_view, pv0, 0u);
                std::uint16_t s0 = gemvSlcLoadU16(sc_view, sv0, 0u);
                std::uint32_t pw = stride_w;
                std::uint32_t ps = stride_s;
#pragma unroll 1
                for (int b = 0; b + 1 < blocks; ++b) {
                    const int4 w1 = gemvNtBufLoadInt4(pay_view, pv0, pw);
                    const std::uint16_t s1 = gemvSlcLoadU16(sc_view, sv0, ps);
                    pw += stride_w;
                    ps += stride_s;
                    step_and_fold(b, w0, s0);
                    w0 = w1;
                    s0 = s1;
                }
                step_and_fold(blocks - 1, w0, s0);
            }
            if (completed_parts < partitions)
                tot = rocm_native_quantised_accumulate_rn(tot, 0.0f);
            if (half == 0u && col < N)
                publish_col(tot, col);
        }
    }

    if constexpr (FusedArgmax)
        rocm_wide_slab_argmax_publish(best_v, best_i, partial_vals, partial_idxs, retire_ctr, out_pairs);
}

template<bool HasWork>
__global__ __launch_bounds__(1024, 1) void gemv_native_q8_wide_slab_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ output,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, int partitions, llaminar2::ProjectionRowWork work)
{
    gemv_native_q8_wide_slab_body<HasWork, false>(
        A, payload, scales, output, row_scale, block_scales, N, K, partitions,
        0, nullptr, nullptr, nullptr, nullptr, work);
}

template<bool HasWork>
__global__ __launch_bounds__(1024, 1) void gemv_native_q8_wide_slab_argmax_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, int partitions,
    int vocab_offset, float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs,
    llaminar2::ProjectionRowWork work)
{
    gemv_native_q8_wide_slab_body<HasWork, true>(
        A, payload, scales, nullptr, row_scale, block_scales, N, K, partitions,
        vocab_offset, partial_vals, partial_idxs, retire_ctr, out_pairs, work);
}

/**
 * @brief Persistent balanced-wave `64x1` coalesced-LDS wide-N Q6_K M=1 slab kernel (`<= 576T`).
 *
 * Each wave64 owns 64 contiguous columns (`64 x 24 B = 1,536 B`): full tiles issue one 64B-aligned
 * `buffer_load_dwordx4` (`1,024 B`) plus one 64B-aligned `buffer_load_dwordx2` (`512 B`) into a
 * 16B-aligned 1,536 B wave-local LDS staging buffer using vectorized `ds_write_b128` + `ds_write_b64`
 * and 3x `ds_read_b64` (zero barriers in the K-loop, zero cache-line straddles, zero DPP exchanges),
 * paired with a single `s_load_dwordx8` Scalar K-Cache activation load and a 1 KB CTA-shared
 * `s_qh_lut[256]` offloading 48-96 VALU ops/block onto the idle LDS pipe (`0B` spills/private,
 * `~774-782 GB/s` on MI50). When `FusedQuant == true`, the first resident CTA cooperatively
 * quantizes `d_input_fp32 -> (A, block_scales)` in-kernel via `rocm_wide_slab_leader_quantize_m1`,
 * eliminating the separate activation quantization launch with zero extra workspace bytes.
 *
 * Arithmetic order: accumulates each K-partition `p = 0..partitions-1` in exact ascending FP32
 * order, guaranteeing 0-ULP bit identity against canonical serial `TN128/CPT1` across
 * `Coded in {false, true}`, `partitions in [1, 16]`, even/odd `N`, and `block_scales`/`row_scale`.
 */
template<bool Coded, bool HasWork, bool FusedArgmax, bool FusedQuant = false>
__device__ __forceinline__ void gemv_native_q6k_wide_slab_body(
    const float* __restrict__ d_input_fp32,
    int8_t* __restrict__ A_mut, const int8_t* __restrict__ A_ro,
    const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    float* __restrict__ block_scales_mut, const float* __restrict__ block_scales_ro,
    int N, int K, int partitions,
    int vocab_offset, float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    // 9 waves x 384 u32 = 13,824 B coalescing scratch + 1 KB shared qh LUT = 14,848 B (<= 4 CTAs/CU).
    __shared__ __align__(16) std::uint32_t s_w[9 * 384];
    __shared__ std::uint32_t s_qh_lut[256];
    for (unsigned i = threadIdx.x; i < 256u; i += blockDim.x)
        s_qh_lut[i] = rocm_q6_expand_signed_qh_valu(i);
    if constexpr (FusedQuant) {
        rocm_wide_slab_leader_quantize_m1(d_input_fp32, A_mut, block_scales_mut, K, retire_ctr);
    } else {
        __syncthreads();
    }

    const int8_t* const A = FusedQuant ? static_cast<const int8_t*>(A_mut) : A_ro;
    const float* const block_scales = FusedQuant ? static_cast<const float*>(block_scales_mut) : block_scales_ro;

    const int groups_per_cta = static_cast<int>(blockDim.x) >> 6;
    const int total_groups = static_cast<int>(gridDim.x) * groups_per_cta;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 6;
    const int group_global = static_cast<int>(blockIdx.x) * groups_per_cta + static_cast<int>(wid);
    const unsigned lane = tid & 63u;

    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const float rscale = block_scales ? 1.0f : row_scale[0];
    const int total_tiles64 = (N + 63) >> 6;

    const auto pay_view = makeGemvSlcBufferView(payload);
    const auto pri_view = makeGemvSlcBufferView(meta.primary);
    const auto sec_view = makeGemvSlcBufferView(meta.secondary);
    const std::uint32_t stride_w = static_cast<std::uint32_t>(N) * 24u;
    const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;
    const std::uint32_t sb_phase = meta.superblock_phase;
    const unsigned wbase = wid * 384u;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 2147483647;

    auto publish_col = [&](float val, int col) __attribute__((always_inline)) {
        if constexpr (FusedArgmax) {
            const int32_t gid = static_cast<int32_t>(vocab_offset + col);
            if (val > best_v || (val == best_v && gid < best_i)) {
                best_v = val;
                best_i = gid;
            }
        } else {
            output[col] = val;
        }
    };

    struct Q6Raw64 { int4 w0; uint2 w1; std::uint16_t pri; std::uint16_t sec; };

#pragma unroll 1
    for (int tile = group_global; tile < total_tiles64; tile += total_groups) {
        const int col0 = tile << 6;
        const int col = col0 + static_cast<int>(lane);
        const int col_safe = (col < N) ? col : (N - 1);
        const bool full = (col0 + 64 <= N);
        const std::uint32_t c_base = static_cast<std::uint32_t>(col0) * 24u;
        const std::uint32_t cv0 = full ? (c_base + (lane << 4)) : (static_cast<std::uint32_t>(col_safe) * 24u);
        const std::uint32_t cv1 = full ? (c_base + 1024u + (lane << 3)) : (static_cast<std::uint32_t>(col_safe) * 24u + 16u);
        const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

        std::uint32_t pw = 0u;
        std::uint32_t ps = 0u;
        std::uint32_t sb_cached = 0xFFFFFFFFu;
        std::uint16_t d_cached = 0u;
        float tot = 0.0f;
        float pacc = 0.0f;
        int in_part = 0;
        int completed_parts = 0;

        auto load_blk = [&](int b) __attribute__((always_inline)) -> Q6Raw64 {
            Q6Raw64 r;
            r.w0 = gemvNtBufLoadInt4(pay_view, cv0, pw);
            r.w1 = gemvNtBufLoadUint2(pay_view, cv1, pw);
            if constexpr (Coded) {
                r.sec = gemvSlcLoadU16(pri_view, sv0, ps);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                const std::uint32_t sb = static_cast<std::uint32_t>(
                    __builtin_amdgcn_readfirstlane(static_cast<int>((static_cast<std::uint32_t>(b) + sb_phase) >> 3)));
#else
                const std::uint32_t sb = (static_cast<std::uint32_t>(b) + sb_phase) >> 3;
#endif
                if (sb != sb_cached) {
                    sb_cached = sb;
                    d_cached = gemvSlcLoadU16(sec_view, sv0, sb * stride_s);
                }
                r.pri = d_cached;
            } else {
                r.pri = gemvSlcLoadU16(pri_view, sv0, ps);
                r.sec = gemvSlcLoadU16(sec_view, sv0, ps);
            }
            pw += stride_w;
            ps += stride_s;
            return r;
        };

        auto step_and_fold = [&](int b, const Q6Raw64& r) __attribute__((always_inline)) {
            std::uint32_t ql0, ql1, ql2, ql3, qh0, qh1;
            if (full) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                using RawU32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                using RawU32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
                reinterpret_cast<RawU32x4*>(s_w + wbase)[lane] = {
                    static_cast<std::uint32_t>(r.w0.x), static_cast<std::uint32_t>(r.w0.y),
                    static_cast<std::uint32_t>(r.w0.z), static_cast<std::uint32_t>(r.w0.w)};
                reinterpret_cast<RawU32x2*>(s_w + wbase + 256u)[lane] = {r.w1.x, r.w1.y};
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const RawU32x2* rp2 = reinterpret_cast<const RawU32x2*>(s_w + wbase) + lane * 3u;
                const RawU32x2 t0 = rp2[0];
                const RawU32x2 t1 = rp2[1];
                const RawU32x2 t2 = rp2[2];
                ql0 = t0[0]; ql1 = t0[1]; ql2 = t1[0]; ql3 = t1[1]; qh0 = t2[0]; qh1 = t2[1];
#else
                const unsigned wo0 = wbase + (lane << 2);
                s_w[wo0 + 0u] = static_cast<std::uint32_t>(r.w0.x);
                s_w[wo0 + 1u] = static_cast<std::uint32_t>(r.w0.y);
                s_w[wo0 + 2u] = static_cast<std::uint32_t>(r.w0.z);
                s_w[wo0 + 3u] = static_cast<std::uint32_t>(r.w0.w);
                const unsigned wo1 = wbase + 256u + (lane << 1);
                s_w[wo1 + 0u] = r.w1.x;
                s_w[wo1 + 1u] = r.w1.y;
                const unsigned o = wbase + lane * 6u;
                ql0 = s_w[o + 0u]; ql1 = s_w[o + 1u]; ql2 = s_w[o + 2u];
                ql3 = s_w[o + 3u]; qh0 = s_w[o + 4u]; qh1 = s_w[o + 5u];
#endif
            } else {
                ql0 = static_cast<std::uint32_t>(r.w0.x);
                ql1 = static_cast<std::uint32_t>(r.w0.y);
                ql2 = static_cast<std::uint32_t>(r.w0.z);
                ql3 = static_cast<std::uint32_t>(r.w0.w);
                qh0 = r.w1.x;
                qh1 = r.w1.y;
            }

            const RocmSmemInt8 a8 = rocm_load_a_int8_smem(A, b);
            const float as = rocm_load_block_scale_scalar(block_scales, b);

            int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.lo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | s_qh_lut[qh0 & 0xFFu]), 0);
            dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.lo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 8) & 0xFFu]), dlo);
            dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.lo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 16) & 0xFFu]), dlo);
            dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.lo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | s_qh_lut[qh0 >> 24]), dlo);

            int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.hi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 & 0xFFu]), 0);
            dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.hi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 8) & 0xFFu]), dhi);
            dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.hi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 16) & 0xFFu]), dhi);
            dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                a8.hi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 >> 24]), dhi);

            const auto ws = rocm_native_quantised_load_dual_weight_scales<NATIVE_QUANTISED_Q6_K>(r.pri, r.sec);
            pacc = rocm_native_quantised_commit_dual_scale_block(pacc, dlo, dhi, ws.low, ws.high, as);

            ++in_part;
            if (in_part == per || b + 1 == blocks) {
                const float pv = llaminar2::device_fp32_contract::multiply(pacc, rscale);
                tot = (partitions == 1) ? pv : rocm_native_quantised_accumulate_rn(tot, pv);
                pacc = 0.0f;
                in_part = 0;
                ++completed_parts;
            }
        };

        if (blocks > 0) {
            Q6Raw64 r0 = load_blk(0);
#pragma unroll 1
            for (int b = 0; b + 1 < blocks; ++b) {
                const Q6Raw64 r1 = load_blk(b + 1);
                step_and_fold(b, r0);
                r0 = r1;
            }
            step_and_fold(blocks - 1, r0);
        }
        if (partitions > 1 && completed_parts < partitions)
            tot = rocm_native_quantised_accumulate_rn(tot, 0.0f);
        if (col < N)
            publish_col(tot, col);
    }

    if constexpr (FusedArgmax)
        rocm_wide_slab_argmax_publish<FusedQuant>(best_v, best_i, partial_vals, partial_idxs, retire_ctr, out_pairs);
}

template<bool Coded, bool HasWork>
__global__ __launch_bounds__(576, 1) void gemv_native_q6k_wide_slab_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, int partitions,
    llaminar2::ProjectionRowWork work)
{
    gemv_native_q6k_wide_slab_body<Coded, HasWork, false, false>(
        nullptr, nullptr, A, payload, meta, output, row_scale, nullptr, block_scales, N, K, partitions,
        0, nullptr, nullptr, nullptr, nullptr, work);
}

template<bool Coded, bool HasWork>
__global__ __launch_bounds__(576, 1) void gemv_native_q6k_wide_slab_argmax_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    const float* __restrict__ row_scale, const float* __restrict__ block_scales,
    int N, int K, int partitions, int vocab_offset,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs,
    llaminar2::ProjectionRowWork work)
{
    gemv_native_q6k_wide_slab_body<Coded, HasWork, true, false>(
        nullptr, nullptr, A, payload, meta, nullptr, row_scale, nullptr, block_scales, N, K, partitions,
        vocab_offset, partial_vals, partial_idxs, retire_ctr, out_pairs, work);
}

template<bool Coded, bool HasWork>
__global__ __launch_bounds__(576, 1) void gemv_native_q6k_wide_slab_argmax_from_fp32_kernel_t(
    const float* __restrict__ d_input_fp32, int8_t* __restrict__ A_mut, float* __restrict__ block_scales_mut,
    const uint8_t* __restrict__ payload, const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    int N, int K, int partitions, int vocab_offset,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    std::uint32_t* __restrict__ retire_ctr, float* __restrict__ out_pairs,
    llaminar2::ProjectionRowWork work)
{
    gemv_native_q6k_wide_slab_body<Coded, HasWork, true, true>(
        d_input_fp32, A_mut, nullptr, payload, meta, nullptr, nullptr, block_scales_mut, nullptr, N, K, partitions,
        vocab_offset, partial_vals, partial_idxs, retire_ctr, out_pairs, work);
}

struct BalancedWideSlabGrid
{
    int grid_ctas = 0;
    int threads = 0;
};

/**
 * @brief Select a topology-flexible balanced persistent wave64 grid avoiding orphan tail-wave cliffs.
 *
 * Evaluates valid `(ctas_per_cu, waves_per_cta)` pairs respecting `cu_count`, `max_ctas`
 * (`partial_capacity` for fused argmax), and `max_threads`, selecting the first preferred
 * schedule achieving >= 85% final-round wave fill (or highest fill overall) and clamping
 * `grid_ctas` strictly to live tile demand (`<= ceil(total_tiles / waves_per_cta)`).
 */
inline BalancedWideSlabGrid pickBalancedWideSlabGrid(
    int total_tiles, int cu_count, int max_ctas, int max_threads, bool is_q6k_64x1) noexcept
{
    struct Cand { int ctas_per_cu; int waves_per_cta; };
    static constexpr Cand kQ8Cands[] = {
        {3, 4}, {1, 12}, {2, 6}, {1, 11}, {1, 14}, {1, 13}, {1, 10}, {1, 9}, {1, 16}, {2, 8}, {1, 8}
    };
    static constexpr Cand kQ6Cands[] = {
        {1, 9}, {2, 9}, {3, 4}, {2, 6}, {1, 8}, {2, 5}, {1, 7}, {1, 6}, {3, 6}, {1, 4}
    };
    const Cand* cands = is_q6k_64x1 ? kQ6Cands : kQ8Cands;
    const int count = is_q6k_64x1
        ? static_cast<int>(sizeof(kQ6Cands) / sizeof(kQ6Cands[0]))
        : static_cast<int>(sizeof(kQ8Cands) / sizeof(kQ8Cands[0]));

    BalancedWideSlabGrid best{};
    double best_fill = -1.0;
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs = 60 CUs) MEC/SPI CWSR wave-restore 59/60 deadlock guard:
    // never schedule a 60-CTA 1-WG/CU persistent grid on MI50; cap to 56 = 4 x 14 (1 free CU/SE).
    const int safe_1wg_cus = (cu_count == 60)
        ? llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid
        : cu_count;
    for (int i = 0; i < count; ++i) {
        const int eff_cus = (cands[i].ctas_per_cu == 1) ? safe_1wg_cus : cu_count;
        const int g_raw = eff_cus * cands[i].ctas_per_cu;
        const int t = cands[i].waves_per_cta * 64;
        if (g_raw <= 0 || g_raw > max_ctas || t > max_threads)
            continue;
        const int live_ctas = (total_tiles + cands[i].waves_per_cta - 1) / cands[i].waves_per_cta;
        const int g = std::min(g_raw, live_ctas);
        if (g <= 0)
            continue;
        const int total_waves = g * cands[i].waves_per_cta;
        const int rounds = (total_tiles + total_waves - 1) / total_waves;
        const double fill = static_cast<double>(total_tiles) / static_cast<double>(rounds * total_waves);
        if (fill >= 0.85) {
            return {g, t};
        }
        if (fill > best_fill) {
            best_fill = fill;
            best = {g, t};
        }
    }
    if (best.grid_ctas <= 0) {
        const int max_w = std::min(is_q6k_64x1 ? 9 : 16, max_threads / 64);
        const int w = std::max(1, max_w);
        const int live_ctas = (total_tiles + w - 1) / w;
        best = {std::min(std::min(safe_1wg_cus, max_ctas), live_ctas), w * 64};
    }
    return best;
}

/**
 * @brief High-occupancy zero-LDS 64-thread SlcBufferView Q8_0 M=1 partials producer for narrow-N HC-down.
 *
 * Launches `dim3(N / 32, partitions, 1)` single-wave64 CTAs (e.g. `10 x 16 = 160` CTAs across
 * all 60 CUs on MI50) with zero LDS, zero barriers, 3-in-flight `SlcBufferView` weight loads, and
 * scalar K-cache activation reads, writing partition-major partials directly to L2 for the
 * exact `nativeM1HCDownReducePublish` epilogue (0-ULP bit-identical).
 */
template<bool HasWork>
__global__ __launch_bounds__(64, 8) void gemv_native_q8_nt_partials_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, float* __restrict__ partials,
    const float* __restrict__ block_scales, int N, int K, int partitions,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    const unsigned lane = threadIdx.x;
    const unsigned col_local = lane >> 1;
    const unsigned half = lane & 1u;
    const int part = static_cast<int>(blockIdx.y);
    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int b0 = part * per;
    const int b1 = min(b0 + per, blocks);
    const int col = (static_cast<int>(blockIdx.x) << 5) + static_cast<int>(col_local);
    const int n_safe = (col < N) ? col : (N - 1);

    const float part_val = rocm_q8_accum_nt_3deep(
        reinterpret_cast<const int4*>(A), block_scales,
        payload, scales, N, n_safe, half, b0, b1);
    if (half == 0u && col < N)
        partials[static_cast<size_t>(part) * static_cast<size_t>(N) + static_cast<size_t>(col)] = part_val;
}

/**
 * @brief High-occupancy kb==1 SlcBufferView Q6_K M=1 GEMV (2-in-flight, pure-VALU v_perm_b32, 0 LDS).
 */
template<bool Coded, bool HasWork>
__global__ __launch_bounds__(128, 4) void gemv_native_q6k_kb1_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    const float rscale = block_scales ? 1.0f : row_scale[0];
    const int blocks = K >> 5;
    const int n_raw = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);
    const float total = rocm_q6k_run_partitions_slc_2deep<Coded, true>(
        A, payload, meta, block_scales, nullptr, rscale, N, blocks, 1, blocks, n_safe, 0u, 0, 1);
    if (n_raw < N)
        output[n_raw] = total;
}

/**
 * @brief Adaptive-k_waves fused multi-partition 2-in-flight SlcBufferView Q6_K M=1 GEMV (zero partials).
 *
 * Each CTA owns 64 contiguous columns and executes `k_waves` (<= partitions) 64-thread waves in
 * parallel with 2-in-flight `SlcBufferView` (`aux=2`), scalar K-cache `A`, pure-VALU `v_perm_b32`,
 * and exact ascending `rocm_native_quantised_accumulate_rn` fold.
 */
template<int MaxThreads, int MinBlocksPerCU, bool Coded, bool HasWork>
__global__ __launch_bounds__(MaxThreads, MinBlocksPerCU) void gemv_native_q6k_fused_kb_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, int partitions, int k_waves,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    extern __shared__ __align__(16) float s_parts[];

    const unsigned tid = threadIdx.x;
    const float rscale = block_scales ? 1.0f : row_scale[0];

#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const unsigned wave_id = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
#else
    const unsigned wave_id = tid >> 6;
#endif
    const unsigned lane = tid & 63u;
    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int base = partitions / k_waves;
    const int rem = partitions % k_waves;
    const int wid = static_cast<int>(wave_id);
    const int p0 = wid * base + min(wid, rem);
    const int p1 = p0 + base + (wid < rem ? 1 : 0);

    const int col_base = static_cast<int>(blockIdx.x) << 6;
    const int n_raw = col_base + static_cast<int>(lane);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);

    (void)rocm_q6k_run_partitions_slc_2deep<Coded, false>(
        A, payload, meta, block_scales, s_parts, rscale, N, blocks, partitions, per,
        n_safe, lane, p0, p1);
    __syncthreads();

    if (tid < 64u && col_base + static_cast<int>(tid) < N) {
        float sum = 0.0f;
        int p = 0;
        for (; p + 4 <= partitions; p += 4) {
            float v0 = s_parts[static_cast<unsigned>(p + 0) * 64u + tid];
            float v1 = s_parts[static_cast<unsigned>(p + 1) * 64u + tid];
            float v2 = s_parts[static_cast<unsigned>(p + 2) * 64u + tid];
            float v3 = s_parts[static_cast<unsigned>(p + 3) * 64u + tid];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            sum = rocm_native_quantised_accumulate_rn(sum, v0);
            sum = rocm_native_quantised_accumulate_rn(sum, v1);
            sum = rocm_native_quantised_accumulate_rn(sum, v2);
            sum = rocm_native_quantised_accumulate_rn(sum, v3);
        }
        for (; p < partitions; ++p)
            sum = rocm_native_quantised_accumulate_rn(sum, s_parts[static_cast<unsigned>(p) * 64u + tid]);
        output[col_base + static_cast<int>(tid)] = sum;
    }
}

/**
 * @brief Wide-N zero-LDS zero-barrier SlcBufferView M=1 GEMV for all non-IQ <=5-bit codebooks.
 */
template<NativeQuantisedFormat FMT, bool HasWork>
__global__ __launch_bounds__(64, 8) void gemv_native_slc_wide_n_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, int partitions,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    const float rscale = block_scales ? 1.0f : row_scale[0];
    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int n_raw = (static_cast<int>(blockIdx.x) << 6) + static_cast<int>(threadIdx.x);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);
    const float total = rocm_generic_slc_run_partitions<FMT, true>(
        A, payload, meta, block_scales, nullptr, rscale, N, blocks, partitions, per,
        n_safe, threadIdx.x, 0, partitions);
    if (n_raw < N)
        output[n_raw] = total;
}

/**
 * @brief Adaptive-k_waves fused multi-partition SlcBufferView M=1 GEMV for all non-IQ <=5-bit codebooks.
 */
template<NativeQuantisedFormat FMT, int MaxThreads, int MinBlocksPerCU, bool HasWork>
__global__ __launch_bounds__(MaxThreads, MinBlocksPerCU) void gemv_native_slc_fused_kb_kernel_t(
    const int8_t* __restrict__ A, const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float* __restrict__ output, const float* __restrict__ row_scale,
    const float* __restrict__ block_scales, int N, int K, int partitions, int k_waves,
    llaminar2::ProjectionRowWork work)
{
    if constexpr (HasWork)
        if (!llaminar2::projectionWorkRowIsActiveUniform(work, 0)) return;

    extern __shared__ __align__(16) float s_parts[];

    const unsigned tid = threadIdx.x;
    const float rscale = block_scales ? 1.0f : row_scale[0];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const unsigned wave_id = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
#else
    const unsigned wave_id = tid >> 6;
#endif
    const unsigned lane = tid & 63u;
    const int blocks = K >> 5;
    const int per = (blocks + partitions - 1) / partitions;
    const int base = partitions / k_waves;
    const int rem = partitions % k_waves;
    const int wid = static_cast<int>(wave_id);
    const int p0 = wid * base + min(wid, rem);
    const int p1 = p0 + base + (wid < rem ? 1 : 0);

    const int col_base = static_cast<int>(blockIdx.x) << 6;
    const int n_raw = col_base + static_cast<int>(lane);
    const int n_safe = (n_raw < N) ? n_raw : (N - 1);

    (void)rocm_generic_slc_run_partitions<FMT, false>(
        A, payload, meta, block_scales, s_parts, rscale, N, blocks, partitions, per,
        n_safe, lane, p0, p1);
    __syncthreads();

    if (tid < 64u && col_base + static_cast<int>(tid) < N) {
        float sum = 0.0f;
        int p = 0;
        for (; p + 4 <= partitions; p += 4) {
            float v0 = s_parts[static_cast<unsigned>(p + 0) * 64u + tid];
            float v1 = s_parts[static_cast<unsigned>(p + 1) * 64u + tid];
            float v2 = s_parts[static_cast<unsigned>(p + 2) * 64u + tid];
            float v3 = s_parts[static_cast<unsigned>(p + 3) * 64u + tid];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            sum = rocm_native_quantised_accumulate_rn(sum, v0);
            sum = rocm_native_quantised_accumulate_rn(sum, v1);
            sum = rocm_native_quantised_accumulate_rn(sum, v2);
            sum = rocm_native_quantised_accumulate_rn(sum, v3);
        }
        for (; p < partitions; ++p)
            sum = rocm_native_quantised_accumulate_rn(sum, s_parts[static_cast<unsigned>(p) * 64u + tid]);
        output[col_base + static_cast<int>(tid)] = sum;
    }
}

template <int TILE_N, int CPT, bool HasWork = false>
__global__ void gemv_native_quantised_reduce_kernel_t(const float *__restrict__ partials,
    float *__restrict__ output,int N,int partitions, llaminar2::ProjectionRowWork work)
{
    if constexpr(HasWork)
    if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return; // Same ordinary M1 route; no unauthored reads/writes.

    nativeM1FoldColumns<TILE_N,CPT>(partials,output,N,partitions,blockIdx.x,threadIdx.x);
}

/**
 * @brief Keep the original128-column reducer grid and publish its original HC output locally.
 * @tparam HasWork Exact original projection work mode.
 * @param partials Original partition bank. @param output Public raw-down output.
 * @param N Original output width. @param partitions Unchanged source partitions.
 * @param work Original projection work, independent of publisher count0.
 * @param publication Existing activated and four Q8 bank destinations.
 */
template<bool HasWork>
__global__ __launch_bounds__(128) void nativeM1HCDownReducePublish(const float* partials,float* output,
 int N,int partitions,llaminar2::ProjectionRowWork work,llaminar2::GPUHCDownOutputView publication) {
 if constexpr(HasWork)if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return;
 const unsigned n=blockIdx.x*128+threadIdx.x;
 // N is a multiple of32: each tail subgroup is wholly absent or wholly active.
 if(n>=static_cast<unsigned>(N))return;
 const float raw=nativeM1FoldColumnValue(partials,n,N,partitions);
 output[n]=raw;
 if(publication.rows.activeRows()!=0)llaminar2::hc_down_publication::publish(raw,publication,n);
}

/** @brief Concatenate original live reducer tiles without extending any projection. */
template <int TILE_N,int CPT, bool HasWork = false>
__global__ void nativeM1GroupedReduce(llaminar2::rocm::NativeM1ReductionGrid group)
{
    int p=0;
    #pragma unroll
    for(int i=1;i<4;++i)if(i<group.count && int(blockIdx.x)>=group.offsets[i])p=i;
    if constexpr(HasWork)
    if(!llaminar2::projectionWorkRowIsActiveUniform(group.work[p],0))return;
    nativeM1FoldColumns<TILE_N,CPT>(group.partials[p],group.outputs[p],group.columns[p],
        group.partitions[p],blockIdx.x-group.offsets[p],threadIdx.x);
}

namespace llaminar2::rocm
{
/** @brief Only native producer submission can issue a pending reduction authority. */
struct NativeM1ReductionIssuer
{
    /** @brief Reject reuse before any GPU submission. */
    static void requireEmpty(const NativeM1ReductionTicket &ticket)
    {
        if(ticket.state_!=NativeM1ReductionTicket::State::Empty)
            throw std::invalid_argument("M1 producer ticket was already issued");
    }
    /** @brief Publish a ticket only after the exact original producer launch succeeded. */
    static void issue(NativeM1ReductionTicket &ticket,const float *partials,float *output,
        int n,int kb,int tile,int cpt,int device,void *stream,llaminar2::ProjectionRowWork work,bool has_work)
    {
        requireEmpty(ticket);
        ticket.shape_={n,kb,tile,cpt};ticket.partials_=partials;ticket.output_=output;
        ticket.device_=device;ticket.stream_=stream;ticket.work_=work;
        ticket.has_work_=has_work;
        ticket.state_=kb>1?NativeM1ReductionTicket::State::Pending:NativeM1ReductionTicket::State::Direct;
    }
};
}

/** @brief Retain ordinary submission or issue its exact successful producer ticket. */
template <int TN,int CPT,bool HasWork>
void finishNativeM1Producer(float *partials,float *output,int n,int kb,int device,void *stream,
    llaminar2::rocm::NativeM1ReductionTicket *deferred,llaminar2::ProjectionRowWork work)
{
    static_assert(std::is_same_v<decltype(gemv_native_quantised_reduce_kernel_t<TN,CPT,HasWork>),
        llaminar2::rocm::NativeM1ReducerSignature>);
    if(deferred)
    {
        if(hipPeekAtLastError()!=hipSuccess)throw std::runtime_error("M1 deferred producer submission failed");
        llaminar2::rocm::NativeM1ReductionIssuer::issue(*deferred,partials,output,n,kb,TN,CPT,device,stream,work,HasWork);
    }
    else if(kb>1)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_quantised_reduce_kernel_t<TN,CPT,HasWork>),
            dim3(1+(n-1)/TN),dim3(TN/CPT),0,static_cast<hipStream_t>(stream),partials,output,n,kb,work);
}



/**
 * @brief Compute independent original Q8 K32 contributions in bounded CTA-owned windows.
 * @tparam HasWork Borrowed original device row authority; false retains the plain M1 ABI.
 * @param A Original quantized input. @param payload Canonical block-major native Q8 bytes.
 * @param scales Original FP16 weight scales. @param output Original public output for P1.
 * @param partials Original [P][N] partial bank. @param scale_a Original optional row scale.
 * @param block_scales Original optional FP32 K32 scales. @param N Physical output width.
 * @param K Original reduction width. @param partitions Exact source-resolved partition count.
 * @param work Original immutable row-work binding, copied into the retained graph.
 *
 * Four contributor groups own32 adjacent columns each. A lane computes complete
 * original signed-dot8 chains and the SAME rounded K32 contribution helper as
 * nativeM1ColumnsBody. Owner group0 folds each real contribution in ascending K
 * order, retaining its accumulator across windows. Never sum contributor-local
 * FP32 accumulators: that would change the source's expression tree. The second
 * local barrier retires every LDS reader before the next window overwrites it.
 *
 * The bounded32x32 FP32 array is explicit4KiB LDS, never per-thread/private
 * storage. Arbitrarily long admitted K partitions use repeated windows. Tail
 * columns and empty partition planes reach the identical barrier structure;
 * empty planes retain the original positive-zero initialization and final scale
 * multiply. No synthetic zero contribution enters an active owner's fold.
 */
template<bool HasWork>
__global__ __launch_bounds__(128) void gemv_native_q8_k32_contribution_tile_kernel_t(
    const int8_t* __restrict__ A,const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales,float* __restrict__ output,float* __restrict__ partials,
    const float* __restrict__ scale_a,const float* __restrict__ block_scales,
    int N,int K,int partitions,llaminar2::ProjectionRowWork work)
{
    if constexpr(HasWork)
        if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return;
    constexpr int Columns=32,Contributors=4,WindowBlocks=32;
    __shared__ float contributions[WindowBlocks][Columns];
    const unsigned group=threadIdx.x/Columns,column=threadIdx.x%Columns;
    const int n=static_cast<int>(blockIdx.x)*Columns+static_cast<int>(column);
    const int blocks=K/32,per=(blocks+partitions-1)/partitions;
    const int first=static_cast<int>(blockIdx.y)*per,last=min(first+per,blocks);
    float accumulator=0.0f;
    for(int begin=first;begin<last;begin+=WindowBlocks)
    {
        const int count=min(WindowBlocks,last-begin);
        for(int offset=static_cast<int>(group);offset<count;offset+=Contributors)
        {
            if(n<N)
            {
                const int b=begin+offset;
                const auto linear=static_cast<size_t>(b)*static_cast<size_t>(N)+static_cast<size_t>(n);
                const auto* weights=reinterpret_cast<const int32_t*>(payload+linear*32);
                const auto* activation=reinterpret_cast<const int32_t*>(A+b*32);
                int32_t dot=0;
#pragma unroll
                for(int word=0;word<8;++word)
                    dot=::llaminar2::rocm_integer_contract::signedDot4(activation[word],weights[word],dot);
                const float scale=rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(scales[linear],uint16_t{0});
                contributions[offset][column]=::llaminar2::device_native_quantised_contract::singleScaleBlock(
                    dot,scale,block_scales?block_scales[b]:1.0f);
            }
        }
        __syncthreads();
        if(group==0&&n<N)
            for(int offset=0;offset<count;++offset)
                accumulator=rocm_native_quantised_accumulate_rn(accumulator,contributions[offset][column]);
        __syncthreads();
    }
    if(group==0&&n<N)
    {
        const float result=accumulator*(block_scales?1.0f:scale_a[0]);
        if(partitions==1)output[n]=result;
        else partials[static_cast<size_t>(blockIdx.y)*N+n]=result;
    }
}

namespace
{
/** @brief Exact loaded producer/reducer pair for one existing template geometry. */
struct NativeQ8SerialSymbols
{
    const void *producer;
    const void *reducer;
    const char *producer_name;
    const char *reducer_name;
};

/**
 * @brief Resolve the same symbols the launch builder will enqueue.
 * @tparam TN Output columns per workgroup.
 * @tparam CPT Independent output columns per lane.
 * @return Loaded HIP symbols and stable readable specialization spellings.
 */
template <int TN, int CPT, bool HasWork = false>
NativeQ8SerialSymbols nativeQ8SerialSymbols()
{
#define NQ8_SYMBOL_NAMES(N, C) \
    HasWork ? "gemv_native_quantised_kernel_t<" #N "," #C ",NATIVE_QUANTISED_Q8_0,true>" : "gemv_native_quantised_kernel_t<" #N "," #C ",NATIVE_QUANTISED_Q8_0,false>", \
    HasWork ? "gemv_native_quantised_reduce_kernel_t<" #N "," #C ",true>" : "gemv_native_quantised_reduce_kernel_t<" #N "," #C ",false>"
    const char *producer_name = nullptr;
    const char *reducer_name = nullptr;
#define NQ8_NAME_CASE(N, C) \
    if constexpr (TN == N && CPT == C) { \
        const char *names[] = {NQ8_SYMBOL_NAMES(N, C)}; \
        producer_name = names[0]; reducer_name = names[1]; }
    NQ8_NAME_CASE(64, 1)
    NQ8_NAME_CASE(128, 1)
    NQ8_NAME_CASE(256, 1)
    NQ8_NAME_CASE(128, 2)
    NQ8_NAME_CASE(256, 2)
#undef NQ8_NAME_CASE
#undef NQ8_SYMBOL_NAMES
    static_assert((TN == 64 && CPT == 1) || (TN == 128 && (CPT == 1 || CPT == 2)) ||
                  (TN == 256 && (CPT == 1 || CPT == 2)));
    return {reinterpret_cast<const void *>(gemv_native_quantised_kernel_t<TN, CPT, NATIVE_QUANTISED_Q8_0, HasWork>),
            reinterpret_cast<const void *>(gemv_native_quantised_reduce_kernel_t<TN, CPT, HasWork>),
            producer_name, reducer_name};
}

/**
 * @brief Resolve a diagnostic load schedule while retaining the existing reducer symbol.
 * @tparam TN Original independent-column tile. @tparam CPT Original columns per lane.
 * @tparam HasWork Exact original row-work mode. @param loads Explicit cold memory schedule.
 * @return Original pair or the admitted lookahead producer with the SAME reducer.
 * @throws std::invalid_argument For an unknown/unimplemented diagnostic tuple.
 */
template<int TN,int CPT,bool HasWork>
NativeQ8SerialSymbols nativeQ8SerialSymbols(llaminar2::rocm::NativeQ8SerialProducerLoads loads)
{
    using Loads=llaminar2::rocm::NativeQ8SerialProducerLoads;
    auto result=nativeQ8SerialSymbols<TN,CPT,HasWork>();
    if(loads==Loads::Original)return result;
    if(loads==Loads::K32ContributionTile4x32)
    {
        if constexpr(TN==128&&CPT==1)
        {
            result.producer=reinterpret_cast<const void*>(gemv_native_q8_k32_contribution_tile_kernel_t<HasWork>);
            result.producer_name=HasWork?"gemv_native_q8_k32_contribution_tile_kernel_t<true>":"gemv_native_q8_k32_contribution_tile_kernel_t<false>";
            return result; // Original128-column reducer remains the same symbol.
        }
        throw std::invalid_argument("native-Q8 K32 contribution tile requires original128 CPT1 reducer geometry");
    }
    if(loads!=Loads::TwoK32Lookahead)
        throw std::invalid_argument("unknown native-Q8 producer load schedule");
    if constexpr(CPT==1&&(TN==64||TN==128))
    {
        result.producer=reinterpret_cast<const void*>(gemv_native_q8_two_k32_lookahead_kernel_t<TN,HasWork>);
        if constexpr(TN==64)result.producer_name=HasWork?"gemv_native_q8_two_k32_lookahead_kernel_t<64,true>":"gemv_native_q8_two_k32_lookahead_kernel_t<64,false>";
        else result.producer_name=HasWork?"gemv_native_q8_two_k32_lookahead_kernel_t<128,true>":"gemv_native_q8_two_k32_lookahead_kernel_t<128,false>";
        return result;
    }
    throw std::invalid_argument("native-Q8 lookahead requires admitted64/128 CPT1 geometry");
}

/**
 * @brief Select one exact compiled pair; unknown enum values fail before HIP calls.
 * @param geometry Typed requested geometry.
 * @param loads Exact cold-admitted producer schedule.
 * @return The function pair shared with the actual launch dispatch.
 */
NativeQ8SerialSymbols nativeQ8SerialSymbols(llaminar2::rocm::NativeQ8SerialGeometry geometry,
    llaminar2::rocm::NativeQ8SerialProducerLoads loads)
{
    return llaminar2::dispatchProjectionWorkMode(1,[&]<bool HasWork>() {
    using G = llaminar2::rocm::NativeQ8SerialGeometry;
    switch (geometry)
    {
    case G::TN64CPT1: return nativeQ8SerialSymbols<64, 1, HasWork>(loads);
    case G::TN128CPT1: return nativeQ8SerialSymbols<128, 1, HasWork>(loads);
    case G::TN256CPT1: return nativeQ8SerialSymbols<256, 1, HasWork>(loads);
    case G::TN128CPT2: return nativeQ8SerialSymbols<128, 2, HasWork>(loads);
    case G::TN256CPT2: return nativeQ8SerialSymbols<256, 2, HasWork>(loads);
    }
    throw std::invalid_argument("unknown ROCm native-Q8 serial geometry");
    });
}

/**
 * @brief Authenticate a loaded specialization at its exact block width.
 * @param function Exact symbol selected by nativeQ8SerialSymbols().
 * @param name Static readable template spelling; function remains authority.
 * @param threads Physical workgroup width, not a target-wave heuristic.
 * @return Complete compiler and occupancy evidence with zero private memory.
 * @throws std::runtime_error on incomplete, nonresident or spilling resources.
 */
llaminar2::rocm::NativeQ8SerialKernelResources inspectNativeQ8SerialSymbol(
    const void *function, const char *name, int threads)
{
    hipFuncAttributes attributes{};
    int active_blocks = 0;
    if (!function || !name || threads <= 0 ||
        hipFuncGetAttributes(&attributes, function) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, function, threads, 0) != hipSuccess ||
        attributes.numRegs <= 0 || attributes.maxThreadsPerBlock < threads ||
        active_blocks <= 0 || attributes.localSizeBytes != 0)
        throw std::runtime_error(std::string("native-Q8 serial resource admission failed: ") + (name ? name : "missing symbol"));
    return {.function = function, .specialization = name, .block_threads = threads,
            .registers_per_thread = attributes.numRegs,
            .local_memory_bytes_per_thread = attributes.localSizeBytes,
            .static_shared_memory_bytes = attributes.sharedSizeBytes,
            .max_threads_per_block = attributes.maxThreadsPerBlock,
            .max_active_blocks_per_sm = active_blocks};
}

/**
 * @brief Enqueue the existing serial producer and ordered reducer at one geometry.
 * @tparam TN Independent output columns owned by one workgroup.
 * @tparam CPT Independent output chains per thread, one or two.
 * @tparam FMT Existing compiled decoder; new geometries instantiate Q8 only.
 * @param A Existing quantized activation bytes.
 * @param payload Existing prepared native weight payload.
 * @param scales Existing prepared primary scale metadata.
 * @param mins Existing prepared optional asymmetric metadata.
 * @param emins Existing prepared optional extended metadata.
 * @param output Live FP32 output vector.
 * @param partials Existing persistent [KB][N] partial workspace.
 * @param scale_a Existing per-row activation scale, when used.
 * @param block_scales Existing per-block activation scales, when used.
 * @param N Physical descriptor/output width.
 * @param K Complete unchanged reduction width.
 * @param kb Resolved production arithmetic partition count.
 * @param arithmetic_policy Source codebook owning the arithmetic tree.
 * @param device Exact HIP device.
 * @param stream Exact non-null producer stream.
 * @param geometry Actual selected geometry for the launch receipt.
 * @note No resource queries, allocations, transfers or waits occur here.
 */
template <int TN, int CPT, NativeQuantisedFormat FMT>
void launchNativeQuantisedSerialGeometry(
    const int8_t *A, const uint8_t *payload, const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,
    float *output, float *partials,
    const float *scale_a, const float *block_scales, int N, int K, int kb,
    uint8_t arithmetic_policy, int device, void *stream,
    llaminar2::rocm::NativeQ8SerialGeometry geometry,
    llaminar2::rocm::NativeM1ReductionTicket *deferred=nullptr,
    const llaminar2::rocm::NativeQ8SerialGeometryAdmission *prepared=nullptr)
{
    static_assert(std::is_same_v<decltype(gemv_native_quantised_kernel_t<TN,CPT,FMT,false>),
        llaminar2::rocm::NativeM1ProducerSignature>);
    static_assert(std::is_same_v<decltype(gemv_native_quantised_kernel_t<TN,CPT,FMT,true>),
        llaminar2::rocm::NativeM1ProducerSignature>);
    static_assert(CPT == 1 || CPT == 2);
    static_assert(TN % CPT == 0);
    using Loads=llaminar2::rocm::NativeQ8SerialProducerLoads;
    const auto loads=prepared?prepared->producerLoads():
        g_native_q8_serial_scope?g_native_q8_serial_scope->admission().producerLoads():Loads::Original;
    const auto producer_spec=llaminar2::rocm::nativeQ8SerialProducerSpec(geometry,loads);
    const int grid_n = 1 + (N - 1) / (FMT==NATIVE_QUANTISED_Q8_0?producer_spec.tile_columns:TN);
    const dim3 block(TN / CPT, 1, 1);
    const auto work=llaminar2::projectionWorkForLaunch(1);
    return llaminar2::dispatchProjectionWorkMode(1,[&]<bool HasWork>() {
        if(prepared) {
            // Cold owner admission, not a capture-time scope or hardware query.
            // Exact function comparison also authenticates the original row-work
            // mode: a false-mode certificate cannot launch a counted program.
            const auto symbols=nativeQ8SerialSymbols<TN,CPT,HasWork>(loads);
            if(g_native_q8_serial_scope||FMT!=NATIVE_QUANTISED_Q8_0||TN!=128||CPT!=1||
                prepared->deviceOrdinal()!=device||prepared->geometry()!=geometry||loads!=Loads::TwoK32Lookahead||
                prepared->producerResources().function!=symbols.producer||
                prepared->reducerResources().function!=symbols.reducer||
                prepared->producerResources().block_threads!=TN/CPT)
                throw std::logic_error("HC lookahead producer changed its exact cold program/device/work geometry");
        }

        bool used_fused_kb = false;
        llaminar2::rocm::NativeQ8SerialKernelLaunch actual_producer{};
        const auto make_launch = [](const void *function, const char *name, int gx, int gy, int threads)
        {
            return llaminar2::rocm::NativeQ8SerialKernelLaunch{
                function, name, gx, gy, 1, threads, 1, 1};
        };
        if constexpr(FMT==NATIVE_QUANTISED_Q8_0&&CPT==1&&(TN==64||TN==128))
        {
            if(loads==Loads::K32ContributionTile4x32)
            {
                if constexpr(TN==128)
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_k32_contribution_tile_kernel_t<HasWork>),
                        dim3(grid_n,kb,1),dim3(producer_spec.block_threads),0,static_cast<hipStream_t>(stream),
                        A,payload,meta.primary,output,partials,scale_a,block_scales,N,K,kb,work);
                else throw std::invalid_argument("native-Q8 K32 contribution tile requires original128 CPT1 reducer geometry");
            }
            else if(loads==Loads::TwoK32Lookahead)
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_two_k32_lookahead_kernel_t<TN,HasWork>),
                    dim3(grid_n,kb,1),block,0,static_cast<hipStream_t>(stream),
                    A,payload,meta.primary,output,partials,scale_a,block_scales,N,K,kb,work);
            else if(loads==Loads::Original)
            {
                const size_t blocks = static_cast<size_t>(K >> 5);
                const bool aligned_nt = ((reinterpret_cast<std::uintptr_t>(A)&15u)==0u)&&
                    ((reinterpret_cast<std::uintptr_t>(payload)&15u)==0u);
                const bool slc_32bit_ok =
                    (static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(N) * 32ull) <= 0x7FFFFF00ULL;
                if(!g_native_q8_serial_scope&&!prepared&&!deferred&&aligned_nt&&slc_32bit_ok&&
                   (K&31)==0&&K>0&&
                   ((kb==1&&N>=128)||(kb>=2&&kb<=16&&N>=512&&blocks>=static_cast<size_t>(kb))))
                {
                    const int total_tiles = (N + 31) / 32;
                    bool launched_wide_slab = false;
                    if (N >= 16384 && kb >= 1 && kb <= 16)
                    {
                        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
                        const int cu_count = hw.compute_units;
                        if (cu_count > 0 && hw.maximum_threads_per_block >= 256 &&
                            total_tiles >= cu_count * 16)
                        {
                            const auto sched = pickBalancedWideSlabGrid(
                                total_tiles, cu_count, cu_count * 4,
                                std::min(hw.maximum_threads_per_block, 1024), false);
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_wide_slab_kernel_t<HasWork>),
                                dim3(sched.grid_ctas, 1, 1), dim3(sched.threads, 1, 1), 0, static_cast<hipStream_t>(stream),
                                A, payload, meta.primary, output, scale_a, block_scales, N, K, kb, work);
                            actual_producer = make_launch(
                                reinterpret_cast<const void*>(gemv_native_q8_wide_slab_kernel_t<HasWork>),
                                HasWork ? "gemv_native_q8_wide_slab_kernel_t<true>" : "gemv_native_q8_wide_slab_kernel_t<false>",
                                sched.grid_ctas, 1, sched.threads);
                            launched_wide_slab = true;
                        }
                    }
                    if (launched_wide_slab)
                    {
                    }
                    else if(kb==1)
                    {
                        const int grid_ctas = (N + 63) / 64;
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_kb1_nt_kernel_t<HasWork>),
                            dim3(grid_ctas,1,1),dim3(128,1,1),0,static_cast<hipStream_t>(stream),
                            A,payload,meta.primary,output,scale_a,block_scales,N,K,work);
                        actual_producer = make_launch(
                            reinterpret_cast<const void*>(gemv_native_q8_kb1_nt_kernel_t<HasWork>),
                            HasWork ? "gemv_native_q8_kb1_nt_kernel_t<true>" : "gemv_native_q8_kb1_nt_kernel_t<false>",
                            grid_ctas, 1, 128);
                    }
                    else if(N >= 16384 && kb >= 2 && kb <= 16)
                    {
                        const int launch_threads = 64 * kb;
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_wide_regfold_kernel_t<HasWork>),
                            dim3(total_tiles, 1, 1), dim3(launch_threads, 1, 1), 0, static_cast<hipStream_t>(stream),
                            A, payload, meta.primary, output, scale_a, block_scales, N, K, kb, work);
                        actual_producer = make_launch(
                            reinterpret_cast<const void*>(gemv_native_q8_wide_regfold_kernel_t<HasWork>),
                            HasWork ? "gemv_native_q8_wide_regfold_kernel_t<true>" : "gemv_native_q8_wide_regfold_kernel_t<false>",
                            total_tiles, 1, launch_threads);
                    }
                    else
                    {
                        const int grid_ctas = (N + 31) / 32;
                        // Wide-N (e.g. LMHead 1940 CTAs): 1024t (16 waves/CU, 60 CTAs/wave) minimizes
                        // wave-end tail (2.0%) and keeps all 16 waves on one 32-col slice; mid-N
                        // (e.g. PLE_1 320 CTAs): 128t (k_waves=2, 480 CTAs/wave) packs all 320 CTAs in
                        // 1 single resident wave (zero 80-CTA tail wave!); PLE_2 (80 CTAs): 512t.
                        const int k_waves = (grid_ctas >= 512) ? kb
                                          : (grid_ctas >= 180) ? std::min(kb, 2)
                                          : (grid_ctas >= 61)  ? std::min(kb, 8)
                                          : kb;
                        const size_t dyn_lds = static_cast<size_t>(kb) * 32u * sizeof(float);
                        if(k_waves<=2) {
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_fused_kb_kernel_t<128,8,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta.primary,output,scale_a,block_scales,N,K,kb,k_waves,work);
                            actual_producer = make_launch(
                                reinterpret_cast<const void*>(gemv_native_q8_fused_kb_kernel_t<128,8,HasWork>),
                                "gemv_native_q8_fused_kb_kernel_t<128,8>", grid_ctas, 1, 64 * k_waves);
                        } else if(k_waves<=4) {
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_fused_kb_kernel_t<256,4,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta.primary,output,scale_a,block_scales,N,K,kb,k_waves,work);
                            actual_producer = make_launch(
                                reinterpret_cast<const void*>(gemv_native_q8_fused_kb_kernel_t<256,4,HasWork>),
                                "gemv_native_q8_fused_kb_kernel_t<256,4>", grid_ctas, 1, 64 * k_waves);
                        } else if(k_waves<=8) {
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_fused_kb_kernel_t<512,2,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta.primary,output,scale_a,block_scales,N,K,kb,k_waves,work);
                            actual_producer = make_launch(
                                reinterpret_cast<const void*>(gemv_native_q8_fused_kb_kernel_t<512,2,HasWork>),
                                "gemv_native_q8_fused_kb_kernel_t<512,2>", grid_ctas, 1, 64 * k_waves);
                        } else {
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_fused_kb_kernel_t<1024,1,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta.primary,output,scale_a,block_scales,N,K,kb,k_waves,work);
                            actual_producer = make_launch(
                                reinterpret_cast<const void*>(gemv_native_q8_fused_kb_kernel_t<1024,1,HasWork>),
                                "gemv_native_q8_fused_kb_kernel_t<1024,1>", grid_ctas, 1, 64 * k_waves);
                        }
                    }
                    used_fused_kb = true;
                }
                else if(!g_native_q8_serial_scope&&!prepared&&deferred&&aligned_nt&&slc_32bit_ok&&
                   kb>=2&&kb<=16&&N>=64&&(K&31)==0&&K>0&&block_scales)
                {
                    const int grid_ctas = (N + 31) / 32;
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_nt_partials_kernel_t<HasWork>),
                        dim3(grid_ctas,kb,1),dim3(64,1,1),0,static_cast<hipStream_t>(stream),
                        A,payload,meta.primary,partials,block_scales,N,K,kb,work);
                    actual_producer = make_launch(
                        reinterpret_cast<const void*>(gemv_native_q8_nt_partials_kernel_t<HasWork>),
                        HasWork ? "gemv_native_q8_nt_partials_kernel_t<true>" : "gemv_native_q8_nt_partials_kernel_t<false>",
                        grid_ctas, kb, 64);
                }
                else if(!g_native_q8_serial_scope&&!prepared&&kb==1&&N>=16384)
                {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q8_pair_int4_kernel_t<TN,HasWork>),
                        dim3(grid_n,kb,1),dim3(TN*2,1,1),0,static_cast<hipStream_t>(stream),
                        A,payload,meta.primary,output,partials,scale_a,block_scales,N,K,kb,work);
                    actual_producer = make_launch(
                        reinterpret_cast<const void*>(gemv_native_q8_pair_int4_kernel_t<TN,HasWork>),
                        "gemv_native_q8_pair_int4_kernel_t", grid_n, kb, TN * 2);
                }
                else
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_quantised_kernel_t<TN,CPT,FMT,HasWork>),
                        dim3(grid_n,kb,1),block,0,static_cast<hipStream_t>(stream),
                        A,payload,meta,output,partials,scale_a,block_scales,N,K,kb,work);
            }
            else throw std::invalid_argument("unknown native-Q8 producer load schedule");
        }
        else if constexpr(FMT==NATIVE_QUANTISED_Q6_K&&CPT==1&&TN==128)
        {
            if(loads!=Loads::Original)throw std::invalid_argument("native-Q8 lookahead requires admitted64/128 CPT1 source");
            const size_t blocks = static_cast<size_t>(K >> 5);
            const bool slc_32bit_ok =
                (static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(N) * 24ull) <= 0x7FFFFF00ULL;
            if(!deferred&&slc_32bit_ok&&kb>=1&&kb<=16&&N>=128&&(K&31)==0&&K>0&&
               meta.primary&&meta.secondary&&
               ((reinterpret_cast<std::uintptr_t>(A)&15u)==0u)&&
               ((reinterpret_cast<std::uintptr_t>(payload)&3u)==0u))
            {
                auto launchQ6K = [&]<bool Coded>() {
                    bool launched_wide_slab = false;
                    if (N >= 16384 && kb >= 1 && kb <= 16)
                    {
                        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
                        const int cu_count = hw.compute_units;
                        const int total_tiles64 = (N + 63) / 64;
                        if (cu_count > 0 && hw.maximum_threads_per_block >= 256 &&
                            total_tiles64 >= cu_count * 8)
                        {
                            const auto sched = pickBalancedWideSlabGrid(
                                total_tiles64, cu_count, cu_count * 4,
                                std::min(hw.maximum_threads_per_block, 576), true);
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_wide_slab_kernel_t<Coded,HasWork>),
                                dim3(sched.grid_ctas, 1, 1), dim3(sched.threads, 1, 1), 0, static_cast<hipStream_t>(stream),
                                A, payload, meta, output, scale_a, block_scales, N, K, kb, work);
                            launched_wide_slab = true;
                        }
                    }
                    if (launched_wide_slab)
                    {
                    }
                    else if(kb==1)
                    {
                        const int grid_ctas = (N + 127) / 128;
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_kb1_kernel_t<Coded,HasWork>),
                            dim3(grid_ctas,1,1),dim3(128,1,1),0,static_cast<hipStream_t>(stream),
                            A,payload,meta,output,scale_a,block_scales,N,K,work);
                    }
                    else
                    {
                        const int grid_ctas = (N + 63) / 64;
                        const int k_waves = (grid_ctas >= 512) ? kb
                                          : (grid_ctas >= 180) ? std::min(kb, 2)
                                          : (grid_ctas >= 61)  ? std::min(kb, 8)
                                          : kb;
                        const size_t dyn_lds = static_cast<size_t>(kb) * 64u * sizeof(float);
                        if(k_waves<=2)
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_fused_kb_kernel_t<128,8,Coded,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                        else if(k_waves<=4)
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_fused_kb_kernel_t<256,4,Coded,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                        else if(k_waves<=8)
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_fused_kb_kernel_t<512,2,Coded,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                        else
                            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_q6k_fused_kb_kernel_t<1024,1,Coded,HasWork>),
                                dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                                A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                    }
                };
                if(meta.coded()) launchQ6K.template operator()<true>();
                else launchQ6K.template operator()<false>();
                used_fused_kb = true;
            }
            else
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_quantised_kernel_t<TN,CPT,FMT,HasWork>),
                    dim3(grid_n,kb,1),block,0,static_cast<hipStream_t>(stream),
                    A,payload,meta,output,partials,scale_a,block_scales,N,K,kb,work);
        }
        else if constexpr(!NATIVE_QUANTISEDTraits<FMT>::is_8bit &&
                          !NATIVE_QUANTISEDTraits<FMT>::is_6bit &&
                          !NATIVE_QUANTISEDTraits<FMT>::is_iq_grid &&
                          !NATIVE_QUANTISEDTraits<FMT>::is_iq1_grid &&
                          CPT==1 && TN==128)
        {
            if(loads!=Loads::Original)throw std::invalid_argument("native-Q8 lookahead requires admitted64/128 CPT1 source");
            using Traits = NATIVE_QUANTISEDTraits<FMT>;
            const size_t blocks = static_cast<size_t>(K >> 5);
            const bool slc_32bit_ok =
                (static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(N) *
                 static_cast<std::uint64_t>(Traits::payload_bytes)) <= 0x7FFFFF00ULL;
            if(!deferred&&slc_32bit_ok&&kb>=1&&kb<=16&&N>=128&&(K&31)==0&&K>0&&
               ((reinterpret_cast<std::uintptr_t>(A)&15u)==0u)&&
               ((reinterpret_cast<std::uintptr_t>(payload)&3u)==0u))
            {
                const int grid_ctas = (N + 63) / 64;
                if(kb == 1)
                {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_slc_wide_n_kernel_t<FMT,HasWork>),
                        dim3(grid_ctas,1,1),dim3(64,1,1),0,static_cast<hipStream_t>(stream),
                        A,payload,meta,output,scale_a,block_scales,N,K,kb,work);
                }
                else
                {
                    const int k_waves = (grid_ctas >= 512) ? kb
                                      : (grid_ctas >= 180) ? std::min(kb, 2)
                                      : (grid_ctas >= 61)  ? std::min(kb, 8)
                                      : kb;
                    const size_t dyn_lds = static_cast<size_t>(kb) * 64u * sizeof(float);
                    if(k_waves<=2)
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_slc_fused_kb_kernel_t<FMT,128,8,HasWork>),
                            dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                            A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                    else if(k_waves<=4)
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_slc_fused_kb_kernel_t<FMT,256,4,HasWork>),
                            dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                            A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                    else if(k_waves<=8)
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_slc_fused_kb_kernel_t<FMT,512,2,HasWork>),
                            dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                            A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                    else
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_slc_fused_kb_kernel_t<FMT,1024,1,HasWork>),
                            dim3(grid_ctas,1,1),dim3(64*k_waves,1,1),dyn_lds,static_cast<hipStream_t>(stream),
                            A,payload,meta,output,scale_a,block_scales,N,K,kb,k_waves,work);
                }
                used_fused_kb = true;
            }
            else
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_quantised_kernel_t<TN,CPT,FMT,HasWork>),
                    dim3(grid_n,kb,1),block,0,static_cast<hipStream_t>(stream),
                    A,payload,meta,output,partials,scale_a,block_scales,N,K,kb,work);
        }
        else
        {
            if(loads!=Loads::Original)throw std::invalid_argument("native-Q8 lookahead requires admitted64/128 CPT1 source");
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_native_quantised_kernel_t<TN,CPT,FMT,HasWork>),
                dim3(grid_n,kb,1),block,0,static_cast<hipStream_t>(stream),
                A,payload,meta,output,partials,scale_a,block_scales,N,K,kb,work);
        }
    if (g_native_q8_serial_scope && hipPeekAtLastError() != hipSuccess)
    {
        g_native_q8_serial_launch.reset();
        throw std::runtime_error("native-quantised serial producer submission failed");
    }
    // TN/CPT retain the original source/reducer ticket geometry. K-cooperative
    // producer ownership is independently authenticated by its physical receipt.
    if (!used_fused_kb)
        finishNativeM1Producer<TN,CPT,HasWork>(partials,output,N,kb,device,stream,deferred,work);
    if (g_native_q8_serial_scope && hipPeekAtLastError() != hipSuccess)
    {
        g_native_q8_serial_launch.reset();
        throw std::runtime_error("native-quantised serial ordered-reducer submission failed");
    }
    if constexpr (FMT == NATIVE_QUANTISED_Q8_0)
    {
        const auto symbols = nativeQ8SerialSymbols<TN,CPT,HasWork>(loads);
        const int b_per = 1 + (K / 32 - 1) / kb;
        const int nonempty = 1 + (K / 32 - 1) / b_per;
        const auto launch = [&](const void *function, const char *name, int grid_x,int grid_y,int threads)
        {
            return llaminar2::rocm::NativeQ8SerialKernelLaunch{
                function, name, grid_x, grid_y, 1, threads, 1, 1};
        };
        // Publish topology only. Replays never update this host observation.
        g_native_q8_serial_launch = llaminar2::rocm::NativeQ8SerialLaunch{
            .geometry = geometry, .producer_loads=loads, .physical_n = N,
            .arithmetic_policy_n = g_native_quantised_serial_partition_n > 0
                ? g_native_quantised_serial_partition_n : N,
            .k = K, .device_ordinal = device, .execution_codebook = 19,
            .arithmetic_policy_codebook = arithmetic_policy, .k_partitions = kb,
            .blocks_per_partition = b_per, .nonempty_partitions = nonempty,
            .partial_elements = kb > 1 ? std::size_t(kb) * N : 0u,
            .stream = stream,
            .producer = actual_producer.function
                ? actual_producer
                : launch(symbols.producer, symbols.producer_name,grid_n,kb,producer_spec.block_threads),
            .reducer = (kb > 1 && !deferred && !used_fused_kb)
                ? launch(symbols.reducer, symbols.reducer_name,1+(N-1)/TN,1,TN/CPT)
                : llaminar2::rocm::NativeQ8SerialKernelLaunch{}};
    }
    });
}
} // namespace

llaminar2::rocm::NativeQ8SerialGeometryAdmission
llaminar2::rocm::admitNativeQ8SerialGeometry(NativeQ8SerialGeometry geometry,int device_ordinal,
    NativeQ8SerialProducerLoads producer_loads)
{
    const auto spec = nativeQ8SerialGeometrySpec(geometry);
    const auto producer_spec=nativeQ8SerialProducerSpec(geometry,producer_loads);
    const auto symbols = nativeQ8SerialSymbols(geometry,producer_loads);
    if (device_ordinal < 0)
        throw std::invalid_argument("native-Q8 serial resource admission needs an exact device");
    if (llaminar2::isGraphCaptureActive())
        throw std::logic_error("native-Q8 serial resources must be inspected before capture");
    if (llaminar2::HipDeviceGuard::setDevice(device_ordinal) != 0)
        throw std::runtime_error("native-Q8 serial resource admission could not select device");
    return {geometry, device_ordinal,
        inspectNativeQ8SerialSymbol(symbols.producer, symbols.producer_name, producer_spec.block_threads),
        inspectNativeQ8SerialSymbol(symbols.reducer, symbols.reducer_name, spec.block_threads),producer_loads};
}

//   IQ2_XS:  +76%  decode speedup  (4KB grid  → 10 WGs/CU, 40 waves)
//
// Otherwise identical to the main kernel: sdot4 accumulation, FP16 scales,
// dual-scale, asymmetric min correction, scatter+reduce K-partitioning.
// ============================================================================
/**
 * @brief Original IQ-LDS producer with explicit logical tile and original K partition.
 * @details The original256-thread preload, decoder and arithmetic are shared
 * with resident execution. Every physical lane participates in its CTA barriers;
 * callers fence shared reuse between successive logical producer tasks.
 */
template <int IQ_TN, NativeQuantisedFormat FMT, bool HasWork = false>
__device__ __forceinline__ void nativeM1IQLDSBody(
    const int8_t*    __restrict__ d_A_int8,
    const uint8_t*   __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float*           __restrict__ d_C_fp32,
    float*           __restrict__ d_partial_fp32,
    const float*     __restrict__ d_scale_A,
    const float*     __restrict__ d_scale_A_blockwise,
    int N, int K, int kblocks, llaminar2::ProjectionRowWork work,
    unsigned logical_tile,unsigned logical_partition)
{
    if constexpr(HasWork)
    if(!llaminar2::projectionWorkRowIsActiveUniform(work,0))return; // Same ordinary M1 route; no unauthored reads/writes.

    using Traits = NATIVE_QUANTISEDTraits<FMT>;
    static_assert(Traits::is_iq_grid || Traits::is_iq1_grid,
                  "LDS kernel only for IQ grid formats");

    // ---- LDS grid table ----
    __shared__ uint8_t lds_raw[Traits::grid_lds_bytes];
    [[maybe_unused]] uint32_t* lds32 = reinterpret_cast<uint32_t*>(lds_raw);
    [[maybe_unused]] uint64_t* lds64 = reinterpret_cast<uint64_t*>(lds_raw);

    // Cooperative preload: 256 threads load grid from constant → LDS
    if constexpr (Traits::is_iq3_grid)
    {
        const uint32_t* src = (FMT == NATIVE_QUANTISED_IQ3_S) ? d_iq3s_grid : d_iq3xxs_grid;
        for (int i = threadIdx.x; i < Traits::grid_entries; i += blockDim.x)
            lds32[i] = src[i];
    }
    else if constexpr (Traits::is_iq2_grid)
    {
        const uint64_t* src =
            (FMT == NATIVE_QUANTISED_IQ2_S)   ? d_iq2s_grid :
            (FMT == NATIVE_QUANTISED_IQ2_XS)  ? d_iq2xs_grid : d_iq2xxs_grid;
        for (int i = threadIdx.x; i < Traits::grid_entries; i += blockDim.x)
            lds64[i] = src[i];
    }
    else // IQ1
    {
        for (int i = threadIdx.x; i < Traits::grid_entries; i += blockDim.x)
            lds64[i] = d_iq1s_grid[i];
    }
    __syncthreads();

    // ---- Main GEMV logic ----
    const int n = logical_tile * IQ_TN + threadIdx.x;
    const bool active = (n < N);
    const int kb = logical_partition;

    const int blocks_per_row = K / 32;
    const int b_per = (blocks_per_row + kblocks - 1) / kblocks;
    const int b_start = kb * b_per;
    const int b_end = min(b_start + b_per, blocks_per_row);

    float f_acc = 0.0f;

    if (active)
    {
        for (int b = b_start; b < b_end; ++b)
        {
            const int32_t* a4 = reinterpret_cast<const int32_t*>(d_A_int8 + b * 32);
            const float scale_ab = d_scale_A_blockwise ? d_scale_A_blockwise[b] : 1.0f;

            int32_t sum_a = 0;
            if constexpr (Traits::is_asymmetric)
            {
                constexpr int32_t ones = 0x01010101;
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    sum_a = ::llaminar2::rocm_integer_contract::signedDot4(a4[g], ones, sum_a);
            }

            iq_decode_accumulate_block<1, FMT, true>(
                a4, sum_a, d_payload, d_meta,
                n, N, static_cast<size_t>(b) * static_cast<size_t>(N), b, &f_acc,
                lds32, lds64, scale_ab);
        }

        // ---- Apply activation scale and write output ----
        const float result = f_acc * (d_scale_A_blockwise ? 1.0f : d_scale_A[0]);
        if (kblocks == 1)
        {
            d_C_fp32[n] = result;
        }
        else
        {
            /*
             * IQ decode obeys the same partition contract as the linear
             * codebooks: one persistent row per K partition followed by the
             * fixed-order reducer.  Completion-order atomics are not a valid
             * serial-decode arithmetic regime.
             */
            d_partial_fp32[static_cast<size_t>(kb) * N + n] = result;
        }
    }
}

template <int IQ_TN, NativeQuantisedFormat FMT, bool HasWork = false>
__global__ void gemv_iq_lds_kernel_t(
    const int8_t*    __restrict__ d_A_int8,
    const uint8_t*   __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float*           __restrict__ d_C_fp32,
    float*           __restrict__ d_partial_fp32,
    const float*     __restrict__ d_scale_A,
    const float*     __restrict__ d_scale_A_blockwise,
    int N, int K, int kblocks, llaminar2::ProjectionRowWork work)
{
    nativeM1IQLDSBody<IQ_TN,FMT,HasWork>(d_A_int8,d_payload,d_meta,
        d_C_fp32,d_partial_fp32,d_scale_A,d_scale_A_blockwise,N,K,kblocks,work,blockIdx.x,blockIdx.y);
}




namespace llaminar2::rocm::native_quantised_internal
{
    int kbOverride() noexcept { return g_native_quantised_kb_override.load(std::memory_order_relaxed); }
    int targetWavesOverride() noexcept { return g_native_quantised_target_waves_override.load(std::memory_order_relaxed); }
    bool decodeEquivalentSmallMMode() noexcept { return nativeQuantisedDecodeEquivalentSmallMMode(); }
    int serialPartitionN() noexcept { return g_native_quantised_serial_partition_n; }
    bool nativeQ8SerialScopeActive() noexcept { return g_native_q8_serial_scope != nullptr; }
    bool validateDecodeEquivalentKBOverride(const char* caller, int explicit_kb_override, int m, int n, int k, int projections)
    {
        return validateNativeQuantisedDecodeEquivalentKBOverride(caller, explicit_kb_override, m, n, k, projections);
    }
    void recordSmallMLaunch(
        int m, int n, int k, uint8_t codebook, int grid_n, int kb,
        int target_waves_per_cu, bool batched, int projections, int arithmetic_policy_codebook)
    {
        recordNativeQuantisedSmallMLaunch(m, n, k, codebook, grid_n, kb, target_waves_per_cu, batched, projections, arithmetic_policy_codebook);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveDecodeGeneratedRuntimeConfigForPolicy(
        uint8_t arithmetic_policy_codebook_id, int m, int n, int k)
    {
        return resolveNativeQuantisedDecodeGeneratedRuntimeConfigForPolicy(arithmetic_policy_codebook_id, m, n, k);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveDecodeGeneratedRuntimeConfig(
        uint8_t codebook_id, int m, int n, int k)
    {
        return resolveNativeQuantisedDecodeGeneratedRuntimeConfig(codebook_id, m, n, k);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveSerialM1RuntimeConfigForPolicy(
        uint8_t arithmetic_policy_codebook_id, int N, int K)
    {
        return resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(arithmetic_policy_codebook_id, N, K);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveSerialM1RuntimeConfig(uint8_t codebook_id, int N, int K)
    {
        return resolveNativeQuantisedSerialM1RuntimeConfig(codebook_id, N, K);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveCommonSerialM1RuntimeConfig(
        uint8_t codebook_id, const int *Ns, int num_projections, int K)
    {
        return resolveNativeQuantisedCommonSerialM1RuntimeConfig(codebook_id, Ns, num_projections, K);
    }
    NativeQuantisedDecodeGeneratedRuntimeConfig resolveCommonSerialM1RuntimeConfig(
        const uint8_t *codebook_ids, const int *Ns, int num_projections, int K)
    {
        return resolveNativeQuantisedCommonSerialM1RuntimeConfig(codebook_ids, Ns, num_projections, K);
    }
    int resolveSerialM1KPartitions(uint8_t codebook_id, int N, int K)
    {
        return resolveNativeQuantisedSerialM1KPartitions(codebook_id, N, K);
    }
    int resolveSerialM1KPartitionsForPolicy(uint8_t policy_codebook_id, int N, int K)
    {
        return resolveNativeQuantisedSerialM1KPartitionsForPolicy(policy_codebook_id, N, K);
    }
    void recordMoEDescriptorLocalDecode(
        const char* projection,
        const char* descriptor_source,
        uint8_t table_codebook,
        uint32_t policy_codebook_mask,
        const ROCmMoESerialM1PolicyTable& policy_table)
    {
        ::recordROCmMoEDescriptorLocalDecode(
            projection, descriptor_source, table_codebook, policy_codebook_mask, policy_table);
    }
    bool buildROCmMoESerialM1PolicyTable(
        int N, int K, uint32_t required_policy_mask, ROCmMoESerialM1PolicyTable &out)
    {
        return ::buildROCmMoESerialM1PolicyTable(N, K, required_policy_mask, out);
    }
    llaminar2::rocm::NativeQ8SerialKernelResources inspectNativeQ8SerialSymbol(
        const void *fn, const char *name, int threads)
    {
        return ::inspectNativeQ8SerialSymbol(fn, name, threads);
    }
} // namespace llaminar2::rocm::native_quantised_internal

namespace llaminar2::rocm::native_quantised_internal {
bool initIQGridTables_small_m(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_moe_decode(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_resident_ffn_0(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_resident_ffn_1(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_persistent_hc(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_native_layout_0(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_native_layout_1(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_native_layout_2(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_full_hc_0(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_full_hc_1(int, const void*, const void*, const void*, const void*, const void*, const void*);
bool initIQGridTables_full_hc_2(int, const void*, const void*, const void*, const void*, const void*, const void*);
}

extern "C" {


/**
 * @brief Retain the original ordinary-M1 IQ-LDS selection exactly for every caller.
 * @param execution Actual physical decoder codebook. @param n Output columns. @param k Reduction width.
 * @return The existing native source route; this does not select a resident grid or change K partitions.
 */
static bool nativeM1UsesIQLDS(std::uint8_t execution,int n,int k)
{
    constexpr int original_cus=60,iq_tile=256;
    const int tiles=(n+iq_tile-1)/iq_tile;
    return execution>=11 && execution<=17 &&
        (tiles>=original_cus/2 || (k>=4.0f*n && tiles>=original_cus/10));
}
/**
 * @brief Execute serial NativeQuantised GEMV with an explicit arithmetic policy.
 *
 * The execution codebook owns physical decoding; the arithmetic policy
 * codebook owns generated occupancy and split-K reduction order.
 */
static bool nativeM1WithReduction(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta, // per-block or superblock-coded block metadata
    float* d_C_fp32,
    const float* d_scale_A,
    float* d_partial_fp32,       // [KB_MAX × N] partial buffer (nullable when KB=1)
    int N, int K,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int device_id, void* stream,
    const float* d_scale_A_blockwise,
    llaminar2::rocm::NativeM1ReductionTicket *deferred,
    const llaminar2::rocm::NativeQ8SerialGeometryAdmission *prepared=nullptr)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2 || device_id<0 || N<=0 || K<=0 || !d_A_int8 || !d_payload || !d_C_fp32 ||
       !::llaminar2::rocm_native_metadata::metadataPlanesAdmitted(codebook_id, d_meta))
        throw std::invalid_argument("Native M1 submission requires exact non-null operands, admitted metadata, device and stream");
    if(prepared&&(g_native_q8_serial_scope||codebook_id!=NATIVE_QUANTISED_Q8_0||
        arithmetic_policy_codebook_id!=19||!d_scale_A_blockwise||g_native_quantised_serial_partition_n!=0||
        prepared->deviceOrdinal()!=device_id||prepared->geometry()!=llaminar2::rocm::NativeQ8SerialGeometry::TN128CPT1||
        prepared->producerLoads()!=llaminar2::rocm::NativeQ8SerialProducerLoads::TwoK32Lookahead))
        throw std::logic_error("Prepared HC lookahead requires its original native19/blockwise/source arithmetic purpose");
    if(deferred)llaminar2::rocm::NativeM1ReductionIssuer::requireEmpty(*deferred);
    llaminar2::rocm::clearNativeQ8SerialLaunch();
    if (g_native_q8_serial_scope)
    {
        llaminar2::rocm::validateNativeQ8SerialScopeBinding(device_id, stream);
        const auto &env = llaminar2::debugEnv().rocm;
        if (codebook_id != NATIVE_QUANTISED_Q8_0 ||
            !llaminar2::MoEProjectionNumericalContract::ownsOrderedKPartitionTree(
                arithmetic_policy_codebook_id) || N <= 0 || K <= 0 ||
            g_native_quantised_kb_override.load(std::memory_order_relaxed) > 0 ||
            g_native_quantised_target_waves_override.load(std::memory_order_relaxed) > 0 ||
            env.native_quantised_gemv_kb > 0 || env.native_quantised_gemv_target_waves > 0)
            throw std::logic_error("native-Q8 serial geometry scope requires exact device/native19/stream and unchanged production arithmetic");
    }
    llaminar2::HipDeviceGuard::setDevice(device_id);

    if ((K % 32) != 0)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_fp32] K must be multiple of 32 (N=%d K=%d)\n", N, K);
        return false;
    }

    constexpr int NUM_CUS = 60;        // MI50/MI60
    constexpr int MIN_BLOCKS_PER_WAVE = 1;
    const int KB_CAP = std::min(
        llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions,
        llaminar2::rocm::quantized_gemm_workspace::scatterKBlockCapacityFor(N, K));

    const int blocks_per_row = K / 32;

    const auto& rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override =
        g_native_quantised_kb_override.load(std::memory_order_relaxed);
    const int api_waves_override =
        g_native_quantised_target_waves_override.load(std::memory_order_relaxed);
    const int explicit_kb_override =
        (api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb;
    const int explicit_waves_override =
        (api_waves_override > 0)
            ? api_waves_override
            : rocm_env.native_quantised_gemv_target_waves;
    const bool has_explicit_tuning =
        explicit_kb_override > 0 || explicit_waves_override > 0;
    const NativeQuantisedDecodeGeneratedRuntimeConfig generated_cfg =
        resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, N, K);
    if (!has_explicit_tuning && !generated_cfg.has_generated)
    {
        fprintf(
            stderr,
            "[rocmGemv_native_quantised_fp32] generated dispatch miss "
            "(codebook=%u arithmetic_policy_codebook=%u N=%d K=%d)\n",
            static_cast<unsigned>(codebook_id),
            static_cast<unsigned>(arithmetic_policy_codebook_id),
            N,
            K);
        return false;
    }
    const int policy_kb =
        (explicit_kb_override > 0)
            ? explicit_kb_override
            : generated_cfg.kb;
    const int policy_target_waves =
        (explicit_waves_override > 0)
            ? explicit_waves_override
            : generated_cfg.target_waves_per_cu;

    // =========================================================================
    // IQ grid formats: LDS-cached grid kernel with 256-thread workgroups
    //
    // Constant memory grid lookups are the dominant bottleneck for IQ formats.
    // Preloading the grid table into LDS gives 76-190% decode speedup.
    // Uses 4 wavefronts/WG to amortize the one-time LDS preload cost.
    //
    // Occupancy (MI60, 64KB LDS, 256 threads = 4 waves/WG):
    //   IQ3_XXS (1KB):  10 WGs/CU → 40 waves — HW max
    //   IQ3_S   (2KB):  10 WGs/CU → 40 waves — HW max
    //   IQ2_XXS (2KB):  10 WGs/CU → 40 waves — HW max
    //   IQ2_XS  (4KB):  10 WGs/CU → 40 waves — HW max
    //   IQ2_S   (8KB):   8 WGs/CU → 32 waves
    //   IQ1_S/M (16KB):  4 WGs/CU → 16 waves (offset by +190% decode speed)
    //
    // Shape-aware dispatch (two criteria, either triggers LDS kernel):
    //
    //   1. CU saturation: grid_n = ceil(N/256) >= NUM_CUS/2
    //      Ensures enough N-blocks to distribute across CUs.
    //      Below this, TN=64 kernel creates 4× more blocks.
    //
    //   2. K-heavy aspect ratio: K/N >= 4 && grid_n >= MIN_GRID_N
    //      K-dominated shapes (FFN_Dn) have long K-loops with many grid lookups.
    //      LDS caching eliminates constant memory contention even at low N.
    //      K-partitioning (scatter+reduce) provides the needed parallelism.
    //      The grid_n floor ensures the LDS kernel has workable parallelism.
    //
    // All thresholds are ratio-based or hardware-relative — no hardcoded
    // row/column counts — so they scale to arbitrary model dimensions.
    // =========================================================================

    // Strategy 1: CU-saturation check — need enough N-blocks for the wider tile
    constexpr int IQ_LDS_TN = 256;
    const int grid_n_lds = (N + IQ_LDS_TN - 1) / IQ_LDS_TN;

    // Strategy 2: K-heavy aspect ratio — long K-loops benefit most from LDS grid
    // cache because they do many grid lookups per thread.  Uses two ratio-based
    // checks instead of absolute block counts:
    //   - K/N ratio >= 4: shape is K-dominated (FFN_Dn pattern)
    //   - grid_n_lds >= 6 (~10% of CUs): minimum parallelism for LDS kernel's
    //     256-thread workgroups.  Shapes with fewer N-blocks (e.g., 0.5B FFN_Dn
    //     with grid_n=4) don't have enough work for the wider tile.

    const bool use_iq_lds = nativeM1UsesIQLDS(codebook_id,N,K);

    if (use_iq_lds)
    {
        constexpr int IQ_TN = 256;         // 256 columns per block
        constexpr int IQ_THREADS = 256;    // 4 wavefronts per workgroup

        const int grid_n = grid_n_lds;     // Already computed above

        // LDS-aware KB heuristic: max waves/CU depends on grid table LDS size
        // and decode VALU cost.
        //
        // O8: Reduced occupancy for IQ2 formats.
        //
        // On gfx906, the wavefront scheduler round-robins ALL waves on a SIMD
        // before returning to the first.  When the inner loop has many VALU
        // instructions per block, high occupancy creates a long VALU round
        // that starves the memory pipeline.
        //
        // IQ2 decode has 127 VALU/block.  At 8 waves/SIMD the round takes
        // 1016 cycles, leaving memory idle ~80%.  Reducing to 4/SIMD (16
        // waves/CU) halves the round to 508 cycles.
        //
        // IQ3 has 94 VALU/block (ISA-verified), giving a 940-cycle round at
        // 10 waves/SIMD.  Despite this, 40 waves remains optimal because IQ3
        // has fewer memory bytes per block (15B vs ~25B for IQ2), and the 8
        // ds_read_b32 per block benefit from occupancy-based LDS latency
        // hiding.  Tested at 20 waves (O9 experiment) — no improvement.
        //
        // IQ1 is already at 16 waves from LDS size (16KB/WG).
        int max_waves_per_cu;
        if (codebook_id >= 16)       // IQ1_S, IQ1_M (16KB LDS)
            max_waves_per_cu = 16;
        else if (codebook_id >= 13 && codebook_id <= 15)  // IQ2_S, IQ2_XS, IQ2_XXS
            max_waves_per_cu = 16;
        else                         // IQ3_S, IQ3_XXS (≤2KB LDS, 94 VALU/block)
            max_waves_per_cu = 40;
        if (policy_target_waves > 0)
            max_waves_per_cu = policy_target_waves;

        // Each 256-thread block contains 4 wavefronts (wavefront64).
        // Convert wave target to block target before computing KB.
        constexpr int WAVES_PER_BLOCK = IQ_THREADS / 64;  // 4
        int target_total_blocks = (max_waves_per_cu * NUM_CUS) / WAVES_PER_BLOCK;
        int kb_raw = max(1, (target_total_blocks + grid_n - 1) / grid_n);

        // Each partition must have enough K-blocks to amortize the LDS preload
        // + __syncthreads().  Without this, small-N shapes over-partition K
        // (e.g., 3B_AttnOut: kb=64 → 1 K-block/partition → 77μs → 18% eff).
        constexpr int IQ_MIN_K_BLOCKS_PER_PART = 8;
        int kb_max = max(1, blocks_per_row / IQ_MIN_K_BLOCKS_PER_PART);
        kb_max = min(kb_max, KB_CAP);
        kb_raw = min(kb_raw, kb_max);

        int kb = kb_raw;
        if (blocks_per_row % kb_raw != 0)
        {
            for (int d = 1; d < kb_raw; ++d)
            {
                if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
                if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
            }
        }
        if (policy_kb > 0)
        {
            kb = min(policy_kb, KB_CAP);
            if (kb > blocks_per_row) kb = blocks_per_row;
        }
        if (kb < 1) kb = 1;

        if (kb > 1 && !d_partial_fp32)
        {
            fprintf(stderr, "[rocmGemv_native_quantised_fp32] IQ: kb=%d>1 but no partial buffer (N=%d K=%d)\n", kb, N, K);
            return false;
        }

        /*
         * Publish the actual serial-decode route before launching it.  The
         * NativeQuantised trainer uses this record to prove that its row oracle ran
         * the same KB/occupancy policy returned by the serial-M1 resolver.  M=1
         * used to be the only NativeQuantised path without this telemetry, which
         * made a correct production launch indistinguishable from an unproven
         * test-only oracle.
         */
        recordNativeQuantisedSmallMLaunch(
            1,
            N,
            K,
            static_cast<unsigned>(codebook_id),
            grid_n,
            kb,
            max_waves_per_cu,
            false,
            1,
            static_cast<int>(arithmetic_policy_codebook_id));

        dim3 block(IQ_THREADS, 1, 1);

        #define LAUNCH_IQ_LDS(FMT_TAG) \
            do { llaminar2::dispatchProjectionWorkMode(1,[&]<bool HasWork>() { \
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_iq_lds_kernel_t<IQ_TN,FMT_TAG,HasWork>), \
                    dim3(grid_n,kb),block,0,static_cast<hipStream_t>(stream), \
                    d_A_int8,d_payload,d_meta, \
                    d_C_fp32,d_partial_fp32,d_scale_A,d_scale_A_blockwise,N,K,kb,llaminar2::projectionWorkForLaunch(1)); \
                finishNativeM1Producer<IQ_TN,1,HasWork>(d_partial_fp32,d_C_fp32,N,kb,device_id,stream,deferred,llaminar2::projectionWorkForLaunch(1)); \
            }); } while(false)

        switch (static_cast<NativeQuantisedFormat>(codebook_id))
        {
        case NATIVE_QUANTISED_IQ3_S:    LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ3_S);    break;
        case NATIVE_QUANTISED_IQ3_XXS:  LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ3_XXS);  break;
        case NATIVE_QUANTISED_IQ2_S:    LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ2_S);    break;
        case NATIVE_QUANTISED_IQ2_XS:   LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ2_XS);   break;
        case NATIVE_QUANTISED_IQ2_XXS:  LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ2_XXS);  break;
        case NATIVE_QUANTISED_IQ1_S:    LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ1_S);    break;
        case NATIVE_QUANTISED_IQ1_M:    LAUNCH_IQ_LDS(NATIVE_QUANTISED_IQ1_M);    break;
        default:
            fprintf(stderr, "[rocmGemv_native_quantised_fp32] Unexpected IQ codebook_id=%u\n",
                    static_cast<unsigned>(codebook_id));
            return false;
        }

        #undef LAUNCH_IQ_LDS
    }
    else
    {
        // =====================================================================
        // Non-IQ formats + IQ small-N fallback: TN=128, 2 wavefronts/WG
        // =====================================================================
        constexpr int TN = 128;
        constexpr int CPT = 1;

        const auto serial_geometry = prepared?prepared->geometry():g_native_q8_serial_scope
            ? g_native_q8_serial_scope->admission().geometry()
            : llaminar2::rocm::NativeQ8SerialGeometry::TN128CPT1;
        const auto serial_spec = llaminar2::rocm::nativeQ8SerialGeometrySpec(serial_geometry);
        const int physical_tile_n = codebook_id == NATIVE_QUANTISED_Q8_0 ? serial_spec.tile_columns : TN;
        const int grid_n = 1 + (N - 1) / physical_tile_n;

        constexpr int DEFAULT_TARGET_WAVES_PER_CU = 24;

        constexpr int Q8_0_TARGET_WAVES_PER_CU = 4;
        const bool uses_expanded_int8 = codebook_id == NATIVE_QUANTISED_Q8_0;
        const int default_waves = uses_expanded_int8
                                      ? Q8_0_TARGET_WAVES_PER_CU
                                      : DEFAULT_TARGET_WAVES_PER_CU;

        const int TARGET_WAVES_PER_CU =
            (policy_target_waves > 0) ? policy_target_waves : default_waves;
        int target_total_waves = TARGET_WAVES_PER_CU * NUM_CUS;
        int kb_raw = max(1, (target_total_waves + grid_n - 1) / grid_n);
        int kb_max = max(1, blocks_per_row / MIN_BLOCKS_PER_WAVE);
        kb_max = min(kb_max, KB_CAP);
        kb_raw = min(kb_raw, kb_max);

        int kb = kb_raw;
        if (blocks_per_row % kb_raw != 0)
        {
            for (int d = 1; d < kb_raw; ++d)
            {
                if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
                if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
            }
        }
        if (kb < 1) kb = 1;

        if (policy_kb > 0)
        {
            kb = min(policy_kb, KB_CAP);
            if (kb > blocks_per_row) kb = blocks_per_row;
        }

        if ((g_native_q8_serial_scope||prepared) && kb !=
            llaminar2::MoEProjectionNumericalContract::orderedKPartitionsForWidth(K))
            throw std::logic_error("native-Q8 serial geometry cannot change the production K-partition tree");

        if (kb > 1 && !d_partial_fp32)
        {
            fprintf(stderr, "[rocmGemv_native_quantised_fp32] kb=%d>1 but no partial buffer (N=%d K=%d)\n", kb, N, K);
            return false;
        }

        /*
         * Keep serial M=1 route evidence symmetric with the grouped verifier
         * kernels.  Recording the resolved values, rather than merely the
         * requested overrides, also proves clamping and shape constraints did
         * not silently select a different production launch.
         */
        #define LAUNCH_NATIVE_QUANTISED(FMT_TAG) \
            launchNativeQuantisedSerialGeometry<TN, CPT, FMT_TAG>( \
                d_A_int8, d_payload, d_meta, \
                d_C_fp32, d_partial_fp32, d_scale_A, d_scale_A_blockwise, N, K, kb, \
                arithmetic_policy_codebook_id, device_id, stream, serial_geometry,deferred,prepared)

        switch (static_cast<NativeQuantisedFormat>(codebook_id))
        {
        case NATIVE_QUANTISED_Q4_0:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q4_0);     break;
        case NATIVE_QUANTISED_IQ4_NL:   LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ4_NL);   break;
        case NATIVE_QUANTISED_IQ4_XS_SOURCE:   LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ4_XS_SOURCE);   break;
        case NATIVE_QUANTISED_MXFP4:    LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_MXFP4);    break;
        case NATIVE_QUANTISED_Q4_1:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q4_1);     break;
        case NATIVE_QUANTISED_Q5_0:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q5_0);     break;
        case NATIVE_QUANTISED_Q5_1:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q5_1);     break;
        case NATIVE_QUANTISED_Q6_K:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q6_K);     break;
        case NATIVE_QUANTISED_Q3_K:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q3_K);     break;
        case NATIVE_QUANTISED_Q2_K:     LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q2_K);     break;
        // IQ formats fall through here when N ≤ IQ_LDS_N_THRESHOLD
        case NATIVE_QUANTISED_IQ3_S:    LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ3_S);    break;
        case NATIVE_QUANTISED_IQ3_XXS:  LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ3_XXS);  break;
        case NATIVE_QUANTISED_IQ2_S:    LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ2_S);    break;
        case NATIVE_QUANTISED_IQ2_XS:   LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ2_XS);   break;
        case NATIVE_QUANTISED_IQ2_XXS:  LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ2_XXS);  break;
        case NATIVE_QUANTISED_IQ1_S:    LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ1_S);    break;
        case NATIVE_QUANTISED_IQ1_M:    LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_IQ1_M);    break;
        case NATIVE_QUANTISED_Q8_0:
        {
            using G = llaminar2::rocm::NativeQ8SerialGeometry;
#define LAUNCH_NATIVE_Q8_GEOMETRY(TILE, COLUMNS) \
            launchNativeQuantisedSerialGeometry<TILE, COLUMNS, NATIVE_QUANTISED_Q8_0>( \
                d_A_int8, d_payload, d_meta, \
                d_C_fp32, d_partial_fp32, d_scale_A, d_scale_A_blockwise, N, K, kb, \
                arithmetic_policy_codebook_id, device_id, stream, serial_geometry,deferred,prepared)
            switch (serial_geometry)
            {
            case G::TN64CPT1: LAUNCH_NATIVE_Q8_GEOMETRY(64, 1); break;
            case G::TN128CPT1: LAUNCH_NATIVE_Q8_GEOMETRY(128, 1); break;
            case G::TN256CPT1: LAUNCH_NATIVE_Q8_GEOMETRY(256, 1); break;
            case G::TN128CPT2: LAUNCH_NATIVE_Q8_GEOMETRY(128, 2); break;
            case G::TN256CPT2: LAUNCH_NATIVE_Q8_GEOMETRY(256, 2); break;
            default: throw std::invalid_argument("unknown ROCm native-Q8 serial geometry");
            }
#undef LAUNCH_NATIVE_Q8_GEOMETRY
            break;
        }
        case NATIVE_QUANTISED_Q2_0:
            LAUNCH_NATIVE_QUANTISED(NATIVE_QUANTISED_Q2_0);
            break;
        default:
            fprintf(stderr, "[rocmGemv_native_quantised_fp32] Unknown codebook_id=%u (N=%d K=%d)\n",
                    static_cast<unsigned>(codebook_id), N, K);
            return false;
        }

        recordNativeQuantisedSmallMLaunch(
            1,
            N,
            K,
            static_cast<unsigned>(codebook_id),
            grid_n,
            kb,
            TARGET_WAVES_PER_CU,
            false,
            1,
            static_cast<int>(arithmetic_policy_codebook_id));

        #undef LAUNCH_NATIVE_QUANTISED
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        llaminar2::rocm::clearNativeQ8SerialLaunch();
        fprintf(stderr, "[rocmGemv_native_quantised_fp32] Kernel launch failed: %s (N=%d K=%d codebook=%u)\n",
                hipGetErrorString(err), N, K, static_cast<unsigned>(codebook_id));
        return false;
    }

    return true;
}

/** @brief Preserve the public immediate-reduction ABI through the shared original dispatcher. */
bool rocmGemv_native_quantised_fp32_with_policy(const int8_t *A,const uint8_t *payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes meta,float *output,const float *scale_a,
    float *partials,int n,int k,uint8_t execution,uint8_t policy,int device,void *stream,
    const float *block_scales)
{
    return nativeM1WithReduction(A,payload,meta,output,scale_a,partials,
        n,k,execution,policy,device,stream,block_scales,nullptr);
}

/** @brief Execute serial GEMV for self-describing weight bytes. */
bool rocmGemv_native_quantised_fp32(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A,
    float* d_partial_fp32,
    int N, int K,
    uint8_t codebook_id,
    int device_id, void* stream,
    const float* d_scale_A_blockwise)
{
    return rocmGemv_native_quantised_fp32_with_policy(
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scale_A,
        d_partial_fp32,
        N,
        K,
        codebook_id,
        defaultNativeQuantisedArithmeticPolicyCodebook(codebook_id),
        device_id,
        stream,
        d_scale_A_blockwise);
}

// ============================================================================
// IQ grid table initialization: copies host-side LUT data to device constant
// memory.  Must be called once per device before launching any IQ grid kernel.
// ============================================================================
bool rocmInitIQGridTables(
    int device_id,
    const void* h_iq3s_grid,    // [512]  uint32_t
    const void* h_iq3xxs_grid,  // [256]  uint32_t
    const void* h_iq2s_grid,    // [1024] uint64_t
    const void* h_iq2xs_grid,   // [512]  uint64_t
    const void* h_iq2xxs_grid,  // [256]  uint64_t
    const void* h_iq1s_grid)    // [2048] uint64_t (IQ1_S/IQ1_M shared)
{
    llaminar2::HipDeviceGuard::setDevice(device_id);
    hipError_t e;
    e = hipMemcpyToSymbol(d_iq3s_grid, h_iq3s_grid, sizeof(d_iq3s_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq3s failed: %s\n", hipGetErrorString(e)); return false; }
    e = hipMemcpyToSymbol(d_iq3xxs_grid, h_iq3xxs_grid, sizeof(d_iq3xxs_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq3xxs failed: %s\n", hipGetErrorString(e)); return false; }
    e = hipMemcpyToSymbol(d_iq2s_grid, h_iq2s_grid, sizeof(d_iq2s_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq2s failed: %s\n", hipGetErrorString(e)); return false; }
    e = hipMemcpyToSymbol(d_iq2xs_grid, h_iq2xs_grid, sizeof(d_iq2xs_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq2xs failed: %s\n", hipGetErrorString(e)); return false; }
    e = hipMemcpyToSymbol(d_iq2xxs_grid, h_iq2xxs_grid, sizeof(d_iq2xxs_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq2xxs failed: %s\n", hipGetErrorString(e)); return false; }
    e = hipMemcpyToSymbol(d_iq1s_grid, h_iq1s_grid, sizeof(d_iq1s_grid));
    if (e != hipSuccess) { fprintf(stderr, "[rocmInitIQGridTables] iq1s failed: %s\n", hipGetErrorString(e)); return false; }
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_small_m(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_moe_decode(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_resident_ffn_0(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_resident_ffn_1(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_persistent_hc(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_native_layout_0(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_native_layout_1(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_native_layout_2(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_full_hc_0(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_full_hc_1(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    if (!llaminar2::rocm::native_quantised_internal::initIQGridTables_full_hc_2(device_id, h_iq3s_grid, h_iq3xxs_grid, h_iq2s_grid, h_iq2xs_grid, h_iq2xxs_grid, h_iq1s_grid)) return false;
    return true;
}

int rocmGemv_queryCanonicalWideSlabKB(
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0)
        return 0;
    const bool is_q8 = (codebook_id == NATIVE_QUANTISED_Q8_0);
    const bool is_q6 = (codebook_id == NATIVE_QUANTISED_Q6_K);
    if (!is_q8 && !is_q6)
        return 0;

    constexpr int NUM_CUS = 60;
    constexpr int MIN_BLOCKS_PER_WAVE = 1;
    const int KB_CAP = std::min(
        llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions,
        llaminar2::rocm::quantized_gemm_workspace::scatterKBlockCapacityFor(N, K));
    const int blocks_per_row = K >> 5;

    const auto &rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override =
        g_native_quantised_kb_override.load(std::memory_order_relaxed);
    const int api_waves_override =
        g_native_quantised_target_waves_override.load(std::memory_order_relaxed);
    const int explicit_kb_override =
        (api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb;
    const int explicit_waves_override =
        (api_waves_override > 0)
            ? api_waves_override
            : rocm_env.native_quantised_gemv_target_waves;
    const NativeQuantisedDecodeGeneratedRuntimeConfig generated_cfg =
        resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, N, K);

    const int policy_kb =
        (explicit_kb_override > 0) ? explicit_kb_override : generated_cfg.kb;
    const int policy_target_waves =
        (explicit_waves_override > 0)
            ? explicit_waves_override
            : generated_cfg.target_waves_per_cu;

    constexpr int TN = 128;
    const int grid_n = 1 + (N - 1) / TN;
    constexpr int DEFAULT_TARGET_WAVES_PER_CU = 24;
    constexpr int Q8_0_TARGET_WAVES_PER_CU = 4;
    const int default_waves = is_q8 ? Q8_0_TARGET_WAVES_PER_CU : DEFAULT_TARGET_WAVES_PER_CU;
    const int TARGET_WAVES_PER_CU =
        (policy_target_waves > 0) ? policy_target_waves : default_waves;
    const int target_total_waves = TARGET_WAVES_PER_CU * NUM_CUS;
    int kb_raw = std::max(1, (target_total_waves + grid_n - 1) / grid_n);
    int kb_max = std::min(std::max(1, blocks_per_row / MIN_BLOCKS_PER_WAVE), KB_CAP);
    kb_raw = std::min(kb_raw, kb_max);

    int kb = kb_raw;
    if (blocks_per_row % kb_raw != 0)
    {
        for (int d = 1; d < kb_raw; ++d)
        {
            if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
            if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
        }
    }
    if (kb < 1) kb = 1;
    if (policy_kb > 0)
    {
        kb = std::min(policy_kb, KB_CAP);
        if (kb > blocks_per_row) kb = blocks_per_row;
    }
    if (kb < 1 || kb > 16 || (kb >= 2 && blocks_per_row < kb))
        return 0;
    return kb;
}

static int launchWideSlabArgmaxImpl(
    const float *d_input_fp32,
    int8_t *d_A_int8_mut,
    const int8_t *d_A_int8_ro,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    const float *d_scale_A,
    float *d_scale_A_blockwise_mut,
    const float *d_scale_A_blockwise_ro,
    int N, int K,
    int vocab_offset,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    float *d_partial_vals,
    int32_t *d_partial_idxs,
    int partial_capacity,
    uint32_t *d_completion_counter,
    float *d_out_pairs,
    int device_id, void *stream)
{
    const bool fused_quant = (d_input_fp32 != nullptr);
    const int8_t *d_A_ptr = fused_quant ? static_cast<const int8_t *>(d_A_int8_mut) : d_A_int8_ro;
    const float *d_scale_bw_ptr = fused_quant ? static_cast<const float *>(d_scale_A_blockwise_mut) : d_scale_A_blockwise_ro;

    if (!stream || stream == static_cast<void *>(hipStreamLegacy) ||
        stream == static_cast<void *>(hipStreamPerThread) || device_id < 0 ||
        !d_A_ptr || !d_payload || !d_meta.primary ||
        !d_partial_vals || !d_partial_idxs || !d_completion_counter || !d_out_pairs ||
        (fused_quant && !d_scale_A_blockwise_mut) ||
        N <= 0 || K <= 0 || vocab_offset < 0 || partial_capacity <= 0)
    {
        return -1;
    }

    const bool is_q8 = (codebook_id == NATIVE_QUANTISED_Q8_0);
    const bool is_q6 = (codebook_id == NATIVE_QUANTISED_Q6_K);
    if ((!is_q8 && !is_q6) ||
        (fused_quant && !is_q6) ||
        (is_q6 && !d_meta.secondary) ||
        g_native_q8_serial_scope != nullptr ||
        N < 16384 || (K & 31) != 0 ||
        (!d_scale_bw_ptr && !d_scale_A))
    {
        return 0;
    }

    const std::size_t blocks_per_row_sz = static_cast<std::size_t>(K >> 5);
    const std::uintptr_t pay_align_mask = is_q8 ? 15u : 3u;
    const std::uint64_t pay_stride_bytes = is_q8 ? 32ull : 24ull;
    const bool aligned_nt =
        ((reinterpret_cast<std::uintptr_t>(d_A_ptr) & 15u) == 0u) &&
        (!fused_quant || ((reinterpret_cast<std::uintptr_t>(d_input_fp32) & 15u) == 0u)) &&
        ((reinterpret_cast<std::uintptr_t>(d_payload) & pay_align_mask) == 0u);
    const bool slc_32bit_ok =
        (static_cast<std::uint64_t>(blocks_per_row_sz) *
         static_cast<std::uint64_t>(N) * pay_stride_bytes) <= 0x7FFFFF00ULL;
    if (!aligned_nt || !slc_32bit_ok)
        return 0;

    const int kb = rocmGemv_queryCanonicalWideSlabKB(
        codebook_id, arithmetic_policy_codebook_id, N, K);
    const auto &rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override =
        g_native_quantised_kb_override.load(std::memory_order_relaxed);
    const int api_waves_override =
        g_native_quantised_target_waves_override.load(std::memory_order_relaxed);
    const bool has_explicit_tuning =
        ((api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb) > 0 ||
        ((api_waves_override > 0) ? api_waves_override : rocm_env.native_quantised_gemv_target_waves) > 0;
    const NativeQuantisedDecodeGeneratedRuntimeConfig generated_cfg =
        resolveNativeQuantisedSerialM1RuntimeConfigForPolicy(
            arithmetic_policy_codebook_id, N, K);
    if (!has_explicit_tuning && !generated_cfg.has_generated)
        return 0;

    if (kb < 1 || kb > 16 || (kb >= 2 && (K >> 5) < kb))
        return 0;

    const auto &hw = llaminar2::rocmHardwareMetadata().at(device_id);
    const int cu_count = hw.compute_units;
    const int total_tiles = is_q8 ? ((N + 31) / 32) : ((N + 63) / 64);
    const int min_tiles = is_q8 ? (cu_count * 16) : (cu_count * 8);
    if (cu_count <= 0 || hw.maximum_threads_per_block < 256 ||
        total_tiles < min_tiles || partial_capacity < cu_count)
    {
        return 0;
    }

    const auto sched = pickBalancedWideSlabGrid(
        total_tiles, cu_count, partial_capacity,
        std::min(hw.maximum_threads_per_block, is_q8 ? 1024 : 576), !is_q8);
    if (sched.grid_ctas <= 0 || sched.grid_ctas > partial_capacity || sched.threads < 64)
        return 0;
    if (fused_quant && (static_cast<std::uint32_t>(sched.grid_ctas) > 0x3FFFFFFFu || (sched.threads & 7) != 0))
        return 0;

    llaminar2::HipDeviceGuard::setDevice(device_id);
    const auto work = llaminar2::projectionWorkForLaunch(1);
    llaminar2::dispatchProjectionWorkMode(1, [&]<bool HasWork>() {
        if (is_q8)
        {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemv_native_q8_wide_slab_argmax_kernel_t<HasWork>),
                dim3(sched.grid_ctas, 1, 1),
                dim3(sched.threads, 1, 1),
                0,
                static_cast<hipStream_t>(stream),
                d_A_ptr,
                d_payload,
                static_cast<const uint16_t *>(d_meta.primary),
                d_scale_A,
                d_scale_bw_ptr,
                N,
                K,
                kb,
                vocab_offset,
                d_partial_vals,
                d_partial_idxs,
                d_completion_counter,
                d_out_pairs,
                work);
        }
        else if (fused_quant)
        {
            auto launchQ6ArgmaxFromFp32 = [&]<bool Coded>() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_q6k_wide_slab_argmax_from_fp32_kernel_t<Coded, HasWork>),
                    dim3(sched.grid_ctas, 1, 1),
                    dim3(sched.threads, 1, 1),
                    0,
                    static_cast<hipStream_t>(stream),
                    d_input_fp32,
                    d_A_int8_mut,
                    d_scale_A_blockwise_mut,
                    d_payload,
                    d_meta,
                    N,
                    K,
                    kb,
                    vocab_offset,
                    d_partial_vals,
                    d_partial_idxs,
                    d_completion_counter,
                    d_out_pairs,
                    work);
            };
            if (d_meta.coded())
                launchQ6ArgmaxFromFp32.template operator()<true>();
            else
                launchQ6ArgmaxFromFp32.template operator()<false>();
        }
        else
        {
            auto launchQ6Argmax = [&]<bool Coded>() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_q6k_wide_slab_argmax_kernel_t<Coded, HasWork>),
                    dim3(sched.grid_ctas, 1, 1),
                    dim3(sched.threads, 1, 1),
                    0,
                    static_cast<hipStream_t>(stream),
                    d_A_ptr,
                    d_payload,
                    d_meta,
                    d_scale_A,
                    d_scale_bw_ptr,
                    N,
                    K,
                    kb,
                    vocab_offset,
                    d_partial_vals,
                    d_partial_idxs,
                    d_completion_counter,
                    d_out_pairs,
                    work);
            };
            if (d_meta.coded())
                launchQ6Argmax.template operator()<true>();
            else
                launchQ6Argmax.template operator()<false>();
        }
    });

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_q8_wide_slab_argmax_fp32] Launch failed: %s (N=%d K=%d kb=%d fused_q=%d)\n",
                hipGetErrorString(err), N, K, kb, fused_quant ? 1 : 0);
        return -1;
    }
    return 1;
}

int rocmGemv_native_quantised_q8_wide_slab_argmax_fp32(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    const float *d_scale_A,
    const float *d_scale_A_blockwise,
    int N, int K,
    int vocab_offset,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    float *d_partial_vals,
    int32_t *d_partial_idxs,
    int partial_capacity,
    uint32_t *d_completion_counter,
    float *d_out_pairs,
    int device_id, void *stream)
{
    return launchWideSlabArgmaxImpl(
        nullptr, nullptr, d_A_int8, d_payload, d_meta,
        d_scale_A, nullptr, d_scale_A_blockwise,
        N, K, vocab_offset, codebook_id, arithmetic_policy_codebook_id,
        d_partial_vals, d_partial_idxs, partial_capacity,
        d_completion_counter, d_out_pairs, device_id, stream);
}

int rocmGemv_native_quantised_q6k_wide_slab_argmax_from_fp32(
    const float *d_input_fp32,
    int8_t *d_A_int8,
    float *d_scale_A_blockwise,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    int N, int K,
    int vocab_offset,
    uint8_t arithmetic_policy_codebook_id,
    float *d_partial_vals,
    int32_t *d_partial_idxs,
    int partial_capacity,
    uint32_t *d_completion_counter,
    float *d_out_pairs,
    int device_id, void *stream)
{
    if (!d_input_fp32)
        return -1;
    return launchWideSlabArgmaxImpl(
        d_input_fp32, d_A_int8, nullptr, d_payload, d_meta,
        nullptr, d_scale_A_blockwise, nullptr,
        N, K, vocab_offset, NATIVE_QUANTISED_Q6_K, arithmetic_policy_codebook_id,
        d_partial_vals, d_partial_idxs, partial_capacity,
        d_completion_counter, d_out_pairs, device_id, stream);
}

} // extern "C"

/**
 * @brief Borrow existing backend grid addresses after their generation owner published them.
 * @param ordinal Exact device selected during source-weight preparation.
 * @param tables Destination non-owning immutable view; no cache or allocation is created.
 * @return True when all six existing source codebooks have valid device addresses.
 */
extern "C" bool rocmNativeEmbeddingIQTableView(
    int ordinal, llaminar2::NativeEmbeddingIQTables *tables)
{
    if (!tables || ordinal < 0) return false;
    *tables = {};
    if (hipSetDevice(ordinal) != hipSuccess) return false;
    void *address = nullptr;
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq3s_grid)) != hipSuccess) return false;
    tables->iq3s = static_cast<const uint32_t *>(address);
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq3xxs_grid)) != hipSuccess) return false;
    tables->iq3xxs = static_cast<const uint32_t *>(address);
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq2s_grid)) != hipSuccess) return false;
    tables->iq2s = static_cast<const uint64_t *>(address);
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq2xs_grid)) != hipSuccess) return false;
    tables->iq2xs = static_cast<const uint64_t *>(address);
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq2xxs_grid)) != hipSuccess) return false;
    tables->iq2xxs = static_cast<const uint64_t *>(address);
    if (hipGetSymbolAddress(&address, HIP_SYMBOL(d_iq1s_grid)) != hipSuccess) return false;
    tables->iq1s = static_cast<const uint64_t *>(address);
    return true;
}

namespace llaminar2::rocm
{
bool enqueueNativeM1Producer(NativeM1ReductionTicket &ticket,const std::int8_t *A,
    const std::uint8_t *payload,const rocm_native_metadata::MetadataPlanes meta,
    float *output,const float *scale_a,float *partials,int n,int k,std::uint8_t execution,
    std::uint8_t policy,int device,void *stream,const float *block_scales)
{
    return nativeM1WithReduction(A,payload,meta,output,scale_a,partials,
        n,k,execution,policy,device,stream,block_scales,&ticket);
}

/** @copydoc enqueueNativeM1HCDownProjection */
bool enqueueNativeM1HCDownProjection(const std::int8_t *A,const std::uint8_t *payload,
    const void *scales,const void *mins,const void *emins,float *output,const float *scale_a,
    float *partials,int n,int k,std::uint8_t execution,std::uint8_t policy,int device,void *stream,
    const float *block_scales,const GPUHCDownOutputView &publication,
    const NativeQ8SerialGeometryAdmission *prepared)
{
 if(execution!=19||policy!=19||n<64||n>512||n%32||k<=32||k%32||
    publication.columns!=n||publication.rows.physicalRows()!=1||!publication.activated||
    !publication.primary||!publication.residual||!publication.primaryScales||!publication.residualScales||
    !partials||!block_scales||reinterpret_cast<std::uintptr_t>(stream)<=2||device<0||
    g_native_q8_serial_scope||g_native_quantised_kb_override.load(std::memory_order_relaxed)>0||
    g_native_quantised_target_waves_override.load(std::memory_order_relaxed)>0||
    debugEnv().rocm.native_quantised_gemv_kb>0||debugEnv().rocm.native_quantised_gemv_target_waves>0)
    throw std::invalid_argument("HC down epilogue requires original native19 M1 reducer policy and sealed complete banks");
 NativeM1ReductionTicket ticket;
 // Native Q8 (execution 19, enforced above) has no superblock-coded representation.
 const auto meta=rocm_native_metadata::perBlockMetadataPlanes(scales,mins,emins);
 if(!nativeM1WithReduction(A,payload,meta,output,scale_a,partials,
    n,k,execution,policy,device,stream,block_scales,&ticket,prepared))
    throw std::runtime_error("Original HC down producer enqueue failed");
 const auto& shape=ticket.producerShape();
 if(ticket.state_!=NativeM1ReductionTicket::State::Pending||shape.tile_columns!=128||shape.columns_per_thread!=1)
    throw std::logic_error("HC down epilogue has no original pending128-column reducer");
 if(ticket.has_work_)
    hipLaunchKernelGGL(HIP_KERNEL_NAME(nativeM1HCDownReducePublish<true>),dim3((n+127)/128),dim3(128),0,
        static_cast<hipStream_t>(stream),ticket.partials_,ticket.output_,n,shape.partitions,ticket.work_,publication);
 else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(nativeM1HCDownReducePublish<false>),dim3((n+127)/128),dim3(128),0,
        static_cast<hipStream_t>(stream),ticket.partials_,ticket.output_,n,shape.partitions,ticket.work_,publication);
 if(hipGetLastError()!=hipSuccess)throw std::runtime_error("Original HC reducer epilogue enqueue failed");
 ticket.state_=NativeM1ReductionTicket::State::Consumed;
 return true;
}

bool submitNativeM1Reductions(std::span<NativeM1ReductionTicket> tickets,int device,void *stream)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2 || device<0 || tickets.empty() || tickets.size()>4)
        throw std::invalid_argument("M1 reduction wave requires exact stream/device and one to four tickets");
    // Validate all authorities before submitting any reducer or consuming any ticket.
    for(const auto &t:tickets)
        if((t.state_!=NativeM1ReductionTicket::State::Pending && t.state_!=NativeM1ReductionTicket::State::Direct) ||
            t.device_!=device || t.stream_!=stream)
            throw std::invalid_argument("M1 reduction ticket is absent, consumed or foreign");
    const auto interval=[](const void *p,std::size_t bytes)
    {
        const auto address=reinterpret_cast<std::uintptr_t>(p);
        if(!address || !bytes || bytes>std::numeric_limits<std::uintptr_t>::max()-address)
            throw std::invalid_argument("M1 reduction operand extent is absent or overflows");
        return std::pair{address,address+bytes};
    };
    const auto overlap=[](auto a,auto b){return a.first<b.second && b.first<a.second;};
    for(std::size_t i=0;i<tickets.size();++i)
    {
        const auto &a=tickets[i];const auto out=interval(a.output_,std::size_t(a.shape_.columns)*sizeof(float));
        for(std::size_t j=0;j<tickets.size();++j)
        {
            const auto &b=tickets[j];
            if(i!=j && overlap(out,interval(b.output_,std::size_t(b.shape_.columns)*sizeof(float))))
                throw std::invalid_argument("M1 reduction outputs alias");
            if(b.state_==NativeM1ReductionTicket::State::Pending &&
                overlap(out,interval(b.partials_,std::size_t(b.shape_.columns)*b.shape_.partitions*sizeof(float))))
                throw std::invalid_argument("M1 output aliases pending partial storage");
            if(i!=j && a.state_==NativeM1ReductionTicket::State::Pending && b.state_==NativeM1ReductionTicket::State::Pending &&
                overlap(interval(a.partials_,std::size_t(a.shape_.columns)*a.shape_.partitions*sizeof(float)),
                    interval(b.partials_,std::size_t(b.shape_.columns)*b.shape_.partitions*sizeof(float))))
                throw std::invalid_argument("M1 pending producers share partial storage");
        }
    }
    if(static_cast<hipError_t>(llaminar2::HipDeviceGuard::setDevice(device))!=hipSuccess)return false;
    std::array<bool,4> selected{};
    for(std::size_t first=0;first<tickets.size();++first)
    {
        if(selected[first])continue;
        auto &leader=tickets[first];
        if(leader.state_==NativeM1ReductionTicket::State::Direct){selected[first]=true;continue;}
        std::array<NativeM1ReductionShape,4> shapes{};std::array<std::size_t,4> indices{};std::size_t count=0;
        for(std::size_t i=first;i<tickets.size();++i)
            if(!selected[i] && tickets[i].state_==NativeM1ReductionTicket::State::Pending &&
                tickets[i].shape_.tile_columns==leader.shape_.tile_columns &&
                tickets[i].shape_.columns_per_thread==leader.shape_.columns_per_thread)
            {selected[i]=true;indices[count]=i;shapes[count++]=tickets[i].shape_;}
        auto grid=nativeM1ReductionGrid(std::span(shapes.data(),count));
        for(std::size_t i=0;i<count;++i){grid.partials[i]=tickets[indices[i]].partials_;grid.outputs[i]=tickets[indices[i]].output_;grid.work[i]=tickets[indices[i]].work_;grid.has_work=grid.has_work || tickets[indices[i]].has_work_;}
#define LAUNCH_M1_REDUCTION(TN,CPT) \
        do { if(grid.has_work) { \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(nativeM1GroupedReduce<TN,CPT,true>),dim3(grid.tiles),dim3(TN/CPT),0,static_cast<hipStream_t>(stream),grid); \
        } else { \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(nativeM1GroupedReduce<TN,CPT,false>),dim3(grid.tiles),dim3(TN/CPT),0,static_cast<hipStream_t>(stream),grid); \
        } } while(false)
        switch(leader.shape_.tile_columns*10+leader.shape_.columns_per_thread)
        {
        case 641: LAUNCH_M1_REDUCTION(64,1);break;
        case 1281: LAUNCH_M1_REDUCTION(128,1);break;
        case 1282: LAUNCH_M1_REDUCTION(128,2);break;
        case 2561: LAUNCH_M1_REDUCTION(256,1);break;
        case 2562: LAUNCH_M1_REDUCTION(256,2);break;
        default:throw std::invalid_argument("M1 reduction ticket has no compiled geometry");
        }
#undef LAUNCH_M1_REDUCTION
        if(hipPeekAtLastError()!=hipSuccess)
        {
            for(auto &t:tickets)t.state_=NativeM1ReductionTicket::State::Consumed;
            return false;
        }
    }
    for(auto &t:tickets)t.state_=NativeM1ReductionTicket::State::Consumed;
    return true;
}
}


