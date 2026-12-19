#pragma once

#include <string>
#include <vector>
#include <set>
#include <atomic>
#include <cstdint>
#include <optional>

#include "utils/PrefillGraphBucketDefaults.h"
#include "execution/local_execution/graph/ReadAheadScheduling.h"
#include "config/GDNProjectionArithmeticPolicy.h"
#include "config/GDNRecurrenceStatePolicy.h"
#include "config/MoERouterArithmeticPolicy.h"
#include "kernels/common/QuantizedActivationOperandPrecision.h"
#include "kernels/qwen4exp/QwenSparseAttentionArithmetic.h"
#include "execution/moe/DeviceMoERebalanceDefaults.h"
#include "collective/AllreducePrecisionPolicy.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"

/**
 * @file DebugEnv.h
 * @brief Runtime configuration via environment variables for v2 architecture
 * @author David Sanftenberg
 *
 * Centralized configuration for debug/instrumentation features.
 * All environment variables are parsed once at startup to avoid hot-path overhead.
 */

// =============================================================================
// ASSERTIONS ACTIVE CHECK (duplicated from Assertions.h to avoid circular dep)
// =============================================================================
// Assertions are active when:
//   1. NDEBUG is NOT defined (Debug builds), OR
//   2. LLAMINAR_ENABLE_ASSERTIONS is defined (Integration builds)
// =============================================================================
#ifndef LLAMINAR_ASSERTIONS_ACTIVE
#if !defined(NDEBUG) || defined(LLAMINAR_ENABLE_ASSERTIONS)
#define LLAMINAR_ASSERTIONS_ACTIVE 1
#else
#define LLAMINAR_ASSERTIONS_ACTIVE 0
#endif
#endif

namespace llaminar2
{

    /**
     * @brief Immutable process opt-in for the gfx906 grouped signed-Q8 HC-up leaf.
     * @return True only when the experimental capture policy is explicitly selected.
     */
    bool qfnGroupedHCUpShortKExperiment(bool qualified_default=false);

    /**
     * @brief Select the grouped gfx906 HC-down contributor at capture time.
     * @return True when the process enables this measured verifier geometry.
     * @throws std::invalid_argument If the switch is neither zero nor one.
     */
    bool qfnGroupedHCDownLongKExperiment();

    /** @brief Allow the measured counted HC-down publication unless diagnostics disable it. */
    bool qfnGroupedHCDownReducePublishEnabled();

    /**
     * @brief Read the cold process opt-in for the gfx906 grouped GDN K4 convolution.
     * @return True when the process requests the measured counted verifier leaf.
     * @throws std::invalid_argument If the environment value is neither zero nor one.
     */
    bool qfnGroupedGDNConvK4Experiment(bool qualified_default=false);

    /** @brief Select the aligned ROCm QFN accepted-state publisher at capture.
     * @return Whether the explicit vector publication experiment is enabled.
     * @throws std::invalid_argument For values other than 0 or 1. */
    bool qfnGroupedGDNAcceptedVectorExperiment(bool qualified_default=false);

    /**
     * @brief Select register-resident Top-K for the qualified counted QFN verifier on MI50.
     * @return True when explicitly requested before native capture.
     * @throws std::invalid_argument If the supplied selector is neither zero nor one.
     */
    bool qfnGroupedTopKRegisterOptIn(bool qualified_default=false);

    /** @brief Select the immutable counted small-row FP16 router program on MI50. */
    bool qfnGroupedFP16RouterFixedRowsOptIn(bool qualified_default=false);

    /**
     * @brief Resolve the optional intermediate-shard diagnostic override at cold setup.
     * @param automatic_grain Preferred tile from the bound domain and source policy.
     * @return The requested tile, or the already resolved automatic tile when unset.
     * @throws std::invalid_argument For values other than 0 and 1.
     */
    int qfnGPUExpertPreferredIntermediateGrain(int automatic_grain=128);

    /** @brief Borrow the request-selected bank directly in the qualified grouped verifier. */
    bool qfnGroupedFFNDirectBankExperiment(bool qualified_default=false);

    /** @brief Admit the separately qualified physical F160 direct-bank program. */
    bool qfnGroupedFFNEqualFrontierOptIn(bool qualified_default=false);

    /** @brief Select the source-aware verifier leaves for a native format qualification run. */
    bool qfnGroupedFFNAllFormatsOptIn();

    /** @brief Select the measured two-node grouped local FFN for the original MI50 verifier tuple. */
    bool qfnGroupedFFNFrontierOptIn(bool qualified_default=false);

    /** @brief Enable Track 70 PMA-admitted Q4_0_L2opt certified M=1 LMHead shadow screening (0 disables for A/B). */
    bool lmHeadShadowScreenEnabled(bool qualified_default = true);

    /**
     * @brief Select QFN Sequence-Parallel HyperConnections mode (auto|on|off) via LLAMINAR_QFN_SP_HC.
     * @return Parsed mode (defaults to Auto calibrated crossover).
     * @throws std::invalid_argument For values outside {auto, on, 1, off, 0}.
     */
    Qwen4ExpSequenceParallelHCMode qfnSequenceParallelHCMode();

    /**
     * @brief Tracks whether selected environment variables were present at the last reload.
     *
     * Some call sites need to distinguish a parsed default from an explicit user override.
     * This snapshot centralizes those presence checks so std::getenv remains contained in
     * DebugEnv.h while parsed config structs continue to expose normalized values.
     */
    struct EnvPresenceConfig
    {
        std::set<std::string> present; ///< Environment variable names present at the last reload.

        EnvPresenceConfig();

        /// @brief Returns true when the tracked environment variable was present at the last reload.
        bool has(const char *name) const;

        /// @brief Rebuilds the presence snapshot from the tracked environment variable list.
        void reload();

    private:
        /// @brief Names whose explicit presence is semantically significant to call sites.
        static const std::vector<const char *> &trackedNames();
    };

    /**
     * @brief Miscellaneous non-kernel runtime/debug environment switches.
     *
     * This group covers app display toggles, benchmark diagnostics, and local
     * execution debug flags that do not belong to the kernel-specific config
     * groups. Presence-based flags preserve their historical "set means on"
     * behavior unless noted otherwise.
     */
    struct RuntimeDebugConfig
    {
        bool no_splash = false;               ///< Disable startup splash when LLAMINAR_NO_SPLASH is present.
        bool no_color_output = false;         ///< Disable ANSI color when NO_COLOR or LLAMINAR_NO_COLOR is present.
        bool assert_thread_affinity = false;  ///< Fail affinity verification only when LLAMINAR_ASSERT_THREAD_AFFINITY=1.
        bool benchmark_memory_log = false;    ///< Emit benchmark GPU memory snapshots when LLAMINAR_BENCH_MEM_LOG is present.
        int benchmark_iterations = 3;         ///< Measured benchmark iterations (LLAMINAR_BENCHMARK_ITERATIONS, default 3).
        int benchmark_warmup_iterations = 1;  ///< Benchmark warmup iterations (LLAMINAR_BENCHMARK_WARMUP_ITERATIONS, default 1).
        bool benchmark_iteration_overrides_valid = true; ///< Raw benchmark integer declarations passed parsing/range checks before legacy normalization.
        bool profiler_normal_exit = false;    ///< Permit profiler finalizers instead of `_exit(0)` when LLAMINAR_PROFILER_NORMAL_EXIT is truthy.
        bool rope_on_read = true;             ///< Enable RoPE-on-read unless LLAMINAR_ROPE_ON_READ parses to 0.
        bool sync_after_stage = false;        ///< Synchronize GPU after every stage when LLAMINAR_SYNC_AFTER_STAGE is present.
        bool serialize_tp_forward = false;    ///< Serialize local TP forwards when LLAMINAR_SERIALIZE_TP_FORWARD is present.
        bool tp_host_allreduce_trace = false; ///< Trace host allreduce tensor slots when LLAMINAR_TP_HOST_ALLREDUCE_TRACE is present.
        bool layer_trace = false;             ///< Emit temporary per-layer residual trace when LLAMINAR_LAYER_TRACE is present.
        bool trace_generated_tokens = false;  ///< Trace streamed/generated token text when LLAMINAR_TRACE_GENERATED_TOKENS is truthy.
        bool moe_grouped_verifier_snapshot_diagnostic = false; ///< Emit grouped MoE verifier routing-row diagnostics.
        bool mtp_publication_diagnostics = false; ///< Emit opt-in device-owned MTP/KV publication diagnostics.
        bool mtp_depth_transaction_trace = false; ///< Explicit finite untimed benchmark transaction trace; conflicts with first-transaction diagnostics.
        bool mtp_device_phase_snapshots = false; ///< Preserve device-only logical-state phase snapshots until a fatal diagnostic boundary.
        bool mtp_condition_graph_contract_trace = false; ///< Trace only the participant/cache/graph lifecycle of resident MTP condition advances.
        bool gpu_graph_kernel_inventory = false; ///< Export captured kernel names/geometries to PerfStats during graph setup.
        bool cuda_gdn_pointer_trace = false;      ///< Emit CUDA GDN grouped-row pointer diagnostics.
        bool allow_numa_bind_fallback = false; ///< Allow requested NUMA bind failures to continue when explicitly enabled.
        bool stage_checksum_trace = false;     ///< Emit per-stage checksum traces when LLAMINAR_STAGE_CHECKSUM_TRACE is truthy.
        std::string stage_checksum_filter;     ///< Optional substring filter for stage checksum traces.
        std::optional<std::string> nccl_graph_mixing_support; ///< Exact external NCCL graph-mixing override, when present.

        RuntimeDebugConfig();

        /// @brief Reloads all miscellaneous runtime/debug switches from the process environment.
        void reload();

    private:
        /// @brief Returns true when an environment variable exists, regardless of value.
        static bool isPresent(const char *name);

        /// @brief Returns true only for the historical strict value "1".
        static bool isExactlyOne(const char *name);

        /// @brief Returns true when unset, otherwise follows historical std::atoi boolean parsing.
        static bool readBoolDefaultTrue(const char *name);

        /// @brief Parse common truthy/falsey debug toggle spellings.
        static bool readTruthy(const char *name);

        /// @brief Read an optional string value, returning empty when unset.
        static std::string readString(const char *name);

        /// @brief Read a string while preserving the distinction between unset and empty.
        static std::optional<std::string> readOptionalString(const char *name);

        /** @brief Parse a count once and retain validity before legacy normalization.
         * @param name Environment declaration. @param default_value Unset default.
         * @param min_value Inclusive supported lower bound. @param max_value Upper bound.
         * @param declaration_valid False for malformed, empty or out-of-range overrides.
         * @return Existing normalized count; strict diagnostics additionally require validity.
         */
        static int readIntClamped(const char *name, int default_value, int min_value,
            int max_value, bool &declaration_valid);

    };

    /**
     * @brief Dequantization configuration group
     */
    struct DequantConfig
    {
        // IQ4_NL tile sizes (tuned via LLAMINAR_IQ4_M_TILE and LLAMINAR_IQ4_N_TILE)
        size_t iq4_m_tile = 64; ///< Default: 64 (optimal from tile sweep)
        size_t iq4_n_tile = 32; ///< Default: 32 (optimal from tile sweep)

        // Experimental features
        bool iq4_microkernel = false;     ///< Multi-block vectorized decode (experimental)
        bool iq4_direct_decode = false;   ///< Direct decode path (vs cache-blocked, experimental)
        bool iq4_gemm_microkernel = true; ///< GEMM microkernel optimization (CANONICAL - enabled by default)

        // Override tile sizes (0 = use adaptive defaults)
        int iq4_override_m_tile = 0;      ///< Override M tile size (FP32)
        int iq4_override_n_tile = 0;      ///< Override N tile size (FP32)
        int iq4_override_m_tile_bf16 = 0; ///< Override M tile size (BF16)
        int iq4_override_n_tile_bf16 = 0; ///< Override N tile size (BF16)

        // SIMD path control for testing (LLAMINAR_DEQUANT_SIMD_PATH)
        // Values: "auto" (default), "scalar", "avx2", "avx512"
        std::string simd_path = "auto"; ///< Force specific SIMD path for testing

        DequantConfig();
    };

    /**
     * @brief Kernel profiling configuration group
     *
     * Controls the legacy hand-instrumented per-kernel timing tables.
     *
     * `LLAMINAR_PROFILING` is intentionally not consumed here.  The unified
     * profiling switch is deprecated and now aliases the graph-safe
     * `PerfStatsCollector` path, so enabling it must never alter executor or
     * kernel execution topology.  Use `LLAMINAR_PROFILE_KERNELS` only when a
     * focused legacy kernel table is explicitly required.
     */
    struct ProfileConfig
    {
        bool enabled = false;       ///< Enable legacy hand-instrumented kernel timing (LLAMINAR_PROFILE_KERNELS=1)
        bool per_layer = false;     ///< Breakdown by layer index (LLAMINAR_PROFILE_PER_LAYER=1)
        bool per_iteration = false; ///< Print stats per decode iteration (LLAMINAR_PROFILE_PER_ITER=1)
        int print_interval = 0;     ///< Print every N iterations (0=only at end)

        ProfileConfig();

        void reload();
    };

    /**
     * @brief GEMM kernel configuration group
     */
    struct GemmConfig
    {
        /**
         * @brief Setup-only LLAMINAR_GDN_PROJECTION_ARITHMETIC=native|fp32|fp16|fp16_alpha_beta|fp16_moe_alpha_beta.
         *
         * FP32 uses strict floating operands. FP16 uses half-RNE operands
         * with FP32 accumulation/output. Decode and verifier use one fixed
         * reduction tree; ordinary GPU prefill uses floating GEMM.
         * The default FP16MoEAlphaBeta applies half operands only to original floating
         * qwen35moe and qwen4exp alpha/beta matrices; dense GDN stays native. Explicit FP16AlphaBeta
         * selects alpha/beta for both dense and MoE models. Experts, routers and full-attention keep their own policy.
         */
        GDNProjectionArithmetic gdn_projection_arithmetic = kDefaultGDNProjectionArithmetic;
        /**
         * @brief Setup-only LLAMINAR_QFN_HC_UP_ACTIVATION=single_q8|two_term_q8.
         *
         * Applies only to Flash Next HC-up projections. The graph copies this
         * policy before workspace preparation; execution never rereads it.
         * TwoTermQ8 is the QFN HC-up default; single_q8 remains an explicit opt-out.
         */
        QuantizedActivationOperandPrecision qfn_hc_up_activation = kDefaultQwen4ExpHCUpActivation;
        /**
         * @brief Setup-only LLAMINAR_QFN_GDN_OUTPUT_ACTIVATION=single_q8|two_term_q8.
         *
         * Selects only original Flash Next GDN output projections. Setup freezes
         * this value into graph and admission configuration; kernels never read
         * the environment. HC-up, alpha/beta, routers and other models retain
         * their independent policies. SingleQ8 remains the default.
         */
        QuantizedActivationOperandPrecision qfn_gdn_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
        /**
         * @brief Setup-only LLAMINAR_QFN_FA_OUTPUT_ACTIVATION=single_q8|two_term_q8.
         *
         * Explicit correction requires the original complete Q8_0 main FA output
         * and existing prepared/query owners. Predictor, HC and GDN keep their
         * independent arithmetic; SingleQ8 remains the serving default.
         */
        QuantizedActivationOperandPrecision qfn_fa_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
        /**
         * @brief Setup-only LLAMINAR_QFN_GDN_QKV_ACTIVATION=single_q8|two_term_q8.
         *
         * Selects only full original native main-GDN mixed-QKV sources. Z,
         * alpha/beta and the other QFN projection selectors stay independent.
         * Graph, workspace and prefix identities retain this parsed value;
         * kernels never read the environment. SingleQ8 remains the default.
         */
        QuantizedActivationOperandPrecision qfn_gdn_qkv_activation = QuantizedActivationOperandPrecision::SingleQ8;
        MoERouterArithmetic moe_router_arithmetic = MoERouterArithmetic::ModelDefault; ///< Omitted selection resolves from the registered model schema; explicit native|fp16|native_hadamard32 remains authoritative.

        // Q8_1 GEMM compensation strategy
        bool use_sa_compensation = false; ///< Use sA-based compensation (vs sum_qs-based, experimental)

        // Q8_1 GEMM microkernel variant selection
        bool use_dense_dpbusd = false; ///< Use dense dpbusd (accumulate across K-blocks, experimental)

        // Cache blocking tuning parameters
        float gemm_l2_limit_pct = 0.9f;          ///< L2 cache limit percentage (default: 0.9)
        float gemm_k_tile_threshold_pct = 0.75f; ///< K-tiling threshold percentage (default: 0.75)
        float gemm_target_b_size_pct = 0.5f;     ///< Target B-tile size percentage (default: 0.5)

        // Advanced tuning parameters
        int gemm_oversubscription_factor = 4;  ///< Task oversubscription factor (default: 4)
        int gemm_min_block_size = 65536;       ///< Minimum block size in bytes (default: 64KB)
        int gemm_k_tile_min_blocks = 32;       ///< Minimum K-tile blocks (default: 32)
        int gemm_k_tile_max_blocks = 256;      ///< Maximum K-tile blocks (default: 256)
        float gemm_l3_share_pct = 0.9f;        ///< L3 cache share percentage (default: 0.9)
        int gemm_m_task_granularity = 2;       ///< M-dimension task granularity (default: 2)
        int gemm_m_unroll_factor = 2;          ///< M-dimension loop unroll factor (default: 2)
        int gemm_quant_parallel_threshold = 0; ///< Threshold for parallel quantization (0=auto)

        // JIT tuning parameters (tuned empirically - see Perf__GemmSweep results)
        int gemm_jit_prefetch_distance = 0; ///< Prefetch distance in cache lines (0=disabled, hw prefetch is better)
        int gemm_jit_unroll_n = 8;          ///< JIT N-dimension unroll factor (optimal: 8 for batch prefill)
        int gemm_jit_unroll_k = 1;          ///< JIT K-dimension unroll factor (default: 1)
        int gemm_jit_m_blocking = 1;        ///< M-rows per JIT call (default: 1, try 2/4 for B-reuse)
        bool gemm_dynamic_schedule = false; ///< Use dynamic OMP scheduling (static is better)
        int gemm_n_tile = 0;                ///< N-dimension tile size (0=no tiling is optimal for large batches)

        bool deterministic = false;               ///< Enable deterministic CUDA GEMM dispatch when LLAMINAR_DETERMINISTIC is non-zero.
        int cuda_bk256_mode = 0;                  ///< CUDA native-quantised BK256 mode override (LLAMINAR_BK256_MODE, default 0=auto).
        int cuda_force_prefill_tile = -1;         ///< CUDA native-quantised prefill tile override (LLAMINAR_FORCE_PREFILL_TILE, -1=auto, 0..5=TileId).
        int cuda_moe_gateup_ordered_kpart_tile_n = 128; ///< Warp-aligned output columns per ordered split-K CUDA gate/up producer block (LLAMINAR_CUDA_MOE_GATEUP_ORDERED_KPART_TILE_N, valid 64..256 in steps of 32, proven default 128)
        bool cuda_moe_gateup_ordered_kpart_tile_n_override_active = false; ///< True only when an explicit environment or trainer override must supersede generated capture-time dispatch.
        int cuda_moe_down_ordered_kpart_tile_n = 128;   ///< Warp-aligned output columns per ordered split-K CUDA down producer block used for canonical route publication (LLAMINAR_CUDA_MOE_DOWN_ORDERED_KPART_TILE_N, valid 64..256 in steps of 32, proven default 128)
        int cuda_moe_imma_gateup_columns = 32;  ///< Capture-time grouped-IMMA fused gate/up output width (LLAMINAR_CUDA_MOE_IMMA_GATEUP_COLUMNS, valid 32|64|128).
        int cuda_moe_imma_down_columns = 32;    ///< Capture-time grouped-IMMA down output width (LLAMINAR_CUDA_MOE_IMMA_DOWN_COLUMNS, valid 32|64|128|256).
        int cuda_moe_imma_gateup_schedule = 0;  ///< Gate/up warp ownership (LLAMINAR_CUDA_MOE_IMMA_GATEUP_SCHEDULE, 0=parallel banks, 1=paired projections).
        bool cuda_moe_imma_geometry_override_active = false; ///< True only when a profiler/trainer or explicit environment overrides installed IMMA dispatch.
        CUDARouterPrefillArithmetic cuda_moe_router_prefill = CUDARouterPrefillArithmetic::FP32; ///< Explicit ordinary CUDA router prefill operands (LLAMINAR_CUDA_MOE_ROUTER_PREFILL=fp32|q8); decode remains independently selected.
        bool cuda_moe_router_q8 = true;           ///< Enable cached Q8 router gate weights for CUDA MoE decode routing (LLAMINAR_CUDA_MOE_ROUTER_Q8)
        bool cuda_moe_reuse_router_q8_hidden = true; ///< Reuse CUDA router Q8 hidden/scales for grouped gate/up decode when safe (LLAMINAR_CUDA_MOE_REUSE_ROUTER_Q8_HIDDEN)
        int cuda_moe_prefill_tile_m = 0;          ///< Tokens-per-block override for grouped MoE prefill on CUDA (LLAMINAR_CUDA_MOE_PREFILL_TILE_M, valid 0|2|4|8|16, default 0=auto)
        bool cuda_moe_prefill_fuse_swiglu = true; ///< Fuse SwiGLU + blockwise int8 quant into the grouped MoE prefill gate/up GEMM epilogue, eliminating the FP32 gate/up global round-trip + separate swiglu_quantize launch (LLAMINAR_CUDA_MOE_PREFILL_FUSE_SWIGLU, default ON)

        GemmConfig();

        void reload();
        bool trace_q8_1_direct = false;      ///< Enable detailed Q8_1 JIT kernel tracing
        bool cuda_concurrent_prefill = true; ///< Multi-stream concurrent fused GEMM projections during CUDA prefill (LLAMINAR_CUDA_CONCURRENT_PREFILL, default ON)
        bool cuda_concurrent_decode = true;  ///< Multi-stream concurrent fused GEMV projections during CUDA decode (m==1), e.g. GDN q/k/v/z/alpha/beta (LLAMINAR_CUDA_CONCURRENT_DECODE, default ON)
        bool cuda_fused_gemm_trace = false;  ///< Trace fused GEMM output checksums for debugging (LLAMINAR_CUDA_FUSED_GEMM_TRACE)
    };

    /**
     * @brief RMSNorm kernel configuration group
     *
     * Parallelization Tuning (Q8_1 Pure Integer RMSNorm):
     *   The Q8_1 pure integer path uses a 3-phase parallel structure:
     *   - Phase 0: Quantize gamma (sequential, once per call, ~1% of work)
     *   - Phase 1: Parallel compute sumsq for all rows (all threads active)
     *   - Phase 2: Compute inv_rms (sequential, tiny per-row)
     *   - Phase 3: Parallel apply normalization (all threads active)
     *
     *   This avoids the "omp single" bottleneck where threads waited idle during
     *   gamma quantization.
     *
     * Environment Variables:
     *   LLAMINAR_Q8_PURE_INTEGER_RMSNORM - Enable pure integer path (default: 1)
     *   LLAMINAR_RMSNORM_PARALLEL_MIN_ROWS - Min rows for parallelism (default: 64)
     *   LLAMINAR_RMSNORM_PARALLEL_MIN_ELEMS - Min elements for parallelism (default: 65536)
     *   LLAMINAR_RMSNORM_MIN_ELEMS_PER_THREAD - Min elements per thread (default: 8192)
     *   LLAMINAR_RMSNORM_MAX_THREADS - Max threads to use (0=unlimited, default: 0)
     *   LLAMINAR_RMSNORM_Q8_MIN_BYTES_PARALLEL - Min bytes for Q8_1 parallelization (default: 512KB)
     *   LLAMINAR_RMSNORM_Q8_SCALE_THRESHOLD - Bytes threshold for scaling threads (default: 8MB)
     *   LLAMINAR_RMSNORM_Q8_MIN_ROWS_PER_THREAD - Min rows per thread (default: 8)
     */
    struct RMSNormConfig
    {
        // Q8_1 pure integer path - default ON (faster, ~0.995 cosine similarity vs FP32)
        // Disable with LLAMINAR_Q8_PURE_INTEGER_RMSNORM=0 if needed
        bool q8_pure_integer = true; ///< Use pure integer RMSNorm (default: enabled)

        // Two-pass approach - default ON (enables block pipelining by separating y-compute from rescale)
        // Uses global max_abs for entire row instead of per-block max_abs
        // Slight precision tradeoff but enables better vectorization
        bool q8_twopass = true; ///< Use two-pass approach (default: enabled)

        // Parallelization tuning parameters (3-phase parallel structure)
        int parallel_min_rows = 64;      ///< Minimum rows before considering parallelism
        int parallel_min_elems = 65536;  ///< Minimum total elements (rows * cols) for parallelism (~64K)
        int min_elems_per_thread = 8192; ///< Min elements per thread to avoid false sharing (~8K)
        int max_threads = 0;             ///< Maximum threads to use (0 = unlimited/OMP_NUM_THREADS)

        // Q8_1-specific parallelization thresholds (empirically tuned Dec 2025)
        // Dynamic thread scaling based on workload size
        size_t q8_bytes_per_thread = 32 * 1024; ///< Target bytes per thread (32KB)
        int q8_min_rows_per_thread = 4;         ///< Min rows per thread for Q8_1

        RMSNormConfig();

        void reload();
    };

    /**
     * @brief Attention kernel configuration group
     *
     * Controls Q8_1 attention precision/performance tradeoffs.
     *
     * Environment Variables:
     *   LLAMINAR_Q8_ATTENTION_FP32_SCORES - Use FP32 for Q·K scores (default: 0)
     *       When enabled, dequantizes Q and K to FP32 before computing attention scores.
     *       This improves precision (softmax sensitivity to small differences) at the cost
     *       of additional computation. V accumulation remains in optimized Q8_1 path.
     *       Useful when high accuracy is required or for debugging precision issues.
     *
     * Performance Impact (approximate):
     *   - FP32 scores: ~10-20% slower attention, but significantly higher accuracy
     *   - Integer scores: Fastest, but accumulates quantization error through softmax
     *
     * Precision Impact:
     *   - FP32 scores: ~0.999 cosine similarity at ATTENTION_CONTEXT
     *   - Integer scores: ~0.89-0.98 cosine similarity at ATTENTION_CONTEXT
     */
    struct AttentionConfig
    {
        /**
         * @brief Setup-only LLAMINAR_QFN_SPARSE_ATTENTION=fp32|fp16_tile.
         * QFN graph construction freezes this explicit arithmetic before capture.
         * The FP16 tile experiment admits ROCm attention with native FP16 KV;
         * CPU/CUDA reject it. Unset remains absent until actual participant admission resolves the
         * installed default.
         */
        std::optional<qwen4exp::QwenSparseAttentionArithmetic> qfn_sparse_attention;
        /** @brief Explicit setup schedule, snapshotted into RuntimeConfig before planning.
         * LLAMINAR_QFN_SPARSE_ATTENTION_PHASE_SCHEDULE=uniform|prefill8_decode33.
         * Split schedule requires a resolved FP16 program and ROCm/native FP16; its
         * immutable copy, never a later environment read, owns arena geometry. */
        std::optional<qwen4exp::QwenSparseAttentionPhaseSchedule>
            qfn_sparse_attention_phase_schedule;
        bool fp32_scores = false; ///< Use FP32 for Q·K score computation (default: integer)

        bool debug_effective_kv_snapshot = false;             ///< Capture effective K/V tensors when LLAMINAR_DEBUG_EFFECTIVE_KV_SNAPSHOT is non-zero.
        std::optional<int> debug_effective_kv_snapshot_layer; ///< Selected layer for effective K/V snapshots; nullopt means all layers.
        bool dump_effective_kv = false;                       ///< Dump effective K/V binary files when LLAMINAR_DUMP_EFFECTIVE_KV is non-zero.
        bool dump_effective_kv_all = false;                   ///< Dump every layer instead of layer 0 when LLAMINAR_DUMP_EFFECTIVE_KV_ALL is non-zero.
        bool enable_fused_tq_attention = false;               ///< Enable fused TQ attention when LLAMINAR_ENABLE_FUSED_TQ_ATTN is present.
        bool debug_kv_cache_snapshot = false;                 ///< Capture KV cache tensors when LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT is non-zero.
        std::optional<int> debug_kv_cache_snapshot_layer;     ///< Selected layer for KV cache snapshots; nullopt means all layers.
        bool debug_kv_append_source_snapshot = false;         ///< Capture source K/V tensors before append when LLAMINAR_DEBUG_KV_APPEND_SOURCE_SNAPSHOT is non-zero.
        std::optional<int> debug_kv_append_source_layer;      ///< Selected layer for source K/V snapshots; nullopt means all layers.
        int cuda_fa2_tile_kv = 0;                             ///< CUDA FA2 KV tile override (LLAMINAR_FA2_TILE_KV, default 0=auto).
        int cuda_fa2_q_warp_groups = 0;                       ///< CUDA FA2 16-row Q groups per block (LLAMINAR_FA2_Q_WARP_GROUPS; 0=geometry policy, positive values select a compiled tournament candidate).
        int cuda_fa2_hd256_pv_warps = 0;                      ///< CUDA HD256-family P@V warps (LLAMINAR_FA2_HD256_PV_WARPS): 0 selects shape policy (default), explicit 1/2/4; -1 rejects malformed input.

        // Wo projection mode (JIT backend only)
        // When enabled, Wo weights are expected to be passed as packed QuantisedPackedWeights
        // and Wo projection is executed via gemm (AVX-512 VNNI) with on-the-fly activation quantization.
        bool wo_vnni_packed = false;

        // CPU flash attention K/V tile override (0 or negative = disabled).
        // One value governs every regime because tile order is observable math.
        int flash_kv_tile = -1; ///< Override the common CPU tile (LLAMINAR_FLASH_ATTN_KV_TILE).

        AttentionConfig();

        /// @brief Returns true when effective K/V snapshots should include the given layer.
        bool debugEffectiveKVSnapshotLayerSelected(int layer_idx) const;

        /// @brief Returns true when KV cache snapshots should include the given layer.
        bool debugKVCacheSnapshotLayerSelected(int layer_idx) const;

        /// @brief Returns true when KV append source snapshots should include the given layer.
        bool debugKVAppendSourceLayerSelected(int layer_idx) const;

        void reload();

    private:
        /**
         * @brief Preserve automatic selection without accepting malformed overrides.
         * @param value Optional environment value; unset selects geometry policy.
         * @return Zero for automatic, 1/2/4 for explicit warps, or -1 for rejection
         *         by the launch validator before native submission.
         */
        static int parseCUDAFA2PVWarps(const char *value);

        /// @brief Parses optional layer selectors where unset or empty means every layer.
        static std::optional<int> selectedLayerFromEnv(const char *name);
    };

    /**
     * @brief Q16 attention debug dump configuration
     *
     * Environment Variables:
     *   LLAMINAR_Q16_ATTN_DUMP            - Enable targeted Q16 attention dumps (default: 0)
     *   LLAMINAR_Q16_ATTN_DUMP_ONCE       - Dump only once per process (default: 1)
     *   LLAMINAR_Q16_ATTN_DUMP_LAYER      - Layer index to dump (default: -1 = any)
     *   LLAMINAR_Q16_ATTN_DUMP_HEAD       - Query head index to dump (default: 0)
     *   LLAMINAR_Q16_ATTN_DUMP_ROW        - Query row to dump (default: -1 = last row)
     *   LLAMINAR_Q16_ATTN_DUMP_TOPK       - Top-k entries to print for scores/weights (default: 8)
     */
    struct Q16AttentionDumpConfig
    {
        bool enabled = false;
        bool once = true;
        int layer = -1;
        int head = 0;
        int row = -1;
        int topk = 8;

        Q16AttentionDumpConfig();

        void reload();
    };

    /**
     * @brief Execution framework configuration group
     *
     * Controls the Graph-based execution system (LayerExecutor / DeviceGraphOrchestrator).
     * As of December 2025, the Graph execution system is the PRIMARY path.
     *
     * Environment Variables:
     *   LLAMINAR_USE_LAYER_EXECUTOR        - Enable LayerExecutor (default: 1 - ON)
     *   LLAMINAR_EXECUTION_MODE            - Execution mode: "sequential", "parallel", "pipelined" (default: "sequential")
     *   LLAMINAR_EXECUTOR_PROFILING        - Enable per-stage profiling in LayerExecutor (default: 0)
     *   LLAMINAR_EXECUTOR_VALIDATION       - Enable output validation after each stage (default: 0)
     *   LLAMINAR_AUTO_WEIGHT_TRANSFER      - Auto-transfer weights to target device (default: 1)
     *   LLAMINAR_USE_GRAPH_BUFFER_MANAGEMENT - Use DeviceGraphBufferManager for buffers (default: 1 - ON)
     *   LLAMINAR_EXEC_FULL_FORWARD         - Use full forward graph execution (default: 1 - ON)
     *   LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED - Opt a proven heterogeneous mixed-device
     *                                        collective domain into segmented replay (default: 0 - OFF).
     *                                        This flag never authorizes homogeneous segmentation.
     *   LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES - Capture homogeneous LocalTP NCCL/RCCL collectives directly
     *                                        into decode GPU graphs (default: 1 - ON)
     *
     * Device Placement / Heterogeneous Execution:
     *   LLAMINAR_CPU_PREFILL_PARTICIPATE   - Enable CPU participation in PREFILL phase (default: 0 - OFF)
     *                                        When OFF (default), CPU only participates in DECODE phase
     *                                        (Option A: Selective Duplication - GPU prefill, CPU decode).
     *                                        When ON, CPU participates in BOTH prefill and decode
     *                                        (Option C: Full CPU Participation - for memory-constrained systems).
     *
     * Per-Operation Flags (all default to 1 - ON):
     *   These flags exist for debugging only - to selectively DISABLE operations.
     *   Set to 0 to disable the corresponding ComputeStage:
     *   LLAMINAR_EXEC_EMBEDDING            - Use ComputeStage for Embedding lookup
     *   LLAMINAR_EXEC_LM_HEAD              - Use ComputeStage for LM head projection
     *   LLAMINAR_EXEC_RMSNORM              - Use ComputeStage for RMSNorm
     *   LLAMINAR_EXEC_ROPE                 - Use ComputeStage for RoPE
     *   LLAMINAR_EXEC_ATTENTION            - Use ComputeStage for Attention
     *   LLAMINAR_EXEC_GEMM                 - Use ComputeStage for GEMM
     *   LLAMINAR_EXEC_SWIGLU               - Use ComputeStage for SwiGLU
     *   LLAMINAR_EXEC_RESIDUAL             - Use ComputeStage for residual add
     *
     * Example Usage:
     *   # Run with profiling enabled
     *   LLAMINAR_EXECUTOR_PROFILING=1 ./run_llaminar.sh ...
     *
     *   # Debug: disable only SwiGLU stage (all others remain enabled)
     *   LLAMINAR_EXEC_SWIGLU=0 ./run_llaminar.sh ...
     */
    struct ExecutionConfig
    {
        /** @brief Cold diagnostic policy, snapshotted into RuntimeConfig before admission.
         * LLAMINAR_QFN_NGRAM_LOOKUP_SCHEDULE accepts only consumer_scheduled,
         * early_current_hosted_candidate or early_current_resident_decode_gpu_candidate.
         * Absence does not enable a candidate. Models never read this environment.
         */
        std::optional<ImmutableLookupSchedule> qfn_ngram_lookup_schedule;

        /** @brief Cold LLAMINAR_CUDA_GDN_STATE_LAYOUT physical-format override; copied into the cache owner. */
        GDNRecurrenceStateLayout cuda_gdn_state_layout = kDefaultCUDAGDNStateLayout;
        /** @brief Cold LLAMINAR_ROCM_GDN_STATE_LAYOUT override of the ValueMajor default; never changes a live bank. */
        GDNRecurrenceStateLayout rocm_gdn_state_layout = kDefaultROCmGDNStateLayout;
        bool use_layer_executor = true;                                        ///< Master switch for LayerExecutor (default: ON)
        std::string execution_mode = "sequential";                             ///< Execution mode
        bool executor_profiling = false;                                       ///< Enable stage profiling
        bool executor_validation = false;                                      ///< Validate outputs after each stage
        bool auto_weight_transfer = true;                                      ///< Auto-transfer weights to device
        bool use_graph_buffer_management = true;                               ///< Use DeviceGraphBufferManager for buffer allocation (default: ON)
        bool exec_full_forward = true;                                         ///< Use orchestrator->executeForward() for complete inference (default: ON)
        bool fast_decode = true;                                               ///< Use fast decode path skipping coherence/debug overhead (default: ON, env: LLAMINAR_FAST_DECODE)
        bool gpu_graphs = true;                                                ///< Use GPU graph capture/replay for decode (default: ON, env: LLAMINAR_GPU_GRAPHS)
        bool gpu_graph_verify = false;                                         ///< Verify graph replay vs direct execution (default: OFF, env: LLAMINAR_GPU_GRAPH_VERIFY)
        bool gpu_graph_recapture = false;                                      ///< Re-capture each decode step instead of replaying cached graph (default: OFF, env: LLAMINAR_GPU_GRAPH_RECAPTURE)
        int gpu_graph_max_stages = 0;                                          ///< Max stages per capturable segment (0=unlimited, env: LLAMINAR_GPU_GRAPH_MAX_STAGES)
        bool gpu_graph_collective_segmented = false;                           ///< Admit segmented replay only after a mixed-device collective topology proof (default: OFF, env: LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED)
        bool gpu_graph_capture_collectives = true;                             ///< Capture homogeneous LocalTP NCCL/RCCL collectives inside decode GPU graphs (default: ON, env: LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES=0 to opt out)
        bool gpu_graph_defer_captured_collective_final_sync = false;           ///< Allow final-sync deferral when collective nodes are captured in the replay graph (env: LLAMINAR_GPU_GRAPH_DEFER_CAPTURED_COLLECTIVE_FINAL_SYNC)
        std::vector<std::string> gpu_graph_collective_segmented_capture_allow; ///< Optional stage-name allowlist inside an already admitted heterogeneous collective segmented plan (env: LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED_CAPTURE_ALLOW)
        bool gpu_graph_stream_only = false;                                    ///< Execute segmented path on stream-only mode (env: LLAMINAR_GPU_GRAPH_STREAM_ONLY)
        bool gpu_graph_stream_only_default = false;                            ///< Stream-only mode uses default stream (env: LLAMINAR_GPU_GRAPH_STREAM_ONLY_DEFAULT)
        bool force_mpi_collective_context = false;                             ///< Force MPI-backed CollectiveContext in GLOBAL TP (env: LLAMINAR_FORCE_MPI_COLLECTIVE_CONTEXT)

        // =================================================================
        // Prefill Graph Capture Configuration
        // =================================================================
        int prefill_graph_min_seq = kDefaultPrefillGraphMinBucketSize; ///< Smallest serving bucket; explicit LLAMINAR_PREFILL_GRAPH_MIN_SEQ overrides coalescing, never graph capture.
        bool prefill_graph_trace = false;                                                                                                                              ///< Verbose prefill graph phase/failure logging (env: LLAMINAR_PREFILL_GRAPH_TRACE)
        bool prefill_graph_buckets = true;                                                                                                                             ///< Enable bucketed prefill graph capture by default (env: LLAMINAR_PREFILL_GRAPH_BUCKETS=0 to opt out)
        bool prefill_graph_required = false;                                                                                                                           ///< Fail benchmark/runtime probes if eligible prefill does not capture/replay (env: LLAMINAR_PREFILL_GRAPH_REQUIRED)
        std::vector<int> prefill_graph_bucket_sizes = defaultPrefillGraphBucketSizes(); ///< Bounded serving ladder; --prefill-max-bucket-size publishes an explicit LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES override here.
        bool prefill_graph_max_cached_buckets_explicit = false; ///< Whether the user authored a cache ceiling.
        int prefill_graph_max_cached_buckets = static_cast<int>(kDefaultPrefillGraphMaxCachedEntries);                                                                 ///< Maximum cached prefill graph bucket entries (env: LLAMINAR_PREFILL_GRAPH_MAX_BUCKETS)
        int prefill_graph_pad_token_id = 0;                                                                                                                            ///< Token ID used for host-side bucket padding (env: LLAMINAR_PREFILL_GRAPH_PAD_TOKEN_ID)

        // =================================================================
        // Device Placement / Heterogeneous Execution
        // =================================================================

        /**
         * @brief Enable CPU participation in PREFILL phase (LLAMINAR_CPU_PREFILL_PARTICIPATE)
         *
         * By default (false), CPU only participates in DECODE phase:
         *   - PREFILL: GPU only (compute-bound, benefits from GPU parallelism)
         *   - DECODE: CPU + GPU (memory-bound, CPU can help with bandwidth)
         *   This is "Option A: Selective Duplication" - optimal for most systems.
         *
         * When enabled (true), CPU participates in BOTH prefill and decode:
         *   - PREFILL: CPU + GPU (slower but uses less GPU memory)
         *   - DECODE: CPU + GPU
         *   This is "Option C: Full CPU Participation" - for memory-constrained systems
         *   where GPU cannot hold 100% of weights.
         *
         * @note This is an escape hatch for memory-constrained systems.
         *       The default (false) provides better prefill performance.
         */
        bool cpu_prefill_participate = false;

        // =================================================================
        // Stage Tracing Configuration (Task 3: Debugging Infrastructure)
        // =================================================================

        /**
         * @brief Enable stage execution tracing (LLAMINAR_TRACE_STAGES)
         *
         * When enabled, logs input/output tensor values for each compute stage.
         * Useful for debugging divergence between configurations (e.g., 1 rank vs 2 ranks).
         */
        bool trace_stages = false;

        /**
         * @brief Include tensor shapes in trace output (LLAMINAR_TRACE_SHAPES)
         */
        bool trace_shapes = false;

        /**
         * @brief Number of tensor elements to print (LLAMINAR_TRACE_SAMPLE_COUNT)
         */
        int trace_sample_count = 8;

        /**
         * @brief Only trace stages matching this substring (LLAMINAR_TRACE_FILTER)
         *
         * Examples: "layer0", "attention", "ffn_down"
         * Empty string = trace all stages
         */
        std::string trace_filter = "";

        /**
         * @brief Compute and log checksum of tensor data (LLAMINAR_TRACE_CHECKSUMS)
         *
         * Useful for detecting divergence without examining all values.
         */
        bool trace_checksums = false;

        // Per-operation feature flags - ALL ENABLED BY DEFAULT as of Dec 2025
        // These flags now exist only for debugging (to selectively disable operations)
        // Model-level operations (embedding, final norm, lm head)
        bool exec_embedding = true; ///< Use ComputeStage for Embedding lookup
        bool exec_lm_head = true;   ///< Use ComputeStage for LM head projection
        // Layer-level operations
        bool exec_rmsnorm = true;   ///< Use ComputeStage for RMSNorm
        bool exec_rope = true;      ///< Use ComputeStage for RoPE
        bool exec_attention = true; ///< Use ComputeStage for Attention
        bool exec_gemm = true;      ///< Use ComputeStage for GEMM
        bool exec_swiglu = true;    ///< Use ComputeStage for SwiGLU
        bool exec_residual = true;  ///< Use ComputeStage for residual add

        /** @brief Resolve production defaults and explicit diagnostic overrides. */
        ExecutionConfig();

        /** @brief Reload execution controls without performing device work. */
        void reload();
    };

    /**
     * @brief Snapshot and tensor dump configuration group
     *
     * Controls the snapshot framework for E2E parity testing and debugging.
     * When tensor_dump is enabled, raw tensor data (both FP32 dequantized and
     * native Q8_1 blocks) are saved to disk for detailed analysis.
     *
     * Environment Variables:
     *   LLAMINAR_SNAPSHOT_TENSOR_DUMP      - Enable tensor dump to disk (default: 0)
     *   LLAMINAR_SNAPSHOT_DUMP_DIR         - Output directory (default: "/tmp/llaminar_tensor_dumps")
     *   LLAMINAR_SNAPSHOT_DUMP_LAYERS      - Comma-separated layer indices to dump (default: "all")
     *                                        Examples: "21", "0,5,21", "all"
     *   LLAMINAR_SNAPSHOT_DUMP_STAGES      - Comma-separated stage names to dump (default: "all")
     *                                        Examples: "FFN_RESIDUAL", "FFN_DOWN,FFN_RESIDUAL", "all"
     *   LLAMINAR_SNAPSHOT_DUMP_RANK        - Only dump from this MPI rank (-1=all, default: 0)
     *
     * Stage Names (for LLAMINAR_SNAPSHOT_DUMP_STAGES):
     *   EMBEDDING, FINAL_NORM, LM_HEAD
     *   Per-layer: ATTENTION_NORM, Q_PROJECTION, K_PROJECTION, V_PROJECTION,
     *              Q_ROPE, K_ROPE, ATTENTION_CONTEXT, ATTENTION_OUTPUT,
     *              ATTENTION_RESIDUAL, FFN_NORM, FFN_GATE, FFN_UP,
     *              FFN_SWIGLU, FFN_DOWN, FFN_INPUT_RESIDUAL, FFN_RESIDUAL
     *
     * Example Usage:
     *   # Dump layer 21 FFN stages for debugging residual add issues
     *   LLAMINAR_SNAPSHOT_TENSOR_DUMP=1 \
     *   LLAMINAR_SNAPSHOT_DUMP_LAYERS=21 \
     *   LLAMINAR_SNAPSHOT_DUMP_STAGES=FFN_INPUT_RESIDUAL,FFN_DOWN,FFN_RESIDUAL \
     *   ./run_llaminar.sh -m model.gguf -p "test"
     */
    struct SnapshotConfig
    {
        bool tensor_dump_enabled = false;                    ///< Enable raw tensor dump to disk
        std::string dump_dir = "/tmp/llaminar_tensor_dumps"; ///< Output directory for dumps
        std::set<int> dump_layers;                           ///< Layer indices to dump (empty=all)
        std::set<std::string> dump_stages;                   ///< Stage names to dump (empty=all)
        int dump_rank = 0;                                   ///< MPI rank to dump (-1=all)
        bool dump_all_layers = true;                         ///< Whether to dump all layers
        bool dump_all_stages = true;                         ///< Whether to dump all stages

        SnapshotConfig();

        void reload();

        /**
         * @brief Check if a specific layer should be dumped
         * @param layer_idx Layer index to check
         * @return true if this layer should be dumped
         */
        bool shouldDumpLayer(int layer_idx) const;

        /**
         * @brief Check if a specific stage should be dumped
         * @param stage_name Stage name to check (e.g., "FFN_RESIDUAL")
         * @return true if this stage should be dumped
         */
        bool shouldDumpStage(const std::string &stage_name) const;

        /**
         * @brief Check if a specific layer/stage combination should be dumped
         * @param layer_idx Layer index (-1 for non-layer stages like EMBEDDING)
         * @param stage_name Stage name suffix (e.g., "FFN_RESIDUAL")
         * @return true if this combination should be dumped
         */
        bool shouldDump(int layer_idx, const std::string &stage_name) const;

        /**
         * @brief Parse a snapshot key to extract layer index and stage name
         *
         * Handles keys like "layer21_FFN_RESIDUAL" → (21, "FFN_RESIDUAL")
         * and "EMBEDDING" → (-1, "EMBEDDING")
         *
         * @param key Full snapshot key
         * @param layer_idx Output: layer index (-1 if not a layer-specific key)
         * @param stage_name Output: stage name suffix
         */
        static void parseSnapshotKey(const std::string &key, int &layer_idx, std::string &stage_name);

        /**
         * @brief Check if a snapshot key should be dumped based on current config
         * @param key Full snapshot key (e.g., "layer21_FFN_RESIDUAL")
         * @return true if this snapshot should be dumped
         */
        bool shouldDumpKey(const std::string &key) const;

        /**
         * @brief Check if this MPI rank should perform dumps
         * @param rank Current MPI rank
         * @return true if this rank should dump
         */
        bool shouldDumpRank(int rank) const;
    };

    /**
     * @brief Configuration for compute stage input/output dumping
     *
     * Enables first-class debugging of individual compute stages by dumping
     * all inputs, outputs, and parameters to disk for later analysis or replay.
     *
     * Unlike SnapshotConfig (which captures tensor values at pipeline stages),
     * StageDumpConfig captures the exact kernel-level inputs for any ComputeStage:
     * - GEMM: A matrix, B tensor (with dequant info), C output, dimensions
     * - RMSNorm: input, gamma weights, output, eps
     * - Attention: Q/K/V projections (Q8_1 blocks), mask, scale, output
     * - SwiGLU: gate input, up input, output
     * - etc.
     *
     * Environment Variables:
     * - LLAMINAR_STAGE_DUMP_ENABLED=1          Master enable for stage dumping
     * - LLAMINAR_STAGE_DUMP_DIR=/path          Output directory (default: /tmp/llaminar_stage_dumps)
     * - LLAMINAR_STAGE_DUMP_TYPES=GEMM,ATTENTION  Stage types to dump (default: all)
     * - LLAMINAR_STAGE_DUMP_NAMES=layer0_attention  Stage names to dump (default: all)
     * - LLAMINAR_STAGE_DUMP_LAYERS=0,1,5       Layer indices to dump (default: all)
     * - LLAMINAR_STAGE_DUMP_RANK=0             MPI rank to dump (-1=all, default: 0)
     * - LLAMINAR_STAGE_DUMP_MAX=100            Maximum dumps per type (prevent disk explosion)
     * - LLAMINAR_STAGE_DUMP_INPUTS=1           Dump input tensors (default: 1)
     * - LLAMINAR_STAGE_DUMP_OUTPUTS=1          Dump output tensors (default: 1)
     * - LLAMINAR_STAGE_DUMP_WEIGHTS=1          Dump weight tensors (default: 1)
     * - LLAMINAR_STAGE_DUMP_ITERATION=0,1,2    Specific decode iterations to dump (default: all)
     *
     * Stage Types (from ComputeStageType enum):
     *   GEMM, GEMM_BIAS, GEMM_FUSED_QKV, RMS_NORM, LAYER_NORM, SWIGLU, GELU, SILU,
     *   ROPE, ATTENTION, ATTENTION_QK, ATTENTION_SOFTMAX, ATTENTION_V,
     *   ADD_RESIDUAL, SCALE, MOE_ROUTER, MOE_EXPERT_FFN, MOE_COMBINE,
     *   ALLREDUCE, ALLGATHER, COPY, QUANTIZE, DEQUANTIZE
     *
     * Output Format:
     *   <dump_dir>/stage_<counter>_<type>_layer<N>/
     *     metadata.txt        - Human-readable parameters
     *     params.bin          - Binary struct for replay
     *     input_A.bin         - Input matrix A (FP32 or Q8_1 blocks)
     *     input_B_dequant.bin - Weight tensor dequantized to FP32
     *     input_B_raw.bin     - Raw quantized weight data
     *     output_C.bin        - Output tensor
     *     <stage-specific files>
     *
     * Example Usage:
     *   # Dump all GEMM stages in layer 0
     *   LLAMINAR_STAGE_DUMP_ENABLED=1 \
     *   LLAMINAR_STAGE_DUMP_TYPES=GEMM \
     *   LLAMINAR_STAGE_DUMP_LAYERS=0 \
     *   ./run_llaminar.sh -m model.gguf -p "test"
     *
     *   # Dump attention stage by name for HybridQ16 debugging
     *   LLAMINAR_STAGE_DUMP_ENABLED=1 \
     *   LLAMINAR_STAGE_DUMP_NAMES=layer0_attention \
     *   ./run_llaminar.sh -m model.gguf -p "test"
     *
     *   # Dump attention stages for first decode iteration only
     *   LLAMINAR_STAGE_DUMP_ENABLED=1 \
     *   LLAMINAR_STAGE_DUMP_TYPES=ATTENTION \
     *   LLAMINAR_STAGE_DUMP_ITERATION=0 \
     *   ./run_llaminar.sh -m model.gguf -p "test"
     */
    struct StageDumpConfig
    {
        bool enabled = false;                               ///< Master enable for stage dumping
        std::string dump_dir = "/tmp/llaminar_stage_dumps"; ///< Output directory
        std::set<std::string> dump_types;                   ///< Stage types to dump (empty=all)
        std::set<std::string> dump_names;                   ///< Stage names to dump (empty=all)
        std::set<int> dump_layers;                          ///< Layer indices to dump (empty=all)
        std::set<int> dump_iterations;                      ///< Decode iterations to dump (empty=all)
        int dump_rank = 0;                                  ///< MPI rank to dump (-1=all)
        int max_dumps_per_type = 100;                       ///< Max dumps per stage type (prevent disk explosion)
        bool dump_inputs = true;                            ///< Dump input tensors
        bool dump_outputs = true;                           ///< Dump output tensors
        bool dump_weights = true;                           ///< Dump weight tensors
        bool async_dump = true;                             ///< Use async I/O for dumps (default: true)
        int async_threads = 2;                              ///< Number of async I/O threads
        bool dump_all_types = true;                         ///< Whether to dump all stage types
        bool dump_all_names = true;                         ///< Whether to dump all stage names
        bool dump_all_layers = true;                        ///< Whether to dump all layers
        bool dump_all_iterations = true;                    ///< Whether to dump all iterations

        StageDumpConfig();

        void reload();

        /**
         * @brief Check if a stage type should be dumped
         * @param type_name Stage type name (e.g., "GEMM", "ATTENTION")
         * @return true if this stage type should be dumped
         */
        bool shouldDumpType(const std::string &type_name) const;

        /**
         * @brief Check if a specific layer should be dumped
         * @param layer_idx Layer index (-1 for non-layer stages)
         * @return true if this layer should be dumped
         */
        bool shouldDumpLayer(int layer_idx) const;

        /**
         * @brief Check if a specific iteration should be dumped
         * @param iteration Decode iteration index (-1 for prefill)
         * @return true if this iteration should be dumped
         */
        bool shouldDumpIteration(int iteration) const;

        /**
         * @brief Check if this MPI rank should perform dumps
         * @param rank Current MPI rank
         * @return true if this rank should dump
         */
        bool shouldDumpRank(int rank) const;

        /**
         * @brief Check if a specific stage name should be dumped
         *
         * Uses **substring matching** for flexibility:
         * - "attn_norm" matches "layer0_attn_norm", "layer5_attn_norm", etc.
         * - "layer0" matches all layer0 stages
         * - Exact match also works: "layer0_attn_norm" matches "layer0_attn_norm"
         *
         * @param stage_name Stage node name (e.g., "layer0_attention", "prefill_attention")
         * @return true if this stage name should be dumped
         */
        bool shouldDumpName(const std::string &stage_name) const;

        /**
         * @brief Full filter: check if a stage execution should be dumped
         * @param type_name Stage type name (e.g., "GEMM", "ATTENTION")
         * @param stage_name Stage node name (e.g., "layer0_attention")
         * @param layer_idx Layer index (-1 for non-layer stages)
         * @param iteration Decode iteration (-1 for prefill)
         * @param rank MPI rank
         * @return true if this stage execution should be dumped
         */
        bool shouldDump(const std::string &type_name, const std::string &stage_name,
                        int layer_idx, int iteration, int rank) const;

        /**
         * @brief Legacy full filter (without stage name)
         * @deprecated Use the overload with stage_name parameter
         */
        bool shouldDump(const std::string &type_name, int layer_idx, int iteration, int rank) const;
    };

    /**
     * @brief MPI collective operation logging configuration
     *
     * Controls diagnostic logging for MPI operations like AllReduce, AllGather, etc.
     * Useful for debugging tensor parallelism issues.
     *
     * **Environment Variables**:
     * - `LLAMINAR_MPI_LOG_COLLECTIVES`: Enable logging of MPI collective operations (0/1)
     * - `LLAMINAR_MPI_LOG_TIMING`: Enable timing of MPI operations (0/1)
     * - `LLAMINAR_MPI_VERIFY_CHECKSUMS`: Enable checksum verification before/after MPI ops (0/1)
     *
     * **Usage**:
     * @code
     *   # Log all MPI collectives with timing
     *   LLAMINAR_MPI_LOG_COLLECTIVES=1 LLAMINAR_MPI_LOG_TIMING=1 \
     *   mpirun -np 2 ./run_llaminar.sh -m model.gguf -p "test"
     *
     *   # Enable checksum verification (slow, for debugging)
     *   LLAMINAR_MPI_VERIFY_CHECKSUMS=1 mpirun -np 2 ...
     * @endcode
     */
    struct MPILoggingConfig
    {
        bool log_collectives = false;  ///< Log MPI collective operations (start/end)
        bool log_timing = false;       ///< Log timing of MPI operations
        bool verify_checksums = false; ///< Verify checksums before/after MPI ops (slow)
        int recv_timeout_ms = 0;       ///< MPI_Recv timeout warning threshold (0 = disabled)

        MPILoggingConfig();

        void reload();
    };

    /**
     * @brief Stage output debug print configuration
     *
     * Enables printing first N elements of stage outputs AFTER coherence is handled,
     * ensuring proper GPU→host synchronization before reading data.
     *
     * Environment Variables:
     *   LLAMINAR_STAGE_OUTPUT_PRINT=1       - Enable output printing
     *   LLAMINAR_STAGE_OUTPUT_PRINT_N=8     - Number of elements to print per row
     *   LLAMINAR_STAGE_OUTPUT_PRINT_ROWS=2  - Number of rows to print (first + last)
     *   LLAMINAR_STAGE_OUTPUT_PRINT_STAGES  - Comma-separated stage names to print
     *
     * Usage:
     * @code
     *   # Print first 8 elements of all stage outputs
     *   LLAMINAR_STAGE_OUTPUT_PRINT=1 ./build_v2/llaminar2 ...
     *
     *   # Print only LM_HEAD stage output
     *   LLAMINAR_STAGE_OUTPUT_PRINT=1 LLAMINAR_STAGE_OUTPUT_PRINT_STAGES=lm_head ./build_v2/llaminar2 ...
     * @endcode
     */
    struct StageOutputPrintConfig
    {
        bool enabled = false;         ///< Enable stage output printing
        int num_elements = 8;         ///< Number of elements to print per row
        int num_rows = 2;             ///< Number of rows to print (first N and last)
        std::set<std::string> stages; ///< Specific stages to print (empty = all)

        StageOutputPrintConfig();

        void reload();

        /// Check if a stage should have its output printed
        bool shouldPrint(const std::string &stage_name) const;
    };

    /**
     * @brief Buffer validation configuration
     *
     * Controls runtime validation of tensor buffers to catch uninitialized
     * or corrupted data early. Part of the Buffer Contract Validation System.
     *
     * **Environment Variables**:
     * - `LLAMINAR_VALIDATE_BUFFERS`: Enable buffer validation after stage execution (0/1)
     * - `LLAMINAR_FAIL_ON_ZERO`: Fail immediately when zero tensor detected (0/1)
     * - `LLAMINAR_FAIL_ON_NAN`: Fail immediately when NaN/Inf detected (0/1)
     *
     * **Automatic Enablement**:
     * When `LLAMINAR_ASSERTIONS_ACTIVE` is defined (Debug/Integration builds),
     * `validate_buffers` defaults to true. Set `LLAMINAR_VALIDATE_BUFFERS=0` to
     * explicitly disable in these builds.
     *
     * **Usage**:
     * @code
     *   # Buffer validation is automatic in Debug/Integration builds
     *   ./build_v2/llaminar2 -m model.gguf -p "test"
     *
     *   # Strict mode: fail on any zero or NaN tensor
     *   LLAMINAR_FAIL_ON_ZERO=1 LLAMINAR_FAIL_ON_NAN=1 ./build_v2/llaminar2 ...
     *
     *   # Disable validation even in debug builds
     *   LLAMINAR_VALIDATE_BUFFERS=0 ./build_v2/llaminar2 ...
     * @endcode
     *
     * @note Validation only compiles in when LLAMINAR_ASSERTIONS_ACTIVE is defined
     * @see Assertions.h for LLAMINAR_ASSERTIONS_ACTIVE definition
     */
    struct ValidationConfig
    {
        bool validate_buffers = false;                    ///< Enable buffer validation after stage execution
        bool validate_inputs = false;                     ///< Enable input validation BEFORE stage execution (Phase 1)
        bool validate_gpu_ptrs = false;                   ///< Validate GPU pointer device ownership before stage execution
        bool sync_each_stage = false;                     ///< Force hipDeviceSynchronize after each stage (ROCm debug)
        bool sync_after_embedding_stage = false;          ///< Force stream sync only after embedding kernel launch (targeted race debug)
        bool sync_local_tp_allreduce = false;             ///< Force device sync before/after LOCAL TP allreduce (targeted debug)
        bool serialize_embedding_stage = false;           ///< Serialize embedding stage execution across LOCAL TP device threads (targeted race debug)
        bool serialize_rocm_gemm_stage = false;           ///< Serialize ROCm CK GEMM dispatch across LOCAL TP device threads (targeted race debug)
        bool strict_local_tp_stage_barrier = false;       ///< Fail fast when LOCAL TP barrier receives mixed stage names in one generation
        bool serialize_local_tp_allreduce_launch = false; ///< Serialize LOCAL TP collective launch section across threads (targeted race debug)
        bool trace_local_tp_pointer = false;              ///< Enable targeted pointer watch for LOCAL TP allreduce buffers
        uint64_t trace_local_tp_pointer_address = 0;      ///< Watched address for LOCAL TP pointer tracing (env accepts hex/decimal)
        bool fail_on_zero = false;                        ///< Fail immediately when all-zero OUTPUT tensor detected (auto-enabled in Debug)
        bool fail_on_nan = false;                         ///< Fail immediately when NaN/Inf detected
        bool dump_on_failure = true;                      ///< Dump all buffers to disk when verification fails
        int sample_rows = 8;                              ///< Number of rows to sample for verification (efficiency)

        ValidationConfig();

        void reload();
    };

    /**
     * @brief Weight streaming configuration (Option B)
     *
     * Controls the weight streaming subsystem for running models that exceed
     * GPU memory capacity. When enabled, layer weights are streamed on-demand
     * from host memory with configurable prefetching and eviction policies.
     *
     * **Environment Variables**:
     * - `LLAMINAR_WEIGHT_STREAMING`: Enable weight streaming mode (0/1, default: 0)
     * - `LLAMINAR_STREAM_MEMORY_MB`: GPU memory budget for weights in MB (0 = auto)
     * - `LLAMINAR_STREAM_PREFETCH_DEPTH`: Number of layers to prefetch ahead (default: 1)
     * - `LLAMINAR_STREAM_EVICTION_POLICY`: Eviction policy: "lru", "fifo", "none" (default: "lru")
     * - `LLAMINAR_STREAM_VERBOSE`: Enable verbose streaming logs (0/1, default: 0)
     *
     * **Usage**:
     * @code
     *   # Enable weight streaming with 4GB GPU budget
     *   LLAMINAR_WEIGHT_STREAMING=1 LLAMINAR_STREAM_MEMORY_MB=4096 \
     *   ./build_v2_release/llaminar2 -m large_model.gguf -p "Hello"
     *
     *   # Enable with aggressive prefetching
     *   LLAMINAR_WEIGHT_STREAMING=1 LLAMINAR_STREAM_PREFETCH_DEPTH=2 \
     *   ./build_v2_release/llaminar2 -m large_model.gguf -p "Hello"
     *
     *   # Debug streaming with verbose logs
     *   LLAMINAR_WEIGHT_STREAMING=1 LLAMINAR_STREAM_VERBOSE=1 \
     *   ./build_v2/llaminar2 -m model.gguf -p "test"
     * @endcode
     *
     * @see IWeightStreamer.h for the streaming interface
     * @see LayerWeightStreamer.h for the implementation
     * @see docs/v2/OPTION_B_WEIGHT_STREAMING_DESIGN.md for design details
     */
    struct StreamingEnv
    {
        bool enabled = false;                ///< Enable weight streaming (LLAMINAR_WEIGHT_STREAMING)
        size_t memory_budget_mb = 0;         ///< GPU memory budget in MB (0 = auto-detect)
        int prefetch_depth = 1;              ///< Layers to prefetch ahead (default: 1)
        std::string eviction_policy = "lru"; ///< Eviction policy: lru, fifo, none
        bool verbose = false;                ///< Enable verbose streaming logs

        StreamingEnv();

        void reload();
    };

    /**
     * @brief Memory transfer tracing configuration
     *
     * Provides diagnostic instrumentation for GPU memory transfers (H2D and D2H).
     * When enabled, logs transfers with stack traces to identify wasteful transfers.
     *
     * Environment variables:
     * - `LLAMINAR_TRACE_TRANSFERS=1` - Enable transfer tracing (logs all H2D/D2H)
     * - `LLAMINAR_TRACE_TRANSFERS_STACKTRACE=1` - Include C++23 stacktrace in log
     * - `LLAMINAR_TRACE_TRANSFERS_THROW=1` - Throw exception with stacktrace for unexpected transfers
     * - `LLAMINAR_TRACE_TRANSFERS_MIN_BYTES=0` - Minimum transfer size to trace (default: 0 = all)
     * - `LLAMINAR_TRACE_TRANSFERS_ONLY_D2H=1` - Only trace D2H transfers (not H2D)
     *
     * @code
     *   # Log all D2H transfers larger than 1MB with stack traces
     *   LLAMINAR_TRACE_TRANSFERS=1 \
     *   LLAMINAR_TRACE_TRANSFERS_STACKTRACE=1 \
     *   LLAMINAR_TRACE_TRANSFERS_ONLY_D2H=1 \
     *   LLAMINAR_TRACE_TRANSFERS_MIN_BYTES=1048576 \
     *   ./build_v2_release/llaminar2 -m model.gguf -p "test"
     * @endcode
     */
    struct TransferTracingConfig
    {
        bool enabled = false;            ///< Master enable for transfer tracing
        bool include_stacktrace = false; ///< Include C++23 stacktrace in log output
        bool throw_on_transfer = false;  ///< Throw exception with stacktrace for unexpected transfers
        size_t min_bytes = 0;            ///< Minimum transfer size to trace (0 = all)
        bool only_d2h = false;           ///< Only trace D2H transfers (D2H is more suspicious)

        // Transfer counters for testing (mutable to allow incrementing from const context)
        mutable std::atomic<size_t> h2d_count{0}; ///< Count of H2D transfers matching filter
        mutable std::atomic<size_t> d2h_count{0}; ///< Count of D2H transfers matching filter
        mutable std::atomic<size_t> h2d_bytes{0}; ///< Total H2D bytes transferred
        mutable std::atomic<size_t> d2h_bytes{0}; ///< Total D2H bytes transferred

        /// Reset transfer counters (call before test runs)
        void resetCounters() const;

        /// Record an H2D transfer
        void recordH2D(size_t bytes) const;

        /// Record a D2H transfer
        void recordD2H(size_t bytes) const;

        TransferTracingConfig();

        void reload();
    };

    /**
     * @brief Logger environment configuration
     */
    struct LoggerConfig
    {
        std::string log_level; ///< LLAMINAR_LOG_LEVEL (empty if unset)
        int buffer_lines = 0;  ///< LLAMINAR_LOG_BUFFER_LINES (0 if unset/invalid)

        LoggerConfig();

        void reload();
    };

    /**
     * @brief Topology-related environment configuration
     */
    struct TopologyEnvConfig
    {
        std::string cuda_visible_devices; ///< CUDA_VISIBLE_DEVICES
        std::string hip_visible_devices;  ///< HIP_VISIBLE_DEVICES

        TopologyEnvConfig();

        void reload();
    };

    /**
     * @brief Process-wide accelerator startup and discovery policy.
     *
     * These switches are operational topology inputs rather than diagnostic
     * hints. Every path that can enumerate a GPU backend, create one of its
     * runtime contexts, or construct one of its collective backends must use
     * this one parsed snapshot. Keeping the decision here prevents a rank that
     * participates only in another backend from accidentally materializing a
     * foreign primary context and consuming that backend's memory.
     */
    struct BackendStartupConfig
    {
        /// Skip every accelerator backend when the integer environment toggle is non-zero.
        bool force_cpu_only = false;
        /// Skip CUDA discovery and context-factory registration when non-zero.
        bool skip_cuda = false;
        /// Skip ROCm discovery and context-factory registration when non-zero.
        bool skip_rocm = false;
        /// Exact vendor backing request; absence lets early ROCr startup install
        /// driver-owned host pages. This is not a hot-path or diagnostic switch.
        std::optional<std::string> rocm_userptr_for_paged_mem;
        /// Exact vendor registration request. Early startup requires explicit
        /// pinned ownership instead of demand-paged HMM/SVM range management.
        std::optional<std::string> rocm_use_svm;

        /**
         * @brief Capture the process environment when the configuration is constructed.
         */
        BackendStartupConfig();

        /**
         * @brief Reload all backend-startup switches from the process environment.
         *
         * The parser deliberately preserves the historical non-zero integer
         * semantics of these operational variables. Production launchers set
         * them before process creation; tests that mutate them must explicitly
         * reload the global DebugEnv snapshot.
         */
        void reload();

        /**
         * @brief Whether this process may initialize any accelerator backend.
         */
        [[nodiscard]] bool acceleratorsEnabled() const noexcept;

        /**
         * @brief Whether CUDA discovery and runtime-context creation are allowed.
         */
        [[nodiscard]] bool cudaEnabled() const noexcept;

        /**
         * @brief Whether ROCm discovery and runtime-context creation are allowed.
         */
        [[nodiscard]] bool rocmEnabled() const noexcept;

    private:
        /**
         * @brief Parse one legacy integer switch without broadening its accepted syntax.
         * @param name Environment-variable name.
         * @return True exactly when the variable exists and `std::atoi` is non-zero.
         */
        static bool readNonZeroInteger(const char *name);
    };

    /**
     * @brief MPI bootstrap environment snapshot
     */
    struct MPIBootstrapEnvConfig
    {
        std::string ompi_comm_world_size;
        std::string ompi_comm_world_rank;
        std::string pmi_size;
        std::string pmi_rank;
        std::string slurm_ntasks;
        std::string slurm_procid;
        std::string mpi_localrankid;
        std::string ompi_comm_world_local_rank;
        std::string ompi_mca_btl_vader_single_copy_mechanism;
        std::string hwloc_components;

        MPIBootstrapEnvConfig();

        void reload();

        std::optional<std::string> get(const char *name) const;

    private:
        const std::string &getRef(const char *name) const;
    };

    /**
     * @brief ROCm-specific debugging and instrumentation configuration
     *
     * Environment variables:
     * - `LLAMINAR_ROCM_TRACE_COHERENCE=1` - Enable detailed coherence timing logs
     * - `LLAMINAR_ROCM_TRACE_KERNELS=1` - Enable per-kernel timing breakdown
     * - `LLAMINAR_ROCM_SYNC_AFTER_KERNEL=1` - Force hipDeviceSynchronize after each kernel
     * - `LLAMINAR_ROCM_GEMV_LAYOUT=vnni` - Use VNNI-packed weights for GEMV when available
     * - `LLAMINAR_ROCM_PACK_VNNI_ONLY=1` - Prefer VNNI-only host packed buffers (drop row-major host copy when safe)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR=1` - Enable INT8 prefill grid-kpar split-K variant
     * - `LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR_SPLITS=<n>` - Split-K slice count for grid-kpar prefill variant (`0` = auto)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_CPT=<n>` - Outputs-per-thread for INT8 prefill kernels (`1`, `2`, or `4`)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR_KB=<n>` - Grid-kpar K-block count override (`0` = auto policy)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_VARIANT=<id>` - Force baseline INT8 prefill tile variant (`-1` auto, `0` 16x16, `1` 32x8, `2` 8x32, `3` 8x8)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_GRID_VARIANT=<id>` - Force grid-kpar INT8 prefill tile variant (`-1` auto, `0` 16x16, `1` 32x8, `2` 8x32, `3` 8x8)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE=1` - Enable FFN-wide policy override for production dispatch path
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_GRID_KPAR=<n>` - FFN override grid-kpar mode (`-1` policy default, `0` baseline, `1` grid-kpar)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_SPLITS=<n>` - FFN override split-K slices (`0` policy default)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_CPT=<n>` - FFN override outputs-per-thread (`0` policy default, `1`,`2`,`4` valid)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_VARIANT=<id>` - FFN override tile variant (`-1` policy default, `0` 16x16, `1` 32x8, `2` 8x32, `3` 8x8)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_KERNEL_BODY=<id>` - FFN override kernel-body variant (`0` baseline loop, `1` software-pipelined loop, `2` LDS B-tile + pipelined loop)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_GRID_SWIZZLE=<id>` - Global grid-kpar swizzle variant (`-1` policy default, `0` unswizzled, `1` swizzled)
     * - `LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_GRID_SWIZZLE=<id>` - FFN override grid-kpar swizzle variant (`-1` policy default, `0` unswizzled, `1` swizzled)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_VARIANT=<id>` - Force ratio-prefill tile variant (`-1` auto, `0` 16x16, `1` 32x8, `2` 8x32, `3` 8x8)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_KB=<n>` - Ratio-prefill split-K blocks (`0` = auto)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_LINEAR_VARIANT=<id>` - Force linear-codebook ratio prefill tile variant (`-1`=use global/auto)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_LINEAR_KB=<n>` - Force linear-codebook ratio prefill split-K blocks (`0`=use global/auto)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_IQ4_VARIANT=<id>` - Force IQ4-codebook ratio prefill tile variant (`-1`=use global/auto)
     * - `LLAMINAR_ROCM_RATIO_PREFILL_IQ4_KB=<n>` - Force IQ4-codebook ratio prefill split-K blocks (`0`=use global/auto)
     * - `LLAMINAR_ROCM_REPACK_SLOTS=<n>` - Ring-buffer slot count for startup GPU repack pipeline
     * - `LLAMINAR_GPU_LOAD_STAGING_MB=<mb>` - Per-GPU pinned-host startup staging cap, mirrored by per-GPU device scratch (default 512 MiB, 0=unlimited)
     * - `LLAMINAR_ROCM_REPACK_BUDGET_MB=<mb>` - Legacy alias for the startup staging cap
     * - `LLAMINAR_ROCM_REPACK_STREAMS=<n>` - Stream count hint for startup GPU repack pipeline
     * - `LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_KB=<n>` - Force native-quantised GEMV K partitions (`-1` = auto)
     * - `LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_TARGET_WAVES=<n>` - Force native-quantised GEMV target waves per CU (`-1` = auto)
     * - `LLAMINAR_ROCM_NATIVE_QUANTISED_FULL_TILES=<-1|0|1>` - Select automatic, checked, or divisibility-proven full-tile NativeQuantised GEMM specialization
     * - `LLAMINAR_ROCM_NATIVE_QUANTISED_DISABLE_GENERATED=1` - Disable generated ROCm NativeQuantised dispatch tables during trainer sweeps
     * - `LLAMINAR_ROCM_GDN_CONCURRENT_DECODE=0` - Disable multi-stream GDN decode projection GEMVs (default: on outside deterministic mode)
     * - `LLAMINAR_ROCM_MOE_GROUPED_DECODE_ROUTER=0` - Disable grouped MoE decode router logits path (default: on)
     * - `LLAMINAR_ROCM_MOE_ROUTER_Q8=0` - Disable cached Q8 router gate weights for ROCm MoE decode routing (default: on)
     * - `LLAMINAR_ROCM_MOE_ROUTER_KPART_DECODE=1` - Enable K-partitioned FP32 router logits for ROCm MoE decode routing (default: off)
     * - `LLAMINAR_ROCM_MOE_ROUTER_KPARTS=<2|4|8|16>` - K partitions for FP32 router logits decode routing (default: 8)
     * - `LLAMINAR_ROCM_MOE_ROUTER_WAVE_TOPK=0` - Disable shared-memory ROCm MoE decode softmax/top-k runtime kernel for <=512 experts (default: on)
     * - `LLAMINAR_ROCM_MOE_REUSE_ROUTER_Q8_HIDDEN=0` - Disable router Q8 hidden/scales reuse for grouped gate/up decode when the hidden row pointer matches (default: on)
     * - `LLAMINAR_ROCM_MOE_PREFILL_GATEUP_TILE_M=<4|8|12|16>` - Force expert-row tile for grouped gate/up prefill training (`-1` = generated policy)
     * - `LLAMINAR_ROCM_MOE_PREFILL_GATEUP_TILE_N=<64|128|256>` - Force output-column tile for grouped gate/up prefill training (`-1` = generated policy)
     * - `LLAMINAR_ROCM_MOE_PREFILL_DOWN_TILE_M=<4|8|12|16>` - Force expert-row tile for grouped down prefill training (`-1` = generated policy)
     * - `LLAMINAR_ROCM_MOE_PREFILL_DOWN_TILE_N=<64|128|256>` - Force output-column tile for grouped down prefill training (`-1` = generated policy)
     * - `LLAMINAR_ROCM_TOPK_SMALLK_PARTIAL_BLOCKS=<0|16|32|64|128>` - Override batched Qwen-style top-k partial block cap (`0` = auto)
     *
     * @code
     *   LLAMINAR_ROCM_TRACE_COHERENCE=1 \
     *   ./build_v2_release/llaminar2 -m model.gguf -p "test"
     * @endcode
     */
    struct ROCmConfig
    {
        bool trace_coherence = false;              ///< Log detailed coherence timings (LLAMINAR_ROCM_TRACE_COHERENCE)
        bool trace_kernels = false;                ///< Log per-kernel timing breakdown (LLAMINAR_ROCM_TRACE_KERNELS)
        bool sync_after_kernel = false;            ///< Force sync after each kernel (LLAMINAR_ROCM_SYNC_AFTER_KERNEL)
        bool fa_decode_num_splits_present = false; ///< True when LLAMINAR_ROCM_FA_DECODE_NUM_SPLITS is present, even if empty.
        std::optional<int> fa_decode_num_splits;   ///< Raw requested ROCm flash decode split count; dynamic call sites clamp it.
        std::optional<int> fa_decode_tpb;          ///< Raw requested ROCm flash decode TPB; dynamic call sites clamp it to 64..256.
        bool fa_decode_via_prefill = false;        ///< Route ROCm single-token decode through prefill when LLAMINAR_ROCM_FA_DECODE_VIA_PREFILL is non-zero.
        bool fa_disable_native_kv = false;         ///< Disable ROCm native KV flash attention when LLAMINAR_ROCM_FA_DISABLE_NATIVE_KV is non-zero.
        bool gdn_ptr_trace = false;                ///< Print ROCm GDN pointer attributes when LLAMINAR_ROCM_GDN_PTR_TRACE is present.
        bool gdn_sync = false;                     ///< Synchronize ROCm GDN streams after launches when LLAMINAR_ROCM_GDN_SYNC is present.
        std::string gemv_mode = "fp32";            ///< GEMV mode: fp32 (default), fp16, int8
        std::string gemv_layout = "row";           ///< GEMV weight layout: row (default), vnni
        bool pack_vnni_only_host = false;          ///< Prefer VNNI-only host packed buffers (LLAMINAR_ROCM_PACK_VNNI_ONLY)
        bool vnni_prefill_grid_kpar = false;       ///< Enable INT8 prefill grid-kpar split-K variant (LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR)
        int vnni_prefill_grid_kpar_splits = 0;     ///< Split-K slices for grid-kpar variant (`0` = auto)
        int vnni_prefill_cpt = 1;                  ///< Outputs-per-thread for INT8 prefill kernels (1,2,4)
        int vnni_prefill_grid_kpar_kb = 0;         ///< Grid-kpar K-block count override (0=auto)
        int vnni_prefill_variant = -1;             ///< Baseline prefill tile variant override (-1=auto,0=16x16,1=32x8,2=8x32,3=8x8)
        int vnni_prefill_grid_variant = -1;        ///< Grid-kpar prefill tile variant override (-1=auto,0=16x16,1=32x8,2=8x32,3=8x8)
        bool vnni_prefill_ffn_override = false;    ///< Enable FFN-wide policy override for INT8 prefill
        int vnni_prefill_ffn_override_grid_kpar = -1;
        int vnni_prefill_ffn_override_splits = 0;
        int vnni_prefill_ffn_override_cpt = 0;
        int vnni_prefill_ffn_override_variant = -1;
        int vnni_prefill_ffn_override_kernel_body = 2;
        int vnni_prefill_grid_swizzle = -1;
        int vnni_prefill_ffn_override_grid_swizzle = 1;
        bool wide_tile_v3 = false;                 ///< Use V3 wide-tile kernel (LDS double-buffered, N64) (LLAMINAR_ROCM_WIDE_TILE_V3)
        bool wide_tile_v7 = false;                 ///< Use V7 wide-tile kernel (safe-tile split, N128) (LLAMINAR_ROCM_WIDE_TILE_V7)
        int wide_tile_kt = 16;                     ///< KT parameter for wide-tile kernels (4, 8, or 16) (LLAMINAR_ROCM_WIDE_TILE_KT)
        int blockwise_v3_mt = -1;                  ///< V3 blockwise M_TILE override (-1=auto, 16/32) (LLAMINAR_ROCM_BLOCKWISE_V3_MT)
        int blockwise_v7_mt = -1;                  ///< V7 blockwise M_TILE override (-1=auto, 16/32/64) (LLAMINAR_ROCM_BLOCKWISE_V7_MT)
        int blockwise_v3_unroll = -1;              ///< V3 blockwise UNROLL_KK override (-1=auto, 0=disable, 1=full, 2/4=partial) (LLAMINAR_ROCM_BLOCKWISE_V3_UNROLL)
        int blockwise_v7_unroll = -1;              ///< V7 blockwise UNROLL_KK override (-1=auto, 0=disable, 1=full, 2/4=partial) (LLAMINAR_ROCM_BLOCKWISE_V7_UNROLL)
        bool blockwise_force_v3 = false;           ///< Force V3 blockwise for all shapes (LLAMINAR_ROCM_BLOCKWISE_FORCE_V3)
        bool blockwise_force_v7 = false;           ///< Force V7 blockwise for all shapes (LLAMINAR_ROCM_BLOCKWISE_FORCE_V7)
        int blockwise_quant_variant = 0;           ///< Blockwise quant kernel variant (0=auto, 1-5=manual) (LLAMINAR_ROCM_BLOCKWISE_QUANT_VARIANT)
        int native_quantised_mt = -1;                         ///< NativeQuantised M_TILE override (-1=auto, 16/32/64) (LLAMINAR_ROCM_NATIVE_QUANTISED_MT)
        int native_quantised_unroll = -1;                     ///< NativeQuantised UNROLL_G override (-1=auto, 0=none, 1=full, 2/4=partial) (LLAMINAR_ROCM_NATIVE_QUANTISED_UNROLL)
        int native_quantised_min_blocks = -1;                 ///< NativeQuantised MIN_BLOCKS override (-1=auto, 1=bare, 2=2-wave, 3=3-wave) (LLAMINAR_ROCM_NATIVE_QUANTISED_MIN_BLOCKS)
        bool native_quantised_force_n64 = false;              ///< Force N64 for all native-quantised shapes (LLAMINAR_ROCM_NATIVE_QUANTISED_FORCE_N64)
        bool native_quantised_force_n128 = false;             ///< Force N128 for all native-quantised shapes (LLAMINAR_ROCM_NATIVE_QUANTISED_FORCE_N128)
        int native_quantised_full_tiles = -1;                 ///< NativeQuantised edge specialization (-1=auto, 0=checked, 1=full tiles) (LLAMINAR_ROCM_NATIVE_QUANTISED_FULL_TILES)
        int native_quantised_gemv_kb = -1;                    ///< NativeQuantised GEMV K-partition override (-1=auto, 1..64) (LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_KB)
        int native_quantised_gemv_target_waves = -1;          ///< NativeQuantised GEMV target waves/CU override (-1=auto) (LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_TARGET_WAVES)
        bool native_quantised_disable_generated = false;      ///< Disable generated ROCm NativeQuantised dispatch tables for trainer sweeps (LLAMINAR_ROCM_NATIVE_QUANTISED_DISABLE_GENERATED)
        int ratio_prefill_variant = -1;            ///< Ratio prefill tile variant override (-1=auto,0=16x16,1=32x8,2=8x32,3=8x8)
        int ratio_prefill_kb = 0;                  ///< Ratio prefill split-K blocks override (0=auto)
        int ratio_prefill_linear_variant = -1;     ///< Linear codebook ratio prefill tile override (-1=use global/auto)
        int ratio_prefill_linear_kb = 0;           ///< Linear codebook ratio prefill split-K override (0=use global/auto)
        int ratio_prefill_iq4_variant = -1;        ///< IQ4 codebook ratio prefill tile override (-1=use global/auto)
        int ratio_prefill_iq4_kb = 0;              ///< IQ4 codebook ratio prefill split-K override (0=use global/auto)
        bool concurrent_prefill = true;            ///< Multi-stream concurrent fused GEMM projections during prefill (LLAMINAR_ROCM_CONCURRENT_PREFILL, default ON)
        bool concurrent_decode = false;            ///< Enable multi-stream concurrent fused GEMV projections during decode (LLAMINAR_ROCM_CONCURRENT_DECODE)
        bool gdn_concurrent_decode = true;         ///< Enable multi-stream GDN decode projection GEMVs only (LLAMINAR_ROCM_GDN_CONCURRENT_DECODE, disabled by LLAMINAR_DETERMINISTIC)
        bool moe_grouped_decode = true;            ///< Enable grouped MoE decode down path when supported (LLAMINAR_ROCM_MOE_GROUPED_DECODE)
        bool moe_grouped_decode_router = true;     ///< Enable grouped MoE decode router logits path (LLAMINAR_ROCM_MOE_GROUPED_DECODE_ROUTER, disabled by LLAMINAR_DETERMINISTIC)
        bool moe_router_q8 = true;                 ///< Enable cached Q8 router gate weights for ROCm MoE decode routing (LLAMINAR_ROCM_MOE_ROUTER_Q8)
        bool moe_router_kpart_decode = false;      ///< Enable K-partitioned FP32 router logits for ROCm MoE decode routing (LLAMINAR_ROCM_MOE_ROUTER_KPART_DECODE, disabled by LLAMINAR_DETERMINISTIC)
        int moe_router_kparts = 8;                 ///< K partitions for FP32 router logits decode routing (LLAMINAR_ROCM_MOE_ROUTER_KPARTS)
        bool moe_router_wave_topk = true;          ///< Enable shared-memory decode softmax/top-k runtime kernel for <=512 experts (LLAMINAR_ROCM_MOE_ROUTER_WAVE_TOPK)
        bool moe_reuse_router_q8_hidden = true;    ///< Reuse router Q8 hidden/scales for grouped gate/up decode when safe (LLAMINAR_ROCM_MOE_REUSE_ROUTER_Q8_HIDDEN)
        int moe_prefill_gateup_tile_m = -1;        ///< Grouped prefill gate/up expert-row policy override (-1=generated; 4/8/12/16 fixed, 20=device-adaptive)
        int moe_prefill_gateup_tile_n = -1;        ///< Grouped prefill gate/up output-column tile override (-1=generated policy; 64/128/256 valid)
        int moe_prefill_down_tile_m = -1;          ///< Grouped prefill down expert-row policy override (-1=generated; 4/8/12/16 fixed, 20=device-adaptive)
        int moe_prefill_down_tile_n = -1;          ///< Grouped prefill down output-column tile override (-1=generated policy; 64/128/256 valid)
        bool moe_device_routed_decode = true;      ///< Enable runtime-table device routed MoE decode (LLAMINAR_ROCM_MOE_DEVICE_ROUTED_DECODE)
        int topk_smallk_partial_blocks = 0;        ///< Override small-k top-k partial block cap (LLAMINAR_ROCM_TOPK_SMALLK_PARTIAL_BLOCKS, valid 0|16|32|64|128; 0=auto)

        // --- Startup GPU weight loading pipeline (LoadOrchestrator) ---
        int repack_slots = 3;     ///< Ring-buffer slot count for startup GPU repack pipeline (LLAMINAR_ROCM_REPACK_SLOTS)
        int repack_budget_mb = 512; ///< Shared startup limit in MiB: each GPU pinned-host/device staging ring and each rank's bounded CPU-joint native source window. These concurrent roots are admitted separately; 0=unlimited (LLAMINAR_GPU_LOAD_STAGING_MB, legacy LLAMINAR_ROCM_REPACK_BUDGET_MB)
        int repack_streams = 3;   ///< H2D stream count for startup GPU repack pipeline (LLAMINAR_ROCM_REPACK_STREAMS)

        ROCmConfig();

        void reload();
    };

    /**
     * @brief HybridQ16 debug configuration
     */
    struct HybridQ16Config
    {
        bool trace = false; ///< Enable HybridQ16 dataflow trace logs (LLAMINAR_HYBRIDQ16_TRACE)

        HybridQ16Config();

        void reload();
    };

    /**
     * @brief Experimental DeepSeek-V4 Hopper prefill arithmetic switches.
     *
     * Raw process-start values only. DeepSeekV4FastArithmeticAdmission.h owns
     * validation, topology admission and the process-fixed snapshot that graph
     * and prefix identity consume. Unset values select the published arithmetic.
     *
     * Environment variables:
     * - `LLAMINAR_DSV4_FP8_INDEXER` (default `0`)
     * - `LLAMINAR_DSV4_DIAGNOSTIC_SHARED_FP8` (default `0`)
     * - `LLAMINAR_DSV4_DIAGNOSTIC_ROUTED_PREFILL` (default `exact-q8`)
     * - `LLAMINAR_DSV4_DIAGNOSTIC_HC_MIXER_BF16` (default `0`)
     * - `LLAMINAR_DSV4_PREFILL_R4_K64` (default `0`)
     */
    struct DeepSeekV4DiagnosticConfig
    {
        std::string fp8_indexer = "0";
        std::string shared_fp8 = "0";
        std::string routed_prefill = "exact-q8";
        std::string hc_mixer_bf16 = "0";
        std::string r4_k64 = "0";

        DeepSeekV4DiagnosticConfig()
        {
            reload();
        }

        void reload()
        {
            const auto read = [](const char *name, const char *fallback) {
                const char *value = std::getenv(name);
                return std::string(value ? value : fallback);
            };
            fp8_indexer = read("LLAMINAR_DSV4_FP8_INDEXER", "0");
            shared_fp8 = read("LLAMINAR_DSV4_DIAGNOSTIC_SHARED_FP8", "0");
            routed_prefill = read("LLAMINAR_DSV4_DIAGNOSTIC_ROUTED_PREFILL", "exact-q8");
            hc_mixer_bf16 = read("LLAMINAR_DSV4_DIAGNOSTIC_HC_MIXER_BF16", "0");
            r4_k64 = read("LLAMINAR_DSV4_PREFILL_R4_K64", "0");
        }
    };

    /**
     * @brief CPU NativeQuantised tile dispatch configuration
     *
     * Override the auto-tuned tile parameters for the CPU NativeQuantised GEMV/GEMM
     * kernel (CPUNativeQuantisedGemv.h / CPUNativeQuantisedTileConfig.h).
     * All values default to 0 (= auto, use heuristic).
     *
     * Environment Variables:
     *   LLAMINAR_CPU_VNNI_N_BLOCK_CHUNKS   - N-chunks per parallel task (0=auto)
     *   LLAMINAR_CPU_VNNI_K_TILE_BLOCKS    - K-blocks per tile (0=auto/full K)
     *   LLAMINAR_CPU_VNNI_M_UNROLL         - M-loop unroll factor (0=auto, 1 or 2)
     *   LLAMINAR_CPU_VNNI_K_TILES          - K-parallel tile count for GEMV (0=auto)
     *   LLAMINAR_CPU_VNNI_MIN_BPR_K_PARALLEL - Min blocks-per-row for K-parallel (0=auto, default 256)
     */
    struct CPUVNNIConfig
    {
        int n_block_chunks = 0;     ///< Override n_block_chunks (0=auto)
        int k_tile_blocks = 0;      ///< Override k_tile_blocks (0=auto)
        int m_unroll = 0;           ///< Override m_unroll (0=auto)
        int k_tiles = 0;            ///< Override k_tiles (0=auto)
        int min_bpr_k_parallel = 0; ///< Override MIN_BPR_FOR_K_PARALLEL (0=auto → 256)

        CPUVNNIConfig();

        void reload();
    };

    /**
     * @brief Global debug environment snapshot
     */
    struct DebugEnv
    {
        EnvPresenceConfig presence;       ///< Explicit env-var presence snapshot for override-sensitive config.
        RuntimeDebugConfig runtime_debug; ///< Miscellaneous app/runtime debug environment switches.
        DequantConfig dequant;
        GemmConfig gemm;
        CPUVNNIConfig cpu_vnni; ///< CPU NativeQuantised tile dispatch overrides
        ProfileConfig profile;
        RMSNormConfig rmsnorm;
        AttentionConfig attention; ///< Q8_1 attention precision configuration
        Q16AttentionDumpConfig q16_attention_dump;
        ExecutionConfig execution;                 ///< LayerExecutor framework configuration
        SnapshotConfig snapshot;                   ///< Snapshot and tensor dump configuration
        StageDumpConfig stage_dump;                ///< Compute stage input/output dumping
        MPILoggingConfig mpi_logging;              ///< MPI collective operation logging
        StageOutputPrintConfig stage_output_print; ///< Stage output debug printing
        ValidationConfig validation;               ///< Buffer validation configuration
        StreamingEnv streaming;                    ///< Weight streaming configuration (Option B)
        HybridQ16Config hybrid_q16;                ///< HybridQ16 debug configuration
        DeepSeekV4DiagnosticConfig deepseek4;      ///< Experimental DeepSeek-V4 prefill arithmetic switches
        ROCmConfig rocm;                           ///< ROCm-specific debugging configuration
        TransferTracingConfig transfer_tracing;    ///< Memory transfer tracing for H2D/D2H debugging
        LoggerConfig logger;                       ///< Logger environment configuration
        TopologyEnvConfig topology;                ///< Topology-related environment configuration
        BackendStartupConfig backend_startup;      ///< Authoritative accelerator discovery/context policy.
        MPIBootstrapEnvConfig mpi_bootstrap;       ///< MPI bootstrap environment snapshot

        /// MoE expert rebalancing configuration
        struct MoERebalanceConfig
        {
            /// Rebalance mode: "off", "observe", "dynamic" (from LLAMINAR_MOE_REBALANCE)
            std::string mode = "dynamic";
            /// Histogram window size in decode tokens (from LLAMINAR_MOE_REBALANCE_WINDOW)
            int window_size = 256;
            /// Max window size for adaptive growth (0 = no growth) (from LLAMINAR_MOE_REBALANCE_MAX_WINDOW)
            int max_window_size = 4096;
            /// Window growth factor after each rebalance (from LLAMINAR_MOE_REBALANCE_WINDOW_GROWTH)
            float window_growth_factor = 1.5f;
            /// Shared Dynamic policy imbalance trigger, in permille max_load/min_load.
            /// 1300 means the overloaded participant must be at least 1.3x the underloaded
            /// participant. (env: LLAMINAR_MOE_DYNAMIC_IMBALANCE_THRESHOLD_PERMILLE)
            int dynamic_imbalance_threshold_per_mille =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille);
            /// Shared Dynamic policy minimum ratio improvement for an ownership swap.
            /// 50 means the projected ratio must improve by at least 5%.
            /// (env: LLAMINAR_MOE_DYNAMIC_MIN_IMPROVEMENT_PERMILLE)
            int dynamic_min_improvement_per_mille =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille);
            /// Shared Dynamic policy paired ownership swaps per layer.
            /// One accepted swap emits two expert movements.
            /// (env: LLAMINAR_MOE_DYNAMIC_MAX_SWAPS_PER_LAYER)
            int dynamic_max_swaps_per_layer =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer);
            /// Shared Dynamic policy command entries per wave/cycle.
            /// (env: LLAMINAR_MOE_DYNAMIC_MAX_PLAN_ENTRIES_PER_WAVE)
            int dynamic_max_plan_entries_per_wave =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave);
            /// Minimum routed activations in a window before Dynamic considers movement.
            /// (env: LLAMINAR_MOE_DYNAMIC_MIN_WINDOW_ACTIVATIONS)
            uint64_t dynamic_min_window_activations =
                moe_rebalance_policy::kDefaultDynamicMinWindowActivations;
            /// Max experts to replicate per socket (0 = auto: 2×top_k) (from LLAMINAR_MOE_REBALANCE_REPLICAS)
            int max_replicas = 0;
            /// Routed experts per layer to cache on GPU in mixed CPU/GPU MoE domains.
            /// 0 disables cross-domain GPU-cache placement. (from LLAMINAR_MOE_GPU_EXPERT_CACHE)
            int gpu_cache_experts_per_layer = 0;
            /// Experts per rolling GPU-direct transfer wave.
            /// (env: LLAMINAR_MOE_GPU_DIRECT_TRANSFER_WAVE_EXPERTS)
            ///
            /// Keep the default tight: larger captured payload waves reduce
            /// overflows but regressed Qwen3.6 CUDA2 512-token decode in the
            /// device-controller path.
            int gpu_direct_transfer_wave_experts = 2;
            /// Number of transfer staging waves to reserve. 2 enables double buffering.
            /// (env: LLAMINAR_MOE_GPU_DIRECT_TRANSFER_BUFFERS)
            int gpu_direct_transfer_buffers = 2;
            /// Run graph-stable GPU rebalance planning/copy as a captured
            /// maintenance graph instead of embedding the producer in decode.
            /// Enabled by default with the device-side controller so histogram
            /// traffic stays off per-token decode collectives. Set the env var
            /// to 0 only for host-path diagnostics. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_GRAPH)
            bool device_rebalance_maintenance_graph = true;
            /// Obsolete legacy collective-allgather transfer fallback. The
            /// graph-side rebalance selector now rejects this path because it
            /// moves fixed payload arenas with empty expert slots. (env:
            /// LLAMINAR_MOE_ALLOW_LEGACY_COLLECTIVE_REBALANCE_TRANSFER)
            bool allow_legacy_collective_rebalance_transfer = false;
            /// Obsolete fixed-size expert payload arena sideband. The graph-side
            /// rebalance selector now rejects this path because it moves empty
            /// expert slots; a future payload lane must transfer only compact
            /// non-empty arrivals. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_PAYLOAD_SIDEBAND)
            bool device_rebalance_payload_sideband = false;
            /// Layers planned by each captured device-side rebalance replay.
            /// 0 means the whole configured layer window. The default is a
            /// small bounded wave so the controller can see useful early
            /// layers in long one-shot generations without turning each
            /// maintenance replay into a full-model policy pass. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_LAYER_WAVE)
            int device_rebalance_layer_wave_count = 4;
            /// Captured compact payload slots per maintenance replay. This is
            /// separate from the physical staging pool so the pool can remain
            /// double-buffered while the graph-captured NCCL/RCCL payload lane
            /// moves a tighter bucket. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_COMPACT_PAYLOAD_SLOTS)
            int device_rebalance_compact_payload_slots = 1;
            /// Keep a ready-wave apply poll in the steady decode graph while
            /// async maintenance graph mode is active. Disabled by default so
            /// no-op maintenance does not add a per-token decode-stage launch;
            /// enable only when measuring immediate post-transfer visibility.
            /// (env: LLAMINAR_MOE_DEVICE_REBALANCE_DECODE_APPLY_POLL)
            bool device_rebalance_decode_apply_poll = false;
            /// Extra decode forwards to wait before launching the async
            /// maintenance graph. The device-side readiness gate still uses
            /// the configured rebalance window. Defaulting to one token avoids
            /// replaying a maintenance graph on a nearly-full rolling histogram
            /// window; CUDA2 Qwen3.6 probes saw 2047/2048 routed slots at zero
            /// slack and action-producing windows at one-token slack.
            /// (env: LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_SLACK_TOKENS)
            int device_rebalance_maintenance_slack_tokens = 1;
            /// Minimum decode-token period for async maintenance graph replay
            /// after the optional first replay. The rebalance policy window
            /// still controls readiness; this only prevents over-frequent
            /// host-scheduled graph replays while the device-side graph
            /// scheduler is not yet the steady-state owner. Set to 0 to run
            /// exactly at window+slack cadence. CUDA2/ROCm2 Qwen3.6 clean
            /// 512-token probes recovered the healthiest shared cadence with
            /// a delayed first replay at 321 tokens and a 512-token floor.
            /// (env: LLAMINAR_MOE_DEVICE_REBALANCE_MIN_MAINTENANCE_PERIOD_TOKENS)
            int device_rebalance_min_maintenance_period_tokens = 512;
            /// Optional first async maintenance graph replay period. When set
            /// above zero, the first replay happens at this decode-token count,
            /// then later replays use the normal minimum maintenance period.
            /// The default waits until the first observed 512-token Qwen3.6
            /// decode window contains enough stable signal for both CUDA and
            /// ROCm hot-cache placement. Set to 0 to use the regular cadence
            /// from token zero. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_INITIAL_MAINTENANCE_PERIOD_TOKENS)
            int device_rebalance_initial_maintenance_period_tokens = 321;
            /// Number of scheduled maintenance periods to skip after a
            /// completed maintenance replay selects no replicas/arrivals. This
            /// is an interim host-scheduler guard until device-selected
            /// zero/payload bucket graph bodies remove empty payload-lane
            /// replays entirely. Set to 0 to disable. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_NO_WORK_BACKOFF_PERIODS)
            int device_rebalance_no_work_backoff_periods = 1;
            /// Compute projected pre/post participant load-spread diagnostics
            /// inside the device-side controller. Disabled by default because
            /// it adds per-expert policy work on the rebalance path. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_LOAD_STATS)
            bool device_rebalance_collect_load_stats = false;
            /// Additional absolute spread improvement required before
            /// scheduling a GPU rebalance arrival. The default is zero so
            /// Dynamic uses the shared admission floor
            /// `max(2, window/16)`. Set this only as an extra GPU cost gate.
            /// (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT)
            int device_rebalance_min_load_spread_improvement = 0;
            /// Additional relative spread-improvement floor:
            /// required >= current_total / divisor. Set to 0 to disable.
            /// (env: LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR)
            int device_rebalance_min_load_spread_improvement_divisor =
                static_cast<int>(moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor);
            /// Optional wave-level transfer value gate. When nonzero, a
            /// transfer-backed maintenance wave must have at least this much
            /// accepted load-spread improvement per requested compact payload
            /// slot before publishing arrivals. CUDA2/ROCm2 Qwen3.6 probes
            /// showed 256 keeps high-value ROCm 2048 transfers while pruning
            /// CUDA 1024 hot-cache transfer churn. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT)
            int device_rebalance_min_wave_spread_improvement_per_payload_slot = 256;
            /// Optional LLEP useful-work gate. When nonzero, the shared
            /// least-loaded assignment planner requires at least this many
            /// foreign routed rows per serialized critical-path payload slot.
            /// Reciprocal and independent lanes overlap; multiple payloads on
            /// one participant lane remain additive. This avoids paying an
            /// expert payload move for tiny dispatch wins without double
            /// charging concurrent edges. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT)
            int device_rebalance_min_foreign_rows_per_critical_path_payload_slot = 0;
            /// Realized router-benefit gate. When nonzero and the
            /// current wave already has active local hot-cache replicas, the
            /// previous router window must have produced at least this much
            /// spread improvement per requested compact payload slot before
            /// scheduling another transfer-backed wave. This keeps bootstrap
            /// arrivals allowed while rejecting steady-state transfer churn
            /// that the router is not using. Qwen3.6 CUDA2/ROCm2 traces showed
            /// low-value hot-cache transfer waves regressing 1024/2048 decode,
            /// while resident-only hot assignments remained the cheap path to
            /// preserve. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT)
            int device_rebalance_min_router_spread_improvement_per_payload_slot = 128;
            /// Maximum projected post-policy participant-load spread for a
            /// transfer-backed maintenance wave, measured in permille of the
            /// projected routed load. This rejects moves that improve spread
            /// numerically but still leave the domain badly imbalanced after
            /// paying transfer cost. Set to 0 to disable. (env:
            /// LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE)
            int device_rebalance_max_post_wave_load_spread_per_mille = 100;
            /// Release raw expert weight data after eager packed-weight preparation.
            /// Enabled by default; set LLAMINAR_MOE_RELEASE_RAW_WEIGHTS=0 to opt out.
            bool release_raw_weights = true;
        } moe_rebalance;

        /// MoE expert overlay transfer/debug bridge configuration.
        struct
        {
            /// Force dense full-sequence routed-tier transfers for compatibility/debugging.
            /// Sparse token-row transfer remains the production default.
            /// (env: LLAMINAR_MOE_EP_DENSE_TRANSFER)
            bool dense_transfer = false;
            /// Emit human-readable overlay profiling and routing diagnostics.
            /// (env: LLAMINAR_MOE_EP_TRACE)
            bool trace = false;
            /// Dump resolved per-layer expert tier placement summaries.
            /// (env: LLAMINAR_MOE_EP_DUMP_PLACEMENT)
            bool dump_placement = false;
            /// Trace selected rows, routed entries, and transfer byte estimates by domain.
            /// (env: LLAMINAR_MOE_EP_TRANSFER_TRACE)
            bool transfer_trace = false;
            /// Write machine-readable overlay profiling rows at timeline flush.
            /// (env: LLAMINAR_MOE_EP_PROFILE_CSV)
            bool profile_csv_enabled = false;
            /// CSV output path. Truthy env values use this default; non-bool env values are paths.
            std::string profile_csv_path = "/tmp/llaminar_moe_ep_profile.csv";
        } moe_expert_overlay;

        bool tp_timing = false;                    ///< Enable TP forward timing breakdown (env: LLAMINAR_TP_TIMING)
        bool skip_allreduce = false;               ///< DIAGNOSTIC: Skip allreduce for profiling (env: LLAMINAR_SKIP_ALLREDUCE)
        bool tp_collective_contract_trace = false; ///< Trace LocalTP collective context identity and sequence contract (env: LLAMINAR_TP_COLLECTIVE_CONTRACT_TRACE)
        bool gpu_stage_timing = false;             ///< GPU event-based per-stage timing (env: LLAMINAR_GPU_STAGE_TIMING)
        bool gpu_stage_timing_detail = false;      ///< Print per-stage detail (env: LLAMINAR_GPU_STAGE_TIMING_DETAIL)
        bool coherence_audit = false;              ///< Per-tensor coherence audit log (env: LLAMINAR_COHERENCE_AUDIT)

        /// Block-diagonal activation rotation for Q8_1 kurtosis reduction.
        /// Reduces outlier sensitivity in int8 quantization by spreading energy across blocks.
        /// (env: LLAMINAR_ACTIVATION_ROTATION, default: "1" = enabled)
        /// Set to "0" to disable. Adds one-time cost at model load (~2s for 4B model).
        bool activation_rotation = true;

        /// Block dimension for activation rotation (env: LLAMINAR_ROTATION_BLOCK_DIM, default: 128)
        /// Must divide hidden_dim and ffn_dim evenly. Smaller = less beneficial, larger = more expensive.
        int rotation_block_dim = 128;

        /// Block-diagonal orthogonal rotation for Q16_1 KV cache quantization.
        /// Spreads outlier energy (from low-frequency RoPE dimensions) across all dims,
        /// reducing clipping at the fixed Q16_1 scale.
        /// (env: LLAMINAR_KV_ROTATION, default: "1" = enabled)
        /// Set to "0" to disable for benchmarking the rotation overhead.
        bool kv_rotation = true;

        /// Global native GPU TP sum precision for dense and MoE models.
        /// (env: LLAMINAR_ALLREDUCE_PRECISION, default: "fp16")
        /// Explicit environment selection takes precedence over CLI selection.
        /// Graph-declared lossless operations retain their FP32 arithmetic contract.
        std::string allreduce_precision = kDefaultAllreducePrecision;

        /// Minimum element count required before an FP32 tensor requested as FP16
        /// actually takes the cast-to-FP16 collective path.
        /// (env: LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS, default: 0)
        /// The default uses FP16 for every row; a nonzero diagnostic threshold
        /// is evaluated against one logical row to preserve grouped equivalence.
        size_t allreduce_fp16_min_elements = kDefaultAllreduceFP16MinimumElements;

        /// Timeout in ms for tensor-parallel collective/rendezvous waits,
        /// blocking MPI collectives, and their enclosing participant-worker
        /// joins. The canonical default is 30 seconds; non-positive overrides
        /// are normalized back to that safety bound by CollectiveTimeoutPolicy.
        /// (env: LLAMINAR_TP_COLLECT_TIMEOUT_MS).
        int tp_collect_timeout_ms = 30000;

        /// Enable model weight lifecycle trace events (env: LLAMINAR_WEIGHT_LIFECYCLE_TRACE=1)
        bool weight_lifecycle_trace = false;

        /// Emit coarse GPU VRAM checkpoints around major allocation phases.
        /// (env: LLAMINAR_VRAM_TRACE=1)
        bool vram_trace = false;

        /// Emit per-buffer VRAM bill-of-materials rows for allocation diagnosis.
        /// (env: LLAMINAR_VRAM_BOM=1)
        bool vram_bom = false;

        static const char *envValue(const char *name);

        static std::string normalizedEnvValue(const char *value);

        static bool isTruthyEnvValue(const char *value);

        static bool isFalseyEnvValue(const char *value);

        static bool isTruthyEnv(const char *name);

        static bool isFalseyEnv(const char *name);

        void reloadMoEExpertOverlayEnv();

        DebugEnv();

        void reload();
    };

    /**
     * @brief Access global debug environment (mutable for testing/reloading)
     */
    DebugEnv &mutableDebugEnv();

    /**
     * @brief Access global debug environment (read-only)
     */
    const DebugEnv &debugEnv();


    /**
     * @brief Resolve an immutable diagnostic override against this participant's measured policy.
     * @param qualified_domain Whether the admitted placement owns the tuned MI50 TP4 program.
     * @return Whether to lower and reserve the retained single-row HC/FFN.
     */
    bool qfnRetainedM1HCFFNEnabled(bool qualified_domain);

    /** @return Whether mapped CUDA M1 topologies select the retained HC/FFN program (default: enabled). */
    bool qfnCUDAMappedRetainedM1HCFFNCandidate();

    /** @return Whether mapped ROCm M1 topologies select the two-kernel retained HC/FFN program (default: enabled). */
    bool qfnROCmMappedRetainedM1HCFFNCandidate();
} // namespace llaminar2
