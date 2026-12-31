/**
 * @file OrchestrationConfig.h
 * @brief Configuration structures for heterogeneous orchestration
 *
 * Defines configuration for:
 * - Device assignment modes (auto, local, explicit)
 * - Tensor parallelism scope and configuration
 * - Pipeline parallelism configuration
 * - Named domains for complex multi-GPU scenarios
 * - Collective backend selection
 * - Saved discovery-to-execution rank selection, applied before runner creation
 *
 * Usage patterns:
 *
 * Simple TP across 2 GPUs:
 *   --tp 2 --device cuda:0 --device cuda:1
 *
 * Explicit domain with NCCL:
 *   --define-domain "gpu_tp=cuda:0,cuda:1;backend=nccl"
 *
 * Hybrid PP+TP:
 *   --pp 2 --define-domain "stage0=cuda:0,cuda:1" --define-domain "stage1=rocm:0,rocm:1"
 *   --pp-stage "0=stage0:0-13" --pp-stage "1=stage1:14-27"
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "backends/GlobalDeviceAddress.h"
#include "CollectiveBackendType.h"
#include "ExecutionDomainDefinition.h"
#include "OrchestrationPlanningPolicy.h"
#include "loaders/SharedPredictorGGUFSource.h"
#include "execution/config/RuntimeConfig.h" // For FusedAttentionBackend
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/moe/MoERoutedExpertStartupSeedingConfig.h"
#include "execution/mtp/MTPDraftDietConfig.h"
#include "execution/parallelism_tree/ParallelismTree.h"
#include <string>
#include <vector>
#include <optional>
#include <cstdint>
#include <utility>
#include <memory>

namespace llaminar2
{
    /** @brief Typed §9.4 intent; definition owned by execution/config/ServingCapacity.h. */
    class ServingCapacityRequest;
}

namespace llaminar2
{

    /** @brief Authoring intent, resolved against the GGUF before physical admission. */
    enum class MTPActivationPolicy
    {
        Automatic, ///< Enable complete learned heads; models without heads use ordinary decode.
        Enabled,   ///< Require learned heads and fail if they are missing or incomplete.
        Disabled,  ///< Ordinary decode, retaining capacity only when explicitly requested.
    };

    // =========================================================================
    // Enums
    // =========================================================================

    /**
     * @brief Scope of tensor parallelism
     */
    enum class TPScope
    {
        AUTO,       ///< Automatically determine based on topology
        RANK_LOCAL, ///< TP within one MPI rank (intra-rank: NVLink, HOST, NCCL)
        NODE_LOCAL, ///< TP across MPI ranks on same physical node (UPI, shmem, cross-process NCCL)
        GLOBAL,     ///< TP across all nodes (MPI over InfiniBand/Ethernet)
        HYBRID      ///< Hierarchical: local TP + global PP
    };

    /**
     * @brief How devices are assigned to MPI ranks
     */
    enum class DeviceAssignmentMode
    {
        AUTO,        ///< Automatic based on topology detection
        LOCAL_GPU,   ///< Each rank gets its local GPU (rank N -> GPU N)
        ROUND_ROBIN, ///< Round-robin across available devices
        EXPLICIT     ///< Explicit mapping via --device-map
    };

    /**
     * @brief How layers are split across PP stages
     */
    enum class PPSplitMode
    {
        EQUAL,    ///< Equal number of layers per stage
        WEIGHTED, ///< Proportional to device compute capacity
        MANUAL    ///< Manual layer assignment via --pp-stage
    };

    /**
     * @brief MPI bootstrap tuning profile
     */
    enum class MPIProfile
    {
        AUTO,  ///< Conservative defaults, auto-upgrade to tuned for explicit CPU intent
        TUNED, ///< Force tuned CPU-centric bootstrap defaults
    };

    /**
     * @brief Cross-node automatic model weight and PLE scattering policy
     */
    enum class ModelWeightScatterMode : std::uint8_t
    {
        Auto, ///< Automatically scatter missing GGUF/PLE files from rank 0 over MPI
        Off,  ///< Require all model files to be pre-staged on every host
    };

    // CollectiveBackendType is defined in CollectiveBackendType.h

    // =========================================================================
    // Conversion functions
    // =========================================================================

    const char *tpScopeToString(TPScope scope);
    const char *deviceAssignmentModeToString(DeviceAssignmentMode mode);
    const char *ppSplitModeToString(PPSplitMode mode);
    const char *mpiProfileToString(MPIProfile profile);
    // collectiveBackendTypeToString and parseCollectiveBackendType declared in CollectiveBackendType.h

    std::optional<TPScope> parseTpScope(const std::string &str);
    std::optional<DeviceAssignmentMode> parseDeviceAssignmentMode(const std::string &str);
    std::optional<PPSplitMode> parsePpSplitMode(const std::string &str);
    std::optional<MPIProfile> parseMPIProfile(const std::string &str);

    // =========================================================================
    // DomainDefinition
    // =========================================================================

    /**
     * @brief Named domain definition for complex TP configurations
     *
     * Migration note: this is a compatibility wrapper for the canonical
     * ExecutionDomainDefinition contract. New orchestration code should convert
     * through toExecutionDomainDefinition() and keep PP layer ownership in
     * PPStageDefinition rather than extending this legacy wrapper.
     *
     * Format: "name=device1,device2,...[;weights=w1,w2,...][;backend=type][;scope=rank_local|node_local|global][;owner=N][;ranks=0,1,...]"
     *
     * Examples:
     *   "gpu_tp=cuda:0,cuda:1" -> Equal split across 2 CUDA GPUs
     *   "mixed=cuda:0,rocm:0;weights=0.73,0.27" -> Proportional split
     *   "fast=cuda:0,cuda:1;backend=nccl" -> Force NCCL backend
     *   "rocm_socket0=0:rocm:0,0:rocm:1;scope=rank_local;backend=rccl;owner=0" -> rank-local TP, rank 0
     *   "cpu_sockets=0:cpu:0,1:cpu:0;scope=node_local;backend=upi;ranks=0,1" -> NodeTP
     */
    struct DomainDefinition
    {
        std::string name;                         ///< Domain name (e.g., "gpu_tp", "stage0")
        std::vector<GlobalDeviceAddress> devices; ///< Devices in this domain
        std::vector<float> weights;               ///< Optional: proportional weights (must sum to 1.0)
        CollectiveBackendType backend = CollectiveBackendType::AUTO;
        RoutedExpertComputePolicy routed_compute_policy =
            RoutedExpertComputePolicy::Unspecified;
        RoutedExpertPhasePolicy routed_phase_policy =
            RoutedExpertPhasePolicy::Unspecified;
        RoutedExpertAssignmentPolicy routed_decode_assignment_policy =
            RoutedExpertAssignmentPolicy::Unspecified;
        RoutedExpertAssignmentPolicy routed_prefill_assignment_policy =
            RoutedExpertAssignmentPolicy::Unspecified;

        // Phase 5: domain scope and rank ownership
        TPScope scope = TPScope::AUTO;   ///< Domain scope (rank_local=single-rank, node_local/global=multi-rank)
        std::optional<int> owner_rank;   ///< Explicit owner MPI rank for local domains (;owner=N)
        std::vector<int> explicit_ranks; ///< Explicit participating ranks for node_local/global (;ranks=0,1,...)

        ExecutionDomainDefinition toExecutionDomainDefinition() const;
        static DomainDefinition fromExecutionDomainDefinition(const ExecutionDomainDefinition &domain);

        /**
         * @brief Parse domain definition from string
         * @param spec Format: "name=device1,device2[;weights=w1,w2][;backend=type]"
         * @return Parsed DomainDefinition
         * @throws std::invalid_argument if parsing fails
         */
        static DomainDefinition parse(const std::string &spec);

        /**
         * @brief Try to parse domain definition from string
         * @param spec Format: "name=device1,device2[;weights=w1,w2][;backend=type]"
         * @return Parsed DomainDefinition or nullopt if invalid
         */
        static std::optional<DomainDefinition> tryParse(const std::string &spec);

        /**
         * @brief Check if weights are specified
         */
        bool hasWeights() const { return !weights.empty(); }

        /**
         * @brief Validate the domain definition
         * @return Empty vector if valid, otherwise list of errors
         */
        std::vector<std::string> validate() const;

        /**
         * @brief String representation for logging
         */
        std::string toString() const;
    };

    // =========================================================================
    // PPStageDefinition
    // =========================================================================

    /**
     * @brief Pipeline parallel stage definition
     *
     * Maps a PP stage to a domain and layer range.
     *
     * Format: "stage_id=domain_name:first_layer-last_layer"
     *
     * Examples:
     *   "0=gpu_tp:0-13" -> Stage 0 uses domain "gpu_tp" for layers 0-13
     *   "1=cpu_tp:14-27" -> Stage 1 uses domain "cpu_tp" for layers 14-27
     */
    struct PPStageDefinition
    {
        int stage_id;            ///< PP stage index (0, 1, 2, ...)
        std::string domain_name; ///< Name of domain handling this stage
        int first_layer;         ///< First layer index (inclusive)
        int last_layer;          ///< Last layer index (inclusive)

        /**
         * @brief Parse PP stage definition from string
         * @param spec Format: "stage_id=domain_name:first_layer-last_layer"
         * @return Parsed PPStageDefinition
         * @throws std::invalid_argument if parsing fails
         */
        static PPStageDefinition parse(const std::string &spec);

        /**
         * @brief Try to parse PP stage definition from string
         * @param spec Format: "stage_id=domain_name:first_layer-last_layer"
         * @return Parsed PPStageDefinition or nullopt if invalid
         */
        static std::optional<PPStageDefinition> tryParse(const std::string &spec);

        /**
         * @brief Get number of layers in this stage
         */
        int layerCount() const { return last_layer - first_layer + 1; }

        /**
         * @brief Validate the stage definition
         * @return Empty vector if valid, otherwise list of errors
         */
        std::vector<std::string> validate() const;

        /**
         * @brief String representation for logging
         */
        std::string toString() const;
    };

    // =========================================================================
    // OrchestrationConfig
    // =========================================================================

    /**
     * @brief Complete orchestration configuration
     *
     * Contains all configuration for device assignment, tensor parallelism,
     * pipeline parallelism, and collective backends.
     */
    struct OrchestrationConfig
    {
        /** Admission intent; applying explicit placement never reruns automatic selection. */
        OrchestrationPlanningMode planning_mode = OrchestrationPlanningMode::InferFromPlacement;
        /** Hard compute/strategy filters and soft ranking hints, not runtime device state. */
        AutomaticOrchestrationOptions automatic_planning;
        /** Exact saved execution membership; omission retains all discovery ranks. */
        std::optional<ExecutionRankSelection> execution_rank_selection;

        // =========================================================================
        // Introspection Flags
        // =========================================================================

        bool dry_run = false;           ///< Show configuration without executing
        bool explain_placement = false; ///< Explain device placement decisions
        bool show_topology = false;     ///< Show detected topology and exit
        bool show_numa = false;         ///< Show NUMA configuration and exit
        bool validate_only = false;     ///< Validate configuration without running

        // =========================================================================
        // Device Assignment
        // =========================================================================

        DeviceAssignmentMode device_mode = DeviceAssignmentMode::AUTO;

        /// Device for this specific rank (--device cuda:0)
        std::optional<GlobalDeviceAddress> device_for_this_rank;

        /// True when --device explicitly includes NUMA (e.g., 1:rocm:0, host:1:rocm:0)
        bool device_for_this_rank_numa_explicit = false;

        /// True when --device cpu shorthand is used (CPU TP across local NUMA nodes)
        bool cpu_global_tp_all_local = false;

        /// Explicit device map: rank -> device (--device-map "0=cuda:0,1=cuda:1")
        std::vector<std::pair<int, GlobalDeviceAddress>> device_map;

        /// For device_map entries: rank -> whether NUMA was explicitly specified
        std::vector<std::pair<int, bool>> device_map_numa_explicit;

        // =========================================================================
        // Named Domains (Complex Scenarios)
        // =========================================================================

        /// Domain definitions (--define-domain "name=devices...")
        std::vector<DomainDefinition> domain_definitions;

        /// PP stage definitions (--pp-stage "stage=domain:layers")
        std::vector<PPStageDefinition> pp_stage_definitions;

        // =========================================================================
        // Simple TP Options
        // =========================================================================

        int tp_degree = 1; ///< TP parallelism degree (--tp)
        TPScope tp_scope = TPScope::AUTO;

        /// Explicit TP devices (--tp-devices "cuda:0,cuda:1")
        std::vector<GlobalDeviceAddress> tp_devices;

        /// TP weights for proportional distribution (--tp-weights "0.73,0.27")
        std::vector<float> tp_weights;

        /// Local TP degree for hybrid parallelism (--tp-local)
        int tp_local_degree = 1;

        /// Global TP degree for hybrid parallelism (--tp-global)
        int tp_global_degree = 1;

        // =========================================================================
        // Simple PP Options
        // =========================================================================

        int pp_degree = 1; ///< PP parallelism degree (--pp)
        PPSplitMode pp_split = PPSplitMode::EQUAL;

        // =========================================================================
        // Layer Placement
        // =========================================================================

        int cpu_layers = 0;            ///< Number of layers on CPU (--cpu-layers)
        bool cpu_layers_first = false; ///< Put CPU layers first (--cpu-layers-first)

        // =========================================================================
        // Backend
        // =========================================================================

        CollectiveBackendType default_backend = CollectiveBackendType::AUTO;

        // =========================================================================
        // Config File
        // =========================================================================

        std::string config_file_path; ///< Path to YAML config file (--config)

        // =========================================================================
        // Recursive Topology Tree (Global PP Phase 8)
        // =========================================================================

        /// Inline topology specification (--topology "PP(...)")
        std::string topology_string;

        /// Path to topology YAML file (--topology-file)
        std::string topology_file_path;

        /// Parsed topology tree (populated by parser if --topology or --topology-file specified)
        std::optional<ParallelismTree> topology_tree;

        // =========================================================================
        // Model Configuration
        // =========================================================================

        std::string model_path; ///< Path to GGUF model file
        /** Explicit optional shared predictor artifact; main metadata and globals remain authoritative. */
        std::optional<SharedPredictorGGUFSource> shared_predictor;
        /** Explicit device placement for the --mmproj vision tower (auto keeps it on the continuation device). */
        enum class VisionTowerDevice : std::uint8_t { Auto, CPU, GPU };
        /** Optional vision projector GGUF (llama.cpp mmproj); enables image input for vision checkpoints. */
        std::string mmproj_path;
        /** Placement of the --mmproj vision tower; cpu keeps its weights/workspace in host RAM to save GPU VRAM. */
        VisionTowerDevice vision_tower_device = VisionTowerDevice::Auto;
        int max_seq_len = 4096; ///< Maximum sequence length
        /**
         * Explicit captured-prefill cap, distinct from KV context capacity.
         * Omission retains inherited startup policy; a value survives plan/apply
         * and is published through the canonical startup-policy adapter.
         */
        std::optional<int> prefill_max_bucket_size;
        bool use_mmap = true;   ///< Use memory-mapped file loading

        // =========================================================================
        // Inference Configuration
        // =========================================================================

        std::string prompt; ///< Input prompt.
        bool prompt_was_explicitly_provided = false; ///< Distinguishes an omitted prompt from `--prompt ""`.
        int n_predict = -1; ///< Tokens to generate (-1 = until EOS)
        int batch_size = 1; ///< Seats of the runner; set by bindParallelToRunner().
        int n_threads = -1; ///< Thread count (-1 = auto)
        int seed = -1;      ///< RNG seed (-1 = random)

        // =========================================================================
        // Serving capacity
        // =========================================================================

        /** @brief Requests that run at the same time (--parallel; serve and benchmark). */
        int parallel = 1;

        /**
         * @brief Serving capacity derived from --parallel.
         * @return N running requests, up to 32 waiting or still being
         *         delivered, and one response buffer per accepted request.
         */
        [[nodiscard]] ServingCapacityRequest servingCapacityRequest() const;

        /**
         * @brief Size the runner for --parallel before it is built.
         *
         * The runner gets one seat per concurrent request (batch_size), so PMA
         * admits KV for all of them. A benchmark starts its requests together, and a
         * runner without a page pool verifies their MTP drafts as one group.
         * @param planning True for plan, whose document serve and benchmark apply.
         * @throws std::invalid_argument When a mode that runs one request asks for more.
         */
        void bindParallelToRunner(bool planning);

        // =========================================================================
        // Sampling Configuration
        // =========================================================================

        float temperature = 0.8f;   ///< Sampling temperature
        int top_k = 40;             ///< Top-K sampling
        float top_p = 0.9f;         ///< Top-P (nucleus) sampling
        bool deterministic = false; ///< Force deterministic mode

        // =========================================================================
        // Chat Configuration
        // =========================================================================

        bool chat_mode = false;             ///< Interactive chat mode
        bool single_shot_chat = false;      ///< Single prompt with chat template
        std::string system_prompt;          ///< System message
        std::string chat_template_override; ///< Template override
        std::vector<std::string> image_paths; ///< Single-shot chat: image files placed before the prompt (needs --mmproj)

        // =========================================================================
        // Benchmark Configuration
        // =========================================================================

        bool benchmark_mode = false;            ///< Run benchmark.
        std::string benchmark_campaign_path; ///< Strict ordered request campaign over one admitted runtime.
        bool benchmark_campaign_was_provided = false; ///< Rejects an explicitly empty campaign path.
        std::string benchmark_json_output_path; ///< Optional machine-readable benchmark JSON output path.
        std::string benchmark_prompt_file_path; ///< Exact benchmark prompt bytes loaded from this text file.
        bool benchmark_prompt_file_was_provided = false; ///< Distinguishes omission from `--prompt-file ""`.

        // =========================================================================
        // Server Configuration
        // =========================================================================

        bool serve_mode = false;              ///< Run HTTP server (--serve)
        bool local_requests = false;          ///< The command runs requests in a serving session without HTTP (oneshot, chat, benchmark).
        /** @return Whether requests run in a serving session. */
        bool servesRequests() const noexcept { return serve_mode || local_requests; }
        int serve_port = 8080;                        ///< Server port (--port)
        std::string serve_host = "127.0.0.1";         ///< Server bind address (--host)
        std::vector<std::string> served_model_names;  ///< Optional model aliases advertised on GET /v1/models (--served-model-name)
        std::string api_key;                          ///< Optional Bearer token required on /v1/* routes (--api-key)

        // =========================================================================
        // Fused Attention Configuration
        // =========================================================================

        bool use_fused_attention = false; ///< Use fused attention+Wo kernel
        FusedAttentionBackend fused_attention_backend = FusedAttentionBackend::JIT;

        // =========================================================================
        // MPI Bootstrap Configuration
        // =========================================================================

        int mpi_procs = 0;                         ///< MPI process count (0 = auto)
        std::string hostfile;                      ///< MPI hostfile path
        bool mpi_dry_run = false;                  ///< Print MPI config and exit
        bool mpi_verbose = false;                  ///< Verbose MPI output
        bool mpi_no_bootstrap = false;             ///< Disable auto-bootstrap
        bool mpi_oversubscribe = false;            ///< Allow oversubscription
        MPIProfile mpi_profile = MPIProfile::AUTO; ///< MPI bootstrap profile (--mpi-profile auto|tuned)

        // =========================================================================
        // Verbosity and Debug
        // =========================================================================

        int verbose_level = 0;     ///< 0=INFO, 1=DEBUG, 2=TRACE
        bool list_devices = false; ///< List devices and exit
        bool show_help = false;    ///< Show help and exit

        // =========================================================================
        // Memory Constraints
        // =========================================================================

        std::optional<size_t> max_gpu_memory_mb; ///< Maximum GPU memory in MB
        std::optional<size_t> max_cpu_memory_mb; ///< Maximum CPU memory in MB

        /**
         * @brief Resolve an explicit CPU/GPU MiB constraint into bytes.
         * @param backend Physical compute/storage backend being priced.
         * @return Requested byte ceiling, or absence; this never observes or subtracts free memory.
         * @throws std::overflow_error when the configured limit cannot fit size_t.
         * @throws std::invalid_argument for an unsupported backend.
         */
        [[nodiscard]] std::optional<size_t> memoryLimitBytes(DeviceType backend) const;

        // =========================================================================
        // MoE Configuration
        // =========================================================================

        bool moe_shared_experts_gpu = true; ///< Place shared experts on GPU
        bool moe_sparse_experts_cpu = true; ///< Place sparse experts on CPU

        /// Request intent; inventory binding seals the concrete physical mode.
        RoutedExpertComputePolicy routed_expert_compute_policy = RoutedExpertComputePolicy::Automatic;

        /// Static whole-expert ownership ordering for apportioned domains.
        RoutedExpertOwnerOrder routed_expert_owner_order =
            RoutedExpertOwnerOrder::Ordinal;

        /// Bounded hot remote-expert cache for dynamic routed-row assignment.
        MoEHotExpertCacheConfig moe_hot_expert_cache;

        /// Ordinary prefill assignment economy and graph-window policy.
        RoutedExpertPrefillRuntimeConfig moe_routed_prefill;

        /// Durable expert-residency observation and maintenance policy.
        MoERebalanceRuntimeConfig moe_rebalance;

        /// Optional Track 72B multi-domain startup seeding and prior export policy.
        std::optional<MoERoutedExpertStartupSeedingConfig> moe_startup_seeding;

        /// Optional same-layer routed-expert placement plan.
        std::shared_ptr<MoERoutedExpertPlacementPlan> moe_routed_expert_plan;

        // =========================================================================
        // Precision
        // =========================================================================

        std::string activation_precision = "fp32"; ///< Only FP32 is implemented for production model activations.
        std::string kv_cache_precision = "auto";   ///< "auto" (q16_1 on CPU, fp16 on GPU), "fp32", "fp16", "q8_1", "q16_1"
        std::string tp_allreduce_precision_override; ///< Empty/auto/schema selects global FP16; fp32/fp16/bf16 are explicit.

        // =========================================================================
        // Prefix Cache and MTP
        // =========================================================================

        PrefixCacheRuntimeConfig prefix_cache; ///< Typed prefix-cache intents and bounded tiered prefix-state cache settings
        bool prefix_cache_ram_budget_explicit = false; ///< True when user explicitly set prefix cache RAM budget via CLI/config.
        ImmutableRowTablePolicy ngram_table_policy; ///< Requested native PLE storage preference and bounded mmap windows; resolved only by final PMA admission.
        MoERoutedExpertStoragePolicy moe_expert_storage_policy{
            .mode = MoERoutedExpertStorageMode::Automatic}; ///< CPU routed-expert storage policy (auto: planner evaluates resident vs SSD).
        /**
         * @brief GGUF-selected dynamic MTP with an explicit serial opt-out.
         *
         * Authoring preserves automatic versus explicit intent. Rank compilation
         * seals activation and terminal placement before physical admission;
         * low-level runtime and graph objects must never consume this sentinel.
         */
        MTPActivationPolicy mtp_activation_policy = MTPActivationPolicy::Automatic;
        MTPRuntimeConfig mtp{
            .sidecar_dense_policy = MTPSidecarDensePolicy::Automatic,
            .terminal_head_policy = MTPTerminalHeadPolicy::Automatic,
            .depth_policy = {.mode = MTPDepthPolicyMode::Dynamic}};
        /// Optional Track 77 Diet MTP Drafting policy (decoupled from RuntimeConfig.h).
        std::optional<MTPDraftDietConfig> mtp_draft_diet;

        // =========================================================================
        // Weight Sharding
        // =========================================================================

        bool shard_weights = false;           ///< Enable weight sharding
        bool disable_weight_sharding = false; ///< Disable weight sharding (--no-shard-weights)

        // =========================================================================
        // Cross-Node Model File Scattering
        // =========================================================================

        ModelWeightScatterMode scatter_weights = ModelWeightScatterMode::Auto; ///< Auto-scatter missing GGUF/PLE files from rank 0 over MPI
        std::string scatter_cache_dir;                                         ///< Optional local SSD cache directory for scattered files

        // =========================================================================
        // Heterogeneous Mode
        // =========================================================================

        bool heterogeneous_mode = false;   ///< Enable heterogeneous mode
        float cpu_compute_fraction = 0.2f; ///< CPU compute fraction (0.0 to 1.0)
        bool disable_gpu_tp = false;       ///< Disable GPU tensor parallelism
        bool disable_cpu_tp = false;       ///< Disable CPU tensor parallelism
        int min_layers_per_domain = 2;     ///< Minimum layers per domain

        // =========================================================================
        // Methods
        // =========================================================================

        /**
         * @brief Check if configuration uses named domains
         *
         * Named domains are used when:
         * - domain_definitions is non-empty, OR
         * - pp_stage_definitions is non-empty
         *
         * @return true if named domains are used
         */
        bool usesNamedDomains() const;

        /**
         * @brief Canonical view of all user-declared execution domains.
         *
         * Named domains and routed-expert domain declarations feed one
         * normalized hardware inventory. Placements such as PP stages and
         * routed tiers remain separate references over those domains.
         */
        std::vector<ExecutionDomainDefinition> executionDomainDefinitions() const;

        /**
         * @brief Validate the configuration
         * @return Empty vector if valid, otherwise list of error messages
         */
        std::vector<std::string> validate() const;

        /**
         * @brief String representation for logging
         */
        std::string toString() const;

        /**
         * @brief Create a default configuration
         */
        static OrchestrationConfig defaults();
    };

    /**
     * @brief Determine whether the MTP predictor (`blk.48`) executes exclusively on CUDA devices.
     *
     * Used by Track 77 `MTPDraftDietMode::Auto` to enable routed-only `blk.48 Q4_0` repacking
     * (`ShardHomA1`, `W = 0`, `-1.172 GiB/GPU`) automatically on CUDA-hosted predictors (`2x3090`,
     * `TieredOverlay` with CUDA `continuation_domain`) while keeping ROCm-hosted predictors on
     * native `Q8_0` in `Auto` until `ROCmGroupedVerifierHCFFN` installs a specialized `Q4_0` shard.
     */
    [[nodiscard]] bool mtpDraftDietPredictorExecutesOnCUDA(
        const OrchestrationConfig &config) noexcept;

    /**
     * @brief Validate the routed-expert placement portion of a configuration.
     *
     * This is intentionally separate from OrchestrationConfig::validate() so the
     * CLI parser can validate placement flags after YAML and CLI merging without
     * coupling that validation to unrelated orchestration modes.
     */
    std::vector<std::string> validateMoERoutedExpertPlacementConfig(
        const OrchestrationConfig &config);

    /**
     * @brief Reconcile routed-expert declarations with the domain inventory.
     *
     * Both --define-domain and --moe-routed-expert-domain contribute typed
     * declarations to one inventory. Continuation, base, shared, and routed-tier
     * placement references are then resolved back into the placement plan.
     *
     * @return Empty vector if normalization succeeded, otherwise conflict or
     *         conversion errors suitable for user-facing validation output.
     */
    std::vector<std::string> normalizeMoERoutedExpertPlacementDomains(
        OrchestrationConfig &config);

    /**
     * @brief Provenance of a hardware-resolved ExpertOverlay installation.
     *
     * A user-declared domain remains the public topology authority. An
     * implicit plan is different: it is the canonical replacement for simple
     * `--tp-devices`/`--tp` selectors after model metadata identifies routed
     * experts. Keeping both representations live would create two authorities
     * and trigger valid mutual-exclusion rules during the second validation.
     */
    enum class MoEExpertOverlayPlanInstallOrigin : std::uint8_t
    {
        UserDeclaredDomains,
        SynthesizedSimpleTP,
    };

    /**
     * @brief Atomically install a hardware-resolved ExpertOverlay plan.
     *
     * Startup first parses rank-agnostic hardware selectors, then resolves
     * them against the gathered cluster inventory. This lifecycle boundary
     * updates both the routed placement plan and the canonical named-domain
     * inventory together. It rejects any change to user intent other than
     * specializing wildcard host/NUMA selectors and filling rank ownership.
     * Rank-local domains install one `owner_rank` with no explicit rank list;
     * cross-rank domains install one rank binding per participant.
     *
     * @param config Configuration whose requested overlay is being resolved.
     * @param resolved_plan Immutable-copy result of inventory binding.
     * @param origin Whether domains came from user intent or replaced simple
     *        TP selectors during implicit single-tier normalization. The latter
     *        atomically retires those selectors after successful installation.
     * @return Empty on success; otherwise validation errors and no mutation.
     */
    std::vector<std::string> installResolvedMoEExpertOverlayPlan(
        OrchestrationConfig &config,
        std::shared_ptr<MoERoutedExpertPlacementPlan> resolved_plan,
        MoEExpertOverlayPlanInstallOrigin origin);

} // namespace llaminar2
