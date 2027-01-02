/**
 * @file ModelCapabilities.h
 * @brief Typed capability record each model architecture declares once.
 *
 * Generic admission, planning, loading, prefix-cache and serving code consults
 * this record instead of comparing architecture names. modelCapabilitiesOf()
 * is the only architecture -> capability mapping: a model gains or loses a
 * capability by editing its entry here, never by adding a name check
 * elsewhere. The record holds no graph or execution state, so a standalone
 * graph builder for a model consumes it unchanged.
 *
 * Fields default to the behaviour of the Qwen-family graphs; an architecture
 * declares only where it differs. Diagnostic strings are the model's own
 * admission messages, so generic validators report them without knowing the
 * model.
 *
 * Stability: field names and modelCapabilitiesOf() are a public contract for
 * backend lanes. Enabling a backend is a one-line change of its flag here once
 * that backend's implementation is qualified (for example
 * `compute.rocm` for DeepSeek-V4 on the native ROCm lane, or `dspark.cuda`).
 */
#pragma once

#include "AttentionStateOwner.h"
#include "backends/DeviceType.h"
#include "deepseek4/DeepSeekV4TopologySupport.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"

#include <cstdint>
#include <string_view>

namespace llaminar2
{
/** @brief GGUF `general.architecture` of DeepSeek-V4; identity, not capability. */
inline constexpr std::string_view kDeepSeekV4Architecture = "deepseek4";

/** @brief GGUF `general.architecture` of DeepSeek-V4.1; identity, not capability. */
inline constexpr std::string_view kDeepSeekV41Architecture = "deepseek41";

/** @brief GGUF `general.architecture` of NemoChonk; identity, not capability. */
inline constexpr std::string_view kNemoChonkArchitecture = "nemochonk";

/** @brief Compute backends a model capability admits. */
struct ModelBackendSupport
{
    bool cpu = true;
    bool cuda = true;
    bool rocm = true;

    /** @return Whether @p type may execute this capability (non-compute types never do). */
    [[nodiscard]] constexpr bool admits(DeviceType type) const noexcept
    {
        switch (type)
        {
        case DeviceType::CPU: return cpu;
        case DeviceType::CUDA: return cuda;
        case DeviceType::ROCm: return rocm;
        default: return false;
        }
    }
    [[nodiscard]] constexpr bool any() const noexcept { return cpu || cuda || rocm; }
    constexpr bool operator==(const ModelBackendSupport &) const = default;
};

/** @brief Where the chat prompt format comes from. */
enum class ModelChatTemplateSource : std::uint8_t
{
    GGUFOrIdentity,   ///< Embedded GGUF template or a recognized repository identity.
    DeepSeekV4Native, ///< DeepSeek-V4's native encoder; no Jinja template.
    DeepSeekV41Native, ///< DeepSeek-V4.1's native encoder; the GGUF template is not used.
    MistralV15Native, ///< Mistral InstructTokenizerV15 native encoder (NemoChonk).
};

/** @brief How a separately supplied predictor GGUF (`--mtp-model`) pairs with the target. */
enum class ModelPredictorPairing : std::uint8_t
{
    LearnedSidecar, ///< Learned MTP layers resolved through the target's sidecar manifest.
    TargetOwnedDrafter, ///< DeepSeek-V4 drafter directory (DSpark or NextN), embedded or external; validated as a pair.
    None,           ///< No separate predictor exists; `--mtp-model` is an error with drafter_message.
};

/** @brief Dense tensor-parallel contract of the main layers. */
enum class ModelDenseTensorParallel : std::uint8_t
{
    Generic,                ///< TensorParallelConfig partition; global native-sum precision policy.
    /// Original rank-local GPU domain and retained assignment; FP32 collectives
    /// only, over the participants' own backend collective (NCCL on CUDA,
    /// RCCL on ROCm). Backend admission is `compute`, not this value.
    OriginalDomainFP32,
};

/** @brief Model-specific planning geometry carried by ModelMemoryProfile. */
enum class ModelMemoryGeometry : std::uint8_t
{
    Standard,   ///< KV-cache geometry from the generic GGUF fields.
    DeepSeekV4, ///< DeepSeekV4MemoryGeometry: compact KV records and model-owned banks.
    DeepSeekV41, ///< DeepSeekV41MemoryGeometry: window rings per layer, compressed KV per source.
};

/** @brief Architecture-specific CUDA objects a model needs in this binary. */
enum class ModelCUDABuildRequirement : std::uint8_t
{
    None,                  ///< Every CUDA capability runs the general kernels.
    DeepSeekV4HopperSplit, ///< Capability 9.0 requires the sm_90a members (LLAMINAR_CUDA_DSV4_HOPPER_SPLIT).
};

/** @brief Sets of participants that one model graph can run on. */
enum class ModelParticipants : std::uint8_t
{
    Any,               ///< Every topology that the shared placement services resolve.
    CardsWithCPUExperts, ///< One CPU, or the CUDA cards of one rank, compute the dense layers. Beside cards, CPUs of their host may hold whole routed experts.
};

/** @brief Capabilities of one model architecture. */
struct ModelCapabilities
{
    /** @brief The graph wires request-local paged append and attention on CPU.
     * Standard KV geometry alone is insufficient: dedicated model graph
     * builders can use identical dimensions without consuming pooled pages.
     */
    bool packed_cpu_kv = false;
    /** @brief The graph builds serving bodies over the page pool of one GPU. */
    bool paged_gpu_kv = false;
    /** @brief The same for several GPUs that compute every layer together. */
    bool paged_gpu_group = false;
    /** @brief Its predictor has serving bodies over the same pages. */
    bool paged_gpu_predictor = false;
    /** @brief Owner of per-layer attention state (KV cache or model banks). */
    AttentionStateOwner attention_state = AttentionStateOwner::KVCache;
    /** @brief Source of the chat prompt format. */
    ModelChatTemplateSource chat_template = ModelChatTemplateSource::GGUFOrIdentity;
    /** @brief Planning geometry populated from the original model metadata. */
    ModelMemoryGeometry memory_geometry = ModelMemoryGeometry::Standard;
    /** @brief Backends that may execute any compute role of this model, expert tiers included. */
    ModelBackendSupport compute{};
    /** @brief Admission diagnostic for a compute role on an unsupported backend. */
    std::string_view unsupported_backend_message = "Model architecture does not support this compute backend";
    /**
     * @brief A ROCm participant must be the only one: one GPU runs the whole
     * model. Splits, expert tiers and hosted experts are rejected at admission.
     */
    bool rocm_whole_model_only = false;
    /** @brief Admission diagnostic for a ROCm participant beside any other one. */
    std::string_view rocm_whole_model_message{};
    /** @brief Participants among which the graph can divide the model. */
    ModelParticipants participants = ModelParticipants::Any;
    /** @brief Admission diagnostic for any other set of participants. */
    std::string_view participants_message{};
    /** @brief Whether one server or session may hold several requests. */
    bool several_requests = true;
    /** @brief Admission diagnostic for a second concurrent request. */
    std::string_view single_request_message{};
    /**
     * @brief Conversations whose whole state the model keeps in the memory of its participants (`--prefix-cache-slots`), by default.
     * @details Such a model has no other prefix cache: its state can be continued at the end of a saved prompt only, so no block of a prompt is
     * shared. 0 for the models whose prefix cache archives blocks in the storage tiers.
     */
    int prefix_slots = 0;
    /** @brief Admission diagnostic for another storage of the prefix cache of such a model. */
    std::string_view prefix_slots_message{};
    /**
     * @brief A single prompt row behind a restored prefix runs as a prompt, not as a decode step.
     * @details For a model whose decode step may give a row other bytes than its prompt chunks.
     */
    bool single_suffix_row_is_prompt = false;
    /**
     * @brief Every prompt runs through the chunk schedule, in chunks of the largest prefill bucket.
     * @details A CPU participant's activation arena then holds one chunk instead of the whole context, also when GPU graph capture or its
     * buckets are switched off. A GPU participant has no other prefill, also for a prompt of one bucket. The model must give every row the
     * same bytes for every chunk split.
     */
    bool prefill_in_chunks = false;
    /**
     * @brief Automatic n-gram storage means RAM, and only RAM.
     * @details The table is so large, and read so often, that serving it from a file is a separate decision. A plan without
     * room for it fails; the memory-mapped table is used only when it is asked for.
     */
    bool automatic_row_table_in_ram = false;
    /** @brief The graph reads the n-gram table from RAM or a mapped file only: no cached tier, no VRAM copy. */
    bool row_table_whole_on_host = false;
    /** @brief Admission diagnostic for another n-gram storage mode. */
    std::string_view row_table_storage_message{};
    /** @brief Whether routed experts may stay on an SSD behind a RAM cache (`--moe-expert-storage ssd`). */
    bool routed_expert_ssd_storage = true;
    /** @brief Admission diagnostic for SSD-backed routed experts. */
    std::string_view routed_expert_storage_message{};
    /**
     * @brief Whether a routed expert may be cut into shards, and whether experts may move between participants while the model serves.
     * @details Observing the routes moves nothing, so a model without movement still admits `--moe-residency-maintenance observe` beside `off`.
     */
    bool sharded_routed_experts = true, moving_routed_experts = true;
    /** @brief Admission diagnostics for the two, and for observing routes without a tier that places the experts. */
    std::string_view sharded_routed_experts_message{}, moving_routed_experts_message{}, observed_routes_message{};
    /** @brief Whether the rows of an expert may go to the least loaded of several participants that hold it, or only to its owner. */
    bool reassigned_routed_rows = true;
    std::string_view reassigned_routed_rows_message{};
    /** @brief One resident grid per layer on the logical root card exchanges the rows of every CPU expert, for all cards; no other stage carries them. */
    bool root_grid_serves_cpu_experts = false;
    /** @brief CUDA objects this binary must contain for a given device capability. */
    ModelCUDABuildRequirement cuda_build_requirement = ModelCUDABuildRequirement::None;
    /** @brief Admission diagnostic for a CUDA device this binary cannot serve. */
    std::string_view cuda_build_message{};
    /** @brief Whether the main layers may be split into pipeline stages (and planned as such). */
    bool pipeline_parallel = true;
    /** @brief Whether pipeline parallelism is implemented only for all-CPU stages (never GPU). */
    bool cpu_only_pipeline_parallel = false;
    /** @brief Admission diagnostic for a rejected pipeline split. */
    std::string_view pipeline_parallel_message{};
    /** @brief Dense tensor-parallel contract of the main layers. */
    ModelDenseTensorParallel dense_tensor_parallel = ModelDenseTensorParallel::Generic;
    /** @brief Whether an all-CPU dense domain of an OriginalDomainFP32 model may add its parts in FP16 or BF16; FP16 is then the default. */
    bool cpu_dense_collectives_any_precision = false;
    /** @brief Whether learned in-model MTP layers (`--mtp`) may be admitted. */
    bool learned_mtp = true;
    /** @brief Admission diagnostic for a rejected learned MTP request. */
    std::string_view learned_mtp_message{};
    /** @brief How a separate predictor GGUF pairs with the target. */
    ModelPredictorPairing predictor_pairing = ModelPredictorPairing::LearnedSidecar;
    /** @brief Continuation backends on which a DSpark block drafter is admitted. */
    ModelBackendSupport dspark{false, false, false};
    /** @brief Continuation backends on which a V4 learned NextN drafter is admitted. */
    ModelBackendSupport nextn{false, false, false};
    /** @brief Whether an admitted CUDA drafter may run on one whole card. */
    bool drafter_cuda_single_device = false;
    /**
     * @brief Cards of the one local dense tensor-parallel domain on which an admitted CUDA drafter may run; 0 for none.
     * @details This records which widths have been qualified on hardware. The graphs themselves derive their width from the topology.
     */
    int drafter_cuda_tensor_parallel_members = 0;
    /** @brief Whether that domain may also use CPU expert shards on the same host. */
    bool drafter_cuda_cpu_experts = false;
    /** @brief Admission diagnostic for a drafter on a backend that does not admit its method. */
    std::string_view drafter_message{};
    /** @brief Continuation backends on which a vision projector (`--mmproj`) and image rows are supported. */
    ModelBackendSupport prompt_images{false, false, false};
    /** @brief Admission diagnostic for `--mmproj` on a continuation backend without image support. */
    std::string_view prompt_images_message = "--mmproj is implemented for DeepSeek-V4 vision checkpoints only";
    /**
     * @brief Routed experts are non-gated (up/down only): the planning sample
     * prices the up projection in the gate slot. Only this declared identity
     * may alias gate and up; every gated architecture still rejects it.
     */
    bool nongated_routed_experts = false;

    /**
     * @return Whether this binary may run the model on a CUDA device of
     * capability @p major.@p minor. Admission and automatic planning share it.
     */
    [[nodiscard]] constexpr bool admitsCUDACapability(int major, int minor) const noexcept
    {
        return cuda_build_requirement != ModelCUDABuildRequirement::DeepSeekV4HopperSplit ||
            deepseek4::deepSeekV4DeviceAdmittedByBuild(deepseek4::kDeepSeekV4HopperSplitCompiled, major, minor);
    }

    /** @return Whether dense TP collectives must run in FP32. */
    [[nodiscard]] constexpr bool requiresFP32DenseCollectives() const noexcept
    {
        return dense_tensor_parallel == ModelDenseTensorParallel::OriginalDomainFP32;
    }
};

/**
 * @brief The one architecture -> capability mapping.
 * @param architecture GGUF `general.architecture`.
 */
constexpr ModelCapabilities modelCapabilitiesOf(std::string_view architecture) noexcept
{
    if (architecture == "qwen4exp")
        return {.packed_cpu_kv = true, .paged_gpu_kv = true, .paged_gpu_predictor = true};
    if (architecture == kDeepSeekV4Architecture)
    {
        ModelCapabilities caps;
        caps.attention_state = AttentionStateOwner::ModelBanks;
        caps.chat_template = ModelChatTemplateSource::DeepSeekV4Native;
        caps.memory_geometry = ModelMemoryGeometry::DeepSeekV4;
        caps.paged_gpu_kv = true; // Single-GPU exact paged serving over per-seat banks.
        caps.paged_gpu_group = true; // Its shards are the unit of the decode dataflow.
        caps.paged_gpu_predictor = true; // Its DSpark block drafter has serving bodies over seat rings.
        // The resident ROCm layer programs own complete, undivided layers.
        // Shards, expert tiers and hosted experts have no ROCm program.
        caps.compute = {.cpu = true, .cuda = true, .rocm = true};
        caps.unsupported_backend_message = "DeepSeek V4: this compute backend is unimplemented";
        caps.rocm_whole_model_only = true;
        caps.rocm_whole_model_message = "DeepSeek V4: ROCm runs the whole model on one GPU; splitting it or its experts "
                                        "between devices is unimplemented";
        // The published Hopper policy includes the sm_90a members; a binary
        // without them must not serve capability 9.0 with the original chain.
        caps.cuda_build_requirement = ModelCUDABuildRequirement::DeepSeekV4HopperSplit;
        caps.cuda_build_message = deepseek4::kDeepSeekV4HopperSplitMissing;
        caps.pipeline_parallel = true;
        caps.cpu_only_pipeline_parallel = true;
        caps.pipeline_parallel_message = deepseek4::kPipelineParallelUnimplemented;
        caps.dense_tensor_parallel = ModelDenseTensorParallel::OriginalDomainFP32;
        caps.cpu_dense_collectives_any_precision = true;
        caps.learned_mtp = false;
        caps.learned_mtp_message = "DeepSeek V4: --mtp needs a drafter, and this target embeds none; pack one with "
                                   "scripts/deepseek4/export_drafter_gguf.py or name it with --mtp-model";
        caps.predictor_pairing = ModelPredictorPairing::TargetOwnedDrafter;
        // The two methods are admitted separately. A backend enters one of these
        // records only with its own proposal graph, grouped target verification
        // and accepted-state publication qualified on that backend.
        caps.dspark = {.cpu = true, .cuda = true, .rocm = false};
        caps.nextn = {.cpu = true, .cuda = true, .rocm = false};
        // Qualified on one CUDA card (exact paged serving + batched DSpark) and on two CUDA cards (with or without CPU expert shards).
        caps.drafter_cuda_single_device = true;
        caps.drafter_cuda_tensor_parallel_members = 2;
        caps.drafter_cuda_cpu_experts = true;
        caps.drafter_message = "DeepSeek V4: this drafter method is not admitted on the continuation backend";
        // The vision tower has CPU and CUDA implementations only; image
        // support is flipped separately from `compute.rocm`.
        caps.packed_cpu_kv = true;
        caps.prompt_images = {.cpu = true, .cuda = true, .rocm = false};
        caps.prompt_images_message = "DeepSeek V4: image prompts (--mmproj) are implemented on CPU and CUDA "
                                     "continuations only";
        return caps;
    }
    if (architecture == kDeepSeekV41Architecture)
    {
        ModelCapabilities caps;
        caps.attention_state = AttentionStateOwner::ModelBanks;
        caps.compute = {.cpu = true, .cuda = true, .rocm = false};
        caps.unsupported_backend_message = "DeepSeek V4.1: the CPU and CUDA backends are implemented; ROCm is not";
        caps.participants = ModelParticipants::CardsWithCPUExperts;
        caps.participants_message = "DeepSeek V4.1: one CPU, one CUDA card, or the CUDA cards of the first --expert-tier compute the dense layers, and CPUs of "
                                    "the same host may hold whole routed experts beside them (a second --expert-tier); other splits are not implemented";
        caps.dense_tensor_parallel = ModelDenseTensorParallel::OriginalDomainFP32;
        caps.sharded_routed_experts = false;
        caps.sharded_routed_experts_message = "DeepSeek V4.1: every routed expert stays whole; remove tensor-sharded expert computation";
        caps.reassigned_routed_rows = false;
        caps.reassigned_routed_rows_message = "DeepSeek V4.1: the owner of an expert computes all of its rows; remove least-loaded-resident from the expert domain";
        caps.moving_routed_experts = false;
        caps.root_grid_serves_cpu_experts = true;
        caps.moving_routed_experts_message = "DeepSeek V4.1: routed experts stay where they were loaded; add --moe-residency-maintenance off, or observe to count their routes";
        caps.observed_routes_message = "DeepSeek V4.1: routes are counted for a later placement of the experts; --moe-residency-maintenance observe needs an --expert-tier";
        caps.several_requests = false;
        caps.single_request_message = "DeepSeek V4.1: one request at a time; --parallel above 1 is not implemented";
        caps.pipeline_parallel = false;
        caps.pipeline_parallel_message = "DeepSeek V4.1: pipeline parallelism is not implemented";
        caps.memory_geometry = ModelMemoryGeometry::DeepSeekV41;
        caps.chat_template = ModelChatTemplateSource::DeepSeekV41Native;
        caps.prefix_slots = 5; // Four conversations and the system message that they share.
        caps.prefix_slots_message = "DeepSeek V4.1: the prefix cache keeps whole conversations on the devices of the model; use --prefix-cache-storage device with "
                                    "--prefix-cache-slots, or --no-prefix-cache";
        caps.single_suffix_row_is_prompt = true;
        caps.learned_mtp = false;
        caps.automatic_row_table_in_ram = true;
        caps.row_table_whole_on_host = true;
        caps.row_table_storage_message = "DeepSeek V4.1: only --ngram-storage ram and mmap are implemented for the Engram table";
        caps.routed_expert_ssd_storage = false;
        caps.routed_expert_storage_message = "DeepSeek V4.1: SSD-backed routed experts are not implemented; remove --moe-expert-storage ssd";
        caps.prefill_in_chunks = true;
        caps.learned_mtp_message = "DeepSeek V4.1: speculative decoding is not implemented; remove --mtp";
        caps.predictor_pairing = ModelPredictorPairing::None;
        caps.drafter_message = "DeepSeek V4.1: drafters are not implemented; remove --mtp-model";
        caps.prompt_images_message = "DeepSeek V4.1: image prompts (--mmproj) are not implemented";
        return caps;
    }
    if (architecture == kNemoChonkArchitecture)
    {
        ModelCapabilities caps;
        caps.packed_cpu_kv = true;
        caps.chat_template = ModelChatTemplateSource::MistralV15Native;
        caps.nongated_routed_experts = true;
        // NemoChonk propagates a 3xH Hyper-Connections trunk between layers;
        // inter-stage pipeline transport (3xH boundary) is tracked separately.
        caps.pipeline_parallel = false;
        caps.pipeline_parallel_message =
            "NemoChonk: pipeline parallelism (3xH Hyper-Connections trunk boundary) is not implemented yet";
        return caps;
    }
    return {};
}
} // namespace llaminar2
