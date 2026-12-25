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
    MistralV15Native, ///< Mistral InstructTokenizerV15 native encoder (NemoChonk).
};

/** @brief How a separately supplied predictor GGUF (`--mtp-model`) pairs with the target. */
enum class ModelPredictorPairing : std::uint8_t
{
    LearnedSidecar, ///< Learned MTP layers resolved through the target's sidecar manifest.
    DSparkBlock,    ///< DSpark block drafter: own file, own context; validated as a pair.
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
};

/** @brief Process-fixed diagnostic arithmetic switches a model honours. */
enum class ModelDiagnosticArithmetic : std::uint8_t
{
    None,       ///< No model-specific diagnostic arithmetic.
    DeepSeekV4, ///< LLAMINAR_DSV4_* switches (config/DeepSeekV4FastArithmeticAdmission.h).
};

/** @brief Architecture-specific CUDA objects a model needs in this binary. */
enum class ModelCUDABuildRequirement : std::uint8_t
{
    None,                  ///< Every CUDA capability runs the general kernels.
    DeepSeekV4HopperSplit, ///< Capability 9.0 requires the sm_90a members (LLAMINAR_CUDA_DSV4_HOPPER_SPLIT).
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
    /** @brief CUDA objects this binary must contain for a given device capability. */
    ModelCUDABuildRequirement cuda_build_requirement = ModelCUDABuildRequirement::None;
    /** @brief Admission diagnostic for a CUDA device this binary cannot serve. */
    std::string_view cuda_build_message{};
    /** @brief Whether the main layers may be split into pipeline stages (and planned as such). */
    bool pipeline_parallel = true;
    /** @brief Admission diagnostic for a rejected pipeline split. */
    std::string_view pipeline_parallel_message{};
    /** @brief Dense tensor-parallel contract of the main layers. */
    ModelDenseTensorParallel dense_tensor_parallel = ModelDenseTensorParallel::Generic;
    /** @brief Whether learned in-model MTP layers (`--mtp`) may be admitted. */
    bool learned_mtp = true;
    /** @brief Admission diagnostic for a rejected learned MTP request. */
    std::string_view learned_mtp_message{};
    /** @brief How a separate predictor GGUF pairs with the target. */
    ModelPredictorPairing predictor_pairing = ModelPredictorPairing::LearnedSidecar;
    /** @brief Continuation backends on which a DSpark block drafter is admitted (greedy). */
    ModelBackendSupport dspark{false, false, false};
    /** @brief Admission diagnostic for a predictor GGUF (`--mtp-model`) on a backend without DSpark admission. */
    std::string_view dspark_message{};
    /** @brief Continuation backends on which a vision projector (`--mmproj`) and image rows are supported. */
    ModelBackendSupport prompt_images{false, false, false};
    /** @brief Admission diagnostic for `--mmproj` on a continuation backend without image support. */
    std::string_view prompt_images_message = "--mmproj is implemented for DeepSeek-V4 vision checkpoints only";
    /** @brief Diagnostic arithmetic switches honoured by this model. */
    ModelDiagnosticArithmetic diagnostic_arithmetic = ModelDiagnosticArithmetic::None;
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
    // These builders implement the pooled QwenGraphBase append/read contract.
    if (architecture == "qwen2" || architecture == "qwen3" ||
        architecture == "qwen35" || architecture == "qwen35moe")
        return {.packed_cpu_kv = true, .paged_gpu_kv = true};
    if (architecture == "qwen4exp")
        return {.packed_cpu_kv = true};
    if (architecture == kDeepSeekV4Architecture)
    {
        ModelCapabilities caps;
        caps.attention_state = AttentionStateOwner::ModelBanks;
        caps.chat_template = ModelChatTemplateSource::DeepSeekV4Native;
        caps.memory_geometry = ModelMemoryGeometry::DeepSeekV4;
        // Scored owned-row routing (sqrt-softplus selection and router gather)
        // has no ROCm implementation and every compute role needs it, expert
        // tiers included. Flip `rocm` when the native ROCm series is qualified.
        caps.compute = {.cpu = true, .cuda = true, .rocm = false};
        caps.unsupported_backend_message = "DeepSeek V4: ROCm unimplemented";
        // The published Hopper policy includes the sm_90a members; a binary
        // without them must not serve capability 9.0 with the original chain.
        caps.cuda_build_requirement = ModelCUDABuildRequirement::DeepSeekV4HopperSplit;
        caps.cuda_build_message = deepseek4::kDeepSeekV4HopperSplitMissing;
        caps.pipeline_parallel = false;
        caps.pipeline_parallel_message = deepseek4::kPipelineParallelUnimplemented;
        caps.dense_tensor_parallel = ModelDenseTensorParallel::OriginalDomainFP32;
        caps.learned_mtp = false;
        caps.learned_mtp_message = "DeepSeek V4: learned MTP (--mtp) is not supported";
        caps.predictor_pairing = ModelPredictorPairing::DSparkBlock;
        // The CPU and CUDA DSpark implementations (and their component and
        // tiny-pair replays) are retained but admitted nowhere: the official
        // checkpoint stores the drafter under its own mtp.* namespace, so
        // DSpark must load from the main GGUF rather than a separate
        // `--mtp-model` file. Flip a backend once that redesign is qualified.
        caps.dspark = {.cpu = false, .cuda = false, .rocm = false};
        caps.dspark_message = "DeepSeek V4: DSpark speculative decoding (--mtp-model) is not admitted yet; it will "
                              "load from the main GGUF (see issue #94)";
        // The vision tower has CPU and CUDA implementations only; image
        // support is flipped separately from `compute.rocm`.
        caps.packed_cpu_kv = true;
        caps.prompt_images = {.cpu = true, .cuda = true, .rocm = false};
        caps.prompt_images_message = "DeepSeek V4: image prompts (--mmproj) are implemented on CPU and CUDA "
                                     "continuations only";
        caps.diagnostic_arithmetic = ModelDiagnosticArithmetic::DeepSeekV4;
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
