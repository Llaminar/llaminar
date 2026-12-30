/**
 * @file PrefixCacheFingerprint.h
 * @brief Canonical cache keys bound to one request-time placement observation.
 *
 * Fingerprints authenticate model, topology and payload compatibility. The
 * returned epoch is the observation used to build the key, not a live mirror
 * of expert placement; callers retain both through lookup and harvest.
 */
#pragma once
#include "kernels/CPUGDNStateLayout.h"
#include "kernels/deepseek4/DeepSeekV4SharedArithmetic.h"
#include "config/DeepSeekV4FastArithmeticAdmission.h"

#include "execution/config/RuntimeConfig.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include <span>
#include "config/GDNProjectionArithmeticPolicy.h"
#include "config/MoERouterArithmeticPolicy.h"
#include "kernels/common/QuantizedActivationOperandPrecision.h"
#include "kernels/common/GDNRecurrenceStateLayout.h"
#include "execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
    class IMoERuntimeTable;

    /** @brief Independently hashed compatibility categories of one cache key. */
    struct PrefixFingerprintParts
    {
        uint64_t model = 0;
        uint64_t tokenizer = 0;
        uint64_t runtime = 0;
        uint64_t topology = 0;
        uint64_t hybrid = 0;
        uint64_t moe = 0;
        uint64_t mtp = 0;
    };

    /** @brief Named, serialized model property with deterministic ordering. */
    struct PrefixFingerprintField
    {
        std::string name;
        std::string value;
    };

    /** @brief Compatibility inputs contributed by the model and execution layout. */
    inline void appendDeepSeekV4HCMixerFingerprintField(std::vector<PrefixFingerprintField> &fields,
        deepseek4::PrefillHCMixerArithmetic arithmetic)
    {
        if (const auto value = deepseek4::prefillHCMixerFingerprintValue(arithmetic); !value.empty())
            fields.push_back({"deepseek4_prefill_hc_mixer", std::string(value)});
    }

    struct PrefixFingerprintMaterial
    {
        std::vector<PrefixFingerprintField> model;
        std::vector<PrefixFingerprintField> tokenizer;
        std::vector<PrefixFingerprintField> runtime;
        std::vector<PrefixFingerprintField> topology;
        std::vector<PrefixFingerprintField> hybrid;
        std::vector<PrefixFingerprintField> moe;
        std::vector<PrefixFingerprintField> mtp;
    };

    /**
     * @brief Seal host/device recurrence formats before persisted prefix lookup.
     * @param fields Canonical hybrid compatibility category.
     * @param host_layout Authenticated host representation, absent without a host payload section.
     * @param device_layout Authenticated device representation, absent without a device payload
     * section.
     * @throws std::invalid_argument For unknown layout or duplicate authority.
     */
    void
    appendGDNStateLayoutFingerprintFields(std::vector<PrefixFingerprintField> &fields,
                                          std::optional<GDNRecurrenceStateLayout> host_layout,
                                          std::optional<GDNRecurrenceStateLayout> device_layout);

    /**
     * @brief Bind only real CPU host-GDN prefixes to their durable wire representation.
     * @param fields Existing hybrid compatibility category; phase never enters its identity.
     * @param encoding Actual cache-owned durable encoding, never a local rollback image.
     * @throws std::invalid_argument For legacy/local/unknown formats or duplicate authority.
     */
    void appendCPUHostPrefixEncodingFingerprintFields(std::vector<PrefixFingerprintField> &fields,
                                                       HybridPrefixHostEncoding encoding);

    /**
     * @brief Bind persisted state to the immutable projection arithmetic choices.
     * @param fields Runtime compatibility fields receiving the owned policy keys.
     * @param gdn Selected GDN projection arithmetic.
     * @param router Selected MoE router operand arithmetic.
     * @param cuda_prefill Independent CUDA prefill arithmetic, sealed at startup.
     * @throws std::invalid_argument If policy keys already exist or an enum is invalid.
     *
     * Arithmetic changes can alter every later KV/recurrent value. Metadata
     * distinguishes policies before RAM/disk payload access, with no payload
     * hashing, conversion, or model-weight inspection.
     */
    void appendProjectionArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        GDNProjectionArithmetic gdn,
        MoERouterArithmetic router,
        CUDARouterPrefillArithmetic cuda_prefill = CUDARouterPrefillArithmetic::FP32);

    /**
     * @brief Record the DeepSeek-V4 terminal head-mix arithmetic family.
     * @param fields Runtime compatibility fields owned by the prefix builder.
     * @param policy Frozen family-level arithmetic contract resolved by the
     * graph owner (never keyed on the last executed bucket M).
     * @throws std::invalid_argument If the authority field is already present
     * or the policy enum is invalid.
     *
     * The terminal hidden and terminal logits RAM/SSD payload sections are
     * produced by the head read that consumes ``hc_head_mixes``; a changed
     * head-mix arithmetic contract therefore invalidates their durable
     * identity. The typed policy is recorded by its stable name. The legacy
     * (pre-contract) fingerprint simply lacks this field, so payloads
     * archived before the contract existed hash differently and are never
     * restored by a contract-bearing run.
     */
    void appendDeepSeekV4HeadMixArithmeticFingerprintField(
        std::vector<PrefixFingerprintField> &fields,
        PrefillProjectionArithmetic policy);

    /**
     * @brief Record the DeepSeek-V4 prefill-arithmetic family identity.
     * @param fields Runtime compatibility fields owned by the prefix builder.
     * @param output_value,shared_value,query_value Resolved member family names
     *        produced by the graph builder from the SAME predicate/rule
     *        functions the selector sites call (no second decision table).
     * @throws std::invalid_argument If one of the three authority fields is
     * already present or a value is unknown.
     *
     * The field names stay; every CUDA DeepSeek-V4 family resolves new value
     * bytes (no grandfathering), so every legacy key misses once. CPU
     * DeepSeek-V4 and other architectures never call this function and keep
     * byte-identical material. The global version tag does not depend on it.
     */
    void appendDeepSeekV4PrefillArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        std::string_view output_value,
        std::string_view shared_value,
        std::string_view query_value,
        std::string_view router_value = {},
        deepseek4::SharedArithmetic shared_execution = deepseek4::SharedArithmetic::Original);

    /**
     * @brief Record the DeepSeek-V4 counted routed-post member.
     * @param fields Runtime compatibility fields owned by the prefix builder.
     * @param roster The same roster the graph builder resolves (single decision
     *        table).
     *
     * Appends `deepseek4_prefill_routed_arithmetic` when the roster admits the
     * grouped Hopper BF16 member, or a mixed-v2 gap, leaving the field absent
     * for an unaffected roster. This is the graph-side emission: it is the
     * authority for the field, and a test asserts the emitted bytes so a dropped
     * field breaks that test.
     */
    void appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(
        std::vector<PrefixFingerprintField> &fields,
        std::span<const deepseek4::DeepSeekV4PrefillFacts> roster);

    /**
     * @brief Distinguish Flash Next activation policies before prefix payload I/O.
     * @param fields Runtime compatibility fields owned by the prefix builder.
     * @param hc_up Frozen graph HC-up activation arithmetic.
     * @param gdn_output Independent frozen GDN-output policy; default preserves historical fields.
     * @param fa_output Independent main-only FA correction; default preserves prior identities.
     * @param gdn_qkv Independent original-main GDN-QKV policy; default preserves existing fingerprints.
     * @param attention_phase_schedule Exact admitted schedule; Uniform preserves historical field bytes.
     * @throws std::invalid_argument For duplicate authority or an invalid enum.
     *
     * The revision authenticates the residual subtraction, each backend's
     * native primary quantizer, and the independent fixed-order dot folds.
     * Ordinary models do not append this model-specific compatibility field.
     */
    void appendQwen4ExpArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        QuantizedActivationOperandPrecision hc_up,
        QuantizedActivationOperandPrecision gdn_output = QuantizedActivationOperandPrecision::SingleQ8,
        QuantizedActivationOperandPrecision fa_output = QuantizedActivationOperandPrecision::SingleQ8,
        QuantizedActivationOperandPrecision gdn_qkv = QuantizedActivationOperandPrecision::SingleQ8,
        qwen4exp::QwenSparseAttentionPhaseSchedule attention_phase_schedule = qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform);

    /**
     * @brief Authenticate the graph-owned frozen QFN base attention program.
     * @param fields Runtime compatibility fields owned by the prefix builder.
     * @param arithmetic Construction-time base snapshot; never a live setup read or resolved phase.
     * @throws std::invalid_argument For unknown/resolved-only programs or duplicate authority.
     * @details FixedFP32 preserves historical fields; explicit FP16 must never restore FP32 state.
     */
    void appendQwen4ExpAttentionBaseFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        qwen4exp::QwenSparseAttentionArithmetic arithmetic);

    /** @brief One fingerprint and the exact placement observation it describes. */
    struct PrefixCacheFingerprintResult
    {
        bool bypass = false;
        std::string bypass_reason;
        PrefixFingerprintParts parts;
        uint64_t key = 0;
        uint64_t placement_epoch = 0; ///< Epoch supplied when constructing this key.
    };

    /**
     * @brief Hash a named category independently of input field order.
     * @param part_name Stable category name, included in the hash.
     * @param fields Named compatibility values.
     * @return Deterministic category hash.
     */
    uint64_t hashPrefixFingerprintFields(
        const std::string &part_name,
        const std::vector<PrefixFingerprintField> &fields);

    /**
     * @brief Hash every compatibility category.
     * @param material Complete named input fields.
     * @return Category hashes for diagnostics and final key construction.
     */
    PrefixFingerprintParts buildPrefixFingerprintParts(
        const PrefixFingerprintMaterial &material);

    /**
     * @brief Join category hashes in fixed order under the cache schema version.
     * @param parts Per-category hashes.
     * @return Stable combined cache key.
     */
    uint64_t combinePrefixFingerprintParts(const PrefixFingerprintParts &parts);

    /**
     * @brief Bind the key and admission epoch using one immutable observation.
     * @param material Model-owned compatibility fields; moved by production.
     * @param model_is_moe Whether MoE compatibility policy applies.
     * @param moe_policy Selected cache compatibility policy.
     * @param placement_epoch Single authority observation for this identity.
     * @return Fingerprint and that same epoch, or the explicit disabled result.
     * @throws std::invalid_argument If material duplicates the owned epoch field.
     *
     * InvalidateOnRebalance incorporates the epoch into the key. Other policies
     * still retain its admission provenance without changing key compatibility.
     */
    PrefixCacheFingerprintResult buildPrefixCacheFingerprint(
        PrefixFingerprintMaterial material,
        bool model_is_moe,
        PrefixCacheMoEPolicy moe_policy,
        uint64_t placement_epoch = 0);

    /**
     * @brief Append published logical placement, excluding histogram telemetry.
     * @param fields Destination compatibility fields.
     * @param table Runtime owner of the published placement banks.
     * @param layer_count Number of logical layers to include.
     * @param scope Stable namespace for this table's fields.
     * @throws std::logic_error If a layer's placement publication is incomplete.
     */
    void appendMoEPlacementFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        const IMoERuntimeTable &table,
        int layer_count,
        const std::string &scope);

} // namespace llaminar2
