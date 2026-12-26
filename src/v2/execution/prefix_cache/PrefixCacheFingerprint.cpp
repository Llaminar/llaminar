/**
 * @file PrefixCacheFingerprint.cpp
 * @brief Stable prefix compatibility hashing and placement-bound admission.
 *
 * Fields are sorted before hashing so construction order cannot change a key.
 * The movement epoch enters through one typed argument and is returned with
 * the key; independently sampled epochs must never relabel cached state.
 * Arithmetic generations reject incompatible retained KV, recurrent state and
 * terminal logits using metadata before any payload is accessed.
 */
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cpu/gdn/CPUAdjustedGDNReadout.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        constexpr uint64_t kFnvOffset = 14695981039346656037ull;
        constexpr uint64_t kFnvPrime = 1099511628211ull;

        /** @brief Fold one byte into the stable FNV-1a accumulator. */
        uint64_t fnvUpdate(uint64_t hash, unsigned char byte)
        {
            hash ^= static_cast<uint64_t>(byte);
            hash *= kFnvPrime;
            return hash;
        }

        /** @brief Hash string bytes and a delimiter to distinguish field boundaries. */
        uint64_t fnvUpdateString(uint64_t hash, const std::string &value)
        {
            for (unsigned char byte : value)
            {
                hash = fnvUpdate(hash, byte);
            }
            return fnvUpdate(hash, 0xffu);
        }

        /** @brief Hash a 64-bit value in fixed byte order on every CPU ISA. */
        uint64_t fnvUpdateU64(uint64_t hash, uint64_t value)
        {
            for (int i = 0; i < 8; ++i)
            {
                hash = fnvUpdate(hash, static_cast<unsigned char>((value >> (i * 8)) & 0xffu));
            }
            return hash;
        }
    } // namespace

    void appendQwen4ExpAttentionBaseFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        qwen4exp::QwenSparseAttentionArithmetic arithmetic)
    {
        using Arithmetic = qwen4exp::QwenSparseAttentionArithmetic;
        if (arithmetic != Arithmetic::FixedFP32 && arithmetic != Arithmetic::TileFP16WithFP32Totals)
            throw std::invalid_argument("QFN prefix identity requires a concrete setup base attention program");
        if (std::any_of(fields.begin(), fields.end(), [](const auto &field) {
                return field.name == "qfn_sparse_attention_arithmetic";
            }))
            throw std::invalid_argument("Duplicate QFN base attention fingerprint authority");
        if (arithmetic != Arithmetic::FixedFP32)
            fields.push_back({"qfn_sparse_attention_arithmetic",
                std::string(qwen4exp::qwenSparseAttentionArithmeticName(arithmetic))});
    }

    void appendProjectionArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        GDNProjectionArithmetic gdn,
        MoERouterArithmetic router,
        CUDARouterPrefillArithmetic cuda_prefill)
    {
        const std::string gdn_name(gdnProjectionArithmeticName(gdn));
        const std::string router_name(moeRouterArithmeticName(router));
        const std::string prefill_name(cudaRouterPrefillArithmeticName(cuda_prefill));
        for (const auto &field : fields)
            if (field.name == "projection_arithmetic_revision" ||
                field.name == "gdn_projection_arithmetic" ||
                field.name == "moe_router_arithmetic" ||
                field.name == "cuda_router_prefill_arithmetic" ||
                field.name == "cpu_gdn_readout_arithmetic")
                throw std::invalid_argument("Duplicate projection prefix arithmetic authority");
        // This revision also distinguishes historical diagnostic FP16 decode,
        // whose accumulator order did not certify grouped verifier equivalence.
        fields.push_back({"projection_arithmetic_revision", "half-operands-v1"});
        fields.push_back({"gdn_projection_arithmetic", gdn_name});
        fields.push_back({"moe_router_arithmetic", router_name});
        fields.push_back({"cuda_router_prefill_arithmetic", prefill_name});
        // Changed readouts affect later layers' KV and recurrent state even
        // when the current layer retains the same state-update arithmetic.
        fields.push_back({"cpu_gdn_readout_arithmetic", std::string(kCPUGDNReadoutArithmetic)});
    }

    void appendDeepSeekV4HeadMixArithmeticFingerprintField(
        std::vector<PrefixFingerprintField> &fields,
        PrefillProjectionArithmetic policy)
    {
        if (policy != PrefillProjectionArithmetic::Ordinary &&
            policy != PrefillProjectionArithmetic::MInvariantFixedOrder &&
            policy != PrefillProjectionArithmetic::MInvariantDecodeOperands)
            throw std::invalid_argument("Unknown DeepSeek-V4 head-mix arithmetic policy");
        if (std::any_of(fields.begin(), fields.end(), [](const auto &field) {
                return field.name == "deepseek4_head_mix_arithmetic";
            }))
            throw std::invalid_argument("Duplicate DeepSeek-V4 head-mix fingerprint authority");
        // The typed family contract is recorded by its stable name. A legacy
        // (pre-contract) runtime material simply has no such field, so its
        // hash differs from any contract-bearing material and legacy payloads
        // are not restored into a contract-bearing run.
        fields.push_back({"deepseek4_head_mix_arithmetic",
            std::string(prefillProjectionArithmeticName(policy))});
    }

    void appendDeepSeekV4PrefillArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        std::string_view output_value,
        std::string_view shared_value,
        std::string_view query_value,
        std::string_view router_value,
        deepseek4::SharedArithmetic shared_execution)
    {
        if (shared_execution != deepseek4::SharedArithmetic::Original &&
            shared_execution != deepseek4::SharedArithmetic::HopperFP8K128V2)
            throw std::invalid_argument("Unknown DeepSeek-V4 shared arithmetic policy");
        constexpr std::string_view kOutput = "deepseek4_prefill_output_arithmetic";
        constexpr std::string_view kShared = "deepseek4_prefill_shared_arithmetic";
        constexpr std::string_view kQuery = "deepseek4_prefill_query_arithmetic";
        constexpr std::string_view kRouter = "deepseek4_prefill_router_arithmetic";
        constexpr std::string_view kSharedDiagnostic = "deepseek4_shared_diagnostic";
        for (const auto &field : fields)
            if (field.name == kOutput || field.name == kShared || field.name == kQuery || field.name == kRouter ||
                field.name == kSharedDiagnostic)
                throw std::invalid_argument("Duplicate DeepSeek-V4 prefill arithmetic fingerprint authority");
        // S8: one spelling of every valid value comes from the resolver header.
        const auto known = deepseek4::deepSeekV4KnownPrefillArithmeticFamilyValue;
        if (!known(output_value) || !known(shared_value) || !known(query_value) ||
            (!router_value.empty() && router_value != deepseek4::kDeepSeekV4InlineRouterValue &&
             !router_value.starts_with("mixed-v2:")))
            throw std::invalid_argument("Unknown DeepSeek-V4 prefill arithmetic family value");
        fields.push_back({std::string(kOutput), std::string(output_value)});
        fields.push_back({std::string(kShared), std::string(shared_value)});
        fields.push_back({std::string(kQuery), std::string(query_value)});
        if (!router_value.empty()) fields.push_back({std::string(kRouter), std::string(router_value)});
        if (shared_execution == deepseek4::SharedArithmetic::HopperFP8K128V2)
            fields.push_back({std::string(kSharedDiagnostic), std::string(deepseek4::kHopperFP8K128V2PrefixValue)});
    }

    void appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(
        std::vector<PrefixFingerprintField> &fields,
        std::span<const deepseek4::DeepSeekV4PrefillFacts> roster)
    {
        constexpr std::string_view kRouted = "deepseek4_prefill_routed_arithmetic";
        // The graph-side authority: the same pure resolver the selectors call.
        // A roster that admits the grouped Hopper BF16 member (or a mixed-v2
        // gap) carries the field; an unaffected roster omits it. Emitting here
        // (rather than inline in the graph) makes a dropped field break the
        // fingerprint test that asserts these bytes.
        const auto routed = deepseek4::deepSeekV4PrefillRoutedArithmeticFieldValue(roster);
        if (routed)
            fields.push_back({std::string(kRouted), *routed});
    }

    void appendQwen4ExpArithmeticFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        QuantizedActivationOperandPrecision hc_up,
        QuantizedActivationOperandPrecision gdn_output,
        QuantizedActivationOperandPrecision fa_output,
        QuantizedActivationOperandPrecision gdn_qkv,
        qwen4exp::QwenSparseAttentionPhaseSchedule attention_phase_schedule)
    {
        if(attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform &&
           attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33)
            throw std::invalid_argument("Invalid Flash Next attention phase schedule fingerprint");
        const std::string name(quantizedActivationOperandPrecisionName(hc_up));
        const std::string gdn_name(quantizedActivationOperandPrecisionName(gdn_output));
        const std::string fa_name(quantizedActivationOperandPrecisionName(fa_output));
        const std::string qkv_name(quantizedActivationOperandPrecisionName(gdn_qkv));
        for (const auto &field : fields)
            if (field.name == "qfn_hc_up_activation" || field.name == "qfn_hc_up_activation_revision" ||
                field.name == "qfn_gdn_output_activation" || field.name == "qfn_gdn_output_activation_revision" ||
                field.name == "qfn_fa_output_activation" || field.name == "qfn_fa_output_activation_revision" ||
                field.name == "qfn_gdn_qkv_activation" || field.name == "qfn_gdn_qkv_activation_revision" ||
                field.name == "qfn_attention_phase_schedule")
                throw std::invalid_argument("Duplicate Flash Next projection arithmetic authority");
        fields.push_back({"qfn_hc_up_activation", name});
        fields.push_back({"qfn_hc_up_activation_revision", "native-primary-residual-folds-v2"});
        if (gdn_output != QuantizedActivationOperandPrecision::SingleQ8)
        {
            fields.push_back({"qfn_gdn_output_activation", gdn_name});
            fields.push_back({"qfn_gdn_output_activation_revision", "native-primary-residual-folds-v2"});
        }
        if (fa_output != QuantizedActivationOperandPrecision::SingleQ8)
        {
            fields.push_back({"qfn_fa_output_activation", fa_name});
            fields.push_back({"qfn_fa_output_activation_revision", "main-native-primary-residual-folds-v1"});
        }
        if (gdn_qkv != QuantizedActivationOperandPrecision::SingleQ8)
        {
            fields.push_back({"qfn_gdn_qkv_activation", qkv_name});
            fields.push_back({"qfn_gdn_qkv_activation_revision", "main-gdn-native-primary-residual-folds-v1"});
        }
        // Uniform emits exactly the historical field sequence. The selected
        // schedule is a copied admission value, never a reloadable setup read.
        if(attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform)
            fields.push_back({"qfn_attention_phase_schedule",std::to_string(static_cast<unsigned>(attention_phase_schedule))});
    }

    uint64_t hashPrefixFingerprintFields(
        const std::string &part_name,
        const std::vector<PrefixFingerprintField> &fields)
    {
        auto sorted_fields = fields;
        std::sort(sorted_fields.begin(), sorted_fields.end(),
                  [](const PrefixFingerprintField &lhs, const PrefixFingerprintField &rhs)
                  {
                      if (lhs.name != rhs.name)
                          return lhs.name < rhs.name;
                      return lhs.value < rhs.value;
                  });

        uint64_t hash = kFnvOffset;
        hash = fnvUpdateString(hash, part_name);
        for (const auto &field : sorted_fields)
        {
            hash = fnvUpdateString(hash, field.name);
            hash = fnvUpdateString(hash, field.value);
        }
        return hash;
    }

    void
    appendGDNStateLayoutFingerprintFields(std::vector<PrefixFingerprintField> &fields,
                                          std::optional<GDNRecurrenceStateLayout> host_layout,
                                          std::optional<GDNRecurrenceStateLayout> device_layout)
    {
        if ((host_layout && !validGDNRecurrenceStateLayout(*host_layout)) ||
            (device_layout && !validGDNRecurrenceStateLayout(*device_layout)))
            throw std::invalid_argument("Unknown GDN prefix recurrence layout");
        for (const auto &field : fields)
            if (field.name == "gdn_host_recurrence_layout" ||
                field.name == "gdn_device_recurrence_layout")
                throw std::invalid_argument("Duplicate GDN prefix recurrence layout authority");
        if (host_layout)
            fields.push_back({"gdn_host_recurrence_layout",
                              std::string(gdnRecurrenceStateLayoutName(*host_layout))});
        if (device_layout)
            fields.push_back({"gdn_device_recurrence_layout",
                              std::string(gdnRecurrenceStateLayoutName(*device_layout))});
    }

    void appendCPUHostPrefixEncodingFingerprintFields(std::vector<PrefixFingerprintField> &fields,
                                                       HybridPrefixHostEncoding encoding)
    {
        if (encoding != HybridPrefixHostEncoding::CPUFixedEpochPackedV2)
            throw std::invalid_argument("Durable CPU GDN prefix requires PackedV2 encoding");
        for (const auto &field : fields)
            if (field.name == "cpu_gdn_host_prefix_encoding")
                throw std::invalid_argument("Duplicate CPU GDN prefix serialization authority");
        fields.push_back({"cpu_gdn_host_prefix_encoding", "cpu-fixed-epoch-packed-v2"});
    }

    PrefixFingerprintParts buildPrefixFingerprintParts(
        const PrefixFingerprintMaterial &material)
    {
        PrefixFingerprintParts parts;
        parts.model = hashPrefixFingerprintFields("model", material.model);
        parts.tokenizer = hashPrefixFingerprintFields("tokenizer", material.tokenizer);
        parts.runtime = hashPrefixFingerprintFields("runtime", material.runtime);
        parts.topology = hashPrefixFingerprintFields("topology", material.topology);
        parts.hybrid = hashPrefixFingerprintFields("hybrid", material.hybrid);
        parts.moe = hashPrefixFingerprintFields("moe", material.moe);
        parts.mtp = hashPrefixFingerprintFields("mtp", material.mtp);
        return parts;
    }

    uint64_t combinePrefixFingerprintParts(const PrefixFingerprintParts &parts)
    {
        uint64_t hash = kFnvOffset;
        // Arithmetic is part of restart compatibility, not just physical layout.
        // V1 could persist chunk-mean AQ8 bases (and downstream states), which
        // cannot certify the request-partition-invariant first-input contract.
        // V2 could also persist rank-zero terminal logits in every TP shard
        // after a full-vocabulary publication. V3 archives the owned vocabulary
        // interval. V9 authenticates the safeguarded CUDA FP16 prefill
        // arithmetic across partial/larger query buckets and saturated grids.
        // This fresh generation also fences the unvalidated V8 checkpoint,
        // whose unrelated MTP/admission changes are not installed here.
        // Earlier V6/V7 tensor dispatch covered fewer geometries, so the same
        // model/topology key could retain FP32-produced GDN state or logits.
        // ROCm register-score scheduling preserves its original FP32 bytes.
        // Retain old files, but reject old arithmetic before reading payloads.
        // V10 preserves original embedding source values instead of the lossy
        // secondary EmbedQ8 representation. Even identical model metadata can
        // now produce different KV/recurrent/terminal state on every backend;
        // reject V9 archives before examining any persisted payload.
        // V11 corrects GDN Q/K normalization to sqrt(sum(x*x) + epsilon)
        // on CPU, CUDA and ROCm. V10's denominator clamp produced different
        // recurrent state; metadata alone must reject those persisted entries.
        // V12 bounds Q8 activation scales to the positive finite half range
        // and saturates rounded values before integer conversion. Earlier
        // zero/infinite scales could produce different downstream state. It
        // also preserves subnormal values in the explicit FP32 byte contract;
        // CUDA's ordinary fast-math policy must not erase those dependencies.
        // V13 gives standalone/full/column shared gating the same separately
        // rounded FP32 product and residual sum, preserving subnormal values.
        // It also includes every ROCm residual tail element. Either correction
        // can change recurrent/KV state; reject V12 metadata before payload I/O.
        // V14 preserves original Q6_K scale factors in prepared GEMM weights.
        // Earlier half-rounded factors can produce different recurrent/KV state;
        // reject that arithmetic using metadata before accessing cached payloads.
        // V15 preserves original IQ2_S base/coefficient words instead of
        // narrowing derived factors. Identical model metadata may produce
        // different recurrent/KV state; reject V14 before payload access.
        // V16 preserves IQ4_XS source base/coefficient products instead of
        // narrowing the derived factor. Fence V15 state before payload access.
        // V17 preserves IQ3_S original factors and rejects V16 state before payload I/O.
        // V18 corrects CUDA grouped DP4A physical-row cursor ownership when
        // register-bounded CTAs cover fewer rows than the logical tuning tile.
        // V17 can retain incorrect projection outputs and all downstream KV,
        // hybrid recurrent state and terminal observations under identical
        // model/policy fields. Fence those archives before payload access;
        // storage generations and CPU readout identities do not version this fix.
        // V19 evaluates ordinary explicit-operand (half-RNE) GPU prefill
        // projections with the fixed-K partition contract instead of vendor
        // BLAS, whose reduction order followed the chunk's row count. GDN
        // alpha/beta, and therefore recurrent/KV state, can differ from V18
        // under identical model/policy fields; reject V18 before payload I/O.
        // V20 follows the CPU attention kernels that name every fused operation.
        // Before, the compiler chose the rounding of scalar tails and of merged
        // context parts, so KV and recurrent state of V19 can differ in the last
        // bits under identical metadata; reject V19 before payload I/O.
        hash = fnvUpdateString(hash, "prefix-cache-v20");

        const std::array<std::pair<const char *, uint64_t>, 7> ordered_parts{{
            {"model", parts.model},
            {"tokenizer", parts.tokenizer},
            {"runtime", parts.runtime},
            {"topology", parts.topology},
            {"hybrid", parts.hybrid},
            {"moe", parts.moe},
            {"mtp", parts.mtp},
        }};

        for (const auto &[name, value] : ordered_parts)
        {
            hash = fnvUpdateString(hash, name);
            hash = fnvUpdateU64(hash, value);
        }
        return hash;
    }

    PrefixCacheFingerprintResult buildPrefixCacheFingerprint(
        PrefixFingerprintMaterial material,
        bool model_is_moe,
        PrefixCacheMoEPolicy moe_policy,
        uint64_t placement_epoch)
    {
        PrefixCacheFingerprintResult result;
        result.placement_epoch = placement_epoch;
        if (model_is_moe && moe_policy == PrefixCacheMoEPolicy::Disabled)
        {
            result.bypass = true;
            result.bypass_reason = "prefix cache disabled for MoE placement policy";
            return result;
        }

        // Own this field centrally: a second stringly supplied epoch could
        // disagree with the immutable provenance returned alongside the key.
        if (std::any_of(material.moe.begin(), material.moe.end(),
                        [](const PrefixFingerprintField &field)
                        { return field.name == "runtime_movement_epoch"; }))
        {
            throw std::invalid_argument(
                "Prefix fingerprint movement epoch must use the typed argument");
        }
        if (model_is_moe && moe_policy == PrefixCacheMoEPolicy::InvalidateOnRebalance)
        {
            material.moe.push_back(
                {"runtime_movement_epoch", std::to_string(placement_epoch)});
        }
        result.parts = buildPrefixFingerprintParts(material);
        result.key = combinePrefixFingerprintParts(result.parts);
        return result;
    }

    void appendMoEPlacementFingerprintFields(
        std::vector<PrefixFingerprintField> &fields,
        const IMoERuntimeTable &table,
        int layer_count,
        const std::string &scope)
    {
        if (layer_count <= 0)
            return;

        fields.push_back({scope + ".layer_count", std::to_string(layer_count)});
        for (int layer = 0; layer < layer_count; ++layer)
        {
            if (table.decodeRuntimePublicationRequired(layer))
            {
                throw std::logic_error(
                    "[PrefixCacheFingerprint] cannot fingerprint unpublished MoE runtime layer " +
                    std::to_string(layer));
            }
            const auto &state = table.hostLayerState(layer);
            const std::string layer_prefix = scope + ".layer." + std::to_string(layer);
            const uint32_t active_bank = state.active_bank <= 1 ? state.active_bank : 0;
            const auto &bank = state.banks[active_bank];
            const uint32_t expert_count = std::min<uint32_t>(bank.expert_count, kDeviceMoEMaxExperts);

            fields.push_back({layer_prefix + ".active_bank", std::to_string(state.active_bank)});
            fields.push_back({layer_prefix + ".active_epoch", std::to_string(state.active_epoch)});
            fields.push_back({layer_prefix + ".expert_count", std::to_string(state.expert_count)});
            fields.push_back({layer_prefix + ".top_k", std::to_string(state.top_k)});
            fields.push_back({layer_prefix + ".bank.epoch", std::to_string(bank.epoch)});
            fields.push_back({layer_prefix + ".bank.expert_count", std::to_string(bank.expert_count)});

            for (uint32_t expert = 0; expert < expert_count; ++expert)
            {
                const auto &desc = bank.experts[expert];
                const std::string expert_prefix = layer_prefix + ".expert." + std::to_string(expert);
                fields.push_back({expert_prefix + ".logical_expert_id", std::to_string(desc.logical_expert_id)});
                fields.push_back({expert_prefix + ".owner_participant", std::to_string(desc.owner_participant)});
                fields.push_back({expert_prefix + ".local_slot", std::to_string(desc.local_slot)});
                fields.push_back({expert_prefix + ".flags", std::to_string(desc.flags)});
                fields.push_back({expert_prefix + ".local_compute_mask", std::to_string(bank.local_compute_mask[expert])});
                fields.push_back({expert_prefix + ".replica_role", std::to_string(bank.replica_role[expert])});
            }
        }
    }

} // namespace llaminar2
