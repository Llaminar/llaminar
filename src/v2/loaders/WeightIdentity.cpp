/**
 * @file WeightIdentity.cpp
 * @brief Implements semantic model-weight identity and canonical-name inference.
 *
 * Metadata-only planning and live prepared bindings must agree on arithmetic
 * roles. Projection matrices stay distinct from SSM vectors and normalization
 * parameters even when their GGUF names share a recurrent-model prefix.
 */

#include "WeightIdentity.h"

#include <functional>

namespace llaminar2
{
    std::string toString(WeightRole role)
    {
        switch (role)
        {
        case WeightRole::Embedding: return "Embedding";
        case WeightRole::LMHead: return "LMHead";
        case WeightRole::OutputNorm: return "OutputNorm";
        case WeightRole::AttentionQ: return "AttentionQ";
        case WeightRole::AttentionK: return "AttentionK";
        case WeightRole::AttentionV: return "AttentionV";
        case WeightRole::AttentionWO: return "AttentionWO";
        case WeightRole::FusedQKV: return "FusedQKV";
        case WeightRole::GDNProjection: return "GDNProjection";
        case WeightRole::GDNAlphaBetaProjection: return "GDNAlphaBetaProjection";
        case WeightRole::GDNSsmParam: return "GDNSsmParam";
        case WeightRole::FFNGate: return "FFNGate";
        case WeightRole::FFNUp: return "FFNUp";
        case WeightRole::FFNDown: return "FFNDown";
        case WeightRole::MoERouter: return "MoERouter";
        case WeightRole::MoEExpertGate: return "MoEExpertGate";
        case WeightRole::MoEExpertUp: return "MoEExpertUp";
        case WeightRole::MoEExpertDown: return "MoEExpertDown";
        case WeightRole::SharedExpertGate: return "SharedExpertGate";
        case WeightRole::SharedExpertInputGate: return "SharedExpertInputGate";
        case WeightRole::SharedExpertUp: return "SharedExpertUp";
        case WeightRole::SharedExpertDown: return "SharedExpertDown";
        case WeightRole::Norm: return "Norm";
        case WeightRole::Bias: return "Bias";
        case WeightRole::Other: return "Other";
        case WeightRole::ImmutableRowTable: return "ImmutableRowTable";
        case WeightRole::HyperConnectionProjection: return "HyperConnectionProjection";
        case WeightRole::HyperConnectionNorm: return "HyperConnectionNorm";
        case WeightRole::SparseIndexerProjection: return "SparseIndexerProjection";
        case WeightRole::SparseIndexerNorm: return "SparseIndexerNorm";
        case WeightRole::PerLayerEmbeddingProjection: return "PerLayerEmbeddingProjection";
        case WeightRole::PerLayerEmbeddingNorm: return "PerLayerEmbeddingNorm";
        case WeightRole::PerLayerEmbeddingConvolution: return "PerLayerEmbeddingConvolution";
        case WeightRole::PredictorProjection: return "PredictorProjection";
        case WeightRole::DeepSeekV4Operator: return "DeepSeekV4Operator";
        case WeightRole::DeepSeekV4NativeProjection: return "DeepSeekV4NativeProjection";
        case WeightRole::DeepSeekV4HashTable: return "DeepSeekV4HashTable";

        }
        return "Other";
    }

    std::string toString(WeightDerivationKind derivation)
    {
        switch (derivation)
        {
        case WeightDerivationKind::Source: return "Source";
        case WeightDerivationKind::RowSlice: return "RowSlice";
        case WeightDerivationKind::ColumnSlice: return "ColumnSlice";
        case WeightDerivationKind::ExpertSlice: return "ExpertSlice";
        case WeightDerivationKind::DeviceClone: return "DeviceClone";
        case WeightDerivationKind::TiedAlias: return "TiedAlias";
        case WeightDerivationKind::FusedSubblockConcat: return "FusedSubblockConcat";
        case WeightDerivationKind::DecodeShard: return "DecodeShard";
        case WeightDerivationKind::RebalancedExpertReplica: return "RebalancedExpertReplica";
        }
        return "Source";
    }

    std::string toString(WeightHostPolicy policy)
    {
        switch (policy)
        {
        case WeightHostPolicy::RequiredForCPUExecution: return "RequiredForCPUExecution";
        case WeightHostPolicy::RequiredUntilGraphMaterialized: return "RequiredUntilGraphMaterialized";
        case WeightHostPolicy::RequiredUntilPreparedOrTransferred: return "RequiredUntilPreparedOrTransferred";
        case WeightHostPolicy::ReleasableAfterPreparation: return "ReleasableAfterPreparation";
        case WeightHostPolicy::Released: return "Released";
        }
        return "RequiredUntilGraphMaterialized";
    }

    std::string toString(WeightResidencyCategory category)
    {
        switch (category)
        {
        case WeightResidencyCategory::Unspecified: return "Unspecified";
        case WeightResidencyCategory::RootNonExpert: return "RootNonExpert";
        case WeightResidencyCategory::SharedExpert: return "SharedExpert";
        case WeightResidencyCategory::AcceleratorRoutedExpert: return "AcceleratorRoutedExpert";
        case WeightResidencyCategory::CpuFallbackExpert: return "CpuFallbackExpert";
        case WeightResidencyCategory::WorkerFallbackExpert: return "WorkerFallbackExpert";
        }
        return "Unspecified";
    }

    const char *toString(WeightLifecycleState state)
    {
        switch (state)
        {
        case WeightLifecycleState::Planned: return "Planned";
        case WeightLifecycleState::SourceLoaded: return "SourceLoaded";
        case WeightLifecycleState::DerivedMaterialized: return "DerivedMaterialized";
        case WeightLifecycleState::DevicePrepared: return "DevicePrepared";
        case WeightLifecycleState::GraphMaterialized: return "GraphMaterialized";
        case WeightLifecycleState::Frozen: return "Frozen";
        case WeightLifecycleState::HostReleased: return "HostReleased";
        }
        return "Unknown";
    }

    /**
     * @brief Resolve canonical source semantics without loading or preparing a tensor.
     * @param name Original GGUF name, including its optional block prefix.
     * @return Shared loading/planning role; unknown names remain explicitly Other.
     */
    WeightRole inferWeightRole(const std::string &name)
    {
        if (name == "per_layer_token_embd.weight") return WeightRole::ImmutableRowTable;
        // Model-owned canonical names are parsed before generic norm or
        // attention matches. MTP's nested nextn component keeps its identity.
        std::string stem = name;
        if (stem.starts_with("blk."))
        {
            const auto dot = stem.find('.', 4);
            if (dot != std::string::npos && dot > 4 &&
                stem.find_first_not_of("0123456789", 4) == dot)
                stem.erase(0, dot + 1);
        }
        if (stem == "hc_attn_down.weight" || stem == "hc_attn_up.weight" ||
            stem == "hc_attn_inject.weight" || stem == "hc_ffn_down.weight" ||
            stem == "hc_ffn_up.weight" || stem == "hc_ffn_inject.weight" ||
            stem == "output_hc_down.weight" || stem == "output_hc_up.weight" ||
            stem == "nextn.hc_head_down.weight" || stem == "nextn.hc_head_up.weight")
            return WeightRole::HyperConnectionProjection;
        if (stem == "hc_attn_norm.weight" || stem == "hc_ffn_norm.weight" ||
            stem == "output_hc_norm.weight" || stem == "nextn.hc_head_norm.weight" ||
            stem == "nextn.hnorm.weight" ||
            stem == "hc_head_read.weight" || stem == "hc_moe_read.weight" ||
            stem == "hc_attn_read.weight" || stem == "hc_attn_write.weight" || stem == "hc_attn_mix.weight" ||
            stem == "hc_ffn_read.weight" || stem == "hc_ffn_write.weight" || stem == "hc_ffn_mix.weight")
            return WeightRole::HyperConnectionNorm;
        if (stem == "indexer.q_proj.weight" || stem == "indexer.k_proj.weight" ||
            stem == "indexer.attn_q_b.weight" || stem == "indexer.attn_k.weight" ||
            stem == "indexer.proj.weight")
            return WeightRole::SparseIndexerProjection;
        if (stem == "indexer.q_norm.weight" || stem == "indexer.k_norm.weight" ||
            stem == "indexer.q_norm.bias" || stem == "indexer.k_norm.bias")
            return WeightRole::SparseIndexerNorm;
        if (stem == "gdp_k0.weight" || stem == "gdp_k1.weight" || stem == "gdp_k2.weight")
            return WeightRole::AttentionK;
        if (stem == "gdp_v0.weight" || stem == "gdp_v1.weight" || stem == "gdp_v2.weight")
            return WeightRole::AttentionV;
        if (stem == "gdp_beta0.weight" || stem == "gdp_beta1.weight" || stem == "gdp_beta2.weight")
            return WeightRole::GDNAlphaBetaProjection;
        if (stem.starts_with("gdp_conv_"))
            return WeightRole::GDNSsmParam;
        if (stem == "ffn_latent_down.weight")
            return WeightRole::FFNUp;
        if (stem == "ffn_latent_up.weight")
            return WeightRole::FFNDown;
        if (stem == "ple_key.weight" || stem == "ple_value.weight")
            return WeightRole::PerLayerEmbeddingProjection;
        if (stem == "ple_norm_key.weight" || stem == "ple_norm_query.weight" || stem == "ple_norm_conv.weight")
            return WeightRole::PerLayerEmbeddingNorm;
        if (stem == "ple_conv1d.weight")
            return WeightRole::PerLayerEmbeddingConvolution;
        if (stem == "nextn.eh_proj.weight") return WeightRole::PredictorProjection;
        if (stem == "attn_compressor_ape.weight" || stem == "indexer_compressor_ape.weight" ||
            stem == "attn_sinks.weight" || stem == "hc_attn_base.weight" || stem == "hc_attn_scale.weight" ||
            stem == "hc_ffn_base.weight" || stem == "hc_ffn_scale.weight" || stem == "output_hc_base.weight" ||
            stem == "output_hc_scale.weight" || stem == "exp_probs_b" || stem == "exp_probs_b.bias" || stem == "exp_probs_b_vl.bias")
            return WeightRole::DeepSeekV4Operator;
        if (stem == "ffn_gate_tid2eid.weight") return WeightRole::DeepSeekV4HashTable;
        if (stem == "attn_output_a.weight") return WeightRole::DeepSeekV4NativeProjection;
        if (name == "token_embd.weight") return WeightRole::Embedding;
        if (name == "output.weight") return WeightRole::LMHead;
        if (name == "output_norm.weight") return WeightRole::OutputNorm;
        if (name.find("attn_qkv.weight") != std::string::npos) return WeightRole::FusedQKV;
        if (name.find("attn_q.weight") != std::string::npos) return WeightRole::AttentionQ;
        if (name.find("attn_k.weight") != std::string::npos) return WeightRole::AttentionK;
        if (name.find("attn_v.weight") != std::string::npos) return WeightRole::AttentionV;
        if (name.find("attn_output.weight") != std::string::npos ||
            name.find("attn_o.weight") != std::string::npos)
            return WeightRole::AttentionWO;
        if (name.find("ssm_alpha.weight") != std::string::npos ||
            name.find("ssm_beta.weight") != std::string::npos)
            return WeightRole::GDNAlphaBetaProjection;
        if (name.find("gdn_qkv.weight") != std::string::npos ||
            name.find("attn_gate.weight") != std::string::npos ||
            name.find("ssm_out.weight") != std::string::npos ||
            name.find("ssm.qkv_proj.weight") != std::string::npos)
            return WeightRole::GDNProjection;
        if (name.find("ssm_conv1d.weight") != std::string::npos ||
            name.find(".ssm_a") != std::string::npos)
            return WeightRole::GDNSsmParam;
        if (name.find("ssm.") != std::string::npos) return WeightRole::GDNSsmParam;
        if (name.find("ffn_gate_exps.weight") != std::string::npos) return WeightRole::MoEExpertGate;
        if (name.find("ffn_up_exps.weight") != std::string::npos) return WeightRole::MoEExpertUp;
        if (name.find("ffn_down_exps.weight") != std::string::npos) return WeightRole::MoEExpertDown;
        if (name.find("ffn_gate_inp.weight") != std::string::npos) return WeightRole::MoERouter;
        if (name.find("ffn_gate_inp_shexp.weight") != std::string::npos) return WeightRole::SharedExpertInputGate;
        if (name.find("ffn_gate_shexp.weight") != std::string::npos) return WeightRole::SharedExpertGate;
        if (name.find("ffn_up_shexp.weight") != std::string::npos) return WeightRole::SharedExpertUp;
        if (name.find("ffn_down_shexp.weight") != std::string::npos) return WeightRole::SharedExpertDown;
        if (name.find("shared_expert_gate.weight") != std::string::npos) return WeightRole::SharedExpertGate;
        if (name.find("shared_expert_up.weight") != std::string::npos) return WeightRole::SharedExpertUp;
        if (name.find("shared_expert_down.weight") != std::string::npos) return WeightRole::SharedExpertDown;
        if (name.find("moe_gate.weight") != std::string::npos || name.find("router") != std::string::npos)
            return WeightRole::MoERouter;
        if (name.find("ffn_gate.weight") != std::string::npos) return WeightRole::FFNGate;
        if (name.find("ffn_up.weight") != std::string::npos) return WeightRole::FFNUp;
        if (name.find("ffn_down.weight") != std::string::npos) return WeightRole::FFNDown;
        if (name.find("norm.weight") != std::string::npos) return WeightRole::Norm;
        if (name.find("bias") != std::string::npos) return WeightRole::Bias;
        return WeightRole::Other;
    }

    int inferWeightLayer(const std::string &name)
    {
        const std::string prefix = "blk.";
        const auto pos = name.find(prefix);
        if (pos == std::string::npos)
            return -1;
        size_t start = pos + prefix.size();
        size_t end = start;
        while (end < name.size() && name[end] >= '0' && name[end] <= '9')
            ++end;
        if (end == start)
            return -1;
        return std::stoi(name.substr(start, end - start));
    }

    int inferWeightExpert(const std::string &name)
    {
        const std::string marker = ".experts.";
        const auto pos = name.find(marker);
        if (pos == std::string::npos)
            return -1;
        size_t start = pos + marker.size();
        size_t end = start;
        while (end < name.size() && name[end] >= '0' && name[end] <= '9')
            ++end;
        if (end == start)
            return -1;
        return std::stoi(name.substr(start, end - start));
    }

    uint64_t stableWeightLogicalId(const std::string &canonical_name)
    {
        return static_cast<uint64_t>(std::hash<std::string>{}(canonical_name));
    }

    WeightIdentity makeSourceWeightIdentity(
        const std::string &canonical_name,
        ModelContextId model_id,
        uint64_t instance_id)
    {
        WeightIdentity identity;
        identity.model_id = model_id;
        identity.logical_id = stableWeightLogicalId(canonical_name);
        identity.instance_id = instance_id;
        identity.canonical_name = canonical_name;
        identity.role = inferWeightRole(canonical_name);
        identity.derivation = WeightDerivationKind::Source;
        identity.layer = inferWeightLayer(canonical_name);
        identity.expert = inferWeightExpert(canonical_name);
        return identity;
    }
}
