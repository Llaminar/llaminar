/**
 * @file PersistentStateMemoryEstimator.cpp
 * @brief Implements exact full-attention, GDN, and stage-owned MTP state sizing.
 *
 * The role is compiled from the same terminal ownership as live construction.
 * Followers contribute rollback for their own main layers, never predictor
 * storage. These are typed BOM contributions, not an independent live ledger.
 */

#include "planning/PersistentStateMemoryEstimator.h"

#include "execution/mtp/MTPCheckpointPolicy.h"
#include "kernels/HybridGDNStateGeometry.h"
#include "kernels/DeviceSequenceStateGeometry.h"
#include "kernels/qwen4exp/Qwen4ExpCheckpointGeometry.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "planning/KVCacheMemoryEstimator.h"
#include "planning/ModelMemoryProfile.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace llaminar2
{
    namespace
    {
        /** @brief Reject byte-count overflow before producing an admission contribution. */
        [[nodiscard]] std::size_t checkedAdd(
            std::size_t left,
            std::size_t right,
            const char *what)
        {
            if (right > std::numeric_limits<std::size_t>::max() - left)
            {
                throw std::overflow_error(
                    std::string("Persistent-state ") + what +
                    " overflows size_t");
            }
            return left + right;
        }

        /** @brief Check an exact layer's tensor directory for an architecture marker. */
        bool layerHasTensor(
            const ModelMemoryProfile &profile,
            int layer,
            std::string_view fragment)
        {
            return std::any_of(
                profile.tensors.begin(),
                profile.tensors.end(),
                [&](const TensorSizeInfo &tensor)
                {
                    return tensor.layer_index == layer &&
                           tensor.name.find(fragment) != std::string::npos;
                });
        }

        /** @brief Prefer concrete tensor geometry to the model's periodic layer map. */
        LayerStateKind classifyLayer(
            const ModelMemoryProfile &profile,
            int layer)
        {
            // DeepSeek-V4: raw window, compressor state and compressed/indexer
            // pools are model arena banks; the cache keeps only the frontier.
            if (deepseek4::memoryGeometry(profile))
                return LayerStateKind::ModelOwned;
            if (qwen4exp::memoryGeometry(profile))
                return qwen4exp::layerKind(profile, layer) == Qwen4ExpLayerKind::GDN
                    ? LayerStateKind::GDN : LayerStateKind::FullAttention;
            if (layerHasTensor(profile, layer, ".attn_qkv.weight"))
                return LayerStateKind::GDN;
            if (layerHasTensor(profile, layer, ".attn_q.weight") ||
                layerHasTensor(profile, layer, ".attn_k.weight") ||
                layerHasTensor(profile, layer, ".attn_v.weight") ||
                layerHasTensor(profile, layer, ".attn_output.weight"))
            {
                return LayerStateKind::FullAttention;
            }
            if (profile.full_attention_interval > 0 &&
                (layer + 1) % profile.full_attention_interval != 0)
            {
                return LayerStateKind::GDN;
            }
            return LayerStateKind::FullAttention;
        }

    } // namespace

    bool PersistentStateMemoryEstimator::isFullAttentionLayer(
        const ModelMemoryProfile &profile, int layer)
    {
        if (layer < 0 || layer >= profile.totalLayerCount())
            throw std::invalid_argument("KV layer classification index is outside the model");
        return layerStateKind(profile, layer) == LayerStateKind::FullAttention;
    }

    LayerStateKind PersistentStateMemoryEstimator::layerStateKind(
        const ModelMemoryProfile &profile, int layer)
    {
        if (layer < 0 || layer >= profile.totalLayerCount())
            throw std::invalid_argument("Layer state classification index is outside the model");
        return classifyLayer(profile, layer);
    }

    PersistentStateEstimate PersistentStateMemoryEstimator::estimate(
        const ModelMemoryProfile &profile,
        DeviceId device,
        int batch_size,
        int max_seq_len,
        int main_local_kv_heads,
        int mtp_local_kv_heads,
        int local_query_head_start,
        int local_query_heads,
        int first_layer,
        int last_layer,
        const std::string &kv_precision,
        MTPStateRole mtp_role,
        bool retain_distinct_full_gdn_bank)
    {
        if (mtp_role != MTPStateRole::Disabled &&
            mtp_role != MTPStateRole::MainModelFollower &&
            mtp_role != MTPStateRole::PredictorOwner)
            throw std::invalid_argument("Unknown MTP persistent-state ownership role");
        PersistentStateEstimate result;
        // A main-model PP slice still uses the hybrid factory when its model
        // has a GDN layer map, even when this particular slice contains only
        // FA layers. The shifted predictor is a separate attention-only cache.
        // Model-owned attention state uses the frontier-only hybrid cache.
        result.main_kv_family =
            (profile.gdn_conv_kernel_size > 0 && profile.gdn_state_size > 0 &&
             profile.full_attention_interval > 0) || deepseek4::memoryGeometry(profile)
                ? KVCacheFamily::Hybrid : KVCacheFamily::AttentionOnly;
        const int main_layer_count =
            profile.mainLayerCount();
        const int first_main_layer =
            std::clamp(first_layer, 0, main_layer_count);
        const int requested_last =
            last_layer >= 0 ? last_layer : main_layer_count - 1;
        const int last_main_layer =
            std::min(requested_last, main_layer_count - 1);

        for (int layer = first_main_layer;
             layer <= last_main_layer;
             ++layer)
        {
            switch (layerStateKind(profile, layer))
            {
            case LayerStateKind::FullAttention: ++result.main_full_attention_layers; break;
            case LayerStateKind::GDN: ++result.main_gdn_layers; break;
            case LayerStateKind::ModelOwned: ++result.main_model_owned_layers; break;
            }
        }

        if (mtp_role == MTPStateRole::PredictorOwner)
        {
            for (int layer = main_layer_count;
                 layer < profile.totalLayerCount();
                 ++layer)
            {
                switch (layerStateKind(profile, layer))
                {
                case LayerStateKind::FullAttention: ++result.mtp_full_attention_layers; break;
                case LayerStateKind::GDN: ++result.mtp_gdn_layers; break;
                case LayerStateKind::ModelOwned:
                    throw std::invalid_argument("Model-owned attention state has no shifted MTP predictor cache");
                }
            }
        }

        if (first_main_layer <= last_main_layer)
            result.main_sparse_attention_layers = profile.sparseLayerCount(first_main_layer, last_main_layer);
        if (mtp_role == MTPStateRole::PredictorOwner && main_layer_count < profile.totalLayerCount())
            result.mtp_sparse_attention_layers = profile.sparseLayerCount(main_layer_count, profile.totalLayerCount() - 1);

        /*
         * Runtime owns committed and shifted KV as distinct cache objects.
         * Price those objects independently: a replicated predictor can own
         * every KV head beside a sharded main cache, and cache-local metadata
         * must follow the geometry of its actual owner.
         */
        result.main_kv_cache_bytes = KVCacheMemoryEstimator::estimate(
            result.main_kv_family,
            result.main_full_attention_layers,
            batch_size,
            max_seq_len,
            main_local_kv_heads,
            profile.head_dim,
            kv_precision,
            device);
        result.mtp_kv_cache_bytes = KVCacheMemoryEstimator::estimate(
            result.mtp_full_attention_layers > 0
                ? result.main_kv_family
                : KVCacheFamily::AttentionOnly,
            result.mtp_full_attention_layers,
            batch_size,
            max_seq_len,
            mtp_local_kv_heads,
            profile.head_dim,
            kv_precision,
            device);
        result.kv_cache_bytes = checkedAdd(
            result.main_kv_cache_bytes,
            result.mtp_kv_cache_bytes,
            "main plus shifted KV-cache bytes");

        HybridGDNStateGeometry geometry;
        const int resident_gdn_layers =
            result.main_gdn_layers + result.mtp_gdn_layers;
        if (resident_gdn_layers > 0)
        {
            geometry = HybridGDNStateGeometry::resolve(
                profile.n_heads,
                local_query_head_start,
                local_query_heads,
                profile.gdn_group_count,
                profile.gdn_time_step_rank,
                profile.gdn_state_size,
                profile.gdn_inner_size,
                profile.gdn_conv_kernel_size,
                GDNRecurrenceStateLayout::KeyMajorValueContiguous,
                retain_distinct_full_gdn_bank);
            if (device.is_gpu())
            {
                result.live_recurrent_state_bytes =
                    geometry.deviceArenaBytes(
                        resident_gdn_layers,
                        batch_size);
                result.prefix_hybrid_device_state_bytes =
                    geometry.deviceSerializedPayloadBytes(
                        result.main_gdn_layers);
            }
            else
            {
                result.live_recurrent_state_bytes =
                    geometry.localPayloadBytes(resident_gdn_layers);
            }
        }

        // Every speculative main-model participant must be able to roll back
        // rejected verifier rows, even when the predictor lives on another stage.
        if (mtp_role != MTPStateRole::Disabled)
        {
            const auto checkpointPayloadBytes =
                [&](int gdn_layers)
                {
                    return device.is_gpu()
                               ? geometry.deviceSerializedPayloadBytes(
                                     gdn_layers)
                               : geometry.localPayloadBytes(gdn_layers);
                };
            const auto *qfn_geom = qwen4exp::memoryGeometry(profile);
            const size_t terminal_width = qfn_geom
                ? qfn_geom->residual_width : static_cast<size_t>(std::max(0, profile.d_model));
            const size_t main_payload_bytes = checkedAdd(
                checkpointPayloadBytes(result.main_gdn_layers), terminal_width * sizeof(float),
                "terminal residual checkpoint");
            const size_t shifted_payload_bytes =
                checkpointPayloadBytes(result.mtp_gdn_layers);
            result.checkpoint_state_bytes =
                kMTPConcurrentLiveCheckpointSets *
                (main_payload_bytes + shifted_payload_bytes);

            if (!device.is_gpu() && qfn_geom)
            {
                const auto &qfn = *qfn_geom;
                const bool owns_ple = first_main_layer <= static_cast<int>(qfn.ple_decoder_layer) &&
                    static_cast<int>(qfn.ple_decoder_layer) <= last_main_layer;
                // The CPU rollback pool borrows the same number of admitted
                // concurrent sets as GDN. Each set has one small accepted
                // endpoint per concrete cache, independent of batch capacity.
                const size_t auxiliary = checkedAdd(
                    qwen4exp::Qwen4ExpCheckpointGeometry::capacity(result.main_sparse_attention_layers,
                        owns_ple ? qfn.residual_width : 0),
                    qwen4exp::Qwen4ExpCheckpointGeometry::capacity(result.mtp_sparse_attention_layers, 0),
                    "CPU auxiliary checkpoint");
                result.checkpoint_state_bytes = checkedAdd(result.checkpoint_state_bytes,
                    kMTPConcurrentLiveCheckpointSets * auxiliary, "CPU auxiliary rollback sets");
            }
            if (!device.is_gpu() && profile.architecture == "nemochonk")
            {
                const int tp = std::max(1, (local_query_heads > 0 && profile.n_heads > 0)
                                               ? (profile.n_heads / local_query_heads)
                                               : 1);
                const int gdp_heads = profile.gdn_group_count > 0 ? profile.gdn_group_count : 24;
                const int gdp_dk = profile.gdn_state_size > 0 ? profile.gdn_state_size : 128;
                const int gdp_dv = (profile.gdn_inner_size > 0 && gdp_heads > 0)
                                       ? std::max(1, profile.gdn_inner_size / gdp_heads)
                                       : 64;
                const int h_local = std::max(1, gdp_heads / tp);
                const size_t local_ch = static_cast<size_t>(h_local) *
                                        static_cast<size_t>(gdp_dk + 3 * (gdp_dk + gdp_dv));
                int num_gdp = 0;
                for (int layer = first_main_layer; layer <= last_main_layer; ++layer)
                {
                    if (layerHasTensor(profile, layer, ".ssm_a.weight"))
                        ++num_gdp;
                }
                const size_t gdp_layers = static_cast<size_t>(std::max(1, num_gdp));
                const size_t conv_bytes = gdp_layers * 3u * local_ch * sizeof(float);
                const size_t rec_bytes = gdp_layers * static_cast<size_t>(h_local) *
                                         static_cast<size_t>(gdp_dk) * static_cast<size_t>(gdp_dv) * sizeof(float);
                const size_t auxiliary = checkedAdd(conv_bytes, rec_bytes, "NemoChonk CPU auxiliary checkpoint");
                result.checkpoint_state_bytes = checkedAdd(
                    result.checkpoint_state_bytes,
                    kMTPConcurrentLiveCheckpointSets * auxiliary,
                    "NemoChonk CPU auxiliary rollback sets");
            }

            if (device.is_gpu())
            {
                // Match each concrete cache's metadata shape, including the
                // recurrent-only frontier. Absent predictor caches have no
                // allocation and therefore contribute nothing.
                size_t main_metadata =
                    DeviceSequenceStateGeometry(
                        result.main_full_attention_layers).checkpointBytes();
                size_t shifted_metadata =
                    result.mtp_full_attention_layers + result.mtp_gdn_layers > 0
                        ? DeviceSequenceStateGeometry(
                              result.mtp_full_attention_layers).checkpointBytes()
                        : 0;
                if (qfn_geom)
                {
                    const auto &qfn = *qfn_geom;
                    const bool owns_ple = first_main_layer <= static_cast<int>(qfn.ple_decoder_layer) &&
                        static_cast<int>(qfn.ple_decoder_layer) <= last_main_layer;
                    // Cache-owned opaque snapshots append only raw tails and
                    // lexical histories to canonical sequence metadata. Pool
                    // capacity lives in the admitted activation inventory.
                    main_metadata = checkedAdd(main_metadata,
                        qwen4exp::Qwen4ExpCheckpointGeometry::capacity(result.main_sparse_attention_layers,
                            owns_ple ? qfn.residual_width : 0), "main auxiliary checkpoint");
                    shifted_metadata = checkedAdd(shifted_metadata,
                        qwen4exp::Qwen4ExpCheckpointGeometry::capacity(result.mtp_sparse_attention_layers, 0),
                        "shifted auxiliary checkpoint");
                }
                result.sequence_metadata_bytes =
                    kMTPConcurrentLiveCheckpointSets *
                        (main_metadata + shifted_metadata) +
                    static_cast<size_t>(std::max(1, batch_size)) *
                        main_metadata;
            }
        }

        return result;
    }
}
