/**
 * @file NemoChonkBufferLayout.cpp
 * @brief Shared, overflow-checked arena declarations for NemoChonk megakernels.
 */
#include "NemoChonkBufferLayout.h"
#include "NemoChonkConfig.h"
#include "../../kernels/nemochonk/NemoChonkMegakernelABI.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
    namespace
    {
        const std::vector<NemoChonkBufferDeclaration> kDeclarations{
            {BufferId::NEMOCHONK_EMBEDDING_ROWS, {"nemochonk_embedding_rows", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_STREAMS, {"nemochonk_streams", {"seq_len", "3", "d_model"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_SHORTCUT, {"nemochonk_shortcut", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_MIXER_OUT, {"nemochonk_mixer_out", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_MOE_FUSED_AR, {"nemochonk_moe_fused_ar", {"seq_len", "nemochonk_fused_ar_width"}, "fp32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_MTP_STREAMS, {"nemochonk_mtp_streams", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_MEGAKERNEL_SCRATCH, {"nemochonk_megakernel_scratch", {"nemochonk_scratch_words"}, "int32", BufferSemantic::Scratch}},
            {BufferId::NEMOCHONK_GDP_CONV_STATE, {"nemochonk_gdp_conv_state", {"nemochonk_gdp_layers", "3", "nemochonk_gdp_local_channels"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_GDP_RECURRENCE_STATE, {"nemochonk_gdp_recurrence_state", {"nemochonk_gdp_layers", "nemochonk_gdp_local_heads", "128", "64"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_GDP_CONV_SNAPSHOT, {"nemochonk_gdp_conv_snapshot", {"nemochonk_gdp_layers", "nemochonk_gdp_snapshot_slots", "3", "nemochonk_gdp_local_channels"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_GDP_STATE_SNAPSHOT, {"nemochonk_gdp_state_snapshot", {"nemochonk_gdp_layers", "nemochonk_gdp_snapshot_slots", "nemochonk_gdp_local_heads", "128", "64"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_MQA_K_CACHE, {"nemochonk_mqa_k_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "256"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_MQA_V_CACHE, {"nemochonk_mqa_v_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "256"}, "fp32", BufferSemantic::InOut}},
            {BufferId::NEMOCHONK_IDX_K_CACHE, {"nemochonk_idx_k_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "128"}, "fp32", BufferSemantic::InOut}},
        };

        std::size_t computeMaxScratchBytes(const NemoChonkConfig &cfg, int tp_size, int max_seq_len, int max_rows)
        {
            const int tp = std::max(1, tp_size);
            const int H = static_cast<int>(cfg.activations().compute);
            const int h_local = std::max(1, static_cast<int>(cfg.gdp().num_heads) / tp);
            const int qh_local = std::max(1, static_cast<int>(cfg.mqa().query_heads) / tp);
            const int F_dense = std::max(1, static_cast<int>(cfg.moe().dense_intermediate) / tp);
            const int F_sh = std::max(1, static_cast<int>(cfg.moe().expert_intermediate) / tp);
            const int F_exp = static_cast<int>(cfg.moe().expert_intermediate);

            std::size_t bytes = 0;
            bytes = std::max(bytes, nemochonk::gdpScratchBytes(max_rows, H, h_local,
                                                               static_cast<int>(cfg.gdp().key_head_dim),
                                                               static_cast<int>(cfg.gdp().value_head_dim)));
            bytes = std::max(bytes, nemochonk::mqaDsaScratchBytes(max_rows, H, qh_local,
                                                                  static_cast<int>(cfg.mqa().head_dim),
                                                                  static_cast<int>(cfg.mqa().indexer_heads),
                                                                  static_cast<int>(cfg.mqa().indexer_dim),
                                                                  max_seq_len,
                                                                  static_cast<int>(cfg.mqa().indexer_top_k)));
            bytes = std::max(bytes, nemochonk::ffnMoeScratchBytes(max_rows, H, true, F_sh,
                                                                  static_cast<int>(cfg.moe().latent_dim),
                                                                  static_cast<int>(cfg.moe().expert_count),
                                                                  static_cast<int>(cfg.moe().top_k),
                                                                  F_exp));
            bytes = std::max(bytes, nemochonk::ffnMoeScratchBytes(max_rows, H, false, F_dense,
                                                                  0, 0, 0, 0));
            bytes = std::max(bytes, nemochonk::headMtpScratchBytes(max_rows, H,
                                                                   static_cast<int>(cfg.moe().latent_dim)));
            return std::max<std::size_t>(bytes, 4096u);
        }
    } // namespace

    std::span<const NemoChonkBufferDeclaration> nemoChonkBufferDeclarations()
    {
        return kDeclarations;
    }

    void applyNemoChonkBufferLayout(GraphSchema &schema, const GraphConfig &model)
    {
        if (!model.nemochonk)
            throw std::invalid_argument("applyNemoChonkBufferLayout requires model.nemochonk");
        for (const auto &decl : kDeclarations)
        {
            const auto it = std::find_if(schema.layer_buffers.begin(), schema.layer_buffers.end(),
                                         [&](const BufferSpec &b) { return b.name == decl.spec.name; });
            if (it == schema.layer_buffers.end())
                schema.layer_buffers.push_back(decl.spec);
        }
    }

    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const GraphConfig &model, int max_rows)
    {
        if (!model.nemochonk)
            throw std::invalid_argument("applyNemoChonkBufferGeometry requires model.nemochonk");
        const auto &cfg = *model.nemochonk;
        const int tp = std::max(1, model.tp_ctx ? model.tp_ctx->degree() : 1);
        const int h_local = std::max(1, static_cast<int>(cfg.gdp().num_heads) / tp);
        const int local_ch = h_local * (static_cast<int>(cfg.gdp().key_head_dim) +
                                        3 * (static_cast<int>(cfg.gdp().key_head_dim) + static_cast<int>(cfg.gdp().value_head_dim)));
        const int max_ctx = std::max(1, model.max_seq_len);
        const int rows = std::max(1, max_rows);

        int num_gdp = 0;
        int num_mqa = 0;
        const int first = model.pp_layer_offset;
        const int end = std::min<int>(first + model.n_layers, static_cast<int>(cfg.mainLayers()));
        for (int l = first; l < end; ++l)
        {
            if (cfg.isGDPLayer(static_cast<uint32_t>(l)))
                ++num_gdp;
            else
                ++num_mqa;
        }
        const std::size_t scratch_bytes = computeMaxScratchBytes(cfg, tp, max_ctx, rows);
        const std::size_t scratch_words = (scratch_bytes + sizeof(std::int32_t) - 1) / sizeof(std::int32_t);

        resolver.custom_formulas["nemochonk_fused_ar_width"] =
            static_cast<std::size_t>(cfg.activations().compute + cfg.moe().latent_dim);
        resolver.custom_formulas["nemochonk_scratch_words"] = scratch_words;
        resolver.custom_formulas["nemochonk_gdp_layers"] = static_cast<std::size_t>(std::max(1, num_gdp));
        resolver.custom_formulas["nemochonk_gdp_snapshot_slots"] = static_cast<std::size_t>(nemoChonkGDPSnapshotSlots(model.mtp));
        resolver.custom_formulas["nemochonk_gdp_local_heads"] = static_cast<std::size_t>(h_local);
        resolver.custom_formulas["nemochonk_gdp_local_channels"] = static_cast<std::size_t>(local_ch);
        resolver.custom_formulas["nemochonk_mqa_cache_layers"] = static_cast<std::size_t>(std::max(1, num_mqa + 1)); // +1 slot for blk.40 MTP
        resolver.custom_formulas["nemochonk_max_seq_len"] = static_cast<std::size_t>(max_ctx);

        for (const auto &decl : kDeclarations)
            resolver.buffer_name_to_id[decl.spec.name] = decl.id;
    }

    std::size_t estimateNemoChonkArenaBytes(const NemoChonkConfig &cfg, int tp_size, int max_seq_len, int max_rows, bool has_mtp)
    {
        const int tp = std::max(1, tp_size);
        const std::size_t H = cfg.activations().compute;
        const std::size_t D = cfg.moe().latent_dim;
        const std::size_t h_local = std::max<std::size_t>(1, cfg.gdp().num_heads / tp);
        const std::size_t local_ch = h_local * (cfg.gdp().key_head_dim + 3 * (cfg.gdp().key_head_dim + cfg.gdp().value_head_dim));
        const std::size_t num_gdp = cfg.gdpLayers().size();
        const std::size_t num_mqa = cfg.mqaLayers().size() + (has_mtp ? 1u : 0u);
        const std::size_t rows = static_cast<std::size_t>(std::max(1, max_rows));
        const std::size_t ctx = static_cast<std::size_t>(std::max(1, max_seq_len));

        std::size_t total = 0;
        total += rows * (H + 3 * H + H + H + (H + D) + H) * sizeof(float);
        total += computeMaxScratchBytes(cfg, tp, static_cast<int>(ctx), static_cast<int>(rows));
        const std::size_t gdp_state_bytes =
            num_gdp * (3 * local_ch + h_local * cfg.gdp().key_head_dim * cfg.gdp().value_head_dim) * sizeof(float);
        total += gdp_state_bytes * (1u + (has_mtp ? 16u : 1u));
        total += num_mqa * ctx * (2 * cfg.mqa().head_dim + cfg.mqa().indexer_dim) * sizeof(float);
        return total;
    }

} // namespace llaminar2
