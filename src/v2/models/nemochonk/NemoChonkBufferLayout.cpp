/**
 * @file NemoChonkBufferLayout.cpp
 * @brief Shared, overflow-checked arena declarations for NemoChonk megakernels.
 */
#include "NemoChonkBufferLayout.h"
#include "NemoChonkBufferId.h"
#include "NemoChonkConfig.h"
#include "NemoChonkGraphExtension.h"
#include "../../kernels/nemochonk/NemoChonkMegakernelABI.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
    namespace
    {
        const std::vector<NemoChonkBufferDeclaration> kDeclarations{
            {nemochonk::NEMOCHONK_EMBEDDING_ROWS, {"nemochonk_embedding_rows", {"1", "1"}, "fp32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_STREAMS, {"nemochonk_streams", {"seq_len", "3", "d_model"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_SHORTCUT, {"nemochonk_shortcut", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_MIXER_OUT, {"nemochonk_mixer_out", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_MOE_FUSED_AR, {"nemochonk_moe_fused_ar", {"seq_len", "nemochonk_fused_ar_width"}, "fp32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_MTP_STREAMS, {"nemochonk_mtp_streams", {"1", "1"}, "fp32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH, {"nemochonk_megakernel_scratch", {"nemochonk_scratch_words"}, "int32", BufferSemantic::Scratch}},
            {nemochonk::NEMOCHONK_GDP_CONV_STATE, {"nemochonk_gdp_conv_state", {"nemochonk_gdp_bank_layers", "3", "nemochonk_gdp_local_channels"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_GDP_RECURRENCE_STATE, {"nemochonk_gdp_recurrence_state", {"nemochonk_gdp_bank_layers", "nemochonk_gdp_local_heads", "128", "64"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_GDP_CONV_SNAPSHOT, {"nemochonk_gdp_conv_snapshot", {"nemochonk_gdp_layers", "nemochonk_gdp_snapshot_slots", "3", "nemochonk_gdp_local_channels"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_GDP_STATE_SNAPSHOT, {"nemochonk_gdp_state_snapshot", {"nemochonk_gdp_layers", "nemochonk_gdp_snapshot_slots", "nemochonk_gdp_local_heads", "128", "64"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_MQA_K_CACHE, {"nemochonk_mqa_k_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "256"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_MQA_V_CACHE, {"nemochonk_mqa_v_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "256"}, "fp32", BufferSemantic::InOut}},
            {nemochonk::NEMOCHONK_IDX_K_CACHE, {"nemochonk_idx_k_cache", {"nemochonk_mqa_cache_layers", "nemochonk_max_seq_len", "128"}, "fp32", BufferSemantic::InOut}},
        };

        std::size_t maxScratchBytes(const NemoChonkMemoryGeometry &model, const NemoChonkBufferDimensions &dims)
        {
            const int H = static_cast<int>(model.hidden), rows = std::max(1, dims.rows);
            const auto shard = [&](std::uint32_t width) { return std::max(1, static_cast<int>(width) / std::max(1, dims.shards)); };
            const int experts = static_cast<int>(model.expert_width);
            return std::max({
                nemochonk::gdpScratchBytes(rows, H, shard(model.gdp_heads), static_cast<int>(model.gdp_key_dim),
                                           static_cast<int>(model.gdp_value_dim)),
                nemochonk::mqaDsaScratchBytes(rows, H, shard(model.query_heads), static_cast<int>(model.head_dim),
                                              static_cast<int>(model.index_heads), static_cast<int>(model.index_dim),
                                              std::max(1, dims.context_tokens), static_cast<int>(model.index_top_k)),
                nemochonk::ffnMoeScratchBytes(rows, H, true, shard(model.expert_width), static_cast<int>(model.latent),
                                              static_cast<int>(model.experts), static_cast<int>(model.experts_used), experts),
                nemochonk::ffnMoeScratchBytes(rows, H, false, shard(model.dense_width), 0, 0, 0, 0),
                nemochonk::headMtpScratchBytes(rows, H, static_cast<int>(model.latent)),
                std::size_t{4096}});
        }
    } // namespace

    std::span<const NemoChonkBufferDeclaration> nemoChonkBufferDeclarations()
    {
        return kDeclarations;
    }

    NemoChonkMemoryGeometry NemoChonkMemoryGeometry::fromConfig(const NemoChonkConfig &config)
    {
        return {
            .hidden = config.activations().compute, .latent = config.moe().latent_dim,
            .gdp_heads = config.gdp().num_heads, .gdp_key_dim = config.gdp().key_head_dim,
            .gdp_value_dim = config.gdp().value_head_dim, .query_heads = config.mqa().query_heads,
            .head_dim = config.mqa().head_dim, .index_heads = config.mqa().indexer_heads,
            .index_dim = config.mqa().indexer_dim, .index_top_k = config.mqa().indexer_top_k,
            .experts = config.moe().expert_count, .experts_used = config.moe().top_k,
            .expert_width = config.moe().expert_intermediate, .dense_width = config.moe().dense_intermediate,
            .gdp_layers = static_cast<uint32_t>(config.gdpLayers().size()),
            .mqa_layers = static_cast<uint32_t>(config.mqaLayers().size())};
    }

    ModelServingState NemoChonkMemoryGeometry::servingState() const
    {
        const KVPageSection keys_values{.row_bytes = 2 * head_dim * sizeof(float)};
        const KVPageSection index{.row_bytes = index_dim * sizeof(float)};
        ModelServingState state{.predictor = {keys_values, index}};
        for (uint32_t layer = 0; layer < mqa_layers; ++layer)
            state.sections.insert(state.sections.end(), {keys_values, index});
        for (uint32_t layer = 0; layer < gdp_layers; ++layer)
            state.regions.insert(state.regions.end(),
                {3 * convolutionChannels(gdp_heads), std::size_t{gdp_heads} * gdp_key_dim * gdp_value_dim});
        return state;
    }

    void applyNemoChonkBufferLayout(GraphSchema &schema)
    {
        for (const auto &decl : kDeclarations)
        {
            const auto it = std::find_if(schema.layer_buffers.begin(), schema.layer_buffers.end(),
                                         [&](const BufferSpec &b) { return b.name == decl.spec.name; });
            if (it == schema.layer_buffers.end())
                schema.layer_buffers.push_back(decl.spec);
        }
    }

    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const NemoChonkMemoryGeometry &model,
                                      const NemoChonkBufferDimensions &dims)
    {
        const auto heads = std::max<std::size_t>(1, model.gdp_heads / static_cast<std::size_t>(std::max(1, dims.shards)));
        const auto layers = [](int count) { return static_cast<std::size_t>(std::max(1, count)); };
        auto &formulas = resolver.custom_formulas;
        formulas["nemochonk_fused_ar_width"] = model.hidden + model.latent;
        formulas["nemochonk_scratch_words"] =
            (maxScratchBytes(model, dims) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t);
        formulas["nemochonk_gdp_layers"] = layers(dims.gdp_layers);
        formulas["nemochonk_gdp_bank_layers"] = dims.paged_state ? 1 : layers(dims.gdp_layers);
        formulas["nemochonk_gdp_snapshot_slots"] = static_cast<std::size_t>(dims.snapshot_slots);
        formulas["nemochonk_gdp_local_heads"] = heads;
        formulas["nemochonk_gdp_local_channels"] = model.convolutionChannels(heads);
        formulas["nemochonk_mqa_cache_layers"] = dims.paged_state ? 1 : layers(dims.mqa_layers + 1); // One for the predictor.
        formulas["nemochonk_max_seq_len"] = dims.paged_state ? 1 : layers(dims.context_tokens);
        for (const auto &decl : kDeclarations)
            resolver.buffer_name_to_id[decl.spec.name] = decl.id;
    }

    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const GraphConfig &model, int max_rows)
    {
        const auto &nc_cfg = nemochonk::config(model);
        if (!nc_cfg)
            throw std::invalid_argument("applyNemoChonkBufferGeometry requires nemochonk::config(model)");
        const auto &cfg = *nc_cfg;
        NemoChonkBufferDimensions dims{.shards = std::max(1, model.tp_ctx ? model.tp_ctx->degree() : 1),
            .context_tokens = model.max_seq_len, .rows = max_rows,
            .snapshot_slots = nemoChonkGDPSnapshotSlots(model.mtp), .paged_state = model.paged_serving_state};
        const int end = std::min<int>(model.pp_layer_offset + model.n_layers, static_cast<int>(cfg.mainLayers()));
        for (int layer = model.pp_layer_offset; layer < end; ++layer)
            ++(cfg.isGDPLayer(static_cast<uint32_t>(layer)) ? dims.gdp_layers : dims.mqa_layers);
        applyNemoChonkBufferGeometry(resolver, NemoChonkMemoryGeometry::fromConfig(cfg), dims);
    }

} // namespace llaminar2
