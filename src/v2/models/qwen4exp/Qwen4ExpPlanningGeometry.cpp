/**
 * @file Qwen4ExpPlanningGeometry.cpp
 * @brief Qwen4Exp (Flash Next) planning geometry validation, GGUF extraction, and wire codec.
 */
#include "Qwen4ExpMemoryGeometry.h"
#include "Qwen4ExpConfig.h"
#include "Qwen4ExpPublishedGeometry.h"
#include "Qwen4ExpSidecarManifest.h"
#include "../../kernels/common/SparseQueryExecutionProgram.h"
#include "../../loaders/ModelLoader.h"
#include "../../loaders/PredictorQ4_0Repack.h"
#include "../../loaders/PreparedWeightRepresentationContract.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <ranges>
#include <stdexcept>

namespace llaminar2
{
    SparseServingState Qwen4ExpMemoryGeometry::servingState(int main_layers) const
    {
        const auto row = std::size_t{indexer_key_heads} * indexer_head_dimension;
        const auto sparse = static_cast<std::size_t>(std::ranges::count_if(
            sparse_decoder_layers,
            [&](auto layer) { return static_cast<int>(layer) < main_layers; }));
        return {.index = {.row_bytes = row * sizeof(float),
                          .row_tokens = static_cast<int>(compression_ratio)},
                .arena_floats = sparse * compression_ratio * row + ple_hash_history_tokens +
                                std::size_t{ple_convolution_history} * residual_width};
    }

    Qwen4ExpMemoryGeometry Qwen4ExpMemoryGeometry::fromConfig(const Qwen4ExpConfig &config)
    {
        const auto &qsa = config.sparseAttention();
        const auto &ple = config.ngrams();
        Qwen4ExpMemoryGeometry geometry{
            .residual_width = config.activations().trunk,
            .terminal_head_width = config.activations().terminal_head,
            .residual_branches = config.hyperConnections().branches,
            .residual_gate_rank = config.hyperConnections().gate_rank,
            .indexer_query_heads = qsa.indexer_query_heads,
            .indexer_key_heads = qsa.indexer_key_heads,
            .indexer_head_dimension = qsa.indexer_dimension,
            .compression_ratio = qsa.compression_ratio,
            .selected_token_budget = qsa.selected_token_budget,
            .maximum_selected_tokens = qsa.maximum_selected_tokens,
            .ple_decoder_layer = ple.decoder_layer,
            .ple_heads = ple.heads,
            .ple_row_elements = ple.row_elements,
            .ple_convolution_kernel = ple.convolution_kernel,
            .ple_convolution_dilation = ple.convolution_dilation,
            .ple_convolution_history = ple.convolution_history,
            .ple_hash_history_tokens = ple.maximum_order - 1,
            .ple_table_gguf_type = static_cast<uint32_t>(ple.table.type),
            .ple_table_rows = ple.table.dimensions[0],
            .ple_table_row_bytes = ple.row_bytes,
            .ple_table_native_bytes = ple.table.size_bytes,
            .ple_head_offsets = ple.head_offsets,
            .ple_head_vocab_sizes = ple.head_vocab_sizes};
        for (uint32_t layer = 0; layer < config.mixers().size(); ++layer)
            if (config.mixers()[layer] == Qwen4ExpMixer::SparseAttention)
                geometry.sparse_decoder_layers.push_back(layer);
        return geometry;
    }

    namespace qwen4exp
    {
        namespace
        {
            constexpr std::array<uint32_t Qwen4ExpMemoryGeometry::*, 18> kFlashNextFields{
                &Qwen4ExpMemoryGeometry::residual_width,
                &Qwen4ExpMemoryGeometry::terminal_head_width,
                &Qwen4ExpMemoryGeometry::residual_branches,
                &Qwen4ExpMemoryGeometry::residual_gate_rank,
                &Qwen4ExpMemoryGeometry::indexer_query_heads,
                &Qwen4ExpMemoryGeometry::indexer_key_heads,
                &Qwen4ExpMemoryGeometry::indexer_head_dimension,
                &Qwen4ExpMemoryGeometry::compression_ratio,
                &Qwen4ExpMemoryGeometry::selected_token_budget,
                &Qwen4ExpMemoryGeometry::maximum_selected_tokens,
                &Qwen4ExpMemoryGeometry::ple_decoder_layer,
                &Qwen4ExpMemoryGeometry::ple_heads,
                &Qwen4ExpMemoryGeometry::ple_row_elements,
                &Qwen4ExpMemoryGeometry::ple_convolution_kernel,
                &Qwen4ExpMemoryGeometry::ple_convolution_dilation,
                &Qwen4ExpMemoryGeometry::ple_convolution_history,
                &Qwen4ExpMemoryGeometry::ple_hash_history_tokens,
                &Qwen4ExpMemoryGeometry::ple_table_gguf_type,
            };

            template <typename T>
            void writeVal(std::vector<uint8_t> &buf, T value)
            {
                const auto *p = reinterpret_cast<const uint8_t *>(&value);
                buf.insert(buf.end(), p, p + sizeof(T));
            }

            template <typename T>
            T readVal(const uint8_t *&ptr, const uint8_t *end)
            {
                if (static_cast<size_t>(end - ptr) < sizeof(T))
                    throw std::runtime_error("ModelMemoryProfile deserialization: buffer underflow");
                T v;
                std::memcpy(&v, ptr, sizeof(T));
                ptr += sizeof(T);
                return v;
            }

            class Qwen4ExpPlanningGeometryCodec final : public IPlanningGeometryCodec
            {
            public:
                const char *architectureName() const noexcept override { return "qwen4exp"; }
                bool matchesArchitecture(const std::string &architecture) const override
                {
                    return architecture == "qwen4exp";
                }

                bool populateFromGGUF(const GGUFModel &model, ModelMemoryProfile &profile) const override
                {
                    const Qwen4ExpConfig config(model);
                    profile.n_layers = config.mainLayers();
                    profile.d_model = config.activations().compute;
                    profile.d_ff = config.experts().shared_intermediate;
                    profile.n_heads = config.sparseAttention().query_heads;
                    profile.n_kv_heads = config.sparseAttention().kv_heads;
                    profile.head_dim = config.sparseAttention().head_dimension;
                    profile.rope_dimension_count = static_cast<int>(config.sparseAttention().rotary_dimension);
                    profile.vocab_size = config.vocabularySize();
                    profile.max_seq_len = config.contextLength();
                    profile.expert_count = config.experts().count;
                    profile.expert_used_count = config.experts().selected;
                    profile.expert_feed_forward_length = config.experts().intermediate;
                    profile.expert_shared_feed_forward_length = config.experts().shared_intermediate;
                    profile.mtp_layer_count = config.predictorLayers();
                    profile.full_attention_interval = static_cast<int>(
                        model.metadata.at("qwen4exp.full_attention_interval").asUInt64Checked());
                    profile.gdn_conv_kernel_size = config.deltaNet().convolution_kernel;
                    profile.gdn_state_size = config.deltaNet().head_dimension;
                    profile.gdn_inner_size = config.deltaNet().value_width;
                    profile.gdn_group_count = config.deltaNet().key_heads;
                    profile.gdn_time_step_rank = config.deltaNet().value_heads;

                    auto pg = std::make_shared<Qwen4ExpPlanningGeometry>();
                    pg->geometry = Qwen4ExpMemoryGeometry::fromConfig(config);
                    if (config.predictorLayers())
                    {
                        pg->predictor = Qwen4ExpPredictorMetadata{
                            config.mainLayers(),
                            Qwen4ExpPredictorAttention::Sparse,
                            Qwen4ExpPredictorHiddenNorm::PerBranch,
                            Qwen4ExpPredictorSource::Inline};
                    }
                    profile.model_geometry = std::move(pg);
                    return true;
                }

                void applySidecarPredictor(
                    const GGUFModel &main,
                    const GGUFModel &predictor,
                    SharedPredictorMaterialization materialization,
                    bool predictor_repack_q4_0,
                    ModelMemoryProfile &profile,
                    const std::function<void(const GGUFTensorInfo &)> &append_tensor) const override
                {
                    const Qwen4ExpSidecarManifest manifest(main, predictor);
                    profile.mtp_layer_count = 1;
                    updatePlanningGeometry(profile, [&](Qwen4ExpPlanningGeometry &pg) {
                        pg.predictor = manifest.predictorMetadata();
                        if (manifest.attention() == Qwen4ExpPredictorAttention::Sparse)
                            pg.geometry.sparse_decoder_layers.push_back(manifest.sourceLayer());
                    });
                    if (materialization == SharedPredictorMaterialization::Active)
                    {
                        for (const auto &source : manifest.sources())
                        {
                            if (source.source == Qwen4ExpTensorSource::Predictor && source.consumed)
                            {
                                if (PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
                                        source.tensor.name,
                                        ggufToTensorType(source.tensor.type),
                                        source.consumed,
                                        predictor_repack_q4_0))
                                {
                                    GGUFTensorInfo repacked = source.tensor;
                                    uint64_t elements = 1;
                                    for (const auto dim : repacked.dimensions)
                                        elements *= dim;
                                    repacked.type = GGUFTensorType::Q4_0;
                                    repacked.size_bytes = predictorQ4_0ByteSize(static_cast<std::size_t>(elements));
                                    append_tensor(repacked);
                                }
                                else
                                {
                                    append_tensor(source.tensor);
                                }
                            }
                        }
                    }
                    profile.model_geometry->validate(profile);
                }

                void validateWithoutGeometry(const ModelMemoryProfile &profile) const override
                {
                    if (profile.architecture == "qwen4exp")
                        throw std::runtime_error("ModelMemoryProfile qwen4exp geometry identity is missing or foreign");
                }

                std::vector<uint8_t> serialize(const IModelPlanningGeometry &base) const override
                {
                    const auto *pg = dynamic_cast<const Qwen4ExpPlanningGeometry *>(&base);
                    if (!pg)
                        throw std::runtime_error("Qwen4Exp codec received foreign planning geometry");
                    std::vector<uint8_t> buf;
                    buf.reserve(256);
                    const auto &g = pg->geometry;
                    for (const auto field : kFlashNextFields)
                        writeVal<uint32_t>(buf, g.*field);
                    writeVal<uint64_t>(buf, g.ple_table_rows);
                    writeVal<uint64_t>(buf, g.ple_table_row_bytes);
                    writeVal<uint64_t>(buf, g.ple_table_native_bytes);
                    for (const auto *values : {&g.ple_head_offsets, &g.ple_head_vocab_sizes})
                    {
                        writeVal<uint32_t>(buf, static_cast<uint32_t>(values->size()));
                        for (const auto value : *values)
                            writeVal<uint64_t>(buf, value);
                    }
                    writeVal<uint32_t>(buf, static_cast<uint32_t>(g.sparse_decoder_layers.size()));
                    for (const auto layer : g.sparse_decoder_layers)
                        writeVal<uint32_t>(buf, layer);

                    writeVal<uint8_t>(buf, pg->predictor.has_value() ? 1u : 0u);
                    if (pg->predictor)
                    {
                        const auto &pred = *pg->predictor;
                        writeVal<uint32_t>(buf, pred.source_layer);
                        writeVal<uint8_t>(buf, static_cast<uint8_t>(pred.attention));
                        writeVal<uint8_t>(buf, static_cast<uint8_t>(pred.hidden_norm));
                        writeVal<uint8_t>(buf, static_cast<uint8_t>(pred.source));
                        writeVal<uint8_t>(buf, static_cast<uint8_t>(pred.cacheOrigin()));
                    }
                    return buf;
                }

                std::shared_ptr<const IModelPlanningGeometry> deserialize(
                    const uint8_t *data, size_t size, const ModelMemoryProfile &profile) const override
                {
                    const uint8_t *ptr = data;
                    const uint8_t *end = data + size;
                    auto pg = std::make_shared<Qwen4ExpPlanningGeometry>();
                    auto &g = pg->geometry;
                    for (const auto field : kFlashNextFields)
                        g.*field = readVal<uint32_t>(ptr, end);
                    g.ple_table_rows = readVal<uint64_t>(ptr, end);
                    g.ple_table_row_bytes = readVal<uint64_t>(ptr, end);
                    g.ple_table_native_bytes = readVal<uint64_t>(ptr, end);
                    for (auto *values : {&g.ple_head_offsets, &g.ple_head_vocab_sizes})
                    {
                        const auto count = readVal<uint32_t>(ptr, end);
                        if (count > 16u || static_cast<size_t>(end - ptr) / sizeof(uint64_t) < count)
                            throw std::runtime_error("ModelMemoryProfile deserialization: invalid qwen4exp head metadata extent");
                        values->reserve(count);
                        for (uint32_t h = 0; h < count; ++h)
                            values->push_back(readVal<uint64_t>(ptr, end));
                    }
                    const auto sparse_count = readVal<uint32_t>(ptr, end);
                    if (profile.n_layers < 0 || profile.mtp_layer_count < 0 ||
                        sparse_count > static_cast<uint64_t>(profile.n_layers) + static_cast<uint64_t>(profile.mtp_layer_count) ||
                        static_cast<size_t>(end - ptr) / sizeof(uint32_t) < sparse_count)
                        throw std::runtime_error("ModelMemoryProfile deserialization: invalid qwen4exp sparse layer extent");
                    g.sparse_decoder_layers.reserve(sparse_count);
                    for (uint32_t i = 0; i < sparse_count; ++i)
                        g.sparse_decoder_layers.push_back(readVal<uint32_t>(ptr, end));

                    const auto has_predictor = readVal<uint8_t>(ptr, end);
                    if (has_predictor > 1u)
                        throw std::runtime_error("ModelMemoryProfile deserialization: invalid predictor policy tag");
                    if (has_predictor == 1u)
                    {
                        const auto source_layer = readVal<uint32_t>(ptr, end);
                        const auto attention = readVal<uint8_t>(ptr, end);
                        const auto hidden_norm = readVal<uint8_t>(ptr, end);
                        const auto source = readVal<uint8_t>(ptr, end);
                        const auto cache_origin = readVal<uint8_t>(ptr, end);
                        if (attention > static_cast<uint8_t>(Qwen4ExpPredictorAttention::Sparse) ||
                            hidden_norm > static_cast<uint8_t>(Qwen4ExpPredictorHiddenNorm::PerBranch) ||
                            source > static_cast<uint8_t>(Qwen4ExpPredictorSource::SharedGGUF) ||
                            cache_origin > static_cast<uint8_t>(MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero))
                            throw std::runtime_error("ModelMemoryProfile deserialization: unknown predictor policy enum");
                        Qwen4ExpPredictorMetadata pred{
                            source_layer,
                            static_cast<Qwen4ExpPredictorAttention>(attention),
                            static_cast<Qwen4ExpPredictorHiddenNorm>(hidden_norm),
                            static_cast<Qwen4ExpPredictorSource>(source)};
                        if (static_cast<MTPShiftedCacheOrigin>(cache_origin) != pred.cacheOrigin())
                            throw std::runtime_error("ModelMemoryProfile deserialization: inconsistent predictor cache origin");
                        pg->predictor = pred;
                    }
                    if (ptr != end)
                        throw std::runtime_error("ModelMemoryProfile deserialization: trailing qwen4exp payload bytes");
                    return pg;
                }
            };
        } // namespace

        std::size_t Qwen4ExpPlanningGeometry::sparseQueryProgramCount(int main_layers) const
        {
            return std::any_of(geometry.sparse_decoder_layers.begin(),
                               geometry.sparse_decoder_layers.end(),
                               [&](auto layer) { return layer < static_cast<std::uint32_t>(main_layers); })
                       ? kSparseQueryExecutionProgramCount
                       : 1u;
        }

        std::size_t Qwen4ExpPlanningGeometry::sparseLayerCount(
            int first_layer, int last_layer, int total_layers) const
        {
            if (first_layer < 0 || last_layer < first_layer || last_layer >= total_layers)
                throw std::invalid_argument("Qwen4Exp sparse layer query exceeds the declared source interval");
            return static_cast<std::size_t>(std::count_if(
                geometry.sparse_decoder_layers.begin(),
                geometry.sparse_decoder_layers.end(),
                [&](uint32_t layer) {
                    return layer >= static_cast<uint32_t>(first_layer) &&
                           layer <= static_cast<uint32_t>(last_layer);
                }));
        }

        Qwen4ExpLayerKind Qwen4ExpPlanningGeometry::resolvedLayerKind(
            const ModelMemoryProfile &profile, int layer) const
        {
            if (profile.architecture != "qwen4exp")
                throw std::invalid_argument("Qwen4Exp layer kind requires authenticated geometry");
            if (layer < 0 || layer >= profile.totalLayerCount())
                throw std::invalid_argument("Qwen4Exp layer kind exceeds the original source interval");
            if (layer >= profile.mainLayerCount())
            {
                if (!predictor || !predictor->validForMainLayers(static_cast<uint32_t>(profile.n_layers)))
                    throw std::invalid_argument("Qwen4Exp predictor lacks an exact attention policy");
                return predictor->attention == Qwen4ExpPredictorAttention::Dense
                           ? Qwen4ExpLayerKind::Dense
                           : Qwen4ExpLayerKind::QSA;
            }
            return std::find(geometry.sparse_decoder_layers.begin(),
                             geometry.sparse_decoder_layers.end(),
                             static_cast<uint32_t>(layer)) != geometry.sparse_decoder_layers.end()
                       ? Qwen4ExpLayerKind::QSA
                       : Qwen4ExpLayerKind::GDN;
        }

        PlanningLayerStateKind Qwen4ExpPlanningGeometry::layerStateKind(
            int layer, int main_layers, int total_layers) const
        {
            if (layer < 0 || layer >= total_layers)
                throw std::invalid_argument("Qwen4Exp layer kind exceeds the original source interval");
            if (layer >= main_layers)
            {
                if (!predictor || !predictor->validForMainLayers(static_cast<uint32_t>(main_layers)))
                    throw std::invalid_argument("Qwen4Exp predictor lacks an exact attention policy");
                return predictor->attention == Qwen4ExpPredictorAttention::Dense
                           ? PlanningLayerStateKind::Dense
                           : PlanningLayerStateKind::SparseAttention;
            }
            return std::find(geometry.sparse_decoder_layers.begin(),
                             geometry.sparse_decoder_layers.end(),
                             static_cast<uint32_t>(layer)) != geometry.sparse_decoder_layers.end()
                       ? PlanningLayerStateKind::SparseAttention
                       : PlanningLayerStateKind::Recurrent;
        }

        void Qwen4ExpPlanningGeometry::validate(const ModelMemoryProfile &profile) const
        {
            if (profile.architecture != "qwen4exp")
                throw std::runtime_error("ModelMemoryProfile qwen4exp geometry identity is missing or foreign");
            if (predictor.has_value() != (profile.mtp_layer_count > 0))
                throw std::runtime_error("Qwen4Exp predictor policy is missing or unexpected");
            if (predictor)
            {
                if (!predictor->validForMainLayers(static_cast<uint32_t>(profile.n_layers)))
                    throw std::runtime_error("Qwen4Exp predictor policy differs from the authenticated source convention");
            }
            const auto &g = geometry;
            const auto *spec = profile.d_model > 0
                                   ? published::findByComputeWidth(static_cast<uint32_t>(profile.d_model))
                                   : nullptr;
            if (!spec || profile.n_layers != static_cast<int>(spec->main_layers) ||
                profile.mtp_layer_count < 0 || profile.mtp_layer_count > 1 ||
                profile.n_heads != static_cast<int>(spec->query_heads) ||
                profile.n_kv_heads != static_cast<int>(spec->kv_heads) ||
                profile.head_dim != static_cast<int>(spec->head_dim) ||
                g.residual_branches != spec->branches || g.residual_gate_rank != spec->gate_rank ||
                g.indexer_query_heads != spec->indexer_query_heads ||
                g.indexer_key_heads != spec->indexer_key_heads ||
                g.indexer_head_dimension != spec->indexer_dim ||
                g.compression_ratio != spec->compression_ratio ||
                g.selected_token_budget != spec->selected_token_budget ||
                g.ple_decoder_layer != spec->ple_layer ||
                g.ple_heads != (spec->ngram_order - 1) * spec->heads_per_order ||
                g.ple_row_elements != spec->ple_row_elements ||
                g.ple_convolution_kernel != spec->ple_kernel ||
                g.ple_convolution_dilation != spec->ngram_order ||
                g.ple_hash_history_tokens != spec->ngram_order - 1)
                throw std::runtime_error("ModelMemoryProfile qwen4exp geometry differs from published source contract");
            std::vector<uint32_t> expected_sparse;
            for (uint32_t layer = 0; layer < spec->main_layers + static_cast<uint32_t>(profile.mtp_layer_count); ++layer)
                if ((layer < spec->main_layers && (layer + 1) % spec->attention_interval == 0) ||
                    (layer >= spec->main_layers && predictor &&
                     predictor->attention == Qwen4ExpPredictorAttention::Sparse))
                    expected_sparse.push_back(layer);
            if (g.sparse_decoder_layers != expected_sparse)
                throw std::runtime_error("ModelMemoryProfile qwen4exp sparse layer set differs from source contract");
            if (profile.d_model <= 0 || profile.n_layers <= 0 || profile.mtp_layer_count < 0 ||
                g.residual_branches < 2 ||
                uint64_t(g.residual_width) != uint64_t(profile.d_model) * g.residual_branches ||
                g.terminal_head_width != uint32_t(profile.d_model) || g.residual_gate_rank == 0 ||
                g.indexer_query_heads == 0 || g.indexer_key_heads == 0 || g.indexer_head_dimension == 0 ||
                g.compression_ratio < 2 || g.selected_token_budget == 0 ||
                g.selected_token_budget % g.compression_ratio != 0 ||
                uint64_t(g.maximum_selected_tokens) != uint64_t(g.selected_token_budget) + g.compression_ratio - 1 ||
                g.ple_heads == 0 || g.ple_row_elements == 0 ||
                uint64_t(g.ple_heads) * g.ple_row_elements != uint32_t(profile.d_model) ||
                g.ple_convolution_kernel < 2 || g.ple_convolution_dilation == 0 ||
                uint64_t(g.ple_convolution_history) != uint64_t(g.ple_convolution_kernel - 1) * g.ple_convolution_dilation ||
                g.ple_hash_history_tokens == 0 || g.ple_table_rows == 0 || g.ple_table_row_bytes == 0 ||
                g.ple_table_rows > UINT64_MAX / g.ple_table_row_bytes ||
                g.ple_table_native_bytes != g.ple_table_rows * g.ple_table_row_bytes ||
                g.ple_decoder_layer >= uint32_t(profile.n_layers) || g.sparse_decoder_layers.empty())
                throw std::runtime_error("ModelMemoryProfile qwen4exp geometry relationships are invalid");
            GGUFTensorInfo table{.type = static_cast<GGUFTensorType>(g.ple_table_gguf_type)};
            (void)ggufToTensorType(table.type);
            const auto block = table.isQuantized() ? table.getBlockSize() : 1u;
            if (block == 0 || g.ple_row_elements % block != 0 ||
                g.ple_table_row_bytes != g.ple_row_elements / block * table.getTypeSize())
                throw std::runtime_error("ModelMemoryProfile qwen4exp native row format is invalid");
            if (!g.ple_head_offsets.empty() || !g.ple_head_vocab_sizes.empty())
            {
                if (g.ple_head_offsets.size() != g.ple_heads || g.ple_head_vocab_sizes.size() != g.ple_heads)
                    throw std::runtime_error("QFN original head metadata is incomplete");
                std::uint64_t end = 0;
                for (std::size_t h = 0; h < g.ple_heads; ++h)
                {
                    const auto begin = g.ple_head_offsets[h], sz = g.ple_head_vocab_sizes[h];
                    if (!sz || begin < end || begin > g.ple_table_rows || sz > g.ple_table_rows - begin)
                        throw std::runtime_error("QFN original head source interval is invalid");
                    end = begin + sz;
                }
            }
            uint32_t previous = 0;
            for (size_t i = 0; i < g.sparse_decoder_layers.size(); ++i)
            {
                const auto layer = g.sparse_decoder_layers[i];
                if (layer >= uint32_t(profile.n_layers + profile.mtp_layer_count) ||
                    (i != 0 && layer <= previous))
                    throw std::runtime_error("ModelMemoryProfile qwen4exp sparse layer identity is invalid");
                previous = layer;
            }
        }

        Qwen4ExpLayerKind layerKind(const ModelMemoryProfile &profile, int layer)
        {
            const auto *pg = planningGeometry(profile);
            if (!pg)
                throw std::invalid_argument("Qwen4Exp layer kind requires authenticated geometry");
            return pg->resolvedLayerKind(profile, layer);
        }

        size_t sparseLayerCount(const ModelMemoryProfile &profile, int first_layer, int last_layer)
        {
            const auto *pg = planningGeometry(profile);
            if (!pg)
                throw std::invalid_argument("Sparse layer query requires qwen4exp geometry");
            return pg->sparseLayerCount(first_layer, last_layer, profile.totalLayerCount());
        }

        std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec()
        {
            return std::make_shared<Qwen4ExpPlanningGeometryCodec>();
        }
    } // namespace qwen4exp
} // namespace llaminar2
