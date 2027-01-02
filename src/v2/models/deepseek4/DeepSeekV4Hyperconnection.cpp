/**
 * @file DeepSeekV4Hyperconnection.cpp
 * @brief DeepSeek-V4 Sinkhorn hyper-connection read/write/expand/head builders.
 */

#include "DeepSeekV4Hyperconnection.h"
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4HeadMixArithmetic.h"
#include "DeepSeekV4ImagePreprocess.h"
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2
{
    namespace
    {
        DeepSeekV4PrimitiveStage::Params::HCWork deepSeekV4HCWork(
            const GraphConfig &config,
            DeviceId device,
            const StageRows &rows)
        {
            using Work = DeepSeekV4PrimitiveStage::Params::HCWork;
            return device.is_cuda() && config.tp_config && config.tp_config->worldSize() > 1 && rows.liveRows
                       ? Work::NativeCounted
                       : Work::Original;
        }

        std::optional<DeviceRowRange> deepSeekV4HCLiveRows(
            const ParticipantGraphCore &core,
            DeviceId device,
            int rows,
            const StageRows &stage_rows,
            DeepSeekV4PrimitiveStage::Params::HCWork work)
        {
            if (work != DeepSeekV4PrimitiveStage::Params::HCWork::NativeCounted)
                return std::nullopt;
            if (auto prefill = core.prefillCollectiveRows(device, rows))
                return prefill;
            if (stage_rows.liveRows)
            {
                if (const auto *native = std::get_if<NativeIntInput>(&stage_rows.liveRows->value);
                    native && native->owner == device && native->data && native->capacity == 1)
                    return DeviceRowRange::deviceCounted(rows, native->data);
            }
            return std::nullopt;
        }

        FloatBinding dsv4Buffer(ActivationBuffers &buffers, BufferId role)
        {
            const auto id = buffers.idFor(role);
            auto *tensor = buffers.get(id);
            if (!tensor)
            {
                throw std::invalid_argument(
                    "DeepSeek-V4 is missing admitted arena buffer " + std::string(bufferIdName(id)));
            }
            return {*tensor, id};
        }

        ImmutableWeightBinding dsv4Gain(const WeightBinding *binding, const char *role)
        {
            if (!binding || !binding->tensor)
                throw std::invalid_argument(std::string("DeepSeek-V4 hyper-connection requires its frozen ") + role);
            return ImmutableWeightBinding(*binding->tensor);
        }
    } // namespace

    std::string addDeepSeekV4MixGEMM(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const std::string &node,
        const WeightBinding *fn,
        TensorBase *trunk,
        BufferId trunk_id,
        int rows,
        DeviceId device,
        std::optional<DeviceRowRange> live_rows,
        PrefillProjectionArithmetic prefill_arithmetic)
    {
        if (!fn || !fn->tensor || !trunk)
            throw std::invalid_argument("DeepSeek-V4 hyper-connection requires its frozen fn projection and trunk");
        const auto &config = core.config();
        const auto &buffers = core.buffers().layer_buffers;
        TensorBase *mixes = buffers.get(buffers.idFor(BufferId::DSV4_HC_MIXES));
        if (!mixes)
            throw std::invalid_argument("DeepSeek-V4 is missing admitted DSV4_HC_MIXES");
        const int n = static_cast<int>(fn->tensor->shape()[0]);
        const int k = static_cast<int>(fn->tensor->shape()[1]);
        if (k != config.residualWidth())
            throw std::invalid_argument("DeepSeek-V4 hyper-connection fn width differs from the trunk width");
        GEMMStage::Params params{
            .device_id = device,
            .A = trunk,
            .B = fn->tensor,
            .C = mixes,
            .m = rows,
            .n = n,
            .k = k,
            .a_buffer_id = trunk_id,
            .c_buffer_id = buffers.idFor(BufferId::DSV4_HC_MIXES),
            .force_decode_equivalent_verifier_prefill = config.serving_group_decode ||
                (device.is_cuda() && config.deepseek_v4_verifier &&
                 fn == core.weightBindings().deepseek_v4_head.fn && rows > 1 &&
                 prefill_arithmetic == PrefillProjectionArithmetic::Ordinary),
            .prefill_projection_arithmetic = prefill_arithmetic,
            .prefill_live_rows = std::move(live_rows),
            .prepared_ref = core.preparedRefForGraphWeight(fn, device),
            .prepared_store = core.preparedWeightStore(),
        };
        graph.addNode(node, ComputeStageFactory::createGEMM(params), device);
        return node;
    }

    DeepSeekV4BlockRead addDeepSeekV4BlockRead(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        int layer_idx,
        int rows,
        DeviceId device,
        DeepSeekV4ResidualBlock block)
    {
        if (const auto *active_input = core.activeForwardInputConstruction())
            applyForwardGraphConstructionIntent(graph, *active_input);
        const auto &config = core.config();
        const auto &model = *config.deepseek_v4;
        const auto bindings = core.layerWeightBindingsForGraph(layer_idx);
        const bool attention = block == DeepSeekV4ResidualBlock::Attention;
        const auto &site = attention ? bindings.deepseek_v4.hc_attn : bindings.deepseek_v4.hc_ffn;
        const std::string role = attention ? "attn" : "ffn";
        const std::string mix_prefix = prefix + "hc_" + role + "_";
        const auto stage_rows = core.modelExtensionRows(rows, device);
        using Work = DeepSeekV4PrimitiveStage::Params::HCWork;
        const auto work = attention ? Work::Original : deepSeekV4HCWork(config, device, stage_rows);
        const auto live = deepSeekV4HCLiveRows(core, device, rows, stage_rows, work);
        const std::string mixes = addDeepSeekV4MixGEMM(
            core, graph, mix_prefix + "mixes", site.fn, buffers.current_hidden,
            buffers.idFor(BufferId::HIDDEN_STATE), rows, device, live);
        using Stage = DeepSeekV4PrimitiveStage;
        Stage::HCRead read{
            .hc = model.hcMult(),
            .hidden = config.d_model,
            .head = false,
            .normEps = model.normEps(),
            .hcEps = model.hcEps(),
            .outputEps = model.normEps(),
            .sinkhornIters = model.sinkhornIters(),
            .trunk = {*buffers.current_hidden, buffers.idFor(BufferId::HIDDEN_STATE)},
            .mixes = dsv4Buffer(buffers, BufferId::DSV4_HC_MIXES),
            .scale = dsv4Gain(site.scale, "scale"),
            .base = dsv4Gain(site.base, "base"),
            .gain = dsv4Gain(attention ? bindings.attn_norm : bindings.ffn_norm,
                             attention ? "attn_norm (layer read)" : "ffn_norm (layer read)"),
            .mixed = std::nullopt,
            .output = {*buffers.normalized, buffers.idFor(BufferId::NORMALIZED)},
            .post = dsv4Buffer(buffers, BufferId::DSV4_HC_POST),
            .comb = dsv4Buffer(buffers, BufferId::DSV4_HC_COMB),
        };
        const std::string terminal = prefix + role + "_norm";
        graph.addNode(terminal, std::make_unique<Stage>(Stage::Params{
                                    .device_id = device,
                                    .mpi_ctx = core.mpiContext().get(),
                                    .rows = stage_rows,
                                    .operation = std::move(read),
                                    .hcWork = work}),
                      device);
        graph.addDependency(terminal, mixes);
        return DeepSeekV4BlockRead(terminal, mix_prefix, device, stage_rows);
    }

    std::string addDeepSeekV4BlockWrite(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        DeepSeekV4BlockRead &&read,
        ActivationBuffers &buffers,
        const std::string &dependency)
    {
        const auto &config = core.config();
        using Stage = DeepSeekV4PrimitiveStage;
        const FloatBinding trunk{*buffers.current_hidden, buffers.idFor(BufferId::HIDDEN_STATE)};
        Stage::HCWrite write{
            .hc = config.deepseek_v4->hcMult(),
            .hidden = config.d_model,
            .block = {*buffers.attn_proj, buffers.idFor(BufferId::ATTN_PROJ)},
            .post = dsv4Buffer(buffers, BufferId::DSV4_HC_POST),
            .comb = dsv4Buffer(buffers, BufferId::DSV4_HC_COMB),
            .trunk = trunk,
            .output = trunk,
        };
        const std::string node = read.prefix() + "write";
        graph.addNode(node, std::make_unique<Stage>(Stage::Params{
                                .device_id = read.device(),
                                .mpi_ctx = core.mpiContext().get(),
                                .rows = read.rows(),
                                .operation = std::move(write),
                                .hcWork = deepSeekV4HCWork(config, read.device(), read.rows())}),
                      read.device());
        graph.addDependency(node, dependency);
        return node;
    }

    std::string addDeepSeekV4HeadRead(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        TensorBase *hidden,
        TensorBase *normalized_out,
        const std::string &dependency,
        int rows,
        DeviceId device,
        BufferId input_buffer_id,
        DeepSeekV4TerminalTrunkRows trunk_rows)
    {
        if (const auto *active_input = core.activeForwardInputConstruction())
            applyForwardGraphConstructionIntent(graph, *active_input);
        const auto &config = core.config();
        const auto &model = *config.deepseek_v4;
        const auto &head = core.weightBindings().deepseek_v4_head;
        ActivationBuffers buffers = core.buffers().layer_buffers;
        const bool compact_terminal = trunk_rows == DeepSeekV4TerminalTrunkRows::SelectedRow;
        if (compact_terminal && rows != 1)
            throw std::invalid_argument("DeepSeek-V4 compact terminal HC requires exactly one row");
        const auto stage_rows = compact_terminal ? StageRows{1, std::nullopt}
                                                 : core.modelExtensionRows(rows, device);
        const auto work = deepSeekV4HCWork(config, device, stage_rows);
        const auto live = deepSeekV4HCLiveRows(core, device, rows, stage_rows, work);
        // A sharded head is lowered into one ingress whose row body is the same at every width, one included. A whole
        // device keeps the standalone projection and needs its decode-equivalent path.
        const bool sharded = config.tp_config && config.tp_config->worldSize() > 1;
        const bool verifier = device.is_cuda() && config.deepseek_v4_verifier && rows > 1 && !sharded;
        const auto stage_arithmetic =
            verifier ? PrefillProjectionArithmetic::Ordinary
                     : deepseek4::headMixStageArithmetic(config.deepseek4_head_mix_arithmetic, rows, device);
        const std::string mixes = addDeepSeekV4MixGEMM(
            core, graph, "hc_head_mixes", head.fn, hidden, input_buffer_id,
            rows, device, live, stage_arithmetic);
        if (!dependency.empty())
            graph.addDependency(mixes, dependency);
        using Stage = DeepSeekV4PrimitiveStage;
        Stage::HCRead read{
            .hc = model.hcMult(),
            .hidden = config.d_model,
            .head = true,
            .normEps = model.normEps(),
            .hcEps = model.hcEps(),
            .outputEps = model.normEps(),
            .sinkhornIters = model.sinkhornIters(),
            .trunk = {*hidden, input_buffer_id},
            .mixes = dsv4Buffer(buffers, BufferId::DSV4_HC_MIXES),
            .scale = dsv4Gain(head.scale, "head scale"),
            .base = dsv4Gain(head.base, "head base"),
            .gain = dsv4Gain(core.modelFinalNormBinding(), "output norm"),
            .mixed = std::nullopt,
            .output = {*normalized_out, compact_terminal ? BufferId::LM_HEAD_INPUT_ROW : BufferId::NORMALIZED},
            .post = std::nullopt,
            .comb = std::nullopt,
        };
        graph.addNode(kDeepSeekV4HeadNorm, std::make_unique<Stage>(Stage::Params{
                                        .device_id = device,
                                        .mpi_ctx = core.mpiContext().get(),
                                        .rows = stage_rows,
                                        .operation = std::move(read),
                                        .hcWork = work}),
                      device);
        graph.addDependency(kDeepSeekV4HeadNorm, mixes);
        return kDeepSeekV4HeadNorm;
    }

    std::string addDeepSeekV4EmbeddingTrunkExpansion(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        TensorBase *embedding,
        TensorBase *trunk,
        const std::string &dependency,
        int rows,
        DeviceId device,
        std::optional<IGraphBuilder::PromptEmbeddingBank> prefill_image_bank)
    {
        if (!embedding || !trunk || dependency.empty())
            throw std::invalid_argument("DeepSeek-V4 embedding expansion requires reconstructed compute rows and trunk storage");
        const auto &config = core.config();
        using Stage = DeepSeekV4PrimitiveStage;
        std::optional<Stage::HCImageEmbedding> image;
        if (prefill_image_bank)
        {
            auto *bank = prefill_image_bank->rows;
            auto *map = prefill_image_bank->map;
            const auto &input = core.modelForwardInput();
            const auto *tokens = device.is_gpu() ? static_cast<const std::int32_t *>(input.token_ids_device)
                                                 : reinterpret_cast<const std::int32_t *>(input.token_ids);
            const auto *positions = device.is_gpu() ? static_cast<const std::int32_t *>(input.position_ids_device)
                                                    : reinterpret_cast<const std::int32_t *>(input.position_ids);
            if (!bank || !map || !tokens || !positions || bank->numel() % static_cast<std::size_t>(config.d_model))
                throw std::invalid_argument("DeepSeek-V4 vision embedding requires its image bank, row map, tokens and positions");
            const auto count = static_cast<std::size_t>(rows);
            image.emplace(Stage::HCImageEmbedding{
                static_cast<int>(bank->numel() / static_cast<std::size_t>(config.d_model)),
                static_cast<int>(map->numel()),
                {deepseek4::kImageSentinelBase, deepseek4::kImageSentinelCount},
                IntInput(NativeIntInput{device, tokens, count}),
                IntInput(NativeIntInput{device, positions, count}),
                {*bank, BufferId::DSV4_IMAGE_BANK},
                {*map, BufferId::DSV4_IMAGE_ROW_MAP}});
        }
        const auto stage_rows = core.modelExtensionRows(rows, device);
        const auto work = device.is_cuda() && stage_rows.liveRows && image
                              ? Stage::Params::HCWork::NativeCounted
                              : deepSeekV4HCWork(config, device, stage_rows);
        graph.addNode("embedding_expand", std::make_unique<Stage>(Stage::Params{
                                              .device_id = device,
                                              .mpi_ctx = core.mpiContext().get(),
                                              .rows = stage_rows,
                                              .operation = Stage::HCExpand{
                                                  config.deepseek_v4->hcMult(),
                                                  config.d_model,
                                                  {*embedding, BufferId::QFN_EMBEDDING_ROWS},
                                                  {*trunk, BufferId::HIDDEN_STATE},
                                                  std::move(image)},
                                              .hcWork = work}),
                      device);
        graph.addDependency("embedding_expand", dependency);
        return "embedding_expand";
    }

    ParticipantTerminalHeadInput addDeepSeekV4TerminalHeadInput(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &upstream,
        DeviceId device,
        const std::string &last_attention_retire_node)
    {
        const auto &config = core.config();
        const auto &buffers = core.buffers();
        TensorBase *source = buffers.current_hidden;
        const BufferId source_id = BufferId::HIDDEN_STATE;
        TensorBase *const normalized = buffers.layer_buffers.normalized;
        const int rows = input.batch_size * input.seq_len;

        if (device.is_cuda() && input.batch_size == 1 &&
            input.execution_phase == ForwardExecutionPhase::Prefill &&
            !config.compute_all_position_logits && !config.grouped_mtp_verifier &&
            !config.live_mtp_request_batch_condition && rows > 1 && input.bucket_seq_len == rows)
        {
            if (last_attention_retire_node.empty() ||
                !graph.getNode(last_attention_retire_node) ||
                !graph.hasPath(last_attention_retire_node, upstream))
            {
                throw std::invalid_argument(
                    "DeepSeek-V4 terminal trunk borrow requires the final attention reader to retire before the trunk producer");
            }
            using Borrow = DeepSeekV4TerminalTrunkBorrow;
            auto *const trunk_row = buffers.layer_buffers.get(Borrow::owner);
            auto *const head_row = buffers.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROW);
            const auto trunk_width = Borrow::words(config.deepseek_v4->hcMult(), config.d_model);
            if (!trunk_row || !head_row || !input.sequence_lengths_device)
                throw std::invalid_argument("DeepSeek-V4 terminal HC requires retired query scratch, a compact head row and device request length");
            if (!Borrow::fits(trunk_width, trunk_row->rows(), trunk_row->cols()))
                throw std::invalid_argument("DeepSeek-V4 terminal trunk exceeds retired query scratch");
            HiddenStateRowSelectStage::Params selection;
            selection.input = source;
            selection.output = trunk_row;
            selection.seq_len = rows;
            selection.d_model = trunk_width;
            selection.selected_row_idx = 0;
            selection.device_id = device;
            selection.input_buffer_id = source_id;
            selection.output_buffer_id = Borrow::owner;
            selection.output_layout = HiddenStateRowSelectStage::Params::OutputLayout::BorrowedWordPrefix;
            selection.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
            // The chunk's count, or one if the last layer already kept only the terminal row.
            const auto live = core.prefillCollectiveRows(device, rows);
            selection.request_sequence_length_device = live ? live->countOwner() : input.sequence_lengths_device;
            graph.addNode("hc_head_trunk_select", ComputeStageFactory::createHiddenStateRowSelect(selection), device);
            graph.addDependency("hc_head_trunk_select", upstream);
            auto producer = addDeepSeekV4HeadRead(
                core, graph, trunk_row, head_row, "hc_head_trunk_select", 1,
                device, Borrow::owner, DeepSeekV4TerminalTrunkRows::SelectedRow);
            return {.rows = head_row, .producer = std::move(producer)};
        }

        const auto norm = addDeepSeekV4HeadRead(
            core, graph, source, normalized, upstream, rows, device, source_id);
        std::string producer = norm;
        TensorBase *const selected = core.maybeAddLMHeadRowSelect(
            graph, norm, normalized, rows,
            input.real_seq_len, input.bucket_seq_len, device, producer,
            input.sequence_lengths_device, input.seq_len);
        return {.rows = selected, .producer = std::move(producer)};
    }

} // namespace llaminar2
