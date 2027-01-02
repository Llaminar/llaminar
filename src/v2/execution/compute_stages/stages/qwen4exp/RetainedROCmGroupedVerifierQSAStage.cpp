/**
 * @file RetainedROCmGroupedVerifierQSAStage.cpp
 * @brief Persistent cooperative ROCm Grouped MTP Verifier QSA Pre- & Post-Attention stages.
 *
 * Replaces ~16 Pre-Attention verifier stages (HC write/norm/inj/down/up/read,
 * prepareReplay, snapshotPrior, Wq/Wk/Wv + split, qsa_key/query, QK-norm, RoPE,
 * speculative FP16 KV append, retainCandidates) with ONE resident cooperative
 * launch, and replaces Post-Attention (attn_output_gate + wo_proj) with ONE
 * resident cooperative launch, while preserving 0-ULP serial-M1 equivalence and
 * accepted-row partial-key publication.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierQSAStage.h"

#ifdef HAVE_ROCM
#include "backends/ExplicitGPUStream.h"
#include "collective/ILocalTPContext.h"
#include "collective/PeerPushReduction.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/IGraphOutputDemand.h"
#include "execution/compute_stages/stages/FullNativeHCFFNOutputDemandResolver.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierMTPInputMixStage.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/IKVCache.h"
#include "kernels/common/AcceptedRequestPrefixes.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/rocm/attention/ROCmQwenSparseAttention.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    uint8_t codebook_id,
    int N,
    int K,
    int *kb,
    int *target_waves_per_cu);

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K,
    int *kb,
    int *target_waves_per_cu);

namespace llaminar2
{
namespace
{
    namespace native = rocm::grouped_verifier_qsa;
    namespace common = rocm::grouped_verifier;
    constexpr int kHeadDim = 256;
    constexpr const char *kPreScratchBank = "qfn_retained_prefill_qsa_pre";
    constexpr const char *kPostScratchBank = "qfn_retained_prefill_qsa_post";

    void require(bool cond, const char *msg)
    {
        if (!cond)
            throw std::invalid_argument(msg);
    }

    const std::int32_t *resolveLiveRowsPtr(
        const std::optional<Qwen4ExpIntInput> &live_rows_input,
        const std::int32_t *fallback_ptr,
        DeviceId device)
    {
        if (live_rows_input)
        {
            if (const auto *n = std::get_if<Qwen4ExpNativeIntInput>(&live_rows_input->value))
            {
                require(n->owner == device && n->data != nullptr,
                    "RetainedROCmGroupedVerifierQSA live_rows owner mismatch");
                return n->data;
            }
            if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&live_rows_input->value))
            {
                require(a->tensor != nullptr, "RetainedROCmGroupedVerifierQSA live_rows arena tensor missing");
                const void *base = a->tensor->gpu_data_ptr();
                require(base != nullptr, "RetainedROCmGroupedVerifierQSA live_rows arena tensor not on device");
                return reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::byte *>(base) + a->byteOffset);
            }
        }
        return fallback_ptr;
    }

    bool exportVerifierOperand(
        ITensorGemm *eng,
        int n,
        int policy_n,
        int k,
        bool allow_floating,
        const std::optional<OriginalOutputSlice> &slice,
        common::VerifierMatrixOperand &out,
        bool two_term_kb1 = false)
    {
        out = {};
        if (!eng) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->exportNativeQuantisedMatrixDesc(qdesc) && qdesc.valid() &&
            qdesc.n == n && qdesc.k == k && qdesc.source_identity_present &&
            common::isSupportedNativeCodebook(qdesc.codebook_id))
        {
            int kb = 1;
            if (!two_term_kb1)
            {
                int target_waves = 0;
                const uint8_t policy_cb = slice
                    ? canonicalDeviceVnniCodebookId(slice->sourceIdentity().codebook_id)
                    : canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
                const bool ok = slice
                    ? rocmGemv_native_quantised_query_serial_m1_config_with_policy(
                          policy_cb, policy_n, k, &kb, &target_waves)
                    : rocmGemv_native_quantised_query_serial_m1_config(
                          policy_cb, policy_n, k, &kb, &target_waves);
                if (!ok || kb <= 0 || kb > k / 32)
                    return false;
            }
            out.encoding = common::WeightEncoding::NativeQuantised;
            out.quantised = qdesc;
            out.n = n;
            out.k = k;
            out.k_partitions = kb;
            return true;
        }
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid() &&
                fdesc.n == n && fdesc.k == k)
            {
                if (fdesc.type == TensorType::FP16) out.encoding = common::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = common::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = common::WeightEncoding::FP32;
                else return false;
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                out.k_partitions = 1;
                return true;
            }
        }
        return false;
    }

    ITensorGemm *resolveEngineFromParams(
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        const std::optional<OriginalOutputSlice> &slice,
        const ITensor *weight,
        DeviceId device)
    {
        if (slice)
            return slice->retainedEngine();
        if (!store || !ref || ref->device != device)
            return nullptr;
        const auto b = store->binding(*ref);
        auto *eng = store->gemmKernel(*ref);
        return (b && b->immutable && b->tensor == weight) ? eng : nullptr;
    }

    bool isSupportedEngine(
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        const std::optional<OriginalOutputSlice> &slice,
        const ITensor *weight,
        DeviceId device,
        int n,
        int k,
        bool allow_floating,
        bool two_term_kb1 = false)
    {
        ITensorGemm *eng = resolveEngineFromParams(store, ref, slice, weight, device);
        const int policy_n = slice ? slice->policyColumns() : n;
        common::VerifierMatrixOperand tmp{};
        return exportVerifierOperand(eng, n, policy_n, k, allow_floating, slice, tmp, two_term_kb1);
    }

    bool tryExtractInlineROCmPeerPushP4Small(
        const TPAllreduceStage *ar,
        DeviceId dev,
        const TensorBase *expected_tensor,
        std::size_t expected_elems,
        PeerPushBinding &out_binding)
    {
        if (!ar || !dev.is_rocm() || !expected_tensor ||
            expected_tensor->native_type() != TensorType::FP32 ||
            (expected_elems != 2560u && expected_elems != 2048u))
            return false;
        const auto &p = ar->params();
        if (p.device_id != dev || p.tensor != expected_tensor)
            return false;
        if (!p.sidebands.empty() || !p.sideband_workspace_bindings.empty() ||
            p.live_rows.has_value() || p.request_rows.has_value())
            return false;
        const std::size_t effective = (p.count > 0u) ? p.count : expected_tensor->numel();
        if (effective != expected_elems)
            return false;
        const std::string requested =
            p.precision.empty() ? debugEnv().allreduce_precision : p.precision;
        if (requested == "fp16" || requested == "bf16")
            return false;
        const auto *local_tp = dynamic_cast<const ILocalTPContext *>(p.tp_ctx);
        if (!local_tp || !local_tp->isLocal() || local_tp->degree() != 4)
            return false;
        int tp_idx = -1;
        const auto &devs = local_tp->devices();
        for (std::size_t i = 0; i < devs.size(); ++i)
        {
            if (devs[i].device_type == dev.type && devs[i].device_ordinal == dev.ordinal)
            {
                tp_idx = static_cast<int>(i);
                break;
            }
        }
        if (tp_idx < 0 || tp_idx >= 4)
            return false;
        const std::size_t min_blocks = (expected_elems + 1023u) >> 10u;
        PeerPushBinding pp{};
        if (!local_tp->exportPeerPushBinding(tp_idx, pp) ||
            pp.endpoints == nullptr || pp.abort == nullptr ||
            pp.layout.participants != 4 || pp.layout.blocks < min_blocks ||
            pp.layout.bank_elements < expected_elems || pp.rank != tp_idx)
            return false;
        out_binding = pp;
        return true;
    }

    void mixPeerPushBinding(auto &mix, const std::optional<PeerPushBinding> &pp)
    {
        mix(static_cast<uint64_t>(pp.has_value() ? 1u : 0u));
        if (pp)
        {
            mix(reinterpret_cast<std::uintptr_t>(pp->endpoints));
            mix(reinterpret_cast<std::uintptr_t>(pp->abort));
            mix(static_cast<uint64_t>(pp->rank));
            mix(static_cast<uint64_t>(pp->layout.participants));
            mix(static_cast<uint64_t>(pp->layout.blocks));
            mix(static_cast<uint64_t>(pp->layout.bank_elements));
            mix(static_cast<uint64_t>(pp->layout.flag_stride));
        }
    }

    struct VerifierHCReadRegion
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string activation;
        std::string up;
        std::string read;
        std::string injection;
    };

    bool discoverVerifierHCReadRegion(
        const ComputeGraph &graph,
        const std::string &previous_write,
        const std::string &read_name,
        VerifierHCReadRegion &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_prim = read_node ? dynamic_cast<const Primitive *>(read_node->stage.get()) : nullptr;
        const auto *read_op = read_prim ? std::get_if<Primitive::ResidualRead>(&read_prim->getParams().operation) : nullptr;
        if (!read_op) return false;

        std::string norm_name, up_name, act_name, down_name, inj_name;
        const Primitive *norm_prim = nullptr;
        const GEMMStage *up_stage = nullptr;
        const Primitive *act_prim = nullptr;
        const GEMMStage *down_stage = nullptr;
        for (const auto &dep : read_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *n = std::get_if<Primitive::BranchRMSNorm>(&prim->getParams().operation);
                    n && n->output.tensor == read_op->normalized.tensor &&
                    n->output.buffer == read_op->normalized.buffer)
                {
                    if (norm_prim) return false;
                    norm_prim = prim;
                    norm_name = dep;
                }
            }
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == read_op->gateLogits.tensor)
            {
                if (up_stage) return false;
                up_stage = gemm;
                up_name = dep;
            }
        }
        if (!norm_prim || !up_stage) return false;
        const auto *up_node = graph.getNode(up_name);
        for (const auto &dep : up_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == up_stage->getParams().A)
            {
                if (down_stage || act_prim) return false;
                down_stage = gemm;
                down_name = dep;
            }
            else if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *rd = std::get_if<Primitive::ResidualDown>(&prim->getParams().operation);
                    rd && rd->output.tensor == up_stage->getParams().A)
                {
                    if (down_stage || act_prim) return false;
                    act_prim = prim;
                    act_name = dep;
                }
            }
        }
        if (act_prim)
        {
            const auto &rd = std::get<Primitive::ResidualDown>(act_prim->getParams().operation);
            const auto *act_node = graph.getNode(act_name);
            for (const auto &dep : act_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
                if (gemm && gemm->getParams().C == rd.input.tensor)
                {
                    if (down_stage) return false;
                    down_stage = gemm;
                    down_name = dep;
                }
            }
        }
        if (!down_stage) return false;

        const auto &norm_op = std::get<Primitive::BranchRMSNorm>(norm_prim->getParams().operation);
        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!gemm || gemm == down_stage || gemm == up_stage) continue;
            const auto &gp = gemm->getParams();
            if (gp.A == norm_op.output.tensor && gp.n == 4 && gp.k == 4 * norm_op.hidden &&
                std::find(node->dependencies.begin(), node->dependencies.end(), norm_name) != node->dependencies.end())
            {
                if (!inj_name.empty()) return false;
                inj_name = name;
            }
        }
        out = {previous_write, norm_name, down_name, act_name, up_name, read_name, inj_name};
        return true;
    }

    struct GroupedVerifierQSAPreDecl
    {
        DeviceId device{};
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        Qwen4ExpStageRows hc_rows{};
        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        std::optional<RetainedROCmGroupedVerifierMTPInputMixDecl> mtp_input_mix;
        std::optional<PeerPushBinding> inline_embedding_peer_push;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        std::optional<GEMMStage::Params> injection;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead read;
        FusedQKVGEMMStage::Params qkv;
        QGateSplitStage::Params split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        bool has_qsa_indexer = true;
        const std::int32_t *live_rows_fallback = nullptr;
        std::optional<QwenSparseAttentionStage::Params> replay_stage;
        std::optional<QwenSparseAttentionStage::Params> snapshot_prior_stage;
        std::optional<QwenSparseAttentionStage::Params> retain_candidates_stage;
        std::optional<KVCacheAppendStage::Params> kv_append;
        std::optional<GEMMStage::Params> key_proj;
        std::optional<GEMMStage::Params> query_proj;
        std::optional<QwenSparseAttentionStage::Params> no_ranking_indexer;
    };

    class RetainedROCmGroupedVerifierQSAPreStage final
        : public IComputeStage, public IWorkspaceConsumer, public IGraphOutputDemand
    {
    public:
        explicit RetainedROCmGroupedVerifierQSAPreStage(GroupedVerifierQSAPreDecl decl)
            : IComputeStage(decl.device),
              decl_(std::move(decl)),
              qsa_kernels_(qwen4exp::createROCmQwenSparseAttentionKernels())
        {
            const std::size_t m = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t H = static_cast<std::size_t>(decl_.hidden);
            const std::size_t R = static_cast<std::size_t>(decl_.low_rank);

            auto addIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmGroupedVerifierQSAPre input tensor missing");
                for (const auto &p : inputs_)
                    if (p.tensor == t && p.id == id && p.off == off)
                        return;
                inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmGroupedVerifierQSAPre output tensor missing");
                for (const auto &p : outputs_)
                    if (p.tensor == t && p.id == id && p.off == off)
                        return;
                outputs_.push_back({t, id, off, bytes, {}});
            };

            if (decl_.mtp_input_mix)
            {
                require(!decl_.prev_write,
                    "RetainedROCmGroupedVerifierQSAPre cannot combine prev_write and mtp_input_mix");
                const auto &mix = *decl_.mtp_input_mix;
                addIn(mix.hidden_in, mix.hidden_in_id, 0, mix.hidden_in->size_bytes());
                addIn(mix.embedding_in, mix.embedding_in_id, 0, mix.embedding_in->size_bytes());
                if (decl_.inline_embedding_peer_push)
                    addOut(mix.embedding_in, mix.embedding_in_id, 0, mix.embedding_in->size_bytes());
                addOut(mix.norm_hidden_out, mix.norm_hidden_out_id, 0, mix.norm_hidden_out->size_bytes());
                addOut(mix.norm_embedding_out, mix.norm_embedding_out_id, 0, mix.norm_embedding_out->size_bytes());
                if (mix.concat_out)
                    addOut(mix.concat_out, mix.concat_out_id, 0, mix.concat_out->size_bytes());
                addOut(mix.projected_out, mix.projected_out_id, 0, mix.projected_out->size_bytes());
            }
            else if (decl_.prev_write)
            {
                addIn(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer, 0, m * 4u * H * sizeof(float));
                addIn(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer, 0, m * H * sizeof(float));
                addIn(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer, 0, m * 4u * sizeof(float));
                addOut(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer, 0, m * 4u * H * sizeof(float));
            }
            else
            {
                addIn(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer, 0, m * 4u * H * sizeof(float));
            }

            addOut(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, 0, m * 4u * H * sizeof(float));
            if (decl_.injection)
            {
                addOut(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, 0,
                    m * 4u * sizeof(float));
            }
            addOut(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, 0, m * R * sizeof(float));
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated &&
                decl_.hc_up.hc_residual_down->activated != decl_.hc_down.C)
            {
                addOut(decl_.hc_up.hc_residual_down->activated,
                    decl_.hc_up.hc_residual_down->buffer, 0, m * R * sizeof(float));
            }
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor &&
                     decl_.hc_activation->output.tensor != decl_.hc_down.C)
            {
                addOut(decl_.hc_activation->output.tensor,
                    decl_.hc_activation->output.buffer, 0, m * R * sizeof(float));
            }
            addOut(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, 0, m * 4u * H * sizeof(float));
            addOut(decl_.read.output.tensor, decl_.read.output.buffer, 0, m * H * sizeof(float));

            const std::size_t q_bytes = m * static_cast<std::size_t>(decl_.split.n_heads) * kHeadDim * sizeof(float);
            const std::size_t kv_bytes = m * static_cast<std::size_t>(decl_.qkv.n_k) * sizeof(float);
            addOut(dynamic_cast<TensorBase *>(decl_.split.output_q), *decl_.split.output_q_buffer_id, 0, q_bytes);
            addOut(dynamic_cast<TensorBase *>(decl_.split.output_gate), *decl_.split.output_gate_buffer_id, 0, q_bytes);
            addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_k), *decl_.qkv.output_k_buffer_id, 0, kv_bytes);
            addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_v), *decl_.qkv.output_v_buffer_id, 0, kv_bytes);
            if (decl_.has_qsa_indexer)
            {
                require(decl_.key_proj.has_value() && decl_.replay_stage.has_value() && decl_.kv_append.has_value(),
                    "RetainedROCmGroupedVerifierQSAPre QSA mode requires key_proj, replay_stage, and kv_append");
                addOut(dynamic_cast<TensorBase *>(decl_.key_proj->C), *decl_.key_proj->c_buffer_id, 0, m * 128u * sizeof(float));
                if (decl_.query_proj)
                {
                    addOut(dynamic_cast<TensorBase *>(decl_.query_proj->C), *decl_.query_proj->c_buffer_id, 0,
                        m * 512u * sizeof(float));
                }

                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                addOut(decl_.replay_stage->replay.tensor, decl_.replay_stage->replay.buffer,
                    decl_.replay_stage->replay.byteOffset, sizeof(qwen4exp::QwenSparseReplay));
                addOut(prep.rowParameters->tensor, prep.rowParameters->buffer,
                    prep.rowParameters->byteOffset, m * sizeof(attention::AttentionDeviceParams));

                if (decl_.snapshot_prior_stage)
                {
                    const auto &snap = std::get<QwenSparseAttentionStage::SnapshotPrior>(decl_.snapshot_prior_stage->operation);
                    addIn(snap.acceptedPartial.tensor, snap.acceptedPartial.buffer,
                        snap.acceptedPartial.byteOffset, 4u * 128u * sizeof(float));
                    addOut(snap.output.storage.tensor, snap.output.storage.buffer,
                        snap.output.storage.byteOffset, sizeof(qwen4exp::QwenSparseTransactionPrior));
                    addOut(snap.traffic.tensor, snap.traffic.buffer,
                        snap.traffic.byteOffset, sizeof(qwen4exp::QwenSparsePriorTraffic));
                }
                if (decl_.retain_candidates_stage)
                {
                    const auto &ret = std::get<QwenSparseAttentionStage::RetainCandidates>(decl_.retain_candidates_stage->operation);
                    addOut(ret.retainedRawKey.tensor, ret.retainedRawKey.buffer,
                        ret.retainedRawKey.byteOffset, m * 128u * sizeof(float));
                    addOut(ret.copiedBytes.tensor, ret.copiedBytes.buffer,
                        ret.copiedBytes.byteOffset, sizeof(std::uint64_t));
                    pub_inputs_ = {{
                        {decl_.replay_stage->replay.buffer, BufferAccess::READ, "INT32", false},
                        {ret.retainedRawKey.buffer, BufferAccess::READ, "FP32", false}}};
                    pub_outputs_[0] = {ret.priorPartial.buffer, BufferAccess::WRITE, "FP32", false};
                }
                if (decl_.no_ranking_indexer)
                {
                    const auto &idx = std::get<QwenSparseAttentionStage::Indexer>(decl_.no_ranking_indexer->operation);
                    addIn(idx.priorPartial.tensor, idx.priorPartial.buffer,
                        idx.priorPartial.byteOffset, 4u * 128u * sizeof(float));
                    const std::size_t pool_bytes = static_cast<std::size_t>(idx.blockCapacity) * 128u * sizeof(float);
                    addIn(idx.pooledKeys.tensor, idx.pooledKeys.buffer, idx.pooledKeys.byteOffset, pool_bytes);
                    addOut(idx.pooledKeys.tensor, idx.pooledKeys.buffer, idx.pooledKeys.byteOffset, pool_bytes);
                    if (idx.pooledKeysQ8)
                    {
                        const std::size_t q8_bytes =
                            static_cast<std::size_t>(idx.blockCapacity) * sizeof(qwen4exp::QwenSparsePoolQ8Record);
                        addIn(idx.pooledKeysQ8->tensor, idx.pooledKeysQ8->buffer, idx.pooledKeysQ8->byteOffset, q8_bytes);
                        addOut(idx.pooledKeysQ8->tensor, idx.pooledKeysQ8->buffer, idx.pooledKeysQ8->byteOffset, q8_bytes);
                    }
                    addOut(idx.selected.tensor, idx.selected.buffer, idx.selected.byteOffset,
                        static_cast<std::size_t>(qwen4exp::QwenSparseSelected) * sizeof(std::int32_t));
                    addOut(idx.selectedCount.tensor, idx.selectedCount.buffer, idx.selectedCount.byteOffset,
                        sizeof(std::int32_t));
                    weights_.push_back(const_cast<TensorBase *>(idx.keyNorm.tensor));
                    if (idx.cosine) weights_.push_back(const_cast<TensorBase *>(idx.cosine->tensor));
                    if (idx.sine) weights_.push_back(const_cast<TensorBase *>(idx.sine->tensor));
                }
            }

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            if (decl_.mtp_input_mix)
            {
                if (decl_.mtp_input_mix->hidden_gain)
                    weights_.push_back(decl_.mtp_input_mix->hidden_gain);
                if (decl_.mtp_input_mix->embedding_gain)
                    weights_.push_back(decl_.mtp_input_mix->embedding_gain);
            }
            if (decl_.q_norm && decl_.q_norm->gamma) weights_.push_back(const_cast<ITensor *>(decl_.q_norm->gamma));
            if (decl_.k_norm && decl_.k_norm->gamma) weights_.push_back(const_cast<ITensor *>(decl_.k_norm->gamma));
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override { return "RetainedROCmGroupedVerifierQSAPreStage"; }
        bool isCollectiveStage() const override { return decl_.inline_embedding_peer_push.has_value(); }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        void attachInlineEmbeddingPeerPush(PeerPushBinding pp)
        {
            require(!admission_ && decl_.mtp_input_mix.has_value(),
                "RetainedROCmGroupedVerifierQSAPre attachInlineEmbeddingPeerPush requires cold MTP InputMix stage");
            decl_.inline_embedding_peer_push = pp;
            const auto &mix = *decl_.mtp_input_mix;
            for (const auto &p : outputs_)
                if (p.tensor == mix.embedding_in && p.id == mix.embedding_in_id && p.off == 0)
                    return;
            outputs_.push_back({mix.embedding_in, mix.embedding_in_id, 0, mix.embedding_in->size_bytes(), {}});
        }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
        bool isGraphCapturable() const override { return true; }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        bool hasVerifierStateCapture() const override { return decl_.retain_candidates_stage.has_value(); }
        bool requiresVerifierStateCaptureForPublication() const override { return hasVerifierStateCapture(); }
        void clearVerifierStateCaptureBindingAfterPublication() override {}

        std::span<const BufferBinding> verifierStatePublicationInputs() const noexcept override
        {
            return decl_.retain_candidates_stage
                ? std::span<const BufferBinding>{pub_inputs_}
                : std::span<const BufferBinding>{};
        }

        std::span<const BufferBinding> verifierStatePublicationOutputs() const noexcept override
        {
            return decl_.retain_candidates_stage
                ? std::span<const BufferBinding>{pub_outputs_}
                : std::span<const BufferBinding>{};
        }

        bool restoreVerifierStateCaptureRowFromDeviceIndex(
            std::span<const int> row_view,
            void *stream) override
        {
            if (!deviceVerifierStateMetadataCovers(row_view, 1, 1) ||
                !decl_.retain_candidates_stage || !qsa_kernels_ || !stream)
            {
                return false;
            }
            const auto &ret_stage = *decl_.retain_candidates_stage;
            const auto &a = std::get<QwenSparseAttentionStage::RetainCandidates>(ret_stage.operation);
            if (a.requestCount != 1)
                return false;
            if (a.terminalCounters)
                a.terminalCounters->requireRequest(device(), a.requestIndex);

            auto execution = gpuExecutionForVerifierPublication(stream);
            void *native_stream = execution.nativeStream();
            execution.requirePreparedInput(ret_stage.replay.tensor);
            execution.requirePreparedInput(a.retainedRawKey.tensor);
            execution.requirePreparedOutput(a.priorPartial.tensor);

            auto ptrAt = [](const auto &binding) -> void * {
                return static_cast<std::byte *>(binding.tensor->gpu_data_ptr()) + binding.byteOffset;
            };
            const auto *replay = static_cast<const qwen4exp::QwenSparseReplay *>(ptrAt(ret_stage.replay));
            const auto *original = a.transactionPrior.storage.tensor
                ? static_cast<const qwen4exp::QwenSparseTransactionPrior *>(ptrAt(a.transactionPrior.storage))
                : nullptr;
            const auto origins = a.verifierOrigins.words()
                ? RequestRowOrigins::nativeWords(
                      a.verifierOrigins.words() + static_cast<std::size_t>(a.requestIndex) * a.verifierOrigins.wordStride())
                : RequestRowOrigins::fixedStride(a.verifierOrigins.resolveNative(a.requestIndex), 1);

            qsa_kernels_->commitPartial({
                replay,
                original ? original->partial : static_cast<const float *>(ptrAt(a.priorPartial)),
                static_cast<const float *>(ptrAt(a.retainedRawKey)),
                AcceptedRequestPrefixes::fromFlatRows(
                    DeviceRequestRowRanges::deviceCounted(1, ret_stage.rowCapacity, &replay->live_rows),
                    row_view.data(), origins),
                static_cast<float *>(ptrAt(a.priorPartial)),
                original,
                ret_stage.tokenCapacity,
                a.terminalCounters ? a.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{}},
                native_stream);
            execution.publish(a.priorPartial.tensor);
            return true;
        }

        bool extractBatchedCommitPartial(
            std::span<const int> row_view,
            void *stream,
            void *&native_stream_out,
            std::optional<qwen4exp::QwenSparsePartialCommit> &commit_out)
        {
            if (!deviceVerifierStateMetadataCovers(row_view, 1, 1) ||
                !decl_.retain_candidates_stage || !qsa_kernels_ || !stream)
                return false;
            const auto &ret_stage = *decl_.retain_candidates_stage;
            const auto &a = std::get<QwenSparseAttentionStage::RetainCandidates>(ret_stage.operation);
            if (a.requestCount != 1)
                return false;
            if (a.terminalCounters)
                a.terminalCounters->requireRequest(device(), a.requestIndex);

            auto execution = gpuExecutionForVerifierPublication(stream);
            native_stream_out = execution.nativeStream();
            execution.requirePreparedInput(ret_stage.replay.tensor);
            execution.requirePreparedInput(a.retainedRawKey.tensor);
            execution.requirePreparedOutput(a.priorPartial.tensor);

            auto ptrAt = [](const auto &binding) -> void * {
                return static_cast<std::byte *>(binding.tensor->gpu_data_ptr()) + binding.byteOffset;
            };
            const auto *replay = static_cast<const qwen4exp::QwenSparseReplay *>(ptrAt(ret_stage.replay));
            const auto *original = a.transactionPrior.storage.tensor
                ? static_cast<const qwen4exp::QwenSparseTransactionPrior *>(ptrAt(a.transactionPrior.storage))
                : nullptr;
            const auto origins = a.verifierOrigins.words()
                ? RequestRowOrigins::nativeWords(
                      a.verifierOrigins.words() + static_cast<std::size_t>(a.requestIndex) * a.verifierOrigins.wordStride())
                : RequestRowOrigins::fixedStride(a.verifierOrigins.resolveNative(a.requestIndex), 1);

            commit_out.emplace(qwen4exp::QwenSparsePartialCommit{
                replay,
                original ? original->partial : static_cast<const float *>(ptrAt(a.priorPartial)),
                static_cast<const float *>(ptrAt(a.retainedRawKey)),
                AcceptedRequestPrefixes::fromFlatRows(
                    DeviceRequestRowRanges::deviceCounted(1, ret_stage.rowCapacity, &replay->live_rows),
                    row_view.data(), origins),
                static_cast<float *>(ptrAt(a.priorPartial)),
                original,
                ret_stage.tokenCapacity,
                a.terminalCounters ? a.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{}});
            return true;
        }

        void publishBatchedCommitOutput(void *stream)
        {
            if (!decl_.retain_candidates_stage || !stream)
                return;
            const auto &a = std::get<QwenSparseAttentionStage::RetainCandidates>(decl_.retain_candidates_stage->operation);
            auto execution = gpuExecutionForVerifierPublication(stream);
            execution.publish(a.priorPartial.tensor);
        }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            auto hasOut = [&](BufferId id) {
                return std::any_of(outputs_.begin(), outputs_.end(),
                    [&](const auto &o) { return o.id == id; });
            };
            auto hasIn = [&](BufferId id) {
                return std::any_of(inputs_.begin(), inputs_.end(),
                    [&](const auto &in) { return in.id == id; });
            };
            auto added = [&](const auto &views, BufferId id) {
                return std::any_of(views.begin(), views.end(),
                    [&](const auto &v) { return v.id == id; });
            };
            for (const auto &in : inputs_)
            {
                if (hasOut(in.id))
                {
                    if (!added(c.inouts, in.id))
                        c.addPreallocatedInOut(in.id);
                }
                else if (!added(c.inputs, in.id))
                {
                    c.addInput(in.id);
                }
            }
            for (const auto &out : outputs_)
            {
                if (!hasIn(out.id) && !added(c.outputs, out.id))
                    c.addOutput(out.id);
            }
            if (decl_.hc_rows.liveRows)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.hc_rows.liveRows->value))
                    c.addInput(a->buffer);
            }
            if (decl_.mtp_input_mix && decl_.mtp_input_mix->live_rows_input)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.mtp_input_mix->live_rows_input->value))
                    c.addInput(a->buffer);
            }
            for (auto *w : weights_) c.addWeight(w);
            if (decl_.mtp_input_mix && decl_.mtp_input_mix->fc_store && decl_.mtp_input_mix->fc_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.mtp_input_mix->fc_weight),
                    decl_.mtp_input_mix->fc_store, *decl_.mtp_input_mix->fc_ref);
            if (decl_.injection && decl_.injection->prepared_store && decl_.injection->prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.injection->B),
                    decl_.injection->prepared_store, *decl_.injection->prepared_ref);
            if (decl_.hc_down.prepared_store && decl_.hc_down.prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B),
                    decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            if (decl_.hc_up.prepared_store && decl_.hc_up.prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B),
                    decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
            if (decl_.qkv.prepared_store)
            {
                if (decl_.qkv.prepared_ref_q)
                    c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wq), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_q);
                if (decl_.qkv.prepared_ref_k)
                    c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wk), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_k);
                if (decl_.qkv.prepared_ref_v)
                    c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wv), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_v);
            }
            if (decl_.key_proj && decl_.key_proj->prepared_store && decl_.key_proj->prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.key_proj->B),
                    decl_.key_proj->prepared_store, *decl_.key_proj->prepared_ref);
            if (decl_.query_proj && decl_.query_proj->prepared_store && decl_.query_proj->prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.query_proj->B),
                    decl_.query_proj->prepared_store, *decl_.query_proj->prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override
        {
            StageBufferRequirements req;
            for (std::size_t i = 0; i < inputs_.size(); ++i)
                req.addInput("in_" + std::to_string(i), inputs_[i].tensor->shape(), BufferTensorType::FP32);
            for (std::size_t i = 0; i < outputs_.size(); ++i)
                req.addOutput("out_" + std::to_string(i), outputs_[i].tensor->shape(), BufferTensorType::FP32);
            return req;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            req.buffers.emplace_back(kPreScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace, "RetainedROCmGroupedVerifierQSAPre workspace changed");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmGroupedVerifierQSAPre must retire before unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ &&
                    workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                    !isGraphCaptureActive(),
                "RetainedROCmGroupedVerifierQSAPre requires valid context, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);

            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.off + in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.off + out.bytes);

            const std::size_t scratch_bytes = native::groupedVerifierQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            scratch_ = workspace_->retainBuffer(kPreScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmGroupedVerifierQSAPre failed to retain scratch");
            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(common::kBarrierBytes, std::byte{0}), stream);

            auto ptrAt = [](const auto &binding) -> void * {
                return static_cast<std::byte *>(binding.tensor->gpu_data_ptr()) + binding.byteOffset;
            };
            auto weightPtr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };

            native::GroupedVerifierQSAPreInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.has_qsa_indexer = decl_.has_qsa_indexer;
            const std::int32_t *live_fallback =
                (decl_.kv_append && decl_.kv_append->request_sequence_lengths_device)
                    ? decl_.kv_append->request_sequence_lengths_device
                    : decl_.live_rows_fallback;
            if (!live_fallback && decl_.mtp_input_mix)
                live_fallback = decl_.mtp_input_mix->live_rows_fallback;
            inv.live_rows = resolveLiveRowsPtr(
                decl_.hc_rows.liveRows ? decl_.hc_rows.liveRows
                                       : (decl_.mtp_input_mix ? decl_.mtp_input_mix->live_rows_input : std::nullopt),
                live_fallback,
                device());
            inv.hc.hidden = decl_.hidden;
            inv.hc.low_rank = decl_.low_rank;
            inv.hc.hc_eps = decl_.hc_eps;

            if (decl_.mtp_input_mix)
            {
                const auto &mix = *decl_.mtp_input_mix;
                require(mix.hidden_gain && mix.hidden_gain->gpu_data_ptr() &&
                        mix.embedding_gain && mix.embedding_gain->gpu_data_ptr(),
                    "RetainedROCmGroupedVerifierQSAPre MTP InputMix norm gains not on device");
                inv.has_mtp_input_mix = true;
                inv.mtp_mix.eps = mix.eps;
                inv.mtp_mix.hidden_in = static_cast<const float *>(mix.hidden_in->gpu_data_ptr());
                inv.mtp_mix.hidden_norm_gamma = static_cast<const float *>(mix.hidden_gain->gpu_data_ptr());
                inv.mtp_mix.norm_hidden_out = static_cast<float *>(mix.norm_hidden_out->gpu_data_ptr());
                inv.mtp_mix.embedding_in = static_cast<const float *>(mix.embedding_in->gpu_data_ptr());
                if (decl_.inline_embedding_peer_push)
                {
                    inv.mtp_mix.embedding_in_out = static_cast<float *>(mix.embedding_in->gpu_data_ptr());
                    inv.mtp_mix.inline_embedding_peer_push_enabled = true;
                    inv.mtp_mix.inline_embedding_peer_push = *decl_.inline_embedding_peer_push;
                }
                inv.mtp_mix.embedding_norm_gamma = static_cast<const float *>(mix.embedding_gain->gpu_data_ptr());
                inv.mtp_mix.norm_embedding_out = static_cast<float *>(mix.norm_embedding_out->gpu_data_ptr());
                inv.mtp_mix.concat_out = mix.concat_out ? static_cast<float *>(mix.concat_out->gpu_data_ptr()) : nullptr;
                inv.mtp_mix.projected_out = static_cast<float *>(mix.projected_out->gpu_data_ptr());
                auto *efc = resolveEngineFromParams(mix.fc_store, mix.fc_ref, std::nullopt, mix.fc_weight, device());
                require(exportVerifierOperand(efc, decl_.hidden, decl_.hidden, 2 * decl_.hidden, true, std::nullopt, inv.mtp_mix.fc),
                    "RetainedROCmGroupedVerifierQSAPre unsupported MTP InputMix fc operand");
                inv.hc.has_previous_write = false;
                inv.hc.trunk_out = inv.mtp_mix.projected_out;
            }
            else if (decl_.prev_write)
            {
                inv.hc.has_previous_write = true;
                inv.hc.prev_write_residual = static_cast<const float *>(decl_.prev_write->residual.tensor->gpu_data_ptr());
                inv.hc.prev_write_block = static_cast<const float *>(decl_.prev_write->block.tensor->gpu_data_ptr());
                inv.hc.prev_write_gates = static_cast<const float *>(decl_.prev_write->gateLogits.tensor->gpu_data_ptr());
                inv.hc.trunk_out = static_cast<float *>(decl_.prev_write->output.tensor->gpu_data_ptr());
            }
            else
            {
                inv.hc.has_previous_write = false;
                inv.hc.trunk_out = static_cast<float *>(decl_.branch_norm.input.tensor->gpu_data_ptr());
            }
            inv.hc.norm_gain = static_cast<const float *>(decl_.branch_norm.gain.tensor->gpu_data_ptr());
            inv.hc.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

            if (decl_.injection)
            {
                auto *eng = resolveEngineFromParams(
                    decl_.injection->prepared_store, decl_.injection->prepared_ref, std::nullopt, decl_.injection->B, device());
                require(exportVerifierOperand(eng, 4, 4, 4 * decl_.hidden, true, std::nullopt, inv.hc.injection),
                    "RetainedROCmGroupedVerifierQSAPre unsupported injection operand");
                inv.hc.injection_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.injection->C)->gpu_data_ptr());
            }
            {
                auto *eng_d = resolveEngineFromParams(decl_.hc_down.prepared_store, decl_.hc_down.prepared_ref, std::nullopt, decl_.hc_down.B, device());
                auto *eng_u = resolveEngineFromParams(decl_.hc_up.prepared_store, decl_.hc_up.prepared_ref, std::nullopt, decl_.hc_up.B, device());
                const bool two_term_up = decl_.hc_up.hc_residual_down.has_value();
                require(exportVerifierOperand(eng_d, decl_.low_rank, decl_.low_rank, 4 * decl_.hidden, true, std::nullopt, inv.hc.hc_down),
                    "RetainedROCmGroupedVerifierQSAPre unsupported hc_down");
                require(exportVerifierOperand(eng_u, 4 * decl_.hidden, 4 * decl_.hidden, decl_.low_rank, true, std::nullopt, inv.hc.hc_up, two_term_up),
                    "RetainedROCmGroupedVerifierQSAPre unsupported hc_up");
                inv.hc.two_term_up = two_term_up &&
                    (inv.hc.hc_up.encoding == common::WeightEncoding::NativeQuantised);
            }
            inv.hc.raw_down_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_down.C)->gpu_data_ptr());
            inv.hc.activated_down_out = output_demand_.contains(FullNativeHCFFNOutputRole::HCActivated)
                ? (decl_.hc_activation
                       ? static_cast<float *>(decl_.hc_activation->output.tensor->gpu_data_ptr())
                       : ((decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                              ? static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr())
                              : inv.hc.raw_down_out))
                : nullptr;
            inv.hc.read_logits_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_up.C)->gpu_data_ptr());
            inv.hc.optional_read_logits_omittable = !output_demand_.contains(FullNativeHCFFNOutputRole::HCUp);
            inv.hc.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            {
                const auto &qkv = decl_.qkv;
                auto *eq = resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, device());
                auto *ek = resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, device());
                auto *ev = resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, device());
                require(exportVerifierOperand(eq, qkv.n_q, qkv.original_output_slice_q ? qkv.original_output_slice_q->policyColumns() : qkv.n_q,
                            decl_.hidden, true, qkv.original_output_slice_q, inv.wq) &&
                        exportVerifierOperand(ek, qkv.n_k, qkv.original_output_slice_k ? qkv.original_output_slice_k->policyColumns() : qkv.n_k,
                            decl_.hidden, true, qkv.original_output_slice_k, inv.wk) &&
                        exportVerifierOperand(ev, qkv.n_v, qkv.original_output_slice_v ? qkv.original_output_slice_v->policyColumns() : qkv.n_v,
                            decl_.hidden, true, qkv.original_output_slice_v, inv.wv),
                    "RetainedROCmGroupedVerifierQSAPre unsupported QKV operands");
            }

            inv.Q_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.split.output_q)->gpu_data_ptr());
            inv.fa_gate_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.split.output_gate)->gpu_data_ptr());
            inv.K_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.qkv.output_k)->gpu_data_ptr());
            inv.V_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.qkv.output_v)->gpu_data_ptr());

            inv.q_norm_gamma = decl_.q_norm ? weightPtr(decl_.q_norm->gamma) : nullptr;
            inv.k_norm_gamma = decl_.k_norm ? weightPtr(decl_.k_norm->gamma) : nullptr;
            inv.qk_norm_eps = decl_.q_norm ? decl_.q_norm->eps : (decl_.k_norm ? decl_.k_norm->eps : 1e-6f);
            inv.local_q_heads = decl_.split.n_heads;
            inv.local_kv_heads = decl_.qkv.n_k / kHeadDim;
            inv.rotary_dim = std::max(8, static_cast<int>(std::lround(
                static_cast<double>(kHeadDim) * static_cast<double>(decl_.rope.partial_rotary_factor))));
            inv.rope_neg_log_theta = -std::log(decl_.rope.theta_base);
            inv.skip_k_rope = decl_.rope.skip_k;
            inv.position_ids_device = static_cast<const std::int32_t *>(decl_.rope.position_ids_device);
            inv.first_position = 0;

            if (decl_.has_qsa_indexer)
            {
                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                const auto *row_params_ptr = static_cast<const attention::AttentionDeviceParams *>(ptrAt(*prep.rowParameters));
                const auto &kva = *decl_.kv_append;
                const attention::AttentionKeyCachePolicy kv_key_policy{
                    .encoding = decl_.rope.skip_k
                                    ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                                    : attention::AttentionKeyCacheEncoding::PostRotary,
                    .rope_theta = decl_.rope.theta_base,
                    .partial_rotary_factor = decl_.rope.partial_rotary_factor,
                };
                if (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1)
                    kva.kv_cache->configureQ81KeyCachePolicy(kv_key_policy);
                const auto kv_view = kva.kv_cache->acquireSparseAttentionNativeView(
                    kva.layer_idx, kva.seq_idx, row_params_ptr, kv_key_policy, stream);
                const bool kv_is_q8_1 =
                    (kv_view.keys.codec == TensorType::Q8_1 && kv_view.values.codec == TensorType::Q8_1);
                require(((kv_view.keys.codec == TensorType::FP16 && kv_view.values.codec == TensorType::FP16) || kv_is_q8_1) &&
                        kv_view.keys.data && kv_view.values.data &&
                        kv_view.keys.token_stride_bytes == kv_view.values.token_stride_bytes &&
                        kv_view.keys.head_stride_bytes == kv_view.values.head_stride_bytes,
                    "RetainedROCmGroupedVerifierQSAPre requires native FP16 or Q8_1 KV cache banks");
                int *ring_head = kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx);
                int *cached_tokens = kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx);
                require(ring_head && cached_tokens, "RetainedROCmGroupedVerifierQSAPre missing KV ring cursors");

                inv.d_cached_tokens = cached_tokens;
                inv.d_ring_head = ring_head;
                if (kva.append_semantics == KVCacheAppendSemantics::Standard)
                {
                    inv.d_cached_tokens_mut = cached_tokens;
                    inv.d_ring_head_mut = ring_head;
                }
                if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
                {
                    inv.position_ids_device = resolveLiveRowsPtr(*pos_in, static_cast<const std::int32_t *>(decl_.rope.position_ids_device), device());
                    inv.first_position = 0;
                }
                else if (const auto *contig = std::get_if<QwenSparseAttentionStage::PrepareReplay::ContiguousPositions>(&prep.positionIds))
                {
                    inv.position_ids_device = static_cast<const std::int32_t *>(decl_.rope.position_ids_device);
                    inv.first_position = contig->first;
                }
                inv.kv_token_capacity = kva.kv_cache->max_seq_len();
                inv.replay_out = static_cast<qwen4exp::QwenSparseReplay *>(ptrAt(decl_.replay_stage->replay));
                inv.row_params_out = static_cast<attention::AttentionDeviceParams *>(ptrAt(*prep.rowParameters));

                if (decl_.snapshot_prior_stage)
                {
                    const auto &snap = std::get<QwenSparseAttentionStage::SnapshotPrior>(decl_.snapshot_prior_stage->operation);
                    if (snap.terminalCounters)
                        snap.terminalCounters->requireFor(device());
                    inv.has_snapshot_prior = true;
                    inv.accepted_partial = static_cast<const float *>(ptrAt(snap.acceptedPartial));
                    inv.transaction_prior = static_cast<qwen4exp::QwenSparseTransactionPrior *>(ptrAt(snap.output.storage));
                    inv.prior_traffic = static_cast<qwen4exp::QwenSparsePriorTraffic *>(ptrAt(snap.traffic));
                    inv.prior_work_counters = snap.terminalCounters ? snap.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{};
                }

                {
                    auto *ekey = resolveEngineFromParams(decl_.key_proj->prepared_store, decl_.key_proj->prepared_ref, std::nullopt, decl_.key_proj->B, device());
                    require(exportVerifierOperand(ekey, 128, 128, decl_.hidden, true, std::nullopt, inv.qsa_key),
                        "RetainedROCmGroupedVerifierQSAPre unsupported qsa_key operand");
                }
                if (decl_.query_proj)
                {
                    auto *equery = resolveEngineFromParams(decl_.query_proj->prepared_store, decl_.query_proj->prepared_ref, std::nullopt, decl_.query_proj->B, device());
                    require(exportVerifierOperand(equery, 512, 512, decl_.hidden, true, std::nullopt, inv.qsa_query),
                        "RetainedROCmGroupedVerifierQSAPre unsupported qsa_query operand");
                    inv.has_query_proj = true;
                    inv.query_ranking_only_guard = decl_.query_proj->projection_row_work.has_value();
                    inv.query_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.query_proj->C)->gpu_data_ptr());
                }
                inv.raw_key_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.key_proj->C)->gpu_data_ptr());
                inv.local_kv_heads = kva.kv_cache->local_n_kv_heads();
                inv.kv_keys_data = const_cast<void *>(kv_view.keys.data);
                inv.kv_values_data = const_cast<void *>(kv_view.values.data);
                inv.kv_token_stride_bytes = kv_view.keys.token_stride_bytes;
                inv.kv_head_stride_bytes = kv_view.keys.head_stride_bytes;
                inv.kv_is_q8_1 = kv_is_q8_1;
                inv.kv_k_hadamard_basis = kv_is_q8_1 ? kv_view.keys.q81_hadamard_basis : kv_hadamard::KVHadamardBasis::None;
                inv.kv_v_hadamard_basis = kv_is_q8_1 ? kv_view.values.q81_hadamard_basis : kv_hadamard::KVHadamardBasis::None;

                if (decl_.retain_candidates_stage)
                {
                    const auto &ret = std::get<QwenSparseAttentionStage::RetainCandidates>(decl_.retain_candidates_stage->operation);
                    if (ret.terminalCounters)
                        ret.terminalCounters->requireRequest(device(), ret.requestIndex);
                    inv.has_retain_candidates = true;
                    inv.retained_raw_key_out = static_cast<float *>(ptrAt(ret.retainedRawKey));
                    inv.retained_copied_bytes = static_cast<std::uint64_t *>(ptrAt(ret.copiedBytes));
                    inv.retain_work_counters = ret.terminalCounters ? ret.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{};
                }
                if (decl_.no_ranking_indexer)
                {
                    const auto &idx = std::get<QwenSparseAttentionStage::Indexer>(decl_.no_ranking_indexer->operation);
                    inv.has_no_ranking_indexer = true;
                    inv.no_ranking_indexer = qwen4exp::QwenSparseIndexer{
                        .replay = inv.replay_out,
                        .query = nullptr,
                        .raw_keys = static_cast<const float *>(ptrAt(idx.rawKey)),
                        .partial_keys = static_cast<const float *>(ptrAt(idx.priorPartial)),
                        .pooled_keys = static_cast<float *>(ptrAt(idx.pooledKeys)),
                        .query_norm = nullptr,
                        .key_norm = weightPtr(idx.keyNorm.tensor),
                        .cosine = idx.cosine ? weightPtr(idx.cosine->tensor) : nullptr,
                        .sine = idx.sine ? weightPtr(idx.sine->tensor) : nullptr,
                        .prepared_query = nullptr,
                        .scores = nullptr,
                        .selected = static_cast<std::int32_t *>(ptrAt(idx.selected)),
                        .selected_count = static_cast<std::int32_t *>(ptrAt(idx.selectedCount)),
                        .row_capacity = decl_.no_ranking_indexer->rowCapacity,
                        .token_capacity = decl_.no_ranking_indexer->tokenCapacity,
                        .block_capacity = idx.blockCapacity,
                        .position_capacity = idx.positionCapacity,
                        .rotary_dim = idx.rotaryDim,
                        .norm_epsilon = idx.epsilon,
                        .representation = idx.representation,
                        .rotary_source = idx.rotarySource,
                        .rope_theta = idx.ropeTheta,
                        .inverse_frequencies = (idx.rotarySource == qwen4exp::QwenSparseRotarySource::AnalyticTheta)
                            ? qwen4exp::makeQwenSparsePowerFrequencies(idx.ropeTheta, idx.rotaryDim)
                            : qwen4exp::QwenSparsePowerFrequencies{},
                        .transaction_prior = nullptr,
                        .pool_selection = idx.poolSelection,
                        .selection_observations = nullptr,
                        .query_demand = idx.queryDemand,
                        .pooled_keys_q8 = idx.pooledKeysQ8
                            ? static_cast<qwen4exp::QwenSparsePoolQ8Record *>(ptrAt(*idx.pooledKeysQ8))
                            : nullptr,
                        .query_q8_meta = nullptr};
                }
            }
            else if (decl_.kv_append)
            {
                const auto &kva = *decl_.kv_append;
                const attention::AttentionKeyCachePolicy kv_key_policy{
                    .encoding = decl_.rope.skip_k
                                    ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                                    : attention::AttentionKeyCacheEncoding::PostRotary,
                    .rope_theta = decl_.rope.theta_base,
                    .partial_rotary_factor = decl_.rope.partial_rotary_factor,
                };
                if (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1)
                    kva.kv_cache->configureQ81KeyCachePolicy(kv_key_policy);
                const auto ring_view = kva.kv_cache->describeDeviceReadStorage({
                    .layer = kva.layer_idx,
                    .first_sequence = kva.seq_idx,
                    .request_count = 1,
                    .kind = IKVCache::DeviceReadStorageKind::NativeRing,
                });
                const bool kv_is_q8_1 = ring_view.has_value() && ring_view->type == TensorType::Q8_1;
                const std::size_t expected_cols = kv_is_q8_1
                    ? static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) *
                          static_cast<std::size_t>(kHeadDim / Q8_1Block::BLOCK_SIZE)
                    : static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) * kHeadDim;
                require(ring_view.has_value() &&
                        (ring_view->type == TensorType::FP16 || kv_is_q8_1) &&
                        ring_view->key && ring_view->value &&
                        ring_view->columns == expected_cols,
                    "RetainedROCmGroupedVerifierQSAPre dense FA requires native FP16 or Q8_1 ring KV storage");
                int *ring_head = kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx);
                int *cached_tokens = kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx);
                require(ring_head && cached_tokens,
                    "RetainedROCmGroupedVerifierQSAPre dense FA missing canonical KV ring cursors");
                inv.has_dense_kv_append = true;
                inv.d_ring_head = ring_head;
                inv.d_cached_tokens = cached_tokens;
                inv.d_ring_head_mut = ring_head;
                inv.d_cached_tokens_mut = cached_tokens;
                inv.kv_token_capacity = kva.kv_cache->max_seq_len();
                inv.local_kv_heads = kva.kv_cache->local_n_kv_heads();
                inv.kv_keys_data = ring_view->key;
                inv.kv_values_data = ring_view->value;
                inv.kv_is_q8_1 = kv_is_q8_1;
                if (kv_is_q8_1)
                {
                    constexpr std::size_t kQ81HeadBytes = (kHeadDim / Q8_1Block::BLOCK_SIZE) * sizeof(Q8_1Block);
                    inv.kv_head_stride_bytes = kQ81HeadBytes;
                    inv.kv_token_stride_bytes = static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) * kQ81HeadBytes;
                    const auto hpol = kva.kv_cache->q81HadamardPolicy();
                    inv.kv_k_hadamard_basis = hpol.k_basis;
                    inv.kv_v_hadamard_basis = hpol.v_basis;
                }
                else
                {
                    inv.kv_token_stride_bytes = ring_view->columns * sizeof(std::uint16_t);
                    inv.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t);
                }
            }

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::GroupedVerifierQSAPreAdmission admitted{};
            require(native::prepareROCmGroupedVerifierQSAPre(inv, device().ordinal, admitted) == hipSuccess,
                "RetainedROCmGroupedVerifierQSAPre native admission failed");
            workspace_id_ = workspace_->id();
            admission_ = admitted;
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmGroupedVerifierQSAPre participant changed");
            auto execution = gpuExecution();
            validateStorage(execution.nativeStream());

            const hipError_t st = native::launchROCmGroupedVerifierQSAPre(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmGroupedVerifierQSAPre launch failed: " +
                                         std::string(hipGetErrorString(st)));

            for (const auto &out : outputs_)
                execution.publish(out.tensor);
            return true;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            stream_ = nullptr;
            workspace_id_ = 0;
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
        }

        uint64_t graphCaptureVariantSignature() const override
        {
            uint64_t sig = 0x52B91C3E8A44D107ULL;
            auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<uint64_t>(decl_.row_capacity));
            mix(static_cast<uint64_t>(decl_.hidden));
            mix(static_cast<uint64_t>(decl_.split.n_heads));
            mix(static_cast<uint64_t>(decl_.has_qsa_indexer));
            mix(static_cast<uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<uint64_t>(decl_.mtp_input_mix.has_value()));
            mixPeerPushBinding(mix, decl_.inline_embedding_peer_push);
            mix(static_cast<uint64_t>(decl_.kv_append.has_value()));
            mix(static_cast<uint64_t>(decl_.query_proj.has_value()));
            mix(static_cast<uint64_t>(decl_.snapshot_prior_stage.has_value()));
            mix(static_cast<uint64_t>(decl_.retain_candidates_stage.has_value()));
            mix(static_cast<uint64_t>(decl_.no_ranking_indexer.has_value()));
            mix(static_cast<uint64_t>(output_demand_.bits()));
            if (admission_)
            {
                validateStorage(stream_);
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid_blocks);
                mix(admission_->block_threads);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(static_cast<uint64_t>(admission_->invocation.has_dense_kv_append));
                mix(static_cast<uint64_t>(admission_->invocation.has_mtp_input_mix));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_keys_data));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_values_data));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.d_ring_head_mut));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.d_cached_tokens_mut));
                mix(static_cast<uint64_t>(admission_->invocation.kv_token_capacity));
                mix(static_cast<uint64_t>(admission_->invocation.kv_is_q8_1));
                mix(static_cast<uint64_t>(admission_->invocation.kv_k_hadamard_basis));
                mix(static_cast<uint64_t>(admission_->invocation.kv_v_hadamard_basis));
                if (admission_->invocation.has_mtp_input_mix)
                {
                    mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.mtp_mix.fc.quantised.payload));
                    mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.mtp_mix.hidden_norm_gamma));
                    mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.mtp_mix.embedding_norm_gamma));
                }
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig;
        }

        std::optional<StageDumpInfo> coldSnapshotPublicationDeclaration() const override
        {
            StageDumpInfo info;
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                info.addOutput("hc_activated_down", decl_.hc_up.hc_residual_down->activated,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(decl_.low_rank));
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
                info.addOutput("hc_activated_down", decl_.hc_activation->output.tensor,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(decl_.low_rank));
            if (auto *up_t = dynamic_cast<TensorBase *>(decl_.hc_up.C))
                info.addOutput("hc_read_logits", up_t,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(4 * decl_.hidden));
            if (auto *q_t = dynamic_cast<TensorBase *>(decl_.split.output_q))
                info.addOutput("q_out", q_t, static_cast<std::size_t>(decl_.row_capacity), q_t->cols());
            return info;
        }

        void sealGraphOutputDemand(
            const ComputeGraph &graph,
            const BufferArena &arena,
            std::span<const std::string> selected,
            std::uint64_t snapshot_epoch) override
        {
            const auto &order = graph.getExecutionOrder();
            const auto prod = std::find_if(order.begin(), order.end(),
                [&](const std::string &n) { return graph.getNode(n)->stage.get() == this; });
            require(prod != order.end(), "RetainedROCmGroupedVerifierQSAPre missing producer node in graph");
            require(!output_seal_ || (output_seal_->first == graph.topologyGeneration() && output_seal_->second == snapshot_epoch),
                "RetainedROCmGroupedVerifierQSAPre output demand generation changed");
            std::vector<FullNativeHCFFNOutputBinding> candidates;
            auto addCand = [&](FullNativeHCFFNOutputRole role, const TensorBase *t, BufferId id) {
                if (!t || !t->transferStorageOwner() || arena.getTensor(id) != t || t->size_bytes() == 0)
                    return;
                for (const auto &c : candidates)
                    if (c.tensor->transferStorageOwner() == t->transferStorageOwner())
                        return;
                candidates.push_back({role, *prod, t, id, 0, t->size_bytes()});
            };
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_up.hc_residual_down->activated,
                        decl_.hc_up.hc_residual_down->buffer);
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
                addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_activation->output.tensor,
                        decl_.hc_activation->output.buffer);
            if (decl_.hc_up.c_buffer_id)
                addCand(FullNativeHCFFNOutputRole::HCUp, dynamic_cast<const TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id);
            auto obs = FullNativeHCFFNOutputDemand::none();
            auto hasCand = [&](FullNativeHCFFNOutputRole r) {
                return std::any_of(candidates.begin(), candidates.end(), [&](const auto &c) { return c.role == r; });
            };
            for (const auto &s : selected)
            {
                if (s == "hc_activated_down" && hasCand(FullNativeHCFFNOutputRole::HCActivated))
                    obs = obs.with(FullNativeHCFFNOutputRole::HCActivated);
                else if (s == "hc_read_logits" && hasCand(FullNativeHCFFNOutputRole::HCUp))
                    obs = obs.with(FullNativeHCFFNOutputRole::HCUp);
            }
            auto resolved = resolveFullNativeHCFFNOutputDemand(graph, arena, *prod, candidates, obs);
            for (auto r : {FullNativeHCFFNOutputRole::HCActivated, FullNativeHCFFNOutputRole::HCUp})
                if (!hasCand(r)) resolved = resolved.with(r);
            output_demand_ = resolved;
            output_seal_ = std::pair{graph.topologyGeneration(), snapshot_epoch};
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            for (const auto &in : inputs_)
                info.addInput("input", in.tensor, static_cast<std::size_t>(decl_.row_capacity), in.tensor->cols());
            for (const auto &out : outputs_)
                info.addOutput("output", out.tensor, static_cast<std::size_t>(decl_.row_capacity), out.tensor->cols());
            return info;
        }

    private:
        struct Port
        {
            TensorBase *tensor = nullptr;
            BufferId id{};
            std::size_t off = 0;
            std::size_t bytes = 0;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };

        void validateStorage(void *stream) const
        {
            require(admission_ && stream == stream_ && workspace_ &&
                    workspace_->id() == workspace_id_ &&
                    workspace_->getBuffer(kPreScratchBank) == scratch_->data(),
                "RetainedROCmGroupedVerifierQSAPre captured stream or workspace generation changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.off + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.off + out.bytes);
        }

        GroupedVerifierQSAPreDecl decl_;
        std::unique_ptr<qwen4exp::IQwenSparseAttentionKernels> qsa_kernels_;
        std::vector<Port> inputs_;
        std::vector<Port> outputs_;
        std::vector<ITensor *> weights_;
        std::array<BufferBinding, 2> pub_inputs_{};
        std::array<BufferBinding, 1> pub_outputs_{};
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        void *stream_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        FullNativeHCFFNOutputDemand output_demand_ = FullNativeHCFFNOutputDemand::all();
        std::optional<std::pair<std::uint64_t, std::uint64_t>> output_seal_;
        std::optional<native::GroupedVerifierQSAPreAdmission> admission_;
    };

    struct GroupedVerifierQSAPostDecl
    {
        DeviceId device{};
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int feature_dim = 0;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        std::optional<QwenSparseAttentionStage::Params> attn_stage;
        std::optional<QwenSparseAttentionStage::CommitPartial> commit_partial;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
        std::optional<PeerPushBinding> inline_out_peer_push;
    };

    class RetainedROCmGroupedVerifierQSAPostStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedROCmGroupedVerifierQSAPostStage(GroupedVerifierQSAPostDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t m = static_cast<std::size_t>(decl_.row_capacity);
            attn_tensor_ = dynamic_cast<TensorBase *>(decl_.gate.input);
            gate_tensor_ = dynamic_cast<TensorBase *>(decl_.gate.gate);
            out_tensor_ = dynamic_cast<TensorBase *>(decl_.wo.C);
            require(attn_tensor_ && gate_tensor_ && out_tensor_,
                "RetainedROCmGroupedVerifierQSAPost tensors missing");
            attn_bytes_ = m * static_cast<std::size_t>(decl_.feature_dim) * sizeof(float);
            out_bytes_ = m * static_cast<std::size_t>(decl_.hidden) * sizeof(float);

            auto addExtraIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmGroupedVerifierQSAPost extra input missing");
                for (const auto &p : extra_inputs_)
                    if (p.tensor == t && p.id == id && p.off == off)
                        return;
                extra_inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addExtraOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmGroupedVerifierQSAPost extra output missing");
                for (const auto &p : extra_outputs_)
                    if (p.tensor == t && p.id == id && p.off == off)
                        return;
                extra_outputs_.push_back({t, id, off, bytes, {}});
            };
            if (decl_.attn_stage)
            {
                const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage->operation);
                require(decl_.row_capacity == 1 && sel.rowParameters && sel.gpuPartials && !sel.gate &&
                        sel.arithmetic == qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33,
                    "RetainedROCmGroupedVerifierQSAPost fused attention requires M=1 TileFP16WithFP32Totals33");
                if (sel.native.keyPolicy.transformsOnRead() &&
                    sel.keyRotarySource == qwen4exp::QwenSparseRotarySource::CanonicalEngineTheta)
                    key_neg_log_theta_ = -std::log(sel.native.keyPolicy.rope_theta);
                addExtraIn(decl_.attn_stage->replay.tensor, decl_.attn_stage->replay.buffer,
                    decl_.attn_stage->replay.byteOffset, sizeof(qwen4exp::QwenSparseReplay));
                addExtraIn(sel.query.tensor, sel.query.buffer, sel.query.byteOffset,
                    static_cast<std::size_t>(sel.queryHeads) * kHeadDim * sizeof(float));
                addExtraIn(sel.selected.tensor, sel.selected.buffer, sel.selected.byteOffset,
                    static_cast<std::size_t>(qwen4exp::QwenSparseSelected) * sizeof(std::int32_t));
                addExtraIn(sel.selectedCount.tensor, sel.selectedCount.buffer, sel.selectedCount.byteOffset,
                    sizeof(std::int32_t));
                addExtraIn(sel.rowParameters->tensor, sel.rowParameters->buffer, sel.rowParameters->byteOffset,
                    sizeof(attention::AttentionDeviceParams));
                const std::size_t parts = static_cast<std::size_t>(
                    qwen4exp::qwenSparseAttentionPartialCount(sel.arithmetic));
                addExtraOut(sel.gpuPartials->tensor, sel.gpuPartials->buffer, sel.gpuPartials->byteOffset,
                    static_cast<std::size_t>(sel.queryHeads) * parts * sizeof(qwen4exp::QwenSparseAttentionPartial));
                if (sel.observations)
                {
                    addExtraOut(sel.observations->tensor, sel.observations->buffer, sel.observations->byteOffset,
                        static_cast<std::size_t>(sel.queryHeads) * sizeof(qwen4exp::QwenSparseAttentionObservation));
                }
                if (sel.keyCosine) extra_weights_.push_back(const_cast<TensorBase *>(sel.keyCosine->tensor));
                if (sel.keySine) extra_weights_.push_back(const_cast<TensorBase *>(sel.keySine->tensor));
                if (decl_.commit_partial)
                {
                    const auto &cp = *decl_.commit_partial;
                    addExtraIn(cp.priorPartial.tensor, cp.priorPartial.buffer, cp.priorPartial.byteOffset,
                        4u * 128u * sizeof(float));
                    addExtraIn(cp.rawKey.tensor, cp.rawKey.buffer, cp.rawKey.byteOffset, 128u * sizeof(float));
                    if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&cp.acceptedRows.value))
                        addExtraIn(b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t));
                    addExtraOut(cp.outputPartial.tensor, cp.outputPartial.buffer, cp.outputPartial.byteOffset,
                        4u * 128u * sizeof(float));
                }
            }
        }

        ComputeStageType type() const override
        {
            return decl_.attn_stage ? ComputeStageType::MODEL_ATTENTION : ComputeStageType::GEMM;
        }
        const char *stageTypeName() const override
        {
            return decl_.attn_stage ? "QWEN4EXP_QSA_ATTENTION" : "GEMM";
        }
        std::string name() const override { return "RetainedROCmGroupedVerifierQSAPostStage"; }
        bool isCollectiveStage() const override { return decl_.inline_out_peer_push.has_value(); }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        void attachInlineOutPeerPush(PeerPushBinding pp)
        {
            require(!admission_, "RetainedROCmGroupedVerifierQSAPost attachInlineOutPeerPush requires cold stage");
            decl_.inline_out_peer_push = pp;
        }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
        bool isGraphCapturable() const override { return true; }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        bool transitionGraphCaptureActivity(IDeviceContext *context, void *stream,
                                            GraphCaptureActivityTransition transition) override
        {
            if (!context || context->deviceId() != device() || !stream)
                return false;
            if (decl_.attn_stage && transition == GraphCaptureActivityTransition::Completed)
                publishAttentionProgram("gpu_graph_inventory", "qsa_attention_program_captures", "capture_setup");
            return true;
        }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            std::vector<BufferId> ins;
            std::vector<BufferId> outs;
            if (!decl_.attn_stage)
                ins.push_back(*decl_.gate.input_buffer_id);
            ins.push_back(*decl_.gate.gate_buffer_id);
            outs.push_back(*decl_.gate.output_buffer_id);
            outs.push_back(*decl_.wo.c_buffer_id);
            for (const auto &p : extra_inputs_) ins.push_back(p.id);
            for (const auto &p : extra_outputs_) outs.push_back(p.id);
            if (decl_.live_rows_input)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    ins.push_back(a->buffer);
            }
            auto hasId = [](const std::vector<BufferId> &v, BufferId id) {
                return std::find(v.begin(), v.end(), id) != v.end();
            };
            auto added = [](const auto &views, BufferId id) {
                return std::any_of(views.begin(), views.end(), [&](const auto &v) { return v.id == id; });
            };
            for (const BufferId id : ins)
            {
                if (hasId(outs, id))
                {
                    if (!added(c.inouts, id))
                        c.addPreallocatedInOut(id);
                }
                else if (!added(c.inputs, id))
                {
                    c.addInput(id);
                }
            }
            for (const BufferId id : outs)
            {
                if (!hasId(ins, id) && !added(c.outputs, id))
                    c.addOutput(id);
            }
            for (auto *w : extra_weights_)
                c.addWeight(w);
            if (decl_.wo.prepared_store && decl_.wo.prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.wo.B), decl_.wo.prepared_store, *decl_.wo.prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override
        {
            StageBufferRequirements req;
            req.addInput("attn", attn_tensor_->shape(), BufferTensorType::FP32);
            req.addInput("gate", gate_tensor_->shape(), BufferTensorType::FP32);
            req.addOutput("attn_out", attn_tensor_->shape(), BufferTensorType::FP32);
            req.addOutput("proj_out", out_tensor_->shape(), BufferTensorType::FP32);
            return req;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, decl_.feature_dim);
            req.buffers.emplace_back(kPostScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace, "RetainedROCmGroupedVerifierQSAPost workspace changed");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmGroupedVerifierQSAPost must retire before unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ &&
                    workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                    !isGraphCaptureActive(),
                "RetainedROCmGroupedVerifierQSAPost requires valid context, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);

            attn_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(*attn_tensor_, device(), attn_bytes_);
            gate_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(*gate_tensor_, device(), attn_bytes_);
            out_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(*out_tensor_, device(), out_bytes_);
            for (auto &in : extra_inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.off + in.bytes);
            for (auto &out : extra_outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.off + out.bytes);

            const std::size_t scratch_bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, decl_.feature_dim);
            scratch_ = workspace_->retainBuffer(kPostScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmGroupedVerifierQSAPost failed to retain scratch");
            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(common::kBarrierBytes, std::byte{0}), stream);

            auto ptrAt = [](const auto &binding) -> void * {
                return static_cast<std::byte *>(binding.tensor->gpu_data_ptr()) + binding.byteOffset;
            };
            auto *eng_wo = resolveEngineFromParams(decl_.wo.prepared_store, decl_.wo.prepared_ref, std::nullopt, decl_.wo.B, device());
            native::GroupedVerifierQSAPostInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsPtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.hidden = decl_.hidden;
            inv.feature_dim = decl_.feature_dim;
            inv.attn_in_out = static_cast<float *>(attn_tensor_->gpu_data_ptr());
            inv.fa_gate = static_cast<const float *>(gate_tensor_->gpu_data_ptr());
            require(exportVerifierOperand(eng_wo, decl_.hidden, decl_.hidden, decl_.feature_dim, true, std::nullopt, inv.wo),
                "RetainedROCmGroupedVerifierQSAPost unsupported Wo operand");
            inv.attn_proj_out = static_cast<float *>(out_tensor_->gpu_data_ptr());
            if (decl_.attn_stage)
            {
                const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage->operation);
                const auto *replay_ptr = static_cast<const qwen4exp::QwenSparseReplay *>(ptrAt(decl_.attn_stage->replay));
                const auto *row_params_ptr = static_cast<const attention::AttentionDeviceParams *>(ptrAt(*sel.rowParameters));
                auto kv = sel.native.cache.acquireSparseAttentionNativeView(
                    sel.native.layer, sel.native.sequence, row_params_ptr, sel.native.keyPolicy, stream);
                kv.key_rotary_source = sel.keyRotarySource;
                kv.key_rotary_dim = sel.keyRotaryDim;
                kv.key_negative_log_theta = key_neg_log_theta_;
                if (sel.keyCosine)
                {
                    kv.key_cosine = static_cast<const float *>(sel.keyCosine->tensor->gpu_data_ptr());
                    kv.key_sine = static_cast<const float *>(sel.keySine->tensor->gpu_data_ptr());
                    kv.key_position_capacity = sel.keyPositionCapacity;
                }
                fused_attention_tiles_.emplace(qwen4exp::QwenSparseAttention{
                    .replay = replay_ptr,
                    .query = static_cast<const float *>(ptrAt(sel.query)),
                    .kv = kv,
                    .selected = static_cast<const std::int32_t *>(ptrAt(sel.selected)),
                    .selected_count = static_cast<const std::int32_t *>(ptrAt(sel.selectedCount)),
                    .gate = nullptr,
                    .output = static_cast<float *>(ptrAt(sel.output)),
                    .gpu_partials = static_cast<qwen4exp::QwenSparseAttentionPartial *>(ptrAt(*sel.gpuPartials)),
                    .observations = sel.observations
                        ? static_cast<qwen4exp::QwenSparseAttentionObservation *>(ptrAt(*sel.observations))
                        : nullptr,
                    .row_capacity = 1,
                    .token_capacity = decl_.attn_stage->tokenCapacity,
                    .query_heads = sel.queryHeads,
                    .kv_heads = sel.kvHeads,
                    .query_head_start = sel.queryHeadStart,
                    .kv_head_start = sel.kvHeadStart,
                    .gqa_group_size = sel.gqaGroupSize,
                    .arithmetic = sel.arithmetic});
                inv.has_fused_attn_reduce = true;
                inv.fused_gpu_partials = fused_attention_tiles_->gpu_partials;
                inv.fused_selected_count = fused_attention_tiles_->selected_count;
                inv.fused_observations = fused_attention_tiles_->observations;
                if (decl_.commit_partial)
                {
                    const auto &cp = *decl_.commit_partial;
                    const std::int32_t *accepted_ptr = nullptr;
                    if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&cp.acceptedRows.value))
                        accepted_ptr = static_cast<const std::int32_t *>(ptrAt(*b));
                    else
                        accepted_ptr = std::get<Qwen4ExpNativeIntInput>(cp.acceptedRows.value).data;
                    inv.has_fused_commit_partial = true;
                    inv.fused_commit_replay = replay_ptr;
                    inv.fused_commit_prior_partial = static_cast<const float *>(ptrAt(cp.priorPartial));
                    inv.fused_commit_raw_keys = static_cast<const float *>(ptrAt(cp.rawKey));
                    inv.fused_commit_accepted_rows = accepted_ptr;
                    inv.fused_commit_partial_keys = static_cast<float *>(ptrAt(cp.outputPartial));
                    inv.fused_commit_work_counters = qwen4exp::QwenSparseWorkCounterRow{};
                }
            }
            if (decl_.inline_out_peer_push)
            {
                inv.inline_out_peer_push_enabled = true;
                inv.inline_out_peer_push = *decl_.inline_out_peer_push;
            }
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::GroupedVerifierQSAPostAdmission admitted{};
            require(native::prepareROCmGroupedVerifierQSAPost(inv, device().ordinal, admitted) == hipSuccess,
                "RetainedROCmGroupedVerifierQSAPost native admission failed");
            workspace_id_ = workspace_->id();
            admission_ = admitted;
            stream_ = stream;
            validateStorage(stream);
            if (decl_.attn_stage)
                publishAttentionProgram("qsa", "attention_arithmetic_policy", "setup");
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmGroupedVerifierQSAPost participant changed");
            auto execution = gpuExecution();
            validateStorage(execution.nativeStream());

            auto *hip_stream = static_cast<hipStream_t>(execution.nativeStream());
            if (fused_attention_tiles_)
                qwen4exp::rocmQwenSparseFP16TilesOnly(*fused_attention_tiles_, hip_stream);
            const hipError_t st = native::launchROCmGroupedVerifierQSAPost(*admission_, hip_stream);
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmGroupedVerifierQSAPost launch failed: " +
                                         std::string(hipGetErrorString(st)));

            execution.publish(attn_tensor_);
            execution.publish(out_tensor_);
            for (const auto &out : extra_outputs_)
                execution.publish(out.tensor);
            return true;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            fused_attention_tiles_.reset();
            scratch_.reset();
            attn_lease_.reset();
            gate_lease_.reset();
            out_lease_.reset();
            for (auto &in : extra_inputs_) in.lease.reset();
            for (auto &out : extra_outputs_) out.lease.reset();
            stream_ = nullptr;
            workspace_id_ = 0;
        }

        uint64_t graphCaptureVariantSignature() const override
        {
            uint64_t sig = 0x89C4E271FA03551BULL;
            auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<uint64_t>(decl_.row_capacity));
            mix(static_cast<uint64_t>(decl_.hidden));
            mix(static_cast<uint64_t>(decl_.feature_dim));
            mix(static_cast<uint64_t>(decl_.attn_stage.has_value()));
            mix(static_cast<uint64_t>(decl_.commit_partial.has_value()));
            mixPeerPushBinding(mix, decl_.inline_out_peer_push);
            if (admission_)
            {
                validateStorage(stream_);
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid_blocks);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                mix(reinterpret_cast<std::uintptr_t>(attn_tensor_->gpu_data_ptr()));
                mix(reinterpret_cast<std::uintptr_t>(gate_tensor_->gpu_data_ptr()));
                mix(reinterpret_cast<std::uintptr_t>(out_tensor_->gpu_data_ptr()));
                for (const auto &in : extra_inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : extra_outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
                if (fused_attention_tiles_)
                {
                    mix(reinterpret_cast<std::uintptr_t>(fused_attention_tiles_->kv.keys.data));
                    mix(reinterpret_cast<std::uintptr_t>(fused_attention_tiles_->kv.values.data));
                    mix(fused_attention_tiles_->kv.keys.token_stride_bytes);
                    mix(fused_attention_tiles_->kv.values.token_stride_bytes);
                }
            }
            return sig;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addInput("attn", attn_tensor_, static_cast<std::size_t>(decl_.row_capacity), attn_tensor_->cols());
            info.addInput("gate", gate_tensor_, static_cast<std::size_t>(decl_.row_capacity), gate_tensor_->cols());
            info.addOutput("attn_out", attn_tensor_, static_cast<std::size_t>(decl_.row_capacity), attn_tensor_->cols());
            info.addOutput("proj_out", out_tensor_, static_cast<std::size_t>(decl_.row_capacity), out_tensor_->cols());
            return info;
        }

    private:
        struct Port
        {
            TensorBase *tensor = nullptr;
            BufferId id{};
            std::size_t off = 0;
            std::size_t bytes = 0;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };

        void publishAttentionProgram(const char *domain, const char *name, const char *phase) const
        {
            if (!decl_.attn_stage || !PerfStatsCollector::isDomainEnabled(domain))
                return;
            const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage->operation);
            PerfStatsCollector::addCounter(domain, name, 1.0, phase, device().to_string(),
                {{"policy", std::string(qwen4exp::qwenSparseAttentionArithmeticName(sel.arithmetic))},
                 {"rows", "1"},
                 {"query_heads", std::to_string(sel.queryHeads)},
                 {"kv_heads", std::to_string(sel.kvHeads)},
                 {"query_head_start", std::to_string(sel.queryHeadStart)},
                 {"kv_head_start", std::to_string(sel.kvHeadStart)},
                 {"phase", "decode"},
                 {"program", std::string(qwen4exp::qwenSparseAttentionArithmeticName(sel.arithmetic))},
                 {"parts", std::to_string(qwen4exp::qwenSparseAttentionPartialCount(sel.arithmetic))},
                 {"capture_signature", std::to_string(graphCaptureVariantSignature())}});
        }

        void validateStorage(void *stream) const
        {
            require(admission_ && stream == stream_ && workspace_ &&
                    workspace_->id() == workspace_id_ &&
                    workspace_->getBuffer(kPostScratchBank) == scratch_->data(),
                "RetainedROCmGroupedVerifierQSAPost captured stream or workspace generation changed");
            TransferEngine::instance().requireCapturedDeviceStorage(*attn_lease_, *attn_tensor_, device(), attn_bytes_);
            TransferEngine::instance().requireCapturedDeviceStorage(*gate_lease_, *gate_tensor_, device(), attn_bytes_);
            TransferEngine::instance().requireCapturedDeviceStorage(*out_lease_, *out_tensor_, device(), out_bytes_);
            for (const auto &in : extra_inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.off + in.bytes);
            for (const auto &out : extra_outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.off + out.bytes);
        }

        GroupedVerifierQSAPostDecl decl_;
        TensorBase *attn_tensor_ = nullptr;
        TensorBase *gate_tensor_ = nullptr;
        TensorBase *out_tensor_ = nullptr;
        std::size_t attn_bytes_ = 0;
        std::size_t out_bytes_ = 0;
        float key_neg_log_theta_ = 0.0f;
        std::shared_ptr<const CapturedDeviceStorageLease> attn_lease_;
        std::shared_ptr<const CapturedDeviceStorageLease> gate_lease_;
        std::shared_ptr<const CapturedDeviceStorageLease> out_lease_;
        std::vector<Port> extra_inputs_;
        std::vector<Port> extra_outputs_;
        std::vector<ITensor *> extra_weights_;
        std::optional<qwen4exp::QwenSparseAttention> fused_attention_tiles_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        void *stream_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        std::optional<native::GroupedVerifierQSAPostAdmission> admission_;
    };

} // namespace

bool lowerRetainedROCmGroupedVerifierQSA(
    ComputeGraph &graph,
    const std::string &layerPrefix,
    const std::string &previousInputBoundary)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string replay_name = layerPrefix + "qsa_prepare_replay";
    const std::string snapshot_name = layerPrefix + "qsa_snapshot_prior";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string key_proj_name = layerPrefix + "qsa_key_proj";
    const std::string query_proj_name = layerPrefix + "qsa_query_proj";
    const std::string retain_name = layerPrefix + "qsa_retain_candidates";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *replay_node = graph.getNode(replay_name);
    const auto *kva_node = graph.getNode(kv_append_name);
    const auto *key_node = graph.getNode(key_proj_name);
    const auto *query_node = graph.getNode(query_proj_name);
    const auto *q_norm_node = graph.getNode(q_norm_name);
    const auto *k_norm_node = graph.getNode(k_norm_name);
    const auto *snapshot_node = graph.getNode(snapshot_name);
    const auto *retain_node = graph.getNode(retain_name);

    const auto *qkv_stage = qkv_node ? dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get()) : nullptr;
    const auto *split_stage = split_node ? dynamic_cast<const QGateSplitStage *>(split_node->stage.get()) : nullptr;
    const auto *rope_stage = rope_node ? dynamic_cast<const RoPEStage *>(rope_node->stage.get()) : nullptr;
    const auto *replay_stage = replay_node ? dynamic_cast<const QwenSparseAttentionStage *>(replay_node->stage.get()) : nullptr;
    const auto *kva_stage = kva_node ? dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()) : nullptr;
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *query_stage = query_node ? dynamic_cast<const GEMMStage *>(query_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;
    const auto *snapshot_stage = snapshot_node ? dynamic_cast<const QwenSparseAttentionStage *>(snapshot_node->stage.get()) : nullptr;
    const auto *retain_stage = retain_node ? dynamic_cast<const QwenSparseAttentionStage *>(retain_node->stage.get()) : nullptr;

    if (!qkv_stage || !split_stage || !rope_stage || !replay_stage || !kva_stage || !key_stage)
        return false;

    const auto &qkv = qkv_stage->getParams();
    const auto &sp = split_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const auto &rprep = replay_stage->getParams();
    const auto *prep = std::get_if<QwenSparseAttentionStage::PrepareReplay>(&rprep.operation);
    const auto &kva = kva_stage->getParams();
    const auto &kp = key_stage->getParams();

    const int M = qkv.m;
    const int H = qkv.k;
    if (!qkv.device_id.is_rocm() || M < 1 || M > common::kMaxRows || H <= 0 || (H % 64) != 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id || !qkv.output_k || !qkv.output_k_buffer_id ||
        !qkv.output_v || !qkv.output_v_buffer_id ||
        sp.seq_len != M || sp.head_dim != kHeadDim || sp.n_heads <= 0 ||
        qkv.n_q != sp.n_heads * 2 * kHeadDim ||
        !sp.output_q || !sp.output_q_buffer_id || !sp.output_gate || !sp.output_gate_buffer_id ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
        !prep || !prep->rowParameters || rprep.rowCapacity != M ||
        !kva.kv_cache || !kva.kv_cache->isGraphCaptureReady() ||
        !((kva.kv_cache->k_precision() == ActivationPrecision::FP16 &&
           kva.kv_cache->v_precision() == ActivationPrecision::FP16) ||
          (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1 &&
           kva.kv_cache->v_precision() == ActivationPrecision::Q8_1)) ||
        kva.num_tokens != M || kva.batch_size != 1 ||
        (kva.append_semantics != KVCacheAppendSemantics::Standard &&
         kva.append_semantics != KVCacheAppendSemantics::DecodeEquivalentVerifier) ||
        qkv.n_k != kva.kv_cache->local_n_kv_heads() * kHeadDim ||
        qkv.n_v != kva.kv_cache->local_n_kv_heads() * kHeadDim ||
        !kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx) ||
        !kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx) ||
        kp.m != M || kp.n != 128 || kp.k != H || kp.bias || kp.bias_tensor ||
        !kp.prepared_store || !kp.prepared_ref || !kp.C || !kp.c_buffer_id || kp.A != qkv.input)
    {
        return false;
    }

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (qp.m != M || qp.n != 512 || qp.k != H || qp.bias || qp.bias_tensor ||
            !qp.prepared_store || !qp.prepared_ref || !qp.C || !qp.c_buffer_id || qp.A != qkv.input)
            return false;
    }
    if (snapshot_stage && !std::holds_alternative<QwenSparseAttentionStage::SnapshotPrior>(snapshot_stage->getParams().operation))
        return false;
    if (retain_stage && !std::holds_alternative<QwenSparseAttentionStage::RetainCandidates>(retain_stage->getParams().operation))
        return false;

    // Locate direct HC ResidualRead feeding qkv_proj
    std::string read_name;
    for (const auto &dep : qkv_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == qkv.input && read->output.buffer == *qkv.input_buffer_id &&
            read->output.byteOffset == 0)
        {
            if (!read_name.empty()) return false;
            read_name = dep;
        }
    }
    if (read_name.empty()) return false;

    VerifierHCReadRegion region;
    if (!discoverVerifierHCReadRegion(graph, previousInputBoundary, read_name, region))
        return false;

    const auto *norm_node = graph.getNode(region.branch_norm);
    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    const auto *read_node = graph.getNode(region.read);
    if (!norm_node || !down_node || !up_node || !read_node) return false;

    const auto *norm_stage = dynamic_cast<const Primitive *>(norm_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    const auto *read_stage = dynamic_cast<const Primitive *>(read_node->stage.get());
    if (!norm_stage || !down_stage || !up_stage || !read_stage) return false;

    const auto *norm_op = std::get_if<Primitive::BranchRMSNorm>(&norm_stage->getParams().operation);
    const auto *read_op = std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation);
    if (!norm_op || !read_op) return false;
    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();

    std::optional<Primitive::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_stage = act_node ? dynamic_cast<const Primitive *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_stage ? std::get_if<Primitive::ResidualDown>(&act_stage->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return false;
        hc_act_op = *rd;
    }

    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_stage->getParams().rows.capacity != M ||
        (!two_term_up && !activation_up) ||
        dp.m != M || up.m != M || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id)
    {
        return false;
    }

    const DeviceId dev = qkv.device_id;
    if (!isSupportedEngine(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dev, dp.n, 4 * H, true) ||
        !isSupportedEngine(up.prepared_store, up.prepared_ref, std::nullopt, up.B, dev, 4 * H, dp.n, true, two_term_up) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, dev, qkv.n_q, H, true) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, dev, qkv.n_k, H, true) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev, qkv.n_v, H, true) ||
        !isSupportedEngine(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev, 128, H, true))
    {
        return false;
    }
    if (query_stage &&
        !isSupportedEngine(query_stage->getParams().prepared_store, query_stage->getParams().prepared_ref,
            std::nullopt, query_stage->getParams().B, dev, 512, H, true))
    {
        return false;
    }

    std::optional<Primitive::ResidualWrite> prev_write_opt;
    if (!region.previous_write.empty())
    {
        const auto *pw_node = graph.getNode(region.previous_write);
        const auto *pw_prim = pw_node ? dynamic_cast<const Primitive *>(pw_node->stage.get()) : nullptr;
        const auto *pw_op = pw_prim ? std::get_if<Primitive::ResidualWrite>(&pw_prim->getParams().operation) : nullptr;
        if (pw_op && pw_op->output.tensor == norm_op->input.tensor &&
            pw_op->output.buffer == norm_op->input.buffer &&
            pw_op->output.byteOffset == 0 && pw_op->residual.byteOffset == 0 &&
            pw_op->block.byteOffset == 0 && pw_op->gateLogits.byteOffset == 0)
        {
            prev_write_opt = *pw_op;
        }
        else
        {
            region.previous_write.clear();
            region.injection.clear();
        }
    }
    if (region.injection == graph.terminalNode())
        region.injection.clear();

    std::optional<GEMMStage::Params> inj_opt;
    if (!region.injection.empty())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage && inj_stage->getParams().m == M && inj_stage->getParams().n == 4 &&
            inj_stage->getParams().k == 4 * H && inj_stage->getParams().C && inj_stage->getParams().c_buffer_id &&
            isSupportedEngine(inj_stage->getParams().prepared_store, inj_stage->getParams().prepared_ref,
                std::nullopt, inj_stage->getParams().B, dev, 4, 4 * H, true))
        {
            inj_opt = inj_stage->getParams();
        }
        else
        {
            region.injection.clear();
        }
    }

    const auto post_live_rows_input = norm_stage->getParams().rows.liveRows;
    const std::int32_t *post_live_rows_fallback = kva.request_sequence_lengths_device;

    // Optional M=1 ProvenNoRanking indexer fusion into groupedVerifierQSAPreCompact1Kernel Phase 5.
    const std::string indexer_name = layerPrefix + "qsa_indexer";
    std::optional<QwenSparseAttentionStage::Params> absorbed_indexer;
    if (M == 1 && !query_stage && !snapshot_stage && !retain_stage &&
        native::supportsROCm60CUWave64GFX9InlinePeerPush(dev.ordinal))
    {
        const int local_kv_heads = kva.kv_cache->local_n_kv_heads();
        const bool compact1_geom =
            ((H == 2560 && dp.n == 320 && sp.n_heads == 6 && local_kv_heads == 2 && qkv.n_q == 3072) ||
             (H == 2048 && dp.n == 256 &&
              ((sp.n_heads == 4 && local_kv_heads == 1 && qkv.n_q == 2048) ||
               (sp.n_heads == 16 && local_kv_heads == 2 && qkv.n_q == 8192))));
        if (compact1_geom)
        {
            common::VerifierMatrixOperand d_op{}, u_op{}, q_op{}, k_op{}, v_op{}, key_op{}, inj_op{};
            const bool ops_ok =
                exportVerifierOperand(resolveEngineFromParams(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dev),
                    dp.n, dp.n, 4 * H, false, std::nullopt, d_op) &&
                exportVerifierOperand(resolveEngineFromParams(up.prepared_store, up.prepared_ref, std::nullopt, up.B, dev),
                    4 * H, 4 * H, dp.n, false, std::nullopt, u_op, true) &&
                exportVerifierOperand(resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, dev),
                    qkv.n_q, qkv.original_output_slice_q ? qkv.original_output_slice_q->policyColumns() : qkv.n_q, H, false, qkv.original_output_slice_q, q_op) &&
                exportVerifierOperand(resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, dev),
                    qkv.n_k, qkv.original_output_slice_k ? qkv.original_output_slice_k->policyColumns() : qkv.n_k, H, false, qkv.original_output_slice_k, k_op) &&
                exportVerifierOperand(resolveEngineFromParams(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev),
                    qkv.n_v, qkv.original_output_slice_v ? qkv.original_output_slice_v->policyColumns() : qkv.n_v, H, false, qkv.original_output_slice_v, v_op) &&
                exportVerifierOperand(resolveEngineFromParams(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev),
                    128, 128, H, true, std::nullopt, key_op) &&
                (!inj_opt || exportVerifierOperand(resolveEngineFromParams(inj_opt->prepared_store, inj_opt->prepared_ref, std::nullopt, inj_opt->B, dev),
                    4, 4, 4 * H, true, std::nullopt, inj_op));
            const bool cb_ok = ops_ok &&
                d_op.encoding == common::WeightEncoding::NativeQuantised && d_op.quantised.codebook_id == 19 && d_op.k_partitions == 16 &&
                u_op.encoding == common::WeightEncoding::NativeQuantised && u_op.quantised.codebook_id == 19 && u_op.k_partitions == 1 &&
                q_op.encoding == common::WeightEncoding::NativeQuantised &&
                (q_op.quantised.codebook_id == 19 || q_op.quantised.codebook_id == 8) &&
                k_op.encoding == common::WeightEncoding::NativeQuantised && k_op.quantised.codebook_id == q_op.quantised.codebook_id &&
                v_op.encoding == common::WeightEncoding::NativeQuantised && v_op.quantised.codebook_id == q_op.quantised.codebook_id &&
                q_op.k_partitions == 16 && k_op.k_partitions == 16 && v_op.k_partitions == 16 &&
                key_op.encoding == common::WeightEncoding::BF16 &&
                (!inj_opt || inj_op.encoding == common::WeightEncoding::FP32);
            if (cb_ok)
            {
                if (const auto *idx_node = graph.getNode(indexer_name))
                {
                    if (const auto *idx_stage = dynamic_cast<const QwenSparseAttentionStage *>(idx_node->stage.get()))
                    {
                        const auto &ip = idx_stage->getParams();
                        if (const auto *idx_op = std::get_if<QwenSparseAttentionStage::Indexer>(&ip.operation);
                            idx_op && ip.rowCapacity == 1 &&
                            idx_op->queryDemand == qwen4exp::QwenSparseQueryDemand::ProvenNoRanking &&
                            !idx_op->transactionPrior && idx_op->rotaryDim == 64 &&
                            ip.replay.tensor == rprep.replay.tensor &&
                            ip.replay.byteOffset == rprep.replay.byteOffset &&
                            idx_op->rawKey.tensor == kp.C && idx_op->rawKey.byteOffset == 0)
                        {
                            absorbed_indexer.emplace(ip);
                        }
                    }
                }
            }
        }
    }

    GroupedVerifierQSAPreDecl pre_decl{
        .device = dev,
        .terminal_name = kv_append_name,
        .row_capacity = M,
        .hidden = H,
        .low_rank = dp.n,
        .hc_eps = norm_op->epsilon,
        .hc_rows = norm_stage->getParams().rows,
        .prev_write = std::move(prev_write_opt),
        .branch_norm = *norm_op,
        .injection = std::move(inj_opt),
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .qkv = qkv,
        .split = sp,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .replay_stage = rprep,
        .snapshot_prior_stage = snapshot_stage ? std::optional{snapshot_stage->getParams()} : std::nullopt,
        .retain_candidates_stage = retain_stage ? std::optional{retain_stage->getParams()} : std::nullopt,
        .kv_append = kva,
        .key_proj = kp,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
        .no_ranking_indexer = absorbed_indexer,
    };

    bool pre_lowered = false;
    {
        GraphComposer composer(graph);
        std::vector<GraphNodeRef> members;
        if (!region.previous_write.empty()) members.push_back(composer.ref(region.previous_write));
        members.push_back(composer.ref(region.branch_norm));
        members.push_back(composer.ref(region.down));
        if (!region.activation.empty()) members.push_back(composer.ref(region.activation));
        members.push_back(composer.ref(region.up));
        members.push_back(composer.ref(region.read));
        if (!region.injection.empty()) members.push_back(composer.ref(region.injection));
        members.push_back(composer.ref(qkv_name));
        members.push_back(composer.ref(split_name));
        if (q_norm_stage) members.push_back(composer.ref(q_norm_name));
        if (k_norm_stage) members.push_back(composer.ref(k_norm_name));
        members.push_back(composer.ref(rope_name));
        members.push_back(composer.ref(replay_name));
        if (snapshot_stage) members.push_back(composer.ref(snapshot_name));
        members.push_back(composer.ref(key_proj_name));
        if (query_stage) members.push_back(composer.ref(query_proj_name));
        if (retain_stage) members.push_back(composer.ref(retain_name));
        if (absorbed_indexer) members.push_back(composer.ref(indexer_name));
        GraphNodeRef pre_terminal = composer.ref(kv_append_name);
        members.push_back(pre_terminal);
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(members),
                .terminal = pre_terminal,
                .replacement = std::make_unique<RetainedROCmGroupedVerifierQSAPreStage>(std::move(pre_decl)),
            });
            pre_lowered = true;
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[RetainedROCmGroupedVerifierQSA] " << layerPrefix << " pre lowering skipped: " << e.what());
            return false;
        }
    }

    // Lower Post-Attention megakernel (attn_output_gate + wo_proj -> 1 launch)
    const auto *gate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;
    if (gate_stage && wo_stage)
    {
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        if (gp.seq_len == M && gp.feature_dim > 0 && (gp.feature_dim % 32) == 0 &&
            gp.input && gp.input == gp.output && gp.input_buffer_id && gp.output_buffer_id &&
            *gp.input_buffer_id == *gp.output_buffer_id && gp.gate && gp.gate_buffer_id &&
            wp.m == M && wp.n == H && wp.k == gp.feature_dim && wp.A == gp.output &&
            wp.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8 &&
            !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isSupportedEngine(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, gp.feature_dim, true))
        {
            const bool densefa_m1_post_geom =
                M == 1 &&
                ((H == 2560 && (gp.feature_dim == 6144 || gp.feature_dim == 3072 || gp.feature_dim == 1536)) ||
                 (H == 2048 && (gp.feature_dim == 4096 || gp.feature_dim == 2048 || gp.feature_dim == 1024))) &&
                native::supportsROCm60CUWave64GFX9InlinePeerPush(dev.ordinal);
            bool densefa_m1_post_q8_ok = false;
            bool post_inline_pp_wo_ok = false;
            if (densefa_m1_post_geom)
            {
                common::VerifierMatrixOperand wo_op{};
                if (exportVerifierOperand(
                        resolveEngineFromParams(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev),
                        H, H, gp.feature_dim, true, std::nullopt, wo_op))
                {
                    if (wo_op.encoding == common::WeightEncoding::NativeQuantised)
                    {
                        const int wcb = wo_op.quantised.codebook_id;
                        densefa_m1_post_q8_ok = (wcb == 19 && wo_op.k_partitions == 16);
                        post_inline_pp_wo_ok = (wcb == 19 || wcb == 8 || wcb == 7 || wcb == 5);
                    }
                    else
                    {
                        post_inline_pp_wo_ok =
                            (H == 2048) &&
                            (wo_op.encoding == common::WeightEncoding::BF16 ||
                             wo_op.encoding == common::WeightEncoding::FP16 ||
                             wo_op.encoding == common::WeightEncoding::FP32);
                    }
                }
            }
            std::optional<QwenSparseAttentionStage::Params> absorbed_attn;
            std::optional<QwenSparseAttentionStage::CommitPartial> absorbed_commit;
            const std::string attn_name = layerPrefix + "attention";
            const std::string commit_name = layerPrefix + "qsa_commit_partial";
            if (densefa_m1_post_q8_ok)
            {
                const auto *attn_node = graph.getNode(attn_name);
                const auto *attn_stage = attn_node ? dynamic_cast<const QwenSparseAttentionStage *>(attn_node->stage.get()) : nullptr;
                if (attn_stage)
                {
                    const auto &ap = attn_stage->getParams();
                    const auto *sel = std::get_if<QwenSparseAttentionStage::SelectedAttention>(&ap.operation);
                    if (sel && ap.rowCapacity == 1 &&
                        sel->arithmetic == qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 &&
                        sel->native.cache.k_precision() == ActivationPrecision::FP16 &&
                        sel->native.cache.v_precision() == ActivationPrecision::FP16 &&
                        sel->rowParameters && sel->gpuPartials && !sel->gate.has_value() &&
                        sel->queryHeads * kHeadDim == gp.feature_dim &&
                        sel->output.tensor == gp.input && sel->output.byteOffset == 0)
                    {
                        absorbed_attn.emplace(ap);
                        const auto *commit_node = graph.getNode(commit_name);
                        const auto *commit_stage = commit_node
                            ? dynamic_cast<const QwenSparseAttentionStage *>(commit_node->stage.get())
                            : nullptr;
                        if (commit_stage)
                        {
                            const auto &cp_params = commit_stage->getParams();
                            if (const auto *cp = std::get_if<QwenSparseAttentionStage::CommitPartial>(&cp_params.operation);
                                cp &&
                                cp_params.replay.tensor == ap.replay.tensor &&
                                cp_params.replay.byteOffset == ap.replay.byteOffset)
                            {
                                absorbed_commit.emplace(*cp);
                            }
                        }
                    }
                }
            }
            std::optional<PeerPushBinding> inline_wo_pp;
            std::string inline_wo_ar_name;
            if (post_inline_pp_wo_ok && !post_live_rows_input.has_value() && post_live_rows_fallback == nullptr)
            {
                const auto consumers = graph.directConsumersOf(wo_name);
                if (consumers.size() == 1u && consumers.front() != graph.terminalNode())
                {
                    const auto *ar_node = graph.getNode(consumers.front());
                    const auto *ar = ar_node ? dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get()) : nullptr;
                    PeerPushBinding pp{};
                    if (ar_node && ar_node->dependencies.size() == 1u &&
                        ar_node->dependencies.front() == wo_name &&
                        tryExtractInlineROCmPeerPushP4Small(
                            ar, dev, dynamic_cast<const TensorBase *>(wp.C),
                            static_cast<std::size_t>(H), pp))
                    {
                        inline_wo_pp = pp;
                        inline_wo_ar_name = consumers.front();
                    }
                }
            }
            GroupedVerifierQSAPostDecl post_decl{
                .device = dev,
                .terminal_name = wo_name,
                .row_capacity = M,
                .hidden = H,
                .feature_dim = gp.feature_dim,
                .live_rows_input = post_live_rows_input,
                .live_rows_fallback = post_live_rows_fallback,
                .attn_stage = absorbed_attn,
                .commit_partial = absorbed_commit,
                .gate = gp,
                .wo = wp,
                .inline_out_peer_push = std::nullopt,
            };
            try
            {
                GraphComposer composer(graph);
                std::vector<GraphNodeRef> post_members;
                if (absorbed_attn) post_members.push_back(composer.ref(attn_name));
                if (absorbed_commit) post_members.push_back(composer.ref(commit_name));
                post_members.push_back(composer.ref(gate_name));
                GraphNodeRef post_terminal = composer.ref(wo_name);
                post_members.push_back(post_terminal);
                auto post_stage = std::make_unique<RetainedROCmGroupedVerifierQSAPostStage>(std::move(post_decl));
                auto *post_stage_raw = post_stage.get();
                (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                    .members = std::move(post_members),
                    .terminal = post_terminal,
                    .replacement = std::move(post_stage),
                });
                if (inline_wo_pp && !inline_wo_ar_name.empty())
                {
                    post_stage_raw->attachInlineOutPeerPush(*inline_wo_pp);
                    graph.removeNodeAndBypass(inline_wo_ar_name);
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN("[RetainedROCmGroupedVerifierQSA] " << layerPrefix << " post lowering skipped: " << e.what());
            }
        }
    }

    return pre_lowered;
}

bool lowerRetainedROCmGroupedVerifierDenseFA(
    ComputeGraph &graph,
    const std::string &layerPrefix,
    const std::string &previousInputBoundary)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *q_norm_node = graph.getNode(q_norm_name);
    const auto *k_norm_node = graph.getNode(k_norm_name);

    const auto *qkv_stage = qkv_node ? dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get()) : nullptr;
    const auto *split_stage = split_node ? dynamic_cast<const QGateSplitStage *>(split_node->stage.get()) : nullptr;
    const auto *rope_stage = rope_node ? dynamic_cast<const RoPEStage *>(rope_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;
    if (!qkv_stage || !split_stage || !rope_stage)
        return false;

    const auto &qkv = qkv_stage->getParams();
    const auto &sp = split_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const int M = qkv.m;
    const int H = qkv.k;
    if (!qkv.device_id.is_rocm() || M < 1 || M > common::kMaxRows || H <= 0 || (H % 64) != 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id || !qkv.output_k || !qkv.output_k_buffer_id ||
        !qkv.output_v || !qkv.output_v_buffer_id ||
        (qkv.n_k % kHeadDim) != 0 || qkv.n_v != qkv.n_k ||
        sp.seq_len != M || sp.head_dim != kHeadDim || sp.n_heads <= 0 ||
        qkv.n_q != sp.n_heads * 2 * kHeadDim ||
        !sp.output_q || !sp.output_q_buffer_id || !sp.output_gate || !sp.output_gate_buffer_id ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
        !rp.position_ids_device)
    {
        return false;
    }

    std::string read_name;
    for (const auto &dep : qkv_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == qkv.input && read->output.buffer == *qkv.input_buffer_id &&
            read->output.byteOffset == 0)
        {
            if (!read_name.empty()) return false;
            read_name = dep;
        }
    }
    if (read_name.empty()) return false;

    VerifierHCReadRegion region;
    if (!discoverVerifierHCReadRegion(graph, previousInputBoundary, read_name, region))
        return false;

    const auto *norm_node = graph.getNode(region.branch_norm);
    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    const auto *read_node = graph.getNode(region.read);
    if (!norm_node || !down_node || !up_node || !read_node) return false;

    const auto *norm_stage = dynamic_cast<const Primitive *>(norm_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    const auto *read_stage = dynamic_cast<const Primitive *>(read_node->stage.get());
    if (!norm_stage || !down_stage || !up_stage || !read_stage) return false;

    const auto *norm_op = std::get_if<Primitive::BranchRMSNorm>(&norm_stage->getParams().operation);
    const auto *read_op = std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation);
    if (!norm_op || !read_op) return false;
    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();

    std::optional<Primitive::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_stage = act_node ? dynamic_cast<const Primitive *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_stage ? std::get_if<Primitive::ResidualDown>(&act_stage->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return false;
        hc_act_op = *rd;
    }

    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_stage->getParams().rows.capacity != M ||
        (!two_term_up && !activation_up) ||
        dp.m != M || up.m != M || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id)
    {
        return false;
    }

    const DeviceId dev = qkv.device_id;
    if (!isSupportedEngine(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dev, dp.n, 4 * H, true) ||
        !isSupportedEngine(up.prepared_store, up.prepared_ref, std::nullopt, up.B, dev, 4 * H, dp.n, true, two_term_up) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, dev, qkv.n_q, H, true) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, dev, qkv.n_k, H, true) ||
        !isSupportedEngine(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev, qkv.n_v, H, true))
    {
        return false;
    }

    std::optional<Primitive::ResidualWrite> prev_write_opt;
    if (!region.previous_write.empty())
    {
        const auto *pw_node = graph.getNode(region.previous_write);
        const auto *pw_prim = pw_node ? dynamic_cast<const Primitive *>(pw_node->stage.get()) : nullptr;
        const auto *pw_op = pw_prim ? std::get_if<Primitive::ResidualWrite>(&pw_prim->getParams().operation) : nullptr;
        if (pw_op && pw_op->output.tensor == norm_op->input.tensor &&
            pw_op->output.buffer == norm_op->input.buffer &&
            pw_op->output.byteOffset == 0 && pw_op->residual.byteOffset == 0 &&
            pw_op->block.byteOffset == 0 && pw_op->gateLogits.byteOffset == 0)
        {
            prev_write_opt = *pw_op;
        }
        else
        {
            region.previous_write.clear();
        }
    }
    if (region.injection == graph.terminalNode())
        region.injection.clear();

    std::optional<GEMMStage::Params> inj_opt;
    if (!region.injection.empty())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage && inj_stage->getParams().m == M && inj_stage->getParams().n == 4 &&
            inj_stage->getParams().k == 4 * H && inj_stage->getParams().C && inj_stage->getParams().c_buffer_id &&
            isSupportedEngine(inj_stage->getParams().prepared_store, inj_stage->getParams().prepared_ref,
                std::nullopt, inj_stage->getParams().B, dev, 4, 4 * H, true))
        {
            inj_opt = inj_stage->getParams();
        }
        else
        {
            region.injection.clear();
        }
    }

    const auto post_live_rows_input = norm_stage->getParams().rows.liveRows;
    const std::int32_t *live_rows_fallback =
        qkv.verifier_row_range ? qkv.verifier_row_range->countOwner() : nullptr;

    // Optional inline FP16 KV-cache append fusion (matches CUDA DenseFA Pre + KVAppend).
    std::optional<KVCacheAppendStage::Params> kv_append_opt;
    if (const auto *kva_node = graph.getNode(kv_append_name))
    {
        if (const auto *kva_stage = dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()))
        {
            const auto &kva = kva_stage->getParams();
            const bool kva_depends_on_rope =
                std::find(kva_node->dependencies.begin(), kva_node->dependencies.end(), rope_name) !=
                kva_node->dependencies.end();
            const bool live_rows_compatible =
                !kva.request_sequence_lengths_device || !live_rows_fallback ||
                kva.request_sequence_lengths_device == live_rows_fallback;
            if (kva_depends_on_rope && live_rows_compatible &&
                kva.K == qkv.output_k && kva.V == qkv.output_v &&
                !kva.V_dequant_out && !kva.turboquant_ctx && !kva.kv_rotation &&
                kva.kv_cache && kva.kv_cache->isGraphCaptureReady() &&
                ((kva.kv_cache->k_precision() == ActivationPrecision::FP16 &&
                  kva.kv_cache->v_precision() == ActivationPrecision::FP16) ||
                 (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1 &&
                  kva.kv_cache->v_precision() == ActivationPrecision::Q8_1)) &&
                kva.num_tokens == M && kva.batch_size == 1 &&
                (kva.append_semantics == KVCacheAppendSemantics::Standard ||
                 kva.append_semantics == KVCacheAppendSemantics::DecodeEquivalentVerifier) &&
                qkv.n_k == kva.kv_cache->local_n_kv_heads() * kHeadDim &&
                qkv.n_v == kva.kv_cache->local_n_kv_heads() * kHeadDim &&
                kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx) != nullptr &&
                kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx) != nullptr)
            {
                const auto ring_view = kva.kv_cache->describeDeviceReadStorage({
                    .layer = kva.layer_idx,
                    .first_sequence = kva.seq_idx,
                    .request_count = 1,
                    .kind = IKVCache::DeviceReadStorageKind::NativeRing,
                });
                const bool ring_is_q8_1 = ring_view.has_value() && ring_view->type == TensorType::Q8_1;
                const std::size_t expected_cols = ring_is_q8_1
                    ? static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) *
                          static_cast<std::size_t>(kHeadDim / Q8_1Block::BLOCK_SIZE)
                    : static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) * kHeadDim;
                if (ring_view.has_value() &&
                    (ring_view->type == TensorType::FP16 || ring_is_q8_1) &&
                    ring_view->key && ring_view->value &&
                    ring_view->columns == expected_cols)
                {
                    kv_append_opt = kva;
                    if (!live_rows_fallback)
                        live_rows_fallback = kva.request_sequence_lengths_device;
                }
            }
        }
    }

    // Optional inline M=1 MTP InputMix prefix fusion (norm_hidden + norm_embedding + concat + eh_proj
    // fused directly into the resident 60x1024 DenseFA Pre launch with strict 0-ULP equivalence).
    std::optional<RetainedROCmGroupedVerifierMTPInputMixDecl> mtp_mix_opt;
    std::string mtp_mix_node_name;
    if (!prev_write_opt && !previousInputBoundary.empty() && M == 1)
    {
        if (const auto *mix_node = graph.getNode(previousInputBoundary); mix_node && mix_node->stage)
        {
            if (auto mix = inspectRetainedROCmGroupedVerifierMTPInputMixDecl(*mix_node->stage))
            {
                const bool mix_live_compatible =
                    !mix->live_rows_fallback || !live_rows_fallback ||
                    mix->live_rows_fallback == live_rows_fallback;
                if (mix_live_compatible &&
                    mix->device == dev && mix->row_capacity == M && mix->hidden == H &&
                    mix->hidden_in && mix->hidden_gain && mix->norm_hidden_out &&
                    mix->embedding_in && mix->embedding_gain && mix->norm_embedding_out &&
                    mix->projected_out &&
                    mix->projected_out == norm_op->input.tensor &&
                    mix->projected_out_id == norm_op->input.buffer &&
                    norm_op->input.byteOffset == 0 &&
                    isSupportedEngine(mix->fc_store, mix->fc_ref, std::nullopt, mix->fc_weight, dev, H, 2 * H, true))
                {
                    if (!live_rows_fallback)
                        live_rows_fallback = mix->live_rows_fallback;
                    mtp_mix_opt = std::move(*mix);
                    mtp_mix_node_name = previousInputBoundary;
                }
            }
        }
    }

    // Optional inline AR#0 (Mode-1 P==4 2560-float PeerPush on embedding_in) fused into DenseFAM1WithInputMix Phase 0a!
    std::optional<PeerPushBinding> inline_emb_pp;
    std::string inline_emb_ar_name;
    if (mtp_mix_opt && !prev_write_opt && M == 1 && H == 2560 && dp.n == 320 &&
        !post_live_rows_input.has_value() && live_rows_fallback == nullptr &&
        !mtp_mix_opt->live_rows_input.has_value() && mtp_mix_opt->live_rows_fallback == nullptr &&
        native::supportsROCm60CUWave64GFX9InlinePeerPush(dev.ordinal))
    {
        auto checkQ8K16 = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                              const std::optional<OriginalOutputSlice> &slice, const ITensor *weight,
                              int n, int k, int want_kb, bool two_term_kb1 = false) -> bool {
            common::VerifierMatrixOperand op{};
            return exportVerifierOperand(
                resolveEngineFromParams(store, ref, slice, weight, dev),
                n, slice ? slice->policyColumns() : n, k, false, slice, op, two_term_kb1) &&
                op.encoding == common::WeightEncoding::NativeQuantised &&
                op.quantised.codebook_id == 19 && op.k_partitions == want_kb;
        };
        bool inj_m1_ok = !inj_opt.has_value();
        if (inj_opt)
        {
            common::VerifierMatrixOperand op{};
            if (exportVerifierOperand(
                    resolveEngineFromParams(inj_opt->prepared_store, inj_opt->prepared_ref, std::nullopt, inj_opt->B, dev),
                    4, 4, 4 * H, true, std::nullopt, op))
            {
                inj_m1_ok = (op.encoding == common::WeightEncoding::FP32) ||
                            (op.encoding == common::WeightEncoding::NativeQuantised &&
                             op.quantised.codebook_id == 19 && op.k_partitions == 16);
            }
        }
        const int local_kv_heads = qkv.n_k / kHeadDim;
        const bool qkv_geom_ok =
            ((local_kv_heads == 2 &&
              ((sp.n_heads == 24 && qkv.n_q == 12288) || (sp.n_heads == 6 && qkv.n_q == 3072))) ||
             (local_kv_heads == 1 && sp.n_heads == 12 && qkv.n_q == 6144));
        if (inj_m1_ok && qkv_geom_ok &&
            checkQ8K16(mtp_mix_opt->fc_store, mtp_mix_opt->fc_ref, std::nullopt, mtp_mix_opt->fc_weight, H, 2 * H, 16) &&
            checkQ8K16(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dp.n, 4 * H, 16) &&
            checkQ8K16(up.prepared_store, up.prepared_ref, std::nullopt, up.B, 4 * H, dp.n, 1, true) &&
            checkQ8K16(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, qkv.n_q, H, 16) &&
            checkQ8K16(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, qkv.n_k, H, 16) &&
            checkQ8K16(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, qkv.n_v, H, 16))
        {
            if (const auto *mix_node = graph.getNode(mtp_mix_node_name))
            {
                for (const auto &dep : mix_node->dependencies)
                {
                    const auto *dep_node = graph.getNode(dep);
                    const auto *ar = dep_node ? dynamic_cast<const TPAllreduceStage *>(dep_node->stage.get()) : nullptr;
                    PeerPushBinding pp{};
                    if (dep != graph.terminalNode() &&
                        tryExtractInlineROCmPeerPushP4Small(ar, dev, mtp_mix_opt->embedding_in, 2560u, pp))
                    {
                        const auto consumers = graph.directConsumersOf(dep);
                        if (consumers.size() == 1u && consumers.front() == mtp_mix_node_name)
                        {
                            inline_emb_pp = pp;
                            inline_emb_ar_name = dep;
                            break;
                        }
                    }
                }
            }
        }
    }

    const std::string pre_terminal_name = kv_append_opt ? kv_append_name : rope_name;
    GroupedVerifierQSAPreDecl pre_decl{
        .device = dev,
        .terminal_name = pre_terminal_name,
        .row_capacity = M,
        .hidden = H,
        .low_rank = dp.n,
        .hc_eps = norm_op->epsilon,
        .hc_rows = norm_stage->getParams().rows,
        .prev_write = std::move(prev_write_opt),
        .mtp_input_mix = std::move(mtp_mix_opt),
        .inline_embedding_peer_push = std::nullopt,
        .branch_norm = *norm_op,
        .injection = std::move(inj_opt),
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .qkv = qkv,
        .split = sp,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .has_qsa_indexer = false,
        .live_rows_fallback = live_rows_fallback,
        .replay_stage = std::nullopt,
        .snapshot_prior_stage = std::nullopt,
        .retain_candidates_stage = std::nullopt,
        .kv_append = std::move(kv_append_opt),
        .key_proj = std::nullopt,
        .query_proj = std::nullopt,
    };

    bool pre_lowered = false;
    {
        GraphComposer composer(graph);
        std::vector<GraphNodeRef> members;
        if (!mtp_mix_node_name.empty()) members.push_back(composer.ref(mtp_mix_node_name));
        if (!region.previous_write.empty()) members.push_back(composer.ref(region.previous_write));
        members.push_back(composer.ref(region.branch_norm));
        members.push_back(composer.ref(region.down));
        if (!region.activation.empty()) members.push_back(composer.ref(region.activation));
        members.push_back(composer.ref(region.up));
        members.push_back(composer.ref(region.read));
        if (!region.injection.empty()) members.push_back(composer.ref(region.injection));
        members.push_back(composer.ref(qkv_name));
        members.push_back(composer.ref(split_name));
        if (q_norm_stage) members.push_back(composer.ref(q_norm_name));
        if (k_norm_stage) members.push_back(composer.ref(k_norm_name));
        members.push_back(composer.ref(rope_name));
        GraphNodeRef pre_terminal = composer.ref(pre_terminal_name);
        if (pre_terminal_name != rope_name)
            members.push_back(pre_terminal);
        try
        {
            auto pre_stage = std::make_unique<RetainedROCmGroupedVerifierQSAPreStage>(std::move(pre_decl));
            auto *pre_stage_raw = pre_stage.get();
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(members),
                .terminal = pre_terminal,
                .replacement = std::move(pre_stage),
            });
            pre_lowered = true;
            if (inline_emb_pp && !inline_emb_ar_name.empty())
            {
                pre_stage_raw->attachInlineEmbeddingPeerPush(*inline_emb_pp);
                graph.removeNodeAndBypass(inline_emb_ar_name);
            }
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[RetainedROCmGroupedVerifierDenseFA] " << layerPrefix << " pre lowering skipped: " << e.what());
        }
    }

    const auto *gate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;
    bool post_lowered = false;
    if (gate_stage && wo_stage)
    {
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        if (gp.seq_len == M && gp.feature_dim > 0 && (gp.feature_dim % 32) == 0 &&
            gp.input && gp.input == gp.output && gp.input_buffer_id && gp.output_buffer_id &&
            *gp.input_buffer_id == *gp.output_buffer_id && gp.gate && gp.gate_buffer_id &&
            wp.m == M && wp.n == H && wp.k == gp.feature_dim && wp.A == gp.output &&
            wp.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8 &&
            !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isSupportedEngine(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, gp.feature_dim, true))
        {
            std::optional<PeerPushBinding> inline_wo_pp;
            std::string inline_wo_ar_name;
            if (M == 1 &&
                ((H == 2560 && (gp.feature_dim == 6144 || gp.feature_dim == 3072 || gp.feature_dim == 1536)) ||
                 (H == 2048 && (gp.feature_dim == 4096 || gp.feature_dim == 2048 || gp.feature_dim == 1024))) &&
                !post_live_rows_input.has_value() && live_rows_fallback == nullptr &&
                native::supportsROCm60CUWave64GFX9InlinePeerPush(dev.ordinal))
            {
                common::VerifierMatrixOperand wo_op{};
                bool wo_pp_ok = false;
                if (exportVerifierOperand(
                        resolveEngineFromParams(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev),
                        H, H, gp.feature_dim, true, std::nullopt, wo_op))
                {
                    if (wo_op.encoding == common::WeightEncoding::NativeQuantised)
                    {
                        const int wcb = wo_op.quantised.codebook_id;
                        wo_pp_ok = (wcb == 19 || wcb == 8 || wcb == 7 || wcb == 5);
                    }
                    else
                    {
                        wo_pp_ok =
                            (H == 2048) &&
                            (wo_op.encoding == common::WeightEncoding::BF16 ||
                             wo_op.encoding == common::WeightEncoding::FP16 ||
                             wo_op.encoding == common::WeightEncoding::FP32);
                    }
                }
                if (wo_pp_ok)
                {
                    const auto consumers = graph.directConsumersOf(wo_name);
                    if (consumers.size() == 1u && consumers.front() != graph.terminalNode())
                    {
                        const auto *ar_node = graph.getNode(consumers.front());
                        const auto *ar = ar_node ? dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get()) : nullptr;
                        PeerPushBinding pp{};
                        if (ar_node && ar_node->dependencies.size() == 1u &&
                            ar_node->dependencies.front() == wo_name &&
                            tryExtractInlineROCmPeerPushP4Small(
                                ar, dev, dynamic_cast<const TensorBase *>(wp.C),
                                static_cast<std::size_t>(H), pp))
                        {
                            inline_wo_pp = pp;
                            inline_wo_ar_name = consumers.front();
                        }
                    }
                }
            }
            GroupedVerifierQSAPostDecl post_decl{
                .device = dev,
                .terminal_name = wo_name,
                .row_capacity = M,
                .hidden = H,
                .feature_dim = gp.feature_dim,
                .live_rows_input = post_live_rows_input,
                .live_rows_fallback = live_rows_fallback,
                .gate = gp,
                .wo = wp,
                .inline_out_peer_push = std::nullopt,
            };
            try
            {
                GraphComposer composer(graph);
                GraphNodeRef post_terminal = composer.ref(wo_name);
                auto post_stage = std::make_unique<RetainedROCmGroupedVerifierQSAPostStage>(std::move(post_decl));
                auto *post_stage_raw = post_stage.get();
                (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                    .members = {composer.ref(gate_name), post_terminal},
                    .terminal = post_terminal,
                    .replacement = std::move(post_stage),
                });
                post_lowered = true;
                if (inline_wo_pp && !inline_wo_ar_name.empty())
                {
                    post_stage_raw->attachInlineOutPeerPush(*inline_wo_pp);
                    graph.removeNodeAndBypass(inline_wo_ar_name);
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN("[RetainedROCmGroupedVerifierDenseFA] " << layerPrefix << " post lowering skipped: " << e.what());
            }
        }
    }

    return pre_lowered || post_lowered;
}

bool tryBatchPublishROCmGroupedVerifierQSAStages(
    const std::vector<IComputeStage *> &stages,
    std::span<const int> device_row_index,
    void *stream,
    std::vector<bool> &handled,
    int &restored_count)
{
    if (!stream || !deviceVerifierStateMetadataCovers(device_row_index, 1, 1))
        return true;

    std::vector<std::size_t> indices;
    std::vector<RetainedROCmGroupedVerifierQSAPreStage *> qsa_stages;
    std::vector<qwen4exp::QwenSparsePartialCommit> commits;
    indices.reserve(stages.size());
    qsa_stages.reserve(stages.size());
    commits.reserve(stages.size());

    void *native_stream = nullptr;
    for (std::size_t i = 0; i < stages.size(); ++i)
    {
        if (handled[i] || stages[i] == nullptr)
            continue;
        auto *qsa = dynamic_cast<RetainedROCmGroupedVerifierQSAPreStage *>(stages[i]);
        if (!qsa || !qsa->hasVerifierStateCapture())
            continue;
        void *ns = nullptr;
        std::optional<qwen4exp::QwenSparsePartialCommit> commit;
        if (!qsa->extractBatchedCommitPartial(device_row_index, stream, ns, commit) ||
            !commit.has_value())
            continue;
        if (indices.empty())
            native_stream = ns;
        else if (ns != native_stream)
            continue;
        indices.push_back(i);
        qsa_stages.push_back(qsa);
        commits.push_back(*commit);
    }

    if (indices.size() < 2)
        return true;

    try
    {
        qwen4exp::rocmQwenSparseCommitPartialBatched(
            commits.data(), commits.size(), static_cast<hipStream_t>(native_stream));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("[RetainedROCmGroupedVerifierQSA] Batched commitPartial failed: " << e.what());
        return false;
    }

    for (std::size_t k = 0; k < indices.size(); ++k)
    {
        qsa_stages[k]->publishBatchedCommitOutput(stream);
        handled[indices[k]] = true;
        ++restored_count;
        stages[indices[k]]->clearVerifierStateCaptureBindingAfterPublication();
    }
    return true;
}

} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmGroupedVerifierQSA(ComputeGraph &, const std::string &, const std::string &)
{
    return false;
}
bool lowerRetainedROCmGroupedVerifierDenseFA(ComputeGraph &, const std::string &, const std::string &)
{
    return false;
}
bool tryBatchPublishROCmGroupedVerifierQSAStages(
    const std::vector<IComputeStage *> &,
    std::span<const int>,
    void *,
    std::vector<bool> &,
    int &)
{
    return true;
}
} // namespace llaminar2
#endif
