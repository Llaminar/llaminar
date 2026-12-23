/**
 * @file RetainedCPUPrefillSPHCStage.cpp
 * @brief Sequence-Parallel HyperConnections stage and cold lowering for multi-rank CPU prefill.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUPrefillSPHCStage.h"

#include "collective/ITPContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/IWorkspaceConsumerStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/KernelFactory.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "loaders/PreparedWeightStore.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "tensors/Tensors.h"
#include "tensors/TensorKernels.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llaminar2
{
    namespace
    {
        Qwen4ExpSequenceParallelHCMode parseCPUSPHCMode()
        {
            return qfnSequenceParallelHCMode();
        }

        bool effectiveTransposeBForFloatingWeight(const TensorBase *weight, int n, int k, bool requested) noexcept
        {
            if (requested || !weight)
                return requested;
            const TensorType t = weight->native_type();
            if (t != TensorType::FP32 && t != TensorType::FP16 && t != TensorType::BF16)
                return requested;
            const auto &shape = weight->shape();
            if (shape.size() >= 2 && shape[0] == static_cast<size_t>(n) && shape[1] == static_cast<size_t>(k))
                return true;
            return requested;
        }

        bool stageTouchesBuffer(const IComputeStage *stage, BufferId id)
        {
            if (!stage)
                return false;
            const auto c = stage->bufferContract();
            const auto has = [&](const auto &vec) {
                return std::any_of(vec.begin(), vec.end(),
                                   [id](const auto &b) { return b.id == id; });
            };
            return has(c.inputs) || has(c.outputs) || has(c.inouts);
        }

        bool stageTouchesHCBuffers(const IComputeStage *stage)
        {
            return stageTouchesBuffer(stage, BufferId::HIDDEN_STATE) ||
                   stageTouchesBuffer(stage, BufferId::QFN_HC_WRITE_LOGITS);
        }

        struct CPUPrefillHCSiteDesc
        {
            std::string ar_name;
            TensorBase *ar_tensor = nullptr;
            std::string write_name;
            std::string norm_name;
            std::string down_name;
            std::string inject_name;
            std::string act_name;
            std::string up_name;
            std::string read_name;
            std::size_t read_order_idx = 0;

            bool fused_write_norm = false;
            std::optional<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm> write_norm_op;
            std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> write_op;
            std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_op;
            GEMMStage::Params down_params{};
            std::optional<GEMMStage::Params> inject_params;
            std::optional<Qwen4ExpPrimitiveStage::ResidualDown> act_op;
            GEMMStage::Params up_params{};
            std::optional<Qwen4ExpPrimitiveStage::ResidualRead> read_op;

            bool read_global_write_logits = false;
            bool broadcast_last_row_at_exit = false;
            bool allgather_trunk_at_exit = false;
        };

        struct ContractedCPUSPHCMetadata
        {
            StageBufferContract contract;
            StageBufferRequirements buffer_reqs;
            WorkspaceRequirements workspace_reqs;
            size_t estimated_flops = 0;
            size_t estimated_mem_bytes = 0;

            void absorb(const ComputeGraph &graph, const std::vector<std::string> &member_names)
            {
                std::unordered_set<BufferId> produced;
                std::unordered_set<BufferId> seen_in;
                std::unordered_set<BufferId> seen_out;
                std::unordered_set<BufferId> seen_inout;
                std::unordered_set<const ITensor *> seen_weights;
                for (const auto &name : member_names)
                {
                    const auto *node = graph.getNode(name);
                    if (!node || !node->stage)
                        continue;
                    const auto *st = node->stage.get();
                    estimated_flops += st->estimatedFlops();
                    estimated_mem_bytes += st->estimatedMemoryBytes();
                    const auto c = st->bufferContract();
                    for (const auto &in : c.inputs)
                    {
                        if (!produced.count(in.id) && seen_in.insert(in.id).second)
                            contract.addInput(in.id);
                    }
                    for (const auto &io : c.inouts)
                    {
                        if (seen_inout.insert(io.id).second)
                            contract.addPreallocatedInOut(io.id);
                        produced.insert(io.id);
                    }
                    for (const auto &out : c.outputs)
                    {
                        if (seen_out.insert(out.id).second)
                            contract.addOutput(out.id);
                        produced.insert(out.id);
                    }
                    for (auto *w : c.weight_tensors)
                    {
                        if (seen_weights.insert(w).second)
                            contract.addWeight(w);
                    }
                    for (const auto &pw : c.prepared_weights)
                    {
                        if (seen_weights.insert(pw.source_tensor).second)
                            contract.addPreparedWeight(pw.source_tensor, pw.store, pw.ref);
                    }
                    if (const auto *ws = dynamic_cast<const IWorkspaceConsumerStage *>(st))
                    {
                        const auto req = ws->getWorkspaceRequirements(0, 0, 0);
                        for (const auto &buf : req.buffers)
                        {
                            auto it = std::find_if(
                                workspace_reqs.buffers.begin(), workspace_reqs.buffers.end(),
                                [&](const WorkspaceDescriptor &d) { return d.name == buf.name; });
                            if (it == workspace_reqs.buffers.end())
                                workspace_reqs.buffers.push_back(buf);
                            else
                            {
                                it->size_bytes = std::max(it->size_bytes, buf.size_bytes);
                                it->alignment = std::max(it->alignment, buf.alignment);
                            }
                        }
                    }
                }
            }
        };

        class RetainedCPUPrefillSPHCStage final : public IComputeStage, public IWorkspaceConsumerStage
        {
        public:
            RetainedCPUPrefillSPHCStage(
                DeviceId device,
                ITPContext *tp_ctx,
                int rank,
                int participants,
                int total_rows,
                int hidden,
                CPUPrefillHCSiteDesc desc,
                ContractedCPUSPHCMetadata meta)
                : IComputeStage(device),
                  tp_ctx_(tp_ctx),
                  rank_(rank),
                  participants_(participants),
                  total_rows_(total_rows),
                  hidden_(hidden),
                  desc_(std::move(desc)),
                  meta_(std::move(meta))
            {
                qwen4exp_kernels_ = llaminar::v2::kernels::KernelFactory::createQwen4Exp(device);
                down_gemm_ = resolveGemm(desc_.down_params);
                up_gemm_ = resolveGemm(desc_.up_params);
                if (desc_.inject_params)
                    inject_gemm_ = resolveGemm(*desc_.inject_params);
                down_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.down_params.B),
                    desc_.down_params.n, desc_.down_params.k, desc_.down_params.transpose_B);
                up_transpose_b_ = effectiveTransposeBForFloatingWeight(
                    dynamic_cast<const TensorBase *>(desc_.up_params.B),
                    desc_.up_params.n, desc_.up_params.k, desc_.up_params.transpose_B);
                if (desc_.inject_params)
                {
                    inject_transpose_b_ = effectiveTransposeBForFloatingWeight(
                        dynamic_cast<const TensorBase *>(desc_.inject_params->B),
                        desc_.inject_params->n, desc_.inject_params->k, desc_.inject_params->transpose_B);
                }
            }

            std::string name() const override { return "RetainedCPUPrefillSPHC"; }
            ComputeStageType type() const override { return ComputeStageType::QWEN4EXP_RESIDUAL_READ; }
            bool isCollectiveStage() const override { return true; }
            bool requiresAllreduce() const override { return false; }

            StageDumpInfo buildDumpInfoImpl() const override
            {
                StageDumpInfo info;
                info.addScalarInt("retained_cpu_prefill_sp_hc", 1);
                info.addScalarInt("rank", rank_);
                info.addScalarInt("participants", participants_);
                info.addScalarInt("total_rows", total_rows_);
                return info;
            }

            bool supportsBackend(ComputeBackendType backend) const override
            {
                return backend == ComputeBackendType::CPU;
            }

            size_t estimatedFlops() const override { return meta_.estimated_flops; }
            size_t estimatedMemoryBytes() const override { return meta_.estimated_mem_bytes; }
            StageBufferContract bufferContract() const override { return meta_.contract; }
            StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }

            WorkspaceRequirements getWorkspaceRequirements(int m, int n, int k) const override
            {
                (void)m;
                (void)n;
                (void)k;
                return meta_.workspace_reqs;
            }

            IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override { return nullptr; }

            bool execute(IDeviceContext *ctx) override
            {
                if (!ctx || ctx->deviceId() != device() || !tp_ctx_ || !qwen4exp_kernels_ ||
                    !down_gemm_ || !up_gemm_)
                {
                    return false;
                }

                const auto slice = computeQwen4ExpSPRowSlice(total_rows_, rank_, participants_);
                const int row_start = slice.row_start;
                const int row_count = slice.row_count;
                const size_t h = static_cast<size_t>(hidden_);
                const size_t h4 = 4u * h;

                // 1. Reduce-scatter upstream attention/FFN output to this rank's contiguous row slice.
                if (desc_.ar_tensor)
                {
                    if (!tp_ctx_->reduceScatterRowSliceFloats(
                            desc_.ar_tensor->mutable_data(), total_rows_, hidden_))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] reduceScatterRowSliceFloats failed");
                        return false;
                    }
                }

                // 2. Execute row-local HyperConnections strictly on [row_start, row_start + row_count).
                if (row_count > 0)
                {
                    const qwen4exp::RowExtent extent{row_count, nullptr};
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                    {
                        const auto &op = *desc_.write_norm_op;
                        const float *res_in = op.residual.tensor->data() + static_cast<size_t>(row_start) * h4;
                        const float *blk_in = op.block.tensor->data() + static_cast<size_t>(row_start) * h;
                        const float *gl_in = op.gateLogits.tensor->data() +
                            (desc_.read_global_write_logits ? static_cast<size_t>(row_start) * 4u : 0u);
                        float *res_out = op.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h4;
                        const float *gain_ptr = op.gain.tensor->data();
                        float *norm_out = op.normalized.tensor->mutable_data();
                        qwen4exp_kernels_->residualWriteBranchRMSNorm(
                            {extent, op.hidden, op.epsilon, res_in, blk_in, gl_in, res_out, gain_ptr, norm_out},
                            nullptr);
                    }
                    else
                    {
                        if (desc_.write_op)
                        {
                            const auto &w = *desc_.write_op;
                            const float *res_in = w.residual.tensor->data() + static_cast<size_t>(row_start) * h4;
                            const float *blk_in = w.block.tensor->data() + static_cast<size_t>(row_start) * h;
                            const float *gl_in = w.gateLogits.tensor->data() +
                                (desc_.read_global_write_logits ? static_cast<size_t>(row_start) * 4u : 0u);
                            float *res_out = w.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h4;
                            qwen4exp_kernels_->residualWrite(
                                {extent, w.hidden, res_in, blk_in, gl_in, res_out}, nullptr);
                        }
                        if (desc_.norm_op)
                        {
                            const auto &n = *desc_.norm_op;
                            const float *in_ptr = n.input.tensor->data() + static_cast<size_t>(row_start) * h4;
                            const float *gain_ptr = n.gain.tensor->data();
                            float *norm_out = n.output.tensor->mutable_data();
                            qwen4exp_kernels_->branchRMSNorm(
                                {extent, n.hidden, n.epsilon, in_ptr, gain_ptr, norm_out}, nullptr);
                        }
                    }

                    const auto *down_a = dynamic_cast<const TensorBase *>(desc_.down_params.A);
                    auto *down_c = dynamic_cast<TensorBase *>(desc_.down_params.C);
                    if (!down_a || !down_c)
                        return false;
                    if (!down_gemm_->multiply_tensor(
                            down_a, down_c, row_count, desc_.down_params.n, desc_.down_params.k,
                            down_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_down GEMM failed");
                        return false;
                    }

                    if (desc_.inject_params && inject_gemm_)
                    {
                        const auto *inj_a = dynamic_cast<const TensorBase *>(desc_.inject_params->A);
                        auto *inj_c = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                        if (!inj_a || !inj_c)
                            return false;
                        if (!inject_gemm_->multiply_tensor(
                                inj_a, inj_c, row_count, desc_.inject_params->n, desc_.inject_params->k,
                                inject_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_inject GEMM failed");
                            return false;
                        }
                    }

                    const auto *up_a = dynamic_cast<const TensorBase *>(desc_.up_params.A);
                    auto *up_c = dynamic_cast<TensorBase *>(desc_.up_params.C);
                    if (!up_a || !up_c)
                        return false;
                    if (desc_.up_params.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8)
                    {
                        const auto rows_range = DeviceRowRange::fullyActive(row_count);
                        if (desc_.up_params.hc_residual_down)
                        {
                            auto *activated = desc_.up_params.hc_residual_down->activated;
                            const HCResidualDownInput input{
                                *up_a, *activated, std::nullopt, desc_.up_params.hc_prepublished_down};
                            up_gemm_->multiply_q8_residual_corrected(
                                input, up_c, rows_range, desc_.up_params.n, desc_.up_params.k, getWorkspace());
                        }
                        else
                        {
                            up_gemm_->multiply_q8_residual_corrected(
                                up_a, up_c, rows_range, desc_.up_params.n, desc_.up_params.k, getWorkspace());
                        }
                    }
                    else
                    {
                        if (desc_.act_op)
                        {
                            const auto &act = *desc_.act_op;
                            qwen4exp_kernels_->residualDown(
                                {extent, act.lowRank, act.input.tensor->data(), act.output.tensor->mutable_data()},
                                nullptr);
                        }
                        if (!up_gemm_->multiply_tensor(
                                up_a, up_c, row_count, desc_.up_params.n, desc_.up_params.k,
                                up_transpose_b_, 1.0f, 0.0f, nullptr, nullptr, -1, getWorkspace()))
                        {
                            LOG_ERROR("[RetainedCPUPrefillSPHCStage] hc_up GEMM failed");
                            return false;
                        }
                    }

                    const auto &rd = *desc_.read_op;
                    const float *norm_in = rd.normalized.tensor->data();
                    const float *gate_in = rd.gateLogits.tensor->data();
                    float *mixed_slice_out = rd.output.tensor->mutable_data() + static_cast<size_t>(row_start) * h;
                    qwen4exp_kernels_->residualRead(
                        {extent, rd.hidden, norm_in, gate_in, mixed_slice_out}, nullptr);
                }

                // 3. All-gather row-local mixed outputs into contiguous [total_rows, H].
                if (!tp_ctx_->allgatherRowSlicesFloats(
                        desc_.read_op->output.tensor->mutable_data(), total_rows_, hidden_))
                {
                    LOG_ERROR("[RetainedCPUPrefillSPHCStage] allgatherRowSlicesFloats failed");
                    return false;
                }

                // 4. Exit synchronization of trunk hidden_state for downstream consumers:
                //    - For output_hc_read (--mtp), all-gather the updated [total_rows, 4*H] trunk so
                //      mtp_shifted_prefill observes the exact full-sequence terminal hidden states.
                //    - For trimmed terminal exit (--no-mtp on final layer QSA), broadcast only row (M - 1).
                if (desc_.allgather_trunk_at_exit)
                {
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    if (!trunk || !tp_ctx_->allgatherRowSlicesFloats(trunk, total_rows_, 4 * hidden_))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal trunk allgatherRowSlicesFloats failed");
                        return false;
                    }
                }
                if (desc_.broadcast_last_row_at_exit && desc_.inject_params)
                {
                    const auto last = locateQwen4ExpSPLastRow(total_rows_, participants_);
                    float *trunk = nullptr;
                    if (desc_.fused_write_norm && desc_.write_norm_op)
                        trunk = desc_.write_norm_op->output.tensor->mutable_data();
                    else if (desc_.write_op)
                        trunk = desc_.write_op->output.tensor->mutable_data();
                    auto *wl_tensor = dynamic_cast<TensorBase *>(desc_.inject_params->C);
                    if (!trunk || !wl_tensor)
                        return false;
                    float *wl = wl_tensor->mutable_data();
                    const size_t last_global = static_cast<size_t>(total_rows_ - 1);
                    if (rank_ == last.owner_rank && last.local_row != total_rows_ - 1)
                    {
                        std::memcpy(
                            wl + last_global * 4u,
                            wl + static_cast<size_t>(last.local_row) * 4u,
                            4u * sizeof(float));
                    }
                    if (!tp_ctx_->broadcastFloats(trunk + last_global * h4, h4, last.owner_rank) ||
                        !tp_ctx_->broadcastFloats(wl + last_global * 4u, 4u, last.owner_rank))
                    {
                        LOG_ERROR("[RetainedCPUPrefillSPHCStage] terminal last-row broadcast failed");
                        return false;
                    }
                }

                return true;
            }

        private:
            static ITensorGemm *resolveGemm(const GEMMStage::Params &p)
            {
                if (!p.prepared_store || !p.prepared_ref.has_value())
                    return nullptr;
                return p.output_range.empty()
                    ? p.prepared_store->gemmKernel(*p.prepared_ref)
                    : p.prepared_store->slicedGemmKernel(*p.prepared_ref, p.output_range.start, p.output_range.end);
            }

            ITPContext *tp_ctx_ = nullptr;
            int rank_ = 0;
            int participants_ = 1;
            int total_rows_ = 0;
            int hidden_ = 0;
            CPUPrefillHCSiteDesc desc_;
            ContractedCPUSPHCMetadata meta_;
            std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
            ITensorGemm *down_gemm_ = nullptr;
            ITensorGemm *up_gemm_ = nullptr;
            ITensorGemm *inject_gemm_ = nullptr;
            bool down_transpose_b_ = false;
            bool up_transpose_b_ = false;
            bool inject_transpose_b_ = false;
        };

        std::optional<int> parseLayerPrefixIndex(const std::string &name) noexcept
        {
            if (name.rfind("layer", 0) != 0)
                return std::nullopt;
            std::size_t pos = 5;
            if (pos >= name.size() || !std::isdigit(static_cast<unsigned char>(name[pos])))
                return std::nullopt;
            int value = 0;
            while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos])))
            {
                value = value * 10 + (name[pos] - '0');
                ++pos;
            }
            if (pos >= name.size() || name[pos] != '_')
                return std::nullopt;
            return value;
        }

        bool discoverCPUPrefillHCSite(
            const ComputeGraph &graph,
            const std::vector<std::string> &order,
            const std::string &read_name,
            std::size_t read_order_idx,
            bool allow_entry_without_write,
            const CPUPrefillSPHCConfig &cfg,
            CPUPrefillHCSiteDesc &out,
            std::string *reject_reason = nullptr)
        {
            const auto fail = [&](const char *reason) {
                if (reject_reason)
                    *reject_reason = std::string(read_name) + ": " + reason;
                return false;
            };
            using Prim = Qwen4ExpPrimitiveStage;
            const auto *read_node = graph.getNode(read_name);
            if (!read_node || !read_node->stage || read_node->device != cfg.device)
                return false;
            const auto *read_stage = dynamic_cast<const Prim *>(read_node->stage.get());
            const auto *r = read_stage ? std::get_if<Prim::ResidualRead>(&read_stage->getParams().operation) : nullptr;
            if (!r || read_stage->getParams().rows.capacity != cfg.bucket_rows ||
                read_stage->getParams().rows.liveRows.has_value() ||
                r->hidden != cfg.hidden ||
                r->normalized.byteOffset != 0u || r->gateLogits.byteOffset != 0u || r->output.byteOffset != 0u)
            {
                return false;
            }

            const Prim *norm_stage = nullptr;
            const GEMMStage *up_stage = nullptr;
            std::string norm_name;
            std::string up_name;
            bool is_fused_wn = false;

            for (const auto &dep : read_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                if (!node || !node->stage || node->device != cfg.device)
                    continue;
                if (const auto *prim = dynamic_cast<const Prim *>(node->stage.get()))
                {
                    if (const auto *wn = std::get_if<Prim::ResidualWriteBranchRMSNorm>(&prim->getParams().operation))
                    {
                        if (wn->normalized.tensor == r->normalized.tensor &&
                            wn->normalized.buffer == r->normalized.buffer &&
                            wn->normalized.byteOffset == 0u &&
                            wn->residual.tensor == cfg.hidden_state &&
                            wn->output.tensor == cfg.hidden_state &&
                            wn->gateLogits.tensor == cfg.hc_write_logits &&
                            wn->residual.byteOffset == 0u && wn->output.byteOffset == 0u &&
                            wn->block.byteOffset == 0u && wn->gateLogits.byteOffset == 0u &&
                            !wn->single_q8 && !wn->write_projection &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            if (norm_stage)
                                return false;
                            norm_stage = prim;
                            norm_name = dep;
                            is_fused_wn = true;
                        }
                    }
                    else if (const auto *bn = std::get_if<Prim::BranchRMSNorm>(&prim->getParams().operation))
                    {
                        if (bn->output.tensor == r->normalized.tensor &&
                            bn->output.buffer == r->normalized.buffer &&
                            bn->output.byteOffset == 0u &&
                            bn->input.tensor == cfg.hidden_state &&
                            bn->input.byteOffset == 0u &&
                            !bn->single_q8 &&
                            bn->diagnostic_input_publication == Prim::DiagnosticInputPublication::None &&
                            bn->input_role == Prim::BranchNormInputRole::Ordinary &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            if (norm_stage)
                                return false;
                            norm_stage = prim;
                            norm_name = dep;
                            is_fused_wn = false;
                        }
                    }
                }
                else if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
                {
                    if (gemm->getParams().C == r->gateLogits.tensor)
                    {
                        if (up_stage)
                            return false;
                        up_stage = gemm;
                        up_name = dep;
                    }
                }
            }
            if (!norm_stage || !up_stage)
                return fail("missing norm or up");

            const auto validGEMM = [&](const GEMMStage::Params &p) -> bool {
                return p.m == cfg.bucket_rows && !p.needs_allreduce && p.output_range.empty() &&
                       !p.force_decode_equivalent_verifier_prefill && !p.request_rows &&
                       !p.projection_row_work && !p.hc_short_k_read && !p.gated_norm &&
                       !p.hc_branch_norm_input && !p.hc_down_output && !p.hc_prepublished_down &&
                       !p.do_swiglu && !p.gate_input && !p.bias && !p.bias_tensor &&
                       p.alpha == 1.0f && p.beta == 0.0f &&
                       p.prepared_store && p.prepared_ref && p.prepared_store->contains(*p.prepared_ref);
            };
            if (!validGEMM(up_stage->getParams()))
                return fail("invalid up GEMM");

            // Locate hc_down (and optional ResidualDown) feeding up_stage.
            const GEMMStage *down_stage = nullptr;
            const Prim *act_stage = nullptr;
            std::string down_name;
            std::string act_name;
            const auto *up_node = graph.getNode(up_name);
            for (const auto &dep : up_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                if (!node || !node->stage || node->device != cfg.device)
                    continue;
                if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
                {
                    if (gemm->getParams().C == up_stage->getParams().A)
                    {
                        down_stage = gemm;
                        down_name = dep;
                    }
                }
                else if (const auto *prim = dynamic_cast<const Prim *>(node->stage.get()))
                {
                    if (const auto *rd = std::get_if<Prim::ResidualDown>(&prim->getParams().operation))
                    {
                        if (rd->output.tensor == up_stage->getParams().A &&
                            rd->input.byteOffset == 0u && rd->output.byteOffset == 0u &&
                            prim->getParams().rows.capacity == cfg.bucket_rows &&
                            !prim->getParams().rows.liveRows.has_value())
                        {
                            act_stage = prim;
                            act_name = dep;
                            for (const auto &adep : node->dependencies)
                            {
                                const auto *anode = graph.getNode(adep);
                                const auto *dgemm = anode ? dynamic_cast<const GEMMStage *>(anode->stage.get()) : nullptr;
                                if (dgemm && dgemm->getParams().C == rd->input.tensor)
                                {
                                    down_stage = dgemm;
                                    down_name = adep;
                                }
                            }
                        }
                    }
                }
            }
            if (!down_stage || !validGEMM(down_stage->getParams()) ||
                down_stage->getParams().A != r->normalized.tensor)
            {
                return fail("invalid down GEMM");
            }

            // Locate optional hc_inject consuming the same norm_name and writing cfg.hc_write_logits.
            const GEMMStage *inject_stage = nullptr;
            std::string inject_name;
            for (const auto &cand : order)
            {
                const auto *cnode = graph.getNode(cand);
                if (!cnode || !cnode->stage || cnode->device != cfg.device)
                    continue;
                const auto *g = dynamic_cast<const GEMMStage *>(cnode->stage.get());
                if (!g || g == down_stage || g == up_stage)
                    continue;
                if (g->getParams().A == r->normalized.tensor &&
                    g->getParams().C == cfg.hc_write_logits &&
                    g->getParams().n == 4 && g->getParams().k == 4 * cfg.hidden &&
                    std::find(cnode->dependencies.begin(), cnode->dependencies.end(), norm_name) !=
                        cnode->dependencies.end())
                {
                    if (!validGEMM(g->getParams()))
                        return false;
                    inject_stage = g;
                    inject_name = cand;
                    break;
                }
            }

            // Locate preceding ResidualWrite (if not fused) and upstream TPAllreduceStage.
            std::string write_name;
            const Prim *write_stage = nullptr;
            const ComputeNode *write_or_wn_node = graph.getNode(norm_name);
            const TensorBase *block_tensor = nullptr;

            if (is_fused_wn)
            {
                block_tensor = std::get<Prim::ResidualWriteBranchRMSNorm>(norm_stage->getParams().operation).block.tensor;
            }
            else
            {
                for (const auto &dep : write_or_wn_node->dependencies)
                {
                    const auto *dnode = graph.getNode(dep);
                    const auto *dprim = dnode ? dynamic_cast<const Prim *>(dnode->stage.get()) : nullptr;
                    const auto *rw = dprim ? std::get_if<Prim::ResidualWrite>(&dprim->getParams().operation) : nullptr;
                    if (rw && rw->residual.tensor == cfg.hidden_state &&
                        rw->output.tensor == cfg.hidden_state &&
                        rw->gateLogits.tensor == cfg.hc_write_logits &&
                        rw->residual.byteOffset == 0u && rw->output.byteOffset == 0u &&
                        rw->block.byteOffset == 0u && rw->gateLogits.byteOffset == 0u &&
                        dprim->getParams().rows.capacity == cfg.bucket_rows &&
                        !dprim->getParams().rows.liveRows.has_value())
                    {
                        write_name = dep;
                        write_stage = dprim;
                        write_or_wn_node = dnode;
                        block_tensor = rw->block.tensor;
                        break;
                    }
                }
            }
            if (!block_tensor)
            {
                if (!allow_entry_without_write)
                    return fail("missing ResidualWrite/block_tensor");
            }

            // Require an upstream TPAllreduceStage on block_tensor when a ResidualWrite is present.
            std::string ar_name;
            TensorBase *ar_tensor = nullptr;
            if (block_tensor)
            {
                const std::size_t expected_elems =
                    static_cast<std::size_t>(cfg.bucket_rows) * static_cast<std::size_t>(cfg.hidden);
                for (const auto &dep : write_or_wn_node->dependencies)
                {
                    const auto *dnode = graph.getNode(dep);
                    const auto *ar = dnode ? dynamic_cast<const TPAllreduceStage *>(dnode->stage.get()) : nullptr;
                    if (!ar || ar->params().tp_ctx != cfg.tp_ctx ||
                        !ar->params().sidebands.empty() || !ar->params().sideband_workspace_bindings.empty() ||
                        ar->params().request_rows.has_value() || ar->params().live_rows.has_value() ||
                        ar->params().arithmetic_policy != TPAllreduceArithmeticPolicy::NativeCollective ||
                        ar->params().tensor != block_tensor ||
                        ar->params().tensor->native_type() != TensorType::FP32)
                    {
                        continue;
                    }
                    const std::size_t eff = ar->params().count > 0u
                        ? ar->params().count
                        : ar->params().tensor->numel();
                    if (eff == expected_elems && graph.directConsumersOf(dep).size() == 1u)
                    {
                        ar_name = dep;
                        ar_tensor = ar->params().tensor;
                        break;
                    }
                }
                if (ar_name.empty() || !ar_tensor)
                    return fail("missing replaceable upstream TPAllreduceStage");
            }

            out = CPUPrefillHCSiteDesc{};
            out.ar_name = ar_name;
            out.ar_tensor = ar_tensor;
            out.write_name = write_name;
            out.norm_name = norm_name;
            out.down_name = down_name;
            out.inject_name = inject_name;
            out.act_name = act_name;
            out.up_name = up_name;
            out.read_name = read_name;
            out.read_order_idx = read_order_idx;
            out.fused_write_norm = is_fused_wn;
            if (is_fused_wn)
                out.write_norm_op = std::get<Prim::ResidualWriteBranchRMSNorm>(norm_stage->getParams().operation);
            else
            {
                if (write_stage)
                    out.write_op = std::get<Prim::ResidualWrite>(write_stage->getParams().operation);
                out.norm_op = std::get<Prim::BranchRMSNorm>(norm_stage->getParams().operation);
            }
            out.down_params = down_stage->getParams();
            if (inject_stage)
                out.inject_params = inject_stage->getParams();
            if (act_stage)
                out.act_op = std::get<Prim::ResidualDown>(act_stage->getParams().operation);
            out.up_params = up_stage->getParams();
            out.read_op = *r;
            return true;
        }
    } // namespace

    bool lowerCPUPrefillSequenceParallelHC(
        ComputeGraph &graph,
        const CPUPrefillSPHCConfig &cfg)
    {
        const auto mode = parseCPUSPHCMode();
        if (mode == Qwen4ExpSequenceParallelHCMode::Off)
            return false;
        if (!cfg.device.is_cpu() || !cfg.tp_ctx || cfg.tp_ctx->degree() < 2 ||
            cfg.participant_index < 0 || cfg.participant_index >= cfg.tp_ctx->degree() ||
            cfg.batch_size != 1 || cfg.hidden <= 0 || cfg.has_live_rows_scalar ||
            !cfg.hidden_state || !cfg.hc_write_logits)
        {
            return false;
        }
        // In Auto mode, enable for multi-row prefill buckets >= 64 rows where halving HC
        // compute far outweighs row-slice collective setup.
        if (mode == Qwen4ExpSequenceParallelHCMode::Auto && cfg.bucket_rows < 64)
            return false;
        if (cfg.bucket_rows < 2)
            return false;

        const auto order = graph.getExecutionOrder();
        const int start_layer = (cfg.ple_layer >= 0) ? (cfg.ple_layer + 1) : cfg.first_layer;
        if (start_layer >= cfg.last_layer_exclusive)
            return false;

        // Dynamically discover all ResidualRead nodes at layer >= start_layer (plus final output HC read)
        // in strict topological execution order, independent of public terminal naming (e.g. attn_norm/ffn_norm/final_norm).
        using Prim = Qwen4ExpPrimitiveStage;
        std::vector<std::pair<std::string, std::size_t>> candidate_reads;
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            const auto *node = graph.getNode(order[i]);
            if (!node || !node->stage || node->device != cfg.device)
                continue;
            const auto *prim = dynamic_cast<const Prim *>(node->stage.get());
            if (!prim || !std::holds_alternative<Prim::ResidualRead>(prim->getParams().operation))
                continue;
            const auto layer_opt = parseLayerPrefixIndex(order[i]);
            if (layer_opt.has_value() && *layer_opt < start_layer)
                continue;
            candidate_reads.emplace_back(order[i], i);
        }

        std::vector<CPUPrefillHCSiteDesc> sites;
        std::unordered_set<std::string> all_member_names;
        std::string reject_reason;
        for (const auto &[rname, ord_idx] : candidate_reads)
        {
            CPUPrefillHCSiteDesc desc;
            const bool is_final_read = !parseLayerPrefixIndex(rname).has_value();
            if (!discoverCPUPrefillHCSite(graph, order, rname, ord_idx, sites.empty(), cfg, desc, &reject_reason))
            {
                if (is_final_read)
                    break;
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (" << reject_reason << ")");
                return false;
            }
            if (!desc.ar_name.empty())
                all_member_names.insert(desc.ar_name);
            if (!desc.write_name.empty())
                all_member_names.insert(desc.write_name);
            all_member_names.insert(desc.norm_name);
            all_member_names.insert(desc.down_name);
            if (!desc.inject_name.empty())
                all_member_names.insert(desc.inject_name);
            if (!desc.act_name.empty())
                all_member_names.insert(desc.act_name);
            all_member_names.insert(desc.up_name);
            all_member_names.insert(desc.read_name);
            sites.push_back(std::move(desc));
        }

        if (sites.size() < 2u)
        {
            LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                     << " (sites=" << sites.size() << ", candidates=" << candidate_reads.size() << ")");
            return false;
        }

        // Verify strict buffer closure: no non-member node between sites.front() and sites.back()
        // may touch HIDDEN_STATE or QFN_HC_WRITE_LOGITS.
        const std::string &first_member = !sites.front().ar_name.empty()
            ? sites.front().ar_name
            : (!sites.front().write_name.empty() ? sites.front().write_name : sites.front().norm_name);
        const std::size_t first_idx = static_cast<std::size_t>(
            std::distance(order.begin(), std::find(order.begin(), order.end(), first_member)));
        const std::size_t last_idx = sites.back().read_order_idx;
        for (std::size_t i = first_idx; i <= last_idx; ++i)
        {
            const std::string &name = order[i];
            if (all_member_names.count(name))
                continue;
            const auto *node = graph.getNode(name);
            if (node && stageTouchesHCBuffers(node->stage.get()))
            {
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (buffer closure broken by " << name << ")");
                return false;
            }
        }

        // Authenticate exit boundary after sites.back():
        // Case A: final output HC read was lowered -> no downstream node touches HIDDEN_STATE or QFN_HC_WRITE_LOGITS.
        // Case B: --no-mtp trimmed terminal on final layer QSA -> only row (M - 1) is consumed after sites.back().
        const auto back_layer = parseLayerPrefixIndex(sites.back().read_name);
        const bool ends_with_output_hc = !back_layer.has_value();
        if (ends_with_output_hc)
        {
            for (std::size_t i = last_idx + 1u; i < order.size(); ++i)
            {
                const auto *node = graph.getNode(order[i]);
                if (node && stageTouchesHCBuffers(node->stage.get()))
                {
                    LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                             << " (post-output_hc buffer touch by " << order[i] << ")");
                    return false;
                }
            }
            // Publish full [M, 4H] trunk hidden_state at output_hc_read so MTP shifted prefill
            // (which consumes BufferId::HIDDEN_STATE after main prefill) sees exact bit-identical rows.
            sites.back().allgather_trunk_at_exit = true;
        }
        else
        {
            const std::string last_prefix = "layer" + std::to_string(cfg.last_layer_exclusive - 1) + "_";
            const bool is_trimmed_final_qsa =
                (*back_layer == cfg.last_layer_exclusive - 1) &&
                sites.back().inject_params.has_value() &&
                graph.getNode(last_prefix + "trim_hidden_commit") != nullptr &&
                graph.getNode(last_prefix + "trim_gates_stage") != nullptr;
            if (!is_trimmed_final_qsa)
            {
                LOG_INFO("[RetainedCPUPrefillSPHCStage] Skipped M=" << cfg.bucket_rows
                         << " (exit boundary not output_hc or trimmed final QSA: back=" << sites.back().read_name << ")");
                return false;
            }
            sites.back().broadcast_last_row_at_exit = true;
        }

        sites.front().read_global_write_logits = true;

        // Atomically contract each discovered HC site (+ its optional upstream TPAllreduceStage).
        int lowered_count = 0;
        for (auto &site : sites)
        {
            std::vector<std::string> members;
            if (!site.ar_name.empty())
                members.push_back(site.ar_name);
            if (!site.write_name.empty())
                members.push_back(site.write_name);
            members.push_back(site.norm_name);
            members.push_back(site.down_name);
            if (!site.inject_name.empty())
                members.push_back(site.inject_name);
            if (!site.act_name.empty())
                members.push_back(site.act_name);
            members.push_back(site.up_name);
            members.push_back(site.read_name);

            ContractedCPUSPHCMetadata meta;
            meta.absorb(graph, members);

            const std::string terminal_name = site.read_name;
            auto replacement = std::make_unique<RetainedCPUPrefillSPHCStage>(
                cfg.device,
                cfg.tp_ctx,
                cfg.participant_index,
                cfg.tp_ctx->degree(),
                cfg.bucket_rows,
                cfg.hidden,
                std::move(site),
                std::move(meta));

            const std::unordered_set<std::string> member_set(members.begin(), members.end());
            const auto addDepIfMissing = [&](const std::string &dst, const std::string &src) {
                if (dst == src)
                    return;
                const auto *n = graph.getNode(dst);
                if (!n)
                    return;
                if (std::find(n->dependencies.begin(), n->dependencies.end(), src) == n->dependencies.end())
                    graph.addDependency(dst, src);
            };
            // Ensure every external dependency of any member reaches terminal_name, and every
            // external consumer of any member (e.g. hc_inject -> next write / trim_gates_stage)
            // depends on terminal_name before bypassing the non-terminal members.
            for (const auto &m : members)
            {
                if (m == terminal_name)
                    continue;
                if (const auto *mnode = graph.getNode(m))
                {
                    for (const auto &dep : mnode->dependencies)
                    {
                        if (!member_set.count(dep))
                            addDepIfMissing(terminal_name, dep);
                    }
                }
                for (const auto &consumer : graph.directConsumersOf(m))
                {
                    if (!member_set.count(consumer))
                        addDepIfMissing(consumer, terminal_name);
                }
            }

            graph.replaceNodeStage(terminal_name, std::move(replacement));
            for (const auto &m : members)
            {
                if (m != terminal_name)
                    graph.removeNodeAndBypass(m);
            }
            ++lowered_count;
        }

        LOG_INFO("[RetainedCPUPrefillSPHCStage] Lowered " << lowered_count
                 << " CPU Sequence-Parallel HC prefill sites (M=" << cfg.bucket_rows
                 << ", TP=" << cfg.tp_ctx->degree()
                 << ", start_layer=" << start_layer
                 << ", exit=" << (ends_with_output_hc ? "output_hc" : "trimmed_last_row_broadcast") << ")");
        return lowered_count > 0;
    }
} // namespace llaminar2
