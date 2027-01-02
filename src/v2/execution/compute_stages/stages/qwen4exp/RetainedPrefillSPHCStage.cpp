/**
 * @file RetainedPrefillSPHCStage.cpp
 * @brief Persistent row-local Sequence-Parallel HyperConnections stage and cold prefill graph lowering.
 *
 * Implements @ref RetainedPrefillSPHCStage (wrapping both ROCm and CUDA persistent
 * cooperative SP-HC megakernels) and @ref lowerSequenceParallelPrefillHC, which
 * atomically rewrites eligible multi-row LocalTP QFN prefill graphs with zero extra
 * VRAM and strict 0-ULP numerical identity.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCStage.h"

#include "collective/AllreducePrecisionPolicy.h"
#include "collective/PeerPushReduction.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/qwen4exp/TPSequenceParallelHCCollectiveStages.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "loaders/PreparedWeightStore.h"
#include "models/qwen4exp/Qwen4ExpBufferId.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"
#include "utils/DebugEnv.h"
#include "utils/FNV1a.h"
#include "utils/Logger.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCBridge.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llaminar2
{
    namespace
    {
        constexpr const char *kROCmPrefillSPHCScratchBank = "qfn_retained_prefill_sp_hc";
        constexpr const char *kCUDAPrefillSPHCScratchBank = "qfn_cuda_megakernel_scratch";

        void requireSPHC(bool cond, const char *msg)
        {
            if (!cond)
                throw std::invalid_argument(msg);
        }

        const std::int32_t *resolveSPHCLiveRowsPtr(
            const std::int32_t *explicit_ptr,
            const std::optional<Qwen4ExpIntInput> &hc_live,
            DeviceId device)
        {
            const std::int32_t *hc_ptr = nullptr;
            if (hc_live.has_value())
            {
                if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&hc_live->value))
                {
                    if (native_in->owner != device || !native_in->data || native_in->capacity < 1)
                        throw std::invalid_argument("RetainedPrefillSPHC live_rows native input owner mismatch");
                    hc_ptr = native_in->data;
                }
                else if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&hc_live->value))
                {
                    if (!arena_in->tensor || !arena_in->tensor->gpu_data_ptr())
                        throw std::invalid_argument("RetainedPrefillSPHC live_rows arena tensor not device-resident");
                    hc_ptr = reinterpret_cast<const std::int32_t *>(
                        static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr()) + arena_in->byteOffset);
                }
            }
            if (explicit_ptr && hc_ptr && explicit_ptr != hc_ptr)
                throw std::invalid_argument("RetainedPrefillSPHC explicit live_rows disagrees with hc_rows");
            return explicit_ptr ? explicit_ptr : hc_ptr;
        }

        /** @brief Immutable declaration for one participant-local Sequence-Parallel HC stage. */
        struct RetainedPrefillSPHCParams
        {
            DeviceId device{};
            std::string stage_name;
            int row_capacity = 0;
            int local_row_capacity = 0;
            int rank = 0;
            int participants = 1;
            int hidden = 0;
            int low_rank = 0;
            float hc_eps = 1e-6f;
            PrefillSPHCSiteKind site_kind = PrefillSPHCSiteKind::GDN;
            bool write_only = false;
            bool read_global_trunk_offset = false;
            bool read_global_block_offset = false;
            bool has_previous_write = false;
            bool iq4nl_hc_fast = false;
            bool reserve_coresidency = false;
            const std::int32_t *live_rows_device = nullptr;
            Qwen4ExpStageRows hc_rows{};

            // Arena buffers (overlaid cleanly on existing prefill buffers -> 0 extra VRAM)
            TensorBase *prev_write_residual = nullptr;
            BufferId prev_write_residual_id = qwen4exp::QFN_HC_NORMALIZED;
            TensorBase *prev_write_block = nullptr;
            BufferId prev_write_block_id = qwen4exp::QFN_HC_NORMALIZED;
            std::size_t prev_write_block_byte_offset = 0u;
            TensorBase *prev_write_gates = nullptr;
            BufferId prev_write_gates_id = qwen4exp::QFN_HC_WRITE_LOGITS;

            TensorBase *trunk_out = nullptr;
            BufferId trunk_out_id = qwen4exp::QFN_HC_NORMALIZED;
            TensorBase *local_mixed_out = nullptr;
            BufferId local_mixed_out_id = qwen4exp::QFN_HC_NORMALIZED;
            std::size_t local_mixed_out_byte_offset = 0u;

            TensorBase *hc_normalized_scratch = nullptr;
            BufferId hc_normalized_scratch_id = qwen4exp::QFN_HC_READ_LOGITS;
            TensorBase *hc_read_logits_scratch = nullptr;
            BufferId hc_read_logits_scratch_id = BufferId::HIDDEN_STATE;
            TensorBase *hc_raw_down_scratch = nullptr;
            std::optional<BufferId> hc_raw_down_scratch_id;
            TensorBase *hc_activated_down_scratch = nullptr;
            std::optional<BufferId> hc_activated_down_scratch_id;
            TensorBase *hc_injection_out = nullptr;
            std::optional<BufferId> hc_injection_out_id;

            const TensorBase *norm_gain = nullptr;
            std::optional<GEMMStage::Params> injection;
            std::optional<GEMMStage::Params> hc_down;
            std::optional<GEMMStage::Params> hc_up;

            // Optional fused row-sharded PeerPush Phase 0 (ReduceScatter) & Phase 4 (AllGather)
            ILocalTPContext *local_tp = nullptr;
            TensorBase *peer_rs_input = nullptr;
            std::optional<BufferId> peer_rs_input_id;
            bool peer_rs_via_fp16 = false;
            std::shared_ptr<MoEOverlayNodeLocalRouteExchange> dense_pub_exchange;
            bool dense_pub_fp16 = false;
            TensorBase *peer_ag_output = nullptr;
            std::optional<BufferId> peer_ag_output_id;
            std::size_t peer_ag_columns = 0u;
        };

        /** @brief Persistent cooperative ROCm/CUDA Row-Local SP-HC megakernel stage. */
        class RetainedPrefillSPHCStage final : public IComputeStage, public IWorkspaceConsumer
        {
        public:
            explicit RetainedPrefillSPHCStage(RetainedPrefillSPHCParams params)
                : IComputeStage(params.device), params_(std::move(params))
            {
                requireSPHC(params_.device.is_gpu() && params_.row_capacity >= 2 &&
                                params_.local_row_capacity > 0 && params_.participants >= 2 &&
                                params_.rank >= 0 && params_.rank < params_.participants &&
                                params_.hidden > 0 && (params_.hidden % 64) == 0 &&
                                params_.trunk_out != nullptr,
                            "RetainedPrefillSPHCStage requires valid GPU SP-HC geometry");
                if (params_.write_only)
                {
                    requireSPHC(params_.has_previous_write &&
                                    params_.prev_write_residual != nullptr &&
                                    params_.prev_write_block != nullptr &&
                                    params_.prev_write_gates != nullptr,
                                "RetainedPrefillSPHCStage write_only requires previous write operands");
                }
                else
                {
                    requireSPHC(params_.low_rank > 0 && (params_.low_rank % 32) == 0 &&
                                    params_.local_mixed_out != nullptr &&
                                    params_.norm_gain != nullptr &&
                                    params_.hc_down.has_value() && params_.hc_up.has_value(),
                                "RetainedPrefillSPHCStage full mode requires HC weights and local_mixed_out");
                }

                if (params_.peer_rs_input || params_.peer_ag_output)
                {
                    requireSPHC(params_.local_tp != nullptr,
                                "RetainedPrefillSPHCStage fused PeerPush requires non-null local_tp");
                }
                if (params_.peer_rs_input)
                {
                    requireSPHC(params_.peer_rs_input_id.has_value() && params_.has_previous_write,
                                "RetainedPrefillSPHCStage fused PeerPush ReduceScatter requires previous write & buffer id");
                }
                if (params_.peer_ag_output)
                {
                    requireSPHC(params_.peer_ag_output_id.has_value() && params_.peer_ag_columns > 0u,
                                "RetainedPrefillSPHCStage fused PeerPush AllGather requires output buffer id and columns");
                }

                auto addPort = [](std::vector<Port> &vec, TensorBase *t, BufferId id, std::size_t bytes) {
                    requireSPHC(t && t->native_type() == TensorType::FP32 && bytes <= t->size_bytes(),
                                "RetainedPrefillSPHCStage tensor must be FP32 within capacity");
                    for (auto &p : vec)
                    {
                        if (p.tensor == t)
                        {
                            p.bytes = std::max(p.bytes, bytes);
                            return;
                        }
                    }
                    vec.push_back({t, id, bytes, {}});
                };

                const std::size_t uM = static_cast<std::size_t>(params_.row_capacity);
                const std::size_t uML = static_cast<std::size_t>(params_.local_row_capacity);
                const std::size_t uH = static_cast<std::size_t>(params_.hidden);
                const std::size_t uR = static_cast<std::size_t>(params_.low_rank);

                if (params_.peer_rs_input)
                {
                    addPort(inputs_, params_.peer_rs_input, *params_.peer_rs_input_id, uM * uH * sizeof(float));
                }
                if (params_.prev_write_residual)
                {
                    const std::size_t res_rows = params_.read_global_trunk_offset ? uM : uML;
                    addPort(inputs_, params_.prev_write_residual, params_.prev_write_residual_id,
                            res_rows * 4u * uH * sizeof(float));
                }
                if (params_.has_previous_write)
                {
                    const std::size_t blk_rows = params_.read_global_block_offset ? uM : uML;
                    const std::size_t blk_bytes = params_.prev_write_block_byte_offset + blk_rows * uH * sizeof(float);
                    if (params_.peer_rs_input || params_.dense_pub_exchange)
                        addPort(outputs_, params_.prev_write_block, params_.prev_write_block_id, blk_bytes);
                    else
                        addPort(inputs_, params_.prev_write_block, params_.prev_write_block_id, blk_bytes);
                    addPort(inputs_, params_.prev_write_gates, params_.prev_write_gates_id,
                            uML * 4u * sizeof(float));
                }

                addPort(outputs_, params_.trunk_out, params_.trunk_out_id, uML * 4u * uH * sizeof(float));
                if (params_.peer_ag_output)
                {
                    addPort(outputs_, params_.peer_ag_output, *params_.peer_ag_output_id,
                            uM * params_.peer_ag_columns * sizeof(float));
                }
                if (!params_.write_only)
                {
                    addPort(outputs_, params_.local_mixed_out, params_.local_mixed_out_id,
                            params_.local_mixed_out_byte_offset + uML * uH * sizeof(float));
                    if (params_.hc_injection_out && params_.hc_injection_out_id)
                        addPort(outputs_, params_.hc_injection_out, *params_.hc_injection_out_id,
                                uML * 4u * sizeof(float));
                    if (params_.hc_normalized_scratch)
                        addPort(outputs_, params_.hc_normalized_scratch, params_.hc_normalized_scratch_id,
                                uML * 4u * uH * sizeof(float));
                    if (params_.hc_read_logits_scratch)
                        addPort(outputs_, params_.hc_read_logits_scratch, params_.hc_read_logits_scratch_id,
                                uML * 4u * uH * sizeof(float));
                    if (params_.hc_raw_down_scratch && params_.hc_raw_down_scratch_id)
                        addPort(outputs_, params_.hc_raw_down_scratch, *params_.hc_raw_down_scratch_id,
                                uML * uR * sizeof(float));
                    if (params_.hc_activated_down_scratch && params_.hc_activated_down_scratch_id)
                        addPort(outputs_, params_.hc_activated_down_scratch, *params_.hc_activated_down_scratch_id,
                                uML * uR * sizeof(float));
                    weights_.push_back(const_cast<TensorBase *>(params_.norm_gain));
                }
            }

            ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
            const char *stageTypeName() const override { return "QWEN4EXP_RESIDUAL_READ"; }
            std::string name() const override
            {
                return params_.stage_name.empty() ? "retained_prefill_sp_hc" : params_.stage_name;
            }
            bool supportsBackend(ComputeBackendType backend) const override
            {
#ifdef HAVE_ROCM
                if (device().is_rocm())
                    return backend == ComputeBackendType::GPU_ROCM;
#endif
#ifdef HAVE_CUDA
                if (device().is_cuda())
                    return backend == ComputeBackendType::GPU_CUDA;
#endif
                return false;
            }
            bool isCollectiveStage() const override
            {
                return params_.peer_rs_input != nullptr || params_.peer_ag_output != nullptr;
            }
            bool requiresAllreduce() const override { return isCollectiveStage(); }
            bool isGraphCapturable() const override { return prepared_; }
            bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
            bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
            bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
            bool supportsPaddedPrefillRealLengthContract() const override { return true; }
            GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
            {
                return GraphLaunchPreparationPolicy::CaptureOnly;
            }
            CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

            StageBufferContract bufferContract() const override
            {
                StageBufferContract contract;
                std::unordered_set<BufferId> in_ids, out_ids;
                for (const auto &in : inputs_)
                    in_ids.insert(in.id);
                for (const auto &out : outputs_)
                    out_ids.insert(out.id);
                for (const auto &in : inputs_)
                {
                    if (out_ids.count(in.id))
                        contract.addPreallocatedInOut(in.id);
                    else
                        contract.addInput(in.id);
                }
                for (const auto &out : outputs_)
                {
                    if (!in_ids.count(out.id))
                        contract.addOutput(out.id);
                }
                for (auto *w : weights_)
                    contract.addWeight(w);
                if (!params_.write_only)
                {
                    if (params_.injection)
                        contract.addPreparedWeight(const_cast<ITensor *>(params_.injection->B),
                                                   params_.injection->prepared_store, *params_.injection->prepared_ref);
                    if (params_.hc_down)
                        contract.addPreparedWeight(const_cast<ITensor *>(params_.hc_down->B),
                                                   params_.hc_down->prepared_store, *params_.hc_down->prepared_ref);
                    if (params_.hc_up)
                        contract.addPreparedWeight(const_cast<ITensor *>(params_.hc_up->B),
                                                   params_.hc_up->prepared_store, *params_.hc_up->prepared_ref);
                }
                return contract;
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

            WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
            {
                WorkspaceRequirements req;
                const int R = params_.write_only ? 32 : params_.low_rank;
#ifdef HAVE_ROCM
                if (device().is_rocm())
                {
                    const std::size_t bytes = sphc_bridge::rocmScratchBytes(
                        params_.local_row_capacity, params_.hidden, R);
                    req.buffers.emplace_back(kROCmPrefillSPHCScratchBank, bytes, 64, true,
                                             WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
                    return req;
                }
#endif
#ifdef HAVE_CUDA
                if (device().is_cuda())
                {
                    const std::size_t bytes = sphc_bridge::cudaScratchBytes(
                        params_.local_row_capacity, params_.hidden, R);
                    req.buffers.emplace_back(kCUDAPrefillSPHCScratchBank, bytes, 64, true,
                                             WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
                    return req;
                }
#endif
                return req;
            }

            void bindWorkspace(DeviceWorkspaceManager *workspace) override
            {
                if (prepared_ && workspace_ != workspace)
                    throw std::logic_error("RetainedPrefillSPHC workspace changed while captured");
                workspace_ = workspace;
            }

            void unbindWorkspace() override
            {
                if (prepared_)
                    throw std::logic_error("RetainedPrefillSPHC must retire before workspace unbind");
                workspace_ = nullptr;
            }

            bool hasWorkspace() const override { return workspace_ != nullptr; }
            DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

            bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
            {
                if (!ctx || ctx->deviceId() != device() || !workspace_ ||
                    workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
                    isGraphCaptureActive())
                {
                    throw std::logic_error("RetainedPrefillSPHC requires valid participant, workspace, and non-null cold stream");
                }
                if (prepared_)
                {
                    validateStorage(stream);
                    return true;
                }
                setGPUStream(stream);
                for (auto &in : inputs_)
                    in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
                for (auto &out : outputs_)
                    out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

                const std::int32_t *live_rows = resolveSPHCLiveRowsPtr(
                    params_.live_rows_device, params_.hc_rows.liveRows, device());
                const int H = params_.hidden;
                const int R = params_.write_only ? 32 : params_.low_rank;

                const auto *prev_res_ptr = params_.prev_write_residual
                    ? static_cast<const float *>(params_.prev_write_residual->gpu_data_ptr())
                    : nullptr;
                const auto *prev_blk_ptr = params_.has_previous_write
                    ? reinterpret_cast<const float *>(
                          static_cast<const std::uint8_t *>(params_.prev_write_block->gpu_data_ptr()) +
                          params_.prev_write_block_byte_offset)
                    : nullptr;
                const auto *prev_gate_ptr = params_.has_previous_write
                    ? static_cast<const float *>(params_.prev_write_gates->gpu_data_ptr())
                    : nullptr;
                auto *trunk_ptr = static_cast<float *>(params_.trunk_out->gpu_data_ptr());
                auto *mixed_ptr = params_.local_mixed_out
                    ? reinterpret_cast<float *>(
                          static_cast<std::uint8_t *>(params_.local_mixed_out->gpu_data_ptr()) +
                          params_.local_mixed_out_byte_offset)
                    : nullptr;

                sphc_bridge::PrepareArgs bargs{};
                bargs.device_ordinal = device().ordinal;
                bargs.row_capacity = params_.row_capacity;
                bargs.local_row_capacity = params_.local_row_capacity;
                bargs.rank = params_.rank;
                bargs.participants = params_.participants;
                bargs.live_rows = live_rows;
                bargs.hidden = H;
                bargs.low_rank = R;
                bargs.hc_eps = params_.hc_eps;
                bargs.site_kind = params_.site_kind;
                bargs.write_only = params_.write_only;
                bargs.read_global_trunk_offset = params_.read_global_trunk_offset;
                bargs.read_global_block_offset = params_.read_global_block_offset;
                bargs.iq4nl_hc_fast = params_.iq4nl_hc_fast;
                bargs.reserve_coresidency = params_.reserve_coresidency;
                bargs.has_previous_write = params_.has_previous_write;
                bargs.prev_write_residual = prev_res_ptr;
                bargs.prev_write_block = prev_blk_ptr;
                bargs.prev_write_gates = prev_gate_ptr;
                bargs.trunk_out = trunk_ptr;
                bargs.local_mixed_out = mixed_ptr;
                if (params_.dense_pub_exchange)
                {
                    if (!params_.dense_pub_exchange->materialized())
                        throw std::runtime_error("RetainedPrefillSPHC dense_pub_exchange not materialized");
                    const auto dense_binding = params_.dense_pub_exchange->densePublicationBinding(device());
                    bargs.dense_pub_control = dense_binding.control;
                    bargs.dense_pub_local_peer = dense_binding.local_peer;
                    bargs.dense_pub_payload = dense_binding.payload;
                    bargs.dense_pub_fp16 = params_.dense_pub_fp16 && ((H & 7) == 0);
                }
                if (params_.peer_rs_input || params_.peer_ag_output)
                {
                    if (!params_.local_tp ||
                        !params_.local_tp->exportPeerPushBinding(params_.rank, bargs.peer_push))
                    {
                        throw std::runtime_error(
                            "RetainedPrefillSPHC failed to export PeerPushBinding for fused collective");
                    }
                    bargs.peer_rs_input = params_.peer_rs_input
                        ? static_cast<const float *>(params_.peer_rs_input->gpu_data_ptr())
                        : nullptr;
                    bargs.peer_rs_via_fp16 = params_.peer_rs_via_fp16;
                    bargs.peer_ag_output = params_.peer_ag_output
                        ? static_cast<float *>(params_.peer_ag_output->gpu_data_ptr())
                        : nullptr;
                    bargs.peer_ag_columns = params_.peer_ag_columns;
                    peer_push_endpoints_ = reinterpret_cast<std::uintptr_t>(bargs.peer_push.endpoints);
                    peer_push_blocks_ = bargs.peer_push.layout.blocks;
                }
                else
                {
                    peer_push_endpoints_ = 0u;
                    peer_push_blocks_ = 0u;
                }
                if (!params_.write_only)
                {
                    if (!params_.norm_gain || !params_.norm_gain->gpu_data_ptr())
                        throw std::runtime_error("RetainedPrefillSPHC norm_gain must be device-resident");
                    bargs.hc_norm_gain = static_cast<const float *>(params_.norm_gain->gpu_data_ptr());
                    bargs.hc_normalized_out = params_.hc_normalized_scratch
                        ? static_cast<float *>(params_.hc_normalized_scratch->gpu_data_ptr())
                        : nullptr;
                    bargs.hc_read_logits_out = params_.hc_read_logits_scratch
                        ? static_cast<float *>(params_.hc_read_logits_scratch->gpu_data_ptr())
                        : nullptr;
                    bargs.hc_raw_down_out = params_.hc_raw_down_scratch
                        ? static_cast<float *>(params_.hc_raw_down_scratch->gpu_data_ptr())
                        : nullptr;
                    bargs.hc_activated_down_out = params_.hc_activated_down_scratch
                        ? static_cast<float *>(params_.hc_activated_down_scratch->gpu_data_ptr())
                        : nullptr;
                    if (params_.injection)
                    {
                        bargs.injection_gemm =
                            params_.injection->prepared_store->gemmKernel(*params_.injection->prepared_ref);
                        bargs.hc_injection_out = params_.hc_injection_out
                            ? static_cast<float *>(params_.hc_injection_out->gpu_data_ptr())
                            : nullptr;
                    }
                    bargs.hc_down_gemm = params_.hc_down->prepared_store->gemmKernel(*params_.hc_down->prepared_ref);
                    bargs.hc_up_gemm = params_.hc_up->prepared_store->gemmKernel(*params_.hc_up->prepared_ref);
                }

#ifdef HAVE_ROCM
                if (device().is_rocm())
                {
                    const std::size_t scratch_bytes = sphc_bridge::rocmScratchBytes(
                        params_.local_row_capacity, H, R);
                    scratch_ = workspace_->retainBuffer(kROCmPrefillSPHCScratchBank, 0, scratch_bytes);
                    if (!scratch_ || !scratch_->data())
                        throw std::runtime_error("RetainedPrefillSPHC failed to retain ROCm scratch bank");
                    bargs.scratch = scratch_->data();
                    bargs.scratch_bytes = scratch_bytes;
                    rocm_handle_ = sphc_bridge::prepareROCm(bargs, stream);
                    prepared_stream_ = stream;
                    workspace_id_ = workspace_->id();
                    prepared_ = true;
                    return true;
                }
#endif
#ifdef HAVE_CUDA
                if (device().is_cuda())
                {
                    const std::size_t scratch_bytes = sphc_bridge::cudaScratchBytes(
                        params_.local_row_capacity, H, R);
                    scratch_ = workspace_->retainBuffer(kCUDAPrefillSPHCScratchBank, 0, scratch_bytes);
                    if (!scratch_ || !scratch_->data())
                        throw std::runtime_error("RetainedPrefillSPHC failed to retain CUDA scratch bank");
                    bargs.scratch = scratch_->data();
                    bargs.scratch_bytes = scratch_bytes;
                    cuda_handle_ = sphc_bridge::prepareCUDA(bargs);
                    prepared_stream_ = stream;
                    workspace_id_ = workspace_->id();
                    prepared_ = true;
                    return true;
                }
#endif
                throw std::runtime_error("RetainedPrefillSPHC unsupported device backend");
            }

            bool execute(IDeviceContext *ctx) override
            {
                if (!ctx || ctx->deviceId() != device() || !prepared_)
                    throw std::logic_error("RetainedPrefillSPHC executed without valid admission");
                const auto execution = gpuExecution();
                validateStorage(execution.nativeStream());
                for (const auto &in : inputs_)
                    execution.requirePreparedInput(in.tensor);
                for (const auto &out : outputs_)
                    execution.requirePreparedOutput(out.tensor);

#ifdef HAVE_ROCM
                if (device().is_rocm())
                {
                    sphc_bridge::launchROCm(*rocm_handle_, execution.nativeStream());
                    for (const auto &out : outputs_)
                        execution.publish(out.tensor);
                    PerfStatsCollector::addCounter(
                        "qfn_sp_hc",
                        "rocm_retained_prefill_sp_hc_launched",
                        1.0,
                        "graph_capture",
                        device().toString(),
                        {{"write_only", params_.write_only ? "1" : "0"},
                         {"general_codebooks", sphc_bridge::rocmGeneralCodebooks(*rocm_handle_) ? "1" : "0"}});
                    return true;
                }
#endif
#ifdef HAVE_CUDA
                if (device().is_cuda())
                {
                    sphc_bridge::launchCUDA(*cuda_handle_, device().ordinal, execution.nativeStream());
                    for (const auto &out : outputs_)
                        execution.publish(out.tensor);
                    PerfStatsCollector::addCounter(
                        "qfn_sp_hc",
                        "cuda_retained_prefill_sp_hc_launched",
                        1.0,
                        "graph_capture",
                        device().toString(),
                        {{"write_only", params_.write_only ? "1" : "0"}});
                    return true;
                }
#endif
                return false;
            }

            std::uint64_t graphCaptureVariantSignature() const override
            {
                std::uint64_t h = kFNV1a64OffsetBasis ^ 0x5350484353544731ull;
                auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
                mix(static_cast<std::uint64_t>(params_.row_capacity));
                mix(static_cast<std::uint64_t>(params_.local_row_capacity));
                mix(static_cast<std::uint64_t>(params_.rank));
                mix(static_cast<std::uint64_t>(params_.participants));
                mix(static_cast<std::uint64_t>(params_.hidden));
                mix(static_cast<std::uint64_t>(params_.low_rank));
                mix(static_cast<std::uint64_t>(params_.site_kind));
                mix(static_cast<std::uint64_t>(params_.write_only));
                mix(static_cast<std::uint64_t>(params_.read_global_trunk_offset));
                mix(static_cast<std::uint64_t>(params_.has_previous_write));
                mix(static_cast<std::uint64_t>(params_.iq4nl_hc_fast));
                mix(static_cast<std::uint64_t>(params_.reserve_coresidency));
                mix(reinterpret_cast<std::uintptr_t>(params_.prev_write_residual));
                mix(reinterpret_cast<std::uintptr_t>(params_.prev_write_block));
                mix(static_cast<std::uint64_t>(params_.prev_write_block_byte_offset));
                mix(reinterpret_cast<std::uintptr_t>(params_.prev_write_gates));
                mix(reinterpret_cast<std::uintptr_t>(params_.trunk_out));
                mix(reinterpret_cast<std::uintptr_t>(params_.local_mixed_out));
                mix(static_cast<std::uint64_t>(params_.local_mixed_out_byte_offset));
                mix(reinterpret_cast<std::uintptr_t>(params_.live_rows_device));
                mix(reinterpret_cast<std::uintptr_t>(params_.peer_rs_input));
                mix(static_cast<std::uint64_t>(params_.peer_rs_via_fp16));
                mix(static_cast<std::uint64_t>(params_.read_global_block_offset));
                mix(static_cast<std::uint64_t>(params_.dense_pub_exchange != nullptr));
                mix(static_cast<std::uint64_t>(params_.dense_pub_fp16));
                mix(reinterpret_cast<std::uintptr_t>(params_.peer_ag_output));
                mix(static_cast<std::uint64_t>(params_.peer_ag_columns));
                if (prepared_)
                {
                    mix(reinterpret_cast<std::uintptr_t>(scratch_ ? scratch_->data() : nullptr));
                    mix(workspace_id_);
                    mix(peer_push_endpoints_);
                    mix(peer_push_blocks_);
#ifdef HAVE_ROCM
                    if (rocm_handle_)
                    {
                        std::uint64_t fn_addr = 0u;
                        unsigned grid = 0u;
                        sphc_bridge::rocmSignatureFields(*rocm_handle_, fn_addr, grid);
                        mix(fn_addr);
                        mix(grid);
                    }
#endif
                }
                return h ? h : 1u;
            }

            void invalidateKernelDynamicState() override
            {
                prepared_ = false;
#ifdef HAVE_ROCM
                rocm_handle_.reset();
#endif
#ifdef HAVE_CUDA
                cuda_handle_.reset();
#endif
                scratch_.reset();
                for (auto &in : inputs_)
                    in.lease.reset();
                for (auto &out : outputs_)
                    out.lease.reset();
                prepared_stream_ = nullptr;
                workspace_id_ = 0u;
                peer_push_endpoints_ = 0u;
                peer_push_blocks_ = 0u;
            }

            StageDumpInfo buildDumpInfoImpl() const override
            {
                StageDumpInfo info;
                info.addScalarInt("retained_prefill_sp_hc", 1);
                info.addScalarInt("rank", params_.rank);
                info.addScalarInt("participants", params_.participants);
                info.addScalarInt("write_only", params_.write_only ? 1 : 0);
                return info;
            }

        private:
            struct Port
            {
                TensorBase *tensor = nullptr;
                BufferId id = qwen4exp::QFN_HC_NORMALIZED;
                std::size_t bytes = 0u;
                std::shared_ptr<const CapturedDeviceStorageLease> lease;
            };

            void validateStorage(void *stream) const
            {
                if (!prepared_ || !workspace_ || workspace_->id() != workspace_id_ ||
                    prepared_stream_ != stream || !scratch_)
                {
                    throw std::logic_error("RetainedPrefillSPHC workspace/stream identity changed");
                }
                for (const auto &in : inputs_)
                    TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
                for (const auto &out : outputs_)
                    TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
            }

            RetainedPrefillSPHCParams params_;
            std::vector<Port> inputs_;
            std::vector<Port> outputs_;
            std::vector<TensorBase *> weights_;
            DeviceWorkspaceManager *workspace_ = nullptr;
            std::shared_ptr<const WorkspaceBufferLease> scratch_;
            void *prepared_stream_ = nullptr;
            std::uint64_t workspace_id_ = 0u;
            std::uint64_t peer_push_endpoints_ = 0u;
            std::uint64_t peer_push_blocks_ = 0u;
            bool prepared_ = false;
#ifdef HAVE_ROCM
            sphc_bridge::ROCmHandlePtr rocm_handle_;
#endif
#ifdef HAVE_CUDA
            sphc_bridge::CUDAHandlePtr cuda_handle_;
#endif
        };

        std::optional<int> parseLayerPrefixIndex(const std::string &node_name) noexcept
        {
            if (node_name.rfind("layer", 0u) != 0u)
                return std::nullopt;
            std::size_t pos = 5u;
            if (pos >= node_name.size() || !std::isdigit(static_cast<unsigned char>(node_name[pos])))
                return std::nullopt;
            int value = 0;
            while (pos < node_name.size() && std::isdigit(static_cast<unsigned char>(node_name[pos])))
            {
                value = value * 10 + (node_name[pos] - '0');
                ++pos;
            }
            if (pos >= node_name.size() || node_name[pos] != '_')
                return std::nullopt;
            return value;
        }

        bool isPlainSPHCReplaceableAllreduce(
            const TPAllreduceStage *ar,
            const ILocalTPContext *expected_tp,
            const TensorBase *expected_tensor,
            std::size_t expected_elements) noexcept
        {
            if (!ar || !expected_tp || !expected_tensor)
                return false;
            const auto &p = ar->params();
            if (p.tp_ctx != expected_tp)
                return false;
            if (p.tensor != expected_tensor)
                return false;
            if (!p.sidebands.empty() || !p.sideband_workspace_bindings.empty())
                return false;
            if (p.request_rows.has_value())
                return false;
            if (p.arithmetic_policy != TPAllreduceArithmeticPolicy::NativeCollective)
                return false;
            const std::size_t effective = (p.count > 0u) ? p.count : expected_tensor->numel();
            if (effective != expected_elements)
                return false;
            return true;
        }

        bool resolveAllreduceViaFP16(const TPAllreduceStage &ar, std::size_t rows, std::size_t cols)
        {
            const auto &p = ar.params();
            const std::string requested =
                p.precision.empty() ? debugEnv().allreduce_precision : p.precision;
            return resolvedFP32SumTransportPrecision(
                       true,
                       requested,
                       rows * cols,
                       cols,
                       debugEnv().allreduce_fp16_min_elements) == "fp16";
        }

        bool stageTouchesShardedHCBuffers(const IComputeStage *stage)
        {
            if (!stage)
                return false;
            const auto contract = stage->bufferContract();
            auto isProtected = [](BufferId id) noexcept {
                return id == BufferId::HIDDEN_STATE ||
                       id == qwen4exp::QFN_HC_NORMALIZED ||
                       id == qwen4exp::QFN_HC_READ_LOGITS ||
                       id == qwen4exp::QFN_HC_WRITE_LOGITS;
            };
            for (const auto &b : contract.inputs)
                if (isProtected(b.id))
                    return true;
            for (const auto &b : contract.outputs)
                if (isProtected(b.id))
                    return true;
            for (const auto &b : contract.inouts)
                if (isProtected(b.id))
                    return true;
            return false;
        }
    } // namespace

    bool lowerSequenceParallelPrefillHC(
        ComputeGraph &graph,
        const SequenceParallelPrefillHCConfig &cfg)
    {
        if (!cfg.device.is_gpu() || !cfg.local_tp || cfg.local_tp->degree() < 2 ||
            cfg.participant_index < 0 || cfg.participant_index >= cfg.local_tp->degree() ||
            cfg.bucket_rows < 2 || cfg.batch_size != 1 || cfg.hidden <= 0 || (cfg.hidden % 64) != 0 ||
            !cfg.hidden_state || !cfg.hc_normalized || !cfg.hc_read_logits || !cfg.hc_write_logits)
        {
            return false;
        }

        const Qwen4ExpSequenceParallelHCMode mode = qfnSequenceParallelHCMode();
        if (mode == Qwen4ExpSequenceParallelHCMode::Off)
            return false;

        const bool peer_push_ready = cfg.local_tp->supportsPeerPushRowShardedOnStream();
        if (!peer_push_ready)
            return false;
        PeerPushBinding peer_push_probe{};
        if (!cfg.local_tp->exportPeerPushBinding(cfg.participant_index, peer_push_probe))
            return false;

        const int P = cfg.local_tp->degree();
        const int M = cfg.bucket_rows;
        const int M_local = qwen4ExpSPLocalRowCapacity(M, P);
        const std::size_t uML = static_cast<std::size_t>(M_local);
        const std::size_t uH = static_cast<std::size_t>(cfg.hidden);
        const std::size_t block_offset = uML * 4u * uH * sizeof(float);
        const std::size_t mixed_offset = uML * 5u * uH * sizeof(float);
        const std::size_t required_overlay_bytes = uML * 6u * uH * sizeof(float);
        if (cfg.hc_normalized->size_bytes() < required_overlay_bytes ||
            cfg.hidden_state->size_bytes() < static_cast<std::size_t>(M) * 4u * uH * sizeof(float) ||
            cfg.hc_read_logits->size_bytes() < uML * 4u * uH * sizeof(float) ||
            cfg.hc_write_logits->size_bytes() < uML * 4u * sizeof(float))
        {
            return false;
        }

        // 1. Discover contiguous candidate sites in topological order.
        const auto order = graph.getExecutionOrder();
        const int min_layer = std::max(cfg.first_layer, cfg.ple_layer >= 0 ? cfg.ple_layer : cfg.first_layer);

        struct SiteCandidate
        {
            std::string node_name;
            std::size_t order_idx = 0u;
            int layer = -1;
            IPrefillHCPrefixStage *stage = nullptr;
            std::string upstream_ar_name;
            bool upstream_ar_via_fp16 = false;
            std::string upstream_dense_recv_name;
            PrefillSPHCReplaceableDenseReceiveInfo upstream_dense_recv_info{};
            bool upstream_already_reduced = false;
        };

        auto stageProducesBuffer = [](const IComputeStage *stage, BufferId target_id) noexcept {
            if (!stage)
                return false;
            const auto contract = stage->bufferContract();
            for (const auto &b : contract.outputs)
                if (b.id == target_id)
                    return true;
            for (const auto &b : contract.inouts)
                if (b.id == target_id)
                    return true;
            return false;
        };

        std::vector<SiteCandidate> sites;
        std::unordered_set<std::string> site_names;
        for (std::size_t idx = 0u; idx < order.size(); ++idx)
        {
            const std::string &name = order[idx];
            auto *node = graph.getNode(name);
            if (!node || !node->stage || node->device != cfg.device)
                continue;
            auto *prefix = dynamic_cast<IPrefillHCPrefixStage *>(node->stage.get());
            if (!prefix)
                continue;
            const auto layer_opt = parseLayerPrefixIndex(name);
            if (!layer_opt || *layer_opt < min_layer)
                continue;
            if (!prefix->canSkipHCPrefix())
                continue;
            const auto &desc = prefix->hcPrefixDescriptor();
            if (desc.device != cfg.device || desc.row_capacity != M || desc.hidden != cfg.hidden)
                continue;
            sites.push_back({name, idx, *layer_opt, prefix, {}, false, {}, {}, false});
            site_names.insert(name);
        }

        // Need at least 2 covered sites (so ReduceScatter + SP-HC amortizes across a chain).
        if (sites.size() < 2u)
            return false;

        // First site must start from global HIDDEN_STATE without a fused previous write.
        const auto &first_desc = sites.front().stage->hcPrefixDescriptor();
        if (first_desc.prev_write.has_value() || first_desc.branch_norm.input.tensor != cfg.hidden_state)
            return false;

        // 2. Validate every interior site (k >= 1) has either:
        //    (A) an exact replaceable upstream TPAllreduceStage (fused into PeerPushReduceScatter + SP-HC), or
        //    (B) an already-reduced global [M, H] block producer (e.g. ExpertOverlay ReturnFoldGate /
        //        PeerReceiveCombined), which SP-HC consumes directly via read_global_block_offset.
        const std::size_t expected_ar_elems = static_cast<std::size_t>(M) * uH;
        std::unordered_set<std::string> interior_ar_names;
        bool any_ar_fp32 = false;
        bool all_ar_fp32 = true;
        for (std::size_t k = 1u; k < sites.size(); ++k)
        {
            const auto &desc = sites[k].stage->hcPrefixDescriptor();
            if (!desc.prev_write.has_value())
                return false;
            if (desc.prev_write->residual.tensor != cfg.hidden_state ||
                desc.prev_write->output.tensor != cfg.hidden_state ||
                desc.prev_write->gateLogits.tensor != cfg.hc_write_logits ||
                desc.prev_write->block.byteOffset != 0u)
                return false;

            const auto *node = graph.getNode(sites[k].node_name);
            if (!node)
                return false;
            std::string found_ar;
            bool found_fp16 = false;
            bool found_reduced = false;
            for (const auto &dep : node->dependencies)
            {
                const auto *dep_node = graph.getNode(dep);
                const auto *ar = dep_node ? dynamic_cast<const TPAllreduceStage *>(dep_node->stage.get()) : nullptr;
                if (isPlainSPHCReplaceableAllreduce(ar, cfg.local_tp, desc.prev_write->block.tensor, expected_ar_elems))
                {
                    if (!found_ar.empty())
                        return false;
                    const auto consumers = graph.directConsumersOf(dep);
                    if (consumers.size() != 1u || consumers.front() != sites[k].node_name)
                        return false;
                    found_ar = dep;
                    found_fp16 = resolveAllreduceViaFP16(*ar, static_cast<std::size_t>(M), uH);
                }
            }
            if (found_ar.empty())
            {
                // Case B1: replaceable mapped dense broadcast receiver (ROCm:1..3 NonRootParticipant -> +0 nodes!).
                std::string found_dense_recv;
                PrefillSPHCReplaceableDenseReceiveInfo found_dense_info{};
                for (const auto &dep : node->dependencies)
                {
                    const auto *dep_node = graph.getNode(dep);
                    const auto *dr = dep_node
                        ? dynamic_cast<const IPrefillSPHCReplaceableDenseReceiveStage *>(dep_node->stage.get())
                        : nullptr;
                    if (dr && dep_node->device == cfg.device)
                    {
                        const auto info = dr->sphcDenseReceiveInfo();
                        const auto consumers = graph.directConsumersOf(dep);
                        if (info.combined_output == desc.prev_write->block.tensor &&
                            info.exchange != nullptr &&
                            consumers.size() == 1u && consumers.front() == sites[k].node_name)
                        {
                            found_dense_recv = dep;
                            found_dense_info = info;
                            break;
                        }
                    }
                }
                if (!found_dense_recv.empty())
                {
                    sites[k].upstream_dense_recv_name = found_dense_recv;
                    sites[k].upstream_dense_recv_info = std::move(found_dense_info);
                    interior_ar_names.insert(found_dense_recv);
                }
                else
                {
                    // Case B2: already-reduced global block producer (e.g. RootOwner ReturnFoldGate).
                    for (const auto &dep : node->dependencies)
                    {
                        const auto *dep_node = graph.getNode(dep);
                        if (!dep_node || !dep_node->stage || dep_node->device != cfg.device)
                            continue;
                        if (dynamic_cast<const TPAllreduceStage *>(dep_node->stage.get()) != nullptr)
                            continue;
                        if (stageTouchesShardedHCBuffers(dep_node->stage.get()))
                            continue;
                        if (stageProducesBuffer(dep_node->stage.get(), desc.prev_write->block.buffer))
                        {
                            found_reduced = true;
                            break;
                        }
                    }
                    if (!found_reduced)
                        return false;
                    sites[k].upstream_already_reduced = true;
                }
            }
            else
            {
                sites[k].upstream_ar_name = found_ar;
                sites[k].upstream_ar_via_fp16 = found_fp16;
                interior_ar_names.insert(found_ar);
                if (!found_fp16)
                    any_ar_fp32 = true;
                else
                    all_ar_fp32 = false;
            }
        }

        // 3. Evaluate calibrated crossover policy with actual resolved AllReduce precision.
        const Qwen4ExpSPHCAdmissionInput admission_in{
            .device_type = cfg.device.type,
            .tp_degree = P,
            .bucket_rows = M,
            .batch_size = cfg.batch_size,
            .is_prefill = true,
            .peer_push_ready = peer_push_ready,
            .allreduce_fp32 = all_ar_fp32 && any_ar_fp32,
            .high_bandwidth_p2p = cfg.high_bandwidth_p2p,
            .mode = mode,
        };
        if (!shouldUseQwen4ExpSequenceParallelHC(admission_in))
            return false;

        // 4. Verify complete buffer closure strictly between sp_first and sp_last.
        for (std::size_t idx = sites.front().order_idx + 1u; idx < sites.back().order_idx; ++idx)
        {
            const std::string &name = order[idx];
            if (site_names.count(name) || interior_ar_names.count(name))
                continue;
            const auto *node = graph.getNode(name);
            if (node && stageTouchesShardedHCBuffers(node->stage.get()))
                return false;
        }

        // 5. Discover and validate the exact exit boundary after sp_last.
        enum class ExitKind : std::uint8_t
        {
            None = 0,
            TrimmedTerminalBroadcast,
            FullWriteOnlyAllGather,
            FusedWriteNormAllGather,
        };
        ExitKind exit_kind = ExitKind::None;
        std::string exit_layer_prefix;
        std::string exit_ar_name;
        bool exit_ar_via_fp16 = false;
        bool exit_already_reduced = false;
        std::string exit_write_name;
        std::size_t exit_boundary_order_idx = order.size();

        const int last_layer = sites.back().layer;
        exit_layer_prefix = "layer" + std::to_string(last_layer) + "_";

        // Exit A: --no-mtp trimmed terminal after last layer QSA Pre.
        const std::string trim_write_node = exit_layer_prefix + "hc_attn_write";
        const std::string trim_hidden_commit = exit_layer_prefix + "trim_hidden_commit";
        const std::string trim_attn_stage = exit_layer_prefix + "trim_attn_stage";
        const std::string trim_attn_commit = exit_layer_prefix + "trim_attn_commit";
        const std::string trim_gates_stage = exit_layer_prefix + "trim_gates_stage";
        const std::string trim_gates_commit = exit_layer_prefix + "trim_gates_commit";

        if (sites.back().stage->hcPrefixDescriptor().site_kind == PrefillSPHCSiteKind::QSA &&
            sites.back().stage->hcPrefixDescriptor().injection.has_value() &&
            graph.getNode(trim_write_node) &&
            graph.getNode(trim_hidden_commit) &&
            graph.getNode(trim_attn_stage) &&
            graph.getNode(trim_attn_commit) &&
            graph.getNode(trim_gates_stage) &&
            graph.getNode(trim_gates_commit))
        {
            for (std::size_t idx = sites.back().order_idx + 1u; idx < order.size(); ++idx)
            {
                if (order[idx] == trim_write_node)
                {
                    exit_boundary_order_idx = idx;
                    break;
                }
                const auto *node = graph.getNode(order[idx]);
                if (node && stageTouchesShardedHCBuffers(node->stage.get()))
                    return false;
            }
            if (exit_boundary_order_idx < order.size())
            {
                exit_kind = ExitKind::TrimmedTerminalBroadcast;
            }
        }
        else if (sites.back().stage->hcPrefixDescriptor().site_kind == PrefillSPHCSiteKind::HCFFN &&
                 sites.back().stage->hcPrefixDescriptor().injection.has_value())
        {
            // Exit B: MTP or non-final PP stage: sp_last (FFN) -> AR_exit -> W_exit (ResidualWrite or ResidualWriteBranchRMSNorm).
            const auto last_consumers = graph.directConsumersOf(sites.back().node_name);
            for (const auto &c_name : last_consumers)
            {
                const auto *ar_node = graph.getNode(c_name);
                const auto *ar = ar_node ? dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get()) : nullptr;
                if (!ar || ar->params().tp_ctx != cfg.local_tp ||
                    !ar->params().sidebands.empty() || !ar->params().sideband_workspace_bindings.empty() ||
                    ar->params().request_rows.has_value() ||
                    ar->params().arithmetic_policy != TPAllreduceArithmeticPolicy::NativeCollective)
                    continue;
                const std::size_t eff = (ar->params().count > 0u)
                    ? ar->params().count
                    : (ar->params().tensor ? ar->params().tensor->numel() : 0u);
                if (eff != expected_ar_elems)
                    continue;
                const auto ar_consumers = graph.directConsumersOf(c_name);
                if (ar_consumers.size() != 1u)
                    continue;
                const auto *w_node = graph.getNode(ar_consumers.front());
                const auto *w_stage = w_node ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(w_node->stage.get()) : nullptr;
                if (!w_stage)
                    continue;

                if (const auto *rw = std::get_if<Qwen4ExpPrimitiveStage::ResidualWrite>(&w_stage->getParams().operation))
                {
                    if (rw->residual.tensor == cfg.hidden_state &&
                        rw->output.tensor == cfg.hidden_state &&
                        rw->block.tensor == ar->params().tensor &&
                        rw->gateLogits.tensor == cfg.hc_write_logits &&
                        rw->residual.byteOffset == 0u && rw->output.byteOffset == 0u &&
                        rw->block.byteOffset == 0u && rw->gateLogits.byteOffset == 0u)
                    {
                        exit_kind = ExitKind::FullWriteOnlyAllGather;
                        exit_ar_name = c_name;
                        exit_ar_via_fp16 = resolveAllreduceViaFP16(*ar, static_cast<std::size_t>(M), uH);
                        exit_write_name = ar_consumers.front();
                        break;
                    }
                }
                else if (const auto *rwn = std::get_if<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm>(&w_stage->getParams().operation))
                {
                    if (!rwn->write_projection.has_value() &&
                        rwn->residual.tensor == cfg.hidden_state &&
                        rwn->output.tensor == cfg.hidden_state &&
                        rwn->block.tensor == ar->params().tensor &&
                        rwn->gateLogits.tensor == cfg.hc_write_logits &&
                        rwn->residual.byteOffset == 0u && rwn->output.byteOffset == 0u &&
                        rwn->block.byteOffset == 0u && rwn->gateLogits.byteOffset == 0u)
                    {
                        exit_kind = ExitKind::FusedWriteNormAllGather;
                        exit_ar_name = c_name;
                        exit_ar_via_fp16 = resolveAllreduceViaFP16(*ar, static_cast<std::size_t>(M), uH);
                        exit_write_name = ar_consumers.front();
                        break;
                    }
                }
            }
            if (exit_kind == ExitKind::None)
            {
                // Exit B2 (ExpertOverlay): already-reduced FFN output feeding ResidualWrite or ResidualWriteBranchRMSNorm.
                for (std::size_t idx = sites.back().order_idx + 1u; idx < order.size(); ++idx)
                {
                    const auto *w_node = graph.getNode(order[idx]);
                    const auto *w_stage = w_node ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(w_node->stage.get()) : nullptr;
                    if (!w_stage || w_node->device != cfg.device)
                        continue;
                    if (const auto *rw = std::get_if<Qwen4ExpPrimitiveStage::ResidualWrite>(&w_stage->getParams().operation))
                    {
                        if (rw->residual.tensor == cfg.hidden_state &&
                            rw->output.tensor == cfg.hidden_state &&
                            rw->gateLogits.tensor == cfg.hc_write_logits &&
                            rw->residual.byteOffset == 0u && rw->output.byteOffset == 0u &&
                            rw->block.byteOffset == 0u && rw->gateLogits.byteOffset == 0u)
                        {
                            exit_kind = ExitKind::FullWriteOnlyAllGather;
                            exit_already_reduced = true;
                            exit_write_name = order[idx];
                            break;
                        }
                    }
                    else if (const auto *rwn = std::get_if<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm>(&w_stage->getParams().operation))
                    {
                        if (!rwn->write_projection.has_value() &&
                            rwn->residual.tensor == cfg.hidden_state &&
                            rwn->output.tensor == cfg.hidden_state &&
                            rwn->gateLogits.tensor == cfg.hc_write_logits &&
                            rwn->residual.byteOffset == 0u && rwn->output.byteOffset == 0u &&
                            rwn->block.byteOffset == 0u && rwn->gateLogits.byteOffset == 0u)
                        {
                            exit_kind = ExitKind::FusedWriteNormAllGather;
                            exit_already_reduced = true;
                            exit_write_name = order[idx];
                            break;
                        }
                    }
                }
            }
            if (exit_kind != ExitKind::None)
            {
                for (std::size_t idx = sites.back().order_idx + 1u; idx < order.size(); ++idx)
                {
                    if (order[idx] == exit_write_name)
                    {
                        exit_boundary_order_idx = idx;
                        break;
                    }
                    if (!exit_ar_name.empty() && order[idx] == exit_ar_name)
                        continue;
                    const auto *node = graph.getNode(order[idx]);
                    if (node && stageTouchesShardedHCBuffers(node->stage.get()))
                        return false;
                }
                if (exit_boundary_order_idx >= order.size())
                    return false;
            }
        }

        if (exit_kind == ExitKind::None)
            return false;

        // =====================================================================
        // All structural, precision, and closure invariants proved!
        // Now rewrite [sp_first .. exit] into fused persistent PeerPush+SP-HC
        // megakernels (0 net added interior nodes; <= 316 nodes on 48L QFN!).
        // =====================================================================

        auto addMissingDep = [&](const std::string &dst, const std::string &dep, GraphDependencyKind kind) {
            if (dep == dst)
                return;
            const auto *dst_node = graph.getNode(dst);
            if (!dst_node)
                return;
            if (std::find(dst_node->dependencies.begin(), dst_node->dependencies.end(), dep) ==
                dst_node->dependencies.end())
            {
                graph.addTypedDependency(dst, dep, kind);
            }
        };

        // 6. Rewrite every covered site k in [0 .. sites.size() - 1].
        std::string prev_fused_node_name;
        for (std::size_t k = 0u; k < sites.size(); ++k)
        {
            const auto &site = sites[k];
            const PrefillHCPrefixDescriptor desc = site.stage->hcPrefixDescriptor();
            const bool is_first = (k == 0u);

            const bool is_dense_recv = !site.upstream_dense_recv_name.empty();
            RetainedPrefillSPHCParams sp_p{};
            sp_p.device = cfg.device;
            sp_p.stage_name = is_dense_recv
                ? (site.upstream_dense_recv_name + "_sp_hc")
                : ((is_first || site.upstream_already_reduced)
                       ? (site.node_name + "_sp_hc")
                       : (site.upstream_ar_name + "_sp_hc"));
            sp_p.row_capacity = M;
            sp_p.local_row_capacity = M_local;
            sp_p.rank = cfg.participant_index;
            sp_p.participants = P;
            sp_p.hidden = cfg.hidden;
            sp_p.low_rank = desc.low_rank;
            sp_p.hc_eps = desc.hc_eps;
            sp_p.site_kind = desc.site_kind;
            sp_p.write_only = false;
            sp_p.read_global_trunk_offset = is_first;
            sp_p.read_global_block_offset = (!is_first && site.upstream_already_reduced);
            sp_p.has_previous_write = !is_first;
            sp_p.iq4nl_hc_fast = desc.iq4nl_hc_fast;
            sp_p.reserve_coresidency = cfg.reserve_coresidency;
            sp_p.live_rows_device = cfg.live_rows_device;
            sp_p.hc_rows = desc.hc_rows;
            sp_p.local_tp = cfg.local_tp;

            sp_p.prev_write_residual = is_first ? cfg.hidden_state : cfg.hc_normalized;
            sp_p.prev_write_residual_id = is_first ? BufferId::HIDDEN_STATE : qwen4exp::QFN_HC_NORMALIZED;
            if (!is_first)
            {
                if (is_dense_recv)
                {
                    sp_p.peer_rs_input = nullptr;
                    sp_p.dense_pub_exchange = site.upstream_dense_recv_info.exchange;
                    sp_p.dense_pub_fp16 = site.upstream_dense_recv_info.dense_pub_fp16;
                    sp_p.prev_write_block = cfg.hc_normalized;
                    sp_p.prev_write_block_id = qwen4exp::QFN_HC_NORMALIZED;
                    sp_p.prev_write_block_byte_offset = block_offset;
                }
                else if (site.upstream_already_reduced)
                {
                    sp_p.peer_rs_input = nullptr;
                    sp_p.prev_write_block = desc.prev_write->block.tensor;
                    sp_p.prev_write_block_id = desc.prev_write->block.buffer;
                    sp_p.prev_write_block_byte_offset = 0u;
                }
                else
                {
                    const auto *ar_node = graph.getNode(site.upstream_ar_name);
                    const auto *old_ar = dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get());
                    sp_p.peer_rs_input = old_ar->params().tensor;
                    sp_p.peer_rs_input_id = old_ar->params().tensor_buffer_id.value_or(desc.prev_write->block.buffer);
                    sp_p.peer_rs_via_fp16 = site.upstream_ar_via_fp16;

                    sp_p.prev_write_block = cfg.hc_normalized;
                    sp_p.prev_write_block_id = qwen4exp::QFN_HC_NORMALIZED;
                    sp_p.prev_write_block_byte_offset = block_offset;
                }
                sp_p.prev_write_gates = cfg.hc_write_logits;
                sp_p.prev_write_gates_id = qwen4exp::QFN_HC_WRITE_LOGITS;
            }
            sp_p.trunk_out = cfg.hc_normalized;
            sp_p.trunk_out_id = qwen4exp::QFN_HC_NORMALIZED;
            sp_p.local_mixed_out = cfg.hc_normalized;
            sp_p.local_mixed_out_id = qwen4exp::QFN_HC_NORMALIZED;
            sp_p.local_mixed_out_byte_offset = mixed_offset;
            sp_p.peer_ag_output = desc.read.output.tensor;
            sp_p.peer_ag_output_id = desc.read.output.buffer;
            sp_p.peer_ag_columns = uH;

            sp_p.hc_normalized_scratch = cfg.hc_read_logits;
            sp_p.hc_normalized_scratch_id = qwen4exp::QFN_HC_READ_LOGITS;
            sp_p.hc_read_logits_scratch = cfg.hidden_state;
            sp_p.hc_read_logits_scratch_id = BufferId::HIDDEN_STATE;
            sp_p.hc_raw_down_scratch = dynamic_cast<TensorBase *>(desc.hc_down.C);
            sp_p.hc_raw_down_scratch_id = desc.hc_down.c_buffer_id;
            sp_p.hc_activated_down_scratch = desc.hc_activation
                ? desc.hc_activation->output.tensor
                : (desc.hc_up.hc_residual_down
                       ? desc.hc_up.hc_residual_down->activated
                       : sp_p.hc_raw_down_scratch);
            sp_p.hc_activated_down_scratch_id = desc.hc_activation
                ? std::optional<BufferId>{desc.hc_activation->output.buffer}
                : (desc.hc_up.hc_residual_down
                       ? std::optional<BufferId>{desc.hc_up.hc_residual_down->buffer}
                       : desc.hc_down.c_buffer_id);
            if (desc.injection)
            {
                sp_p.injection = desc.injection;
                sp_p.hc_injection_out = cfg.hc_write_logits;
                sp_p.hc_injection_out_id = qwen4exp::QFN_HC_WRITE_LOGITS;
            }
            sp_p.norm_gain = desc.branch_norm.gain.tensor;
            sp_p.hc_down = desc.hc_down;
            sp_p.hc_up = desc.hc_up;

            // Capture original dependencies of site node BEFORE rewriting.
            auto *site_node = graph.getNode(site.node_name);
            const auto orig_deps = site_node->dependencies;
            auto orig_kinds = site_node->dependency_kinds;
            if (orig_kinds.size() < orig_deps.size())
                orig_kinds.resize(orig_deps.size(), GraphDependencyKind::DataFlow);

            std::string fused_node_name;
            if (is_first || site.upstream_already_reduced)
            {
                // Entry site or already-reduced upstream block: insert 1 fused SPHC + AllGather node before site.
                fused_node_name = site.node_name + "_sp_hc";
                graph.addNode(fused_node_name, std::make_unique<RetainedPrefillSPHCStage>(std::move(sp_p)), cfg.device);
                for (std::size_t d = 0u; d < orig_deps.size(); ++d)
                    addMissingDep(fused_node_name, orig_deps[d], orig_kinds[d]);
                if (!is_first && !prev_fused_node_name.empty())
                    addMissingDep(fused_node_name, prev_fused_node_name, GraphDependencyKind::DataFlow);
            }
            else
            {
                // Interior site: replace upstream AR or PeerReceiveCombined IN PLACE with 1 fused Phase0 + SPHC + AG node (+0 nodes!).
                fused_node_name = is_dense_recv ? site.upstream_dense_recv_name : site.upstream_ar_name;
                graph.replaceNodeStage(
                    fused_node_name,
                    std::make_unique<RetainedPrefillSPHCStage>(std::move(sp_p)));
                for (std::size_t d = 0u; d < orig_deps.size(); ++d)
                {
                    if (orig_deps[d] != fused_node_name)
                        addMissingDep(fused_node_name, orig_deps[d], orig_kinds[d]);
                }
                if (is_dense_recv && !prev_fused_node_name.empty())
                    addMissingDep(fused_node_name, prev_fused_node_name, GraphDependencyKind::DataFlow);
            }
            prev_fused_node_name = fused_node_name;

            // Detach HC prefix from the downstream prefill megakernel and wire fused_node_name -> site.
            site.stage->enableSkipHCPrefix();
            site_node = graph.getNode(site.node_name);
            site_node->dependencies.clear();
            site_node->dependency_kinds.clear();
            graph.addTypedDependency(site.node_name, fused_node_name, GraphDependencyKind::DataFlow);
        }

        // 7. Rewrite the exit boundary cleanly.
        if (exit_kind == ExitKind::TrimmedTerminalBroadcast)
        {
            PeerPushBroadcastLastRowFP32Stage::Params bc_p{};
            bc_p.device_id = cfg.device;
            bc_p.mpi_ctx = cfg.mpi_ctx;
            bc_p.tp_ctx = cfg.local_tp;
            bc_p.participant_device_index = cfg.participant_index;
            bc_p.trunk_shard = cfg.hc_normalized;
            bc_p.trunk_shard_buffer_id = qwen4exp::QFN_HC_NORMALIZED;
            bc_p.trunk_row0 = cfg.hidden_state;
            bc_p.trunk_row0_buffer_id = BufferId::HIDDEN_STATE;
            bc_p.trunk_cols = 4u * uH;
            bc_p.gates_shard = cfg.hc_write_logits;
            bc_p.gates_shard_buffer_id = qwen4exp::QFN_HC_WRITE_LOGITS;
            bc_p.gates_row0 = cfg.hc_write_logits;
            bc_p.gates_row0_buffer_id = qwen4exp::QFN_HC_WRITE_LOGITS;
            bc_p.gate_cols = 4u;
            bc_p.rows = static_cast<std::size_t>(M);
            bc_p.live_rows_device = cfg.live_rows_device;
            bc_p.stage_name = trim_write_node + "_sp_bcast_last";

            graph.replaceNodeStage(
                trim_write_node,
                std::make_unique<PeerPushBroadcastLastRowFP32Stage>(std::move(bc_p)));
            graph.removeNodeAndBypass(trim_hidden_commit);
            graph.removeNodeAndBypass(trim_gates_stage);
            graph.removeNodeAndBypass(trim_gates_commit);
        }
        else if (exit_kind == ExitKind::FullWriteOnlyAllGather ||
                 exit_kind == ExitKind::FusedWriteNormAllGather)
        {
            const auto *w_node = graph.getNode(exit_write_name);
            const auto *w_stage = dynamic_cast<const Qwen4ExpPrimitiveStage *>(w_node->stage.get());
            const auto saved_rows = w_stage->getParams().rows;
            const auto &block_binding =
                (exit_kind == ExitKind::FullWriteOnlyAllGather)
                    ? std::get<Qwen4ExpPrimitiveStage::ResidualWrite>(w_stage->getParams().operation).block
                    : std::get<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm>(w_stage->getParams().operation).block;
            const BufferId block_buf_id = block_binding.buffer;

            const auto w_orig_deps = w_node->dependencies;
            auto w_orig_kinds = w_node->dependency_kinds;
            if (w_orig_kinds.size() < w_orig_deps.size())
                w_orig_kinds.resize(w_orig_deps.size(), GraphDependencyKind::DataFlow);

            RetainedPrefillSPHCParams exit_p{};
            exit_p.device = cfg.device;
            exit_p.stage_name = exit_already_reduced
                ? (exit_write_name + "_sp_write_ag")
                : (exit_ar_name + "_sp_write_ag");
            exit_p.row_capacity = M;
            exit_p.local_row_capacity = M_local;
            exit_p.rank = cfg.participant_index;
            exit_p.participants = P;
            exit_p.hidden = cfg.hidden;
            exit_p.low_rank = 32;
            exit_p.write_only = true;
            exit_p.read_global_trunk_offset = false;
            exit_p.read_global_block_offset = exit_already_reduced;
            exit_p.has_previous_write = true;
            exit_p.reserve_coresidency = cfg.reserve_coresidency;
            exit_p.live_rows_device = cfg.live_rows_device;
            exit_p.hc_rows = saved_rows;
            exit_p.local_tp = cfg.local_tp;
            if (exit_already_reduced)
            {
                exit_p.peer_rs_input = nullptr;
                exit_p.prev_write_block = block_binding.tensor;
                exit_p.prev_write_block_id = block_buf_id;
                exit_p.prev_write_block_byte_offset = 0u;
            }
            else
            {
                const auto *ar_node = graph.getNode(exit_ar_name);
                const auto *old_ar = dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get());
                exit_p.peer_rs_input = old_ar->params().tensor;
                exit_p.peer_rs_input_id = old_ar->params().tensor_buffer_id.value_or(block_buf_id);
                exit_p.peer_rs_via_fp16 = exit_ar_via_fp16;
                exit_p.prev_write_block = cfg.hc_normalized;
                exit_p.prev_write_block_id = qwen4exp::QFN_HC_NORMALIZED;
                exit_p.prev_write_block_byte_offset = block_offset;
            }
            exit_p.prev_write_residual = cfg.hc_normalized;
            exit_p.prev_write_residual_id = qwen4exp::QFN_HC_NORMALIZED;
            exit_p.prev_write_gates = cfg.hc_write_logits;
            exit_p.prev_write_gates_id = qwen4exp::QFN_HC_WRITE_LOGITS;
            exit_p.trunk_out = cfg.hc_normalized;
            exit_p.trunk_out_id = qwen4exp::QFN_HC_NORMALIZED;
            exit_p.peer_ag_output = cfg.hidden_state;
            exit_p.peer_ag_output_id = BufferId::HIDDEN_STATE;
            exit_p.peer_ag_columns = 4u * uH;

            std::string exit_fused_name;
            if (exit_already_reduced)
            {
                if (exit_kind == ExitKind::FullWriteOnlyAllGather)
                {
                    exit_fused_name = exit_write_name;
                    graph.replaceNodeStage(
                        exit_write_name,
                        std::make_unique<RetainedPrefillSPHCStage>(std::move(exit_p)));
                    if (!prev_fused_node_name.empty())
                        addMissingDep(exit_write_name, prev_fused_node_name, GraphDependencyKind::DataFlow);
                }
                else
                {
                    exit_fused_name = exit_write_name + "_sp_write_ag";
                    graph.addNode(
                        exit_fused_name,
                        std::make_unique<RetainedPrefillSPHCStage>(std::move(exit_p)),
                        cfg.device);
                    for (std::size_t d = 0u; d < w_orig_deps.size(); ++d)
                        addMissingDep(exit_fused_name, w_orig_deps[d], w_orig_kinds[d]);
                    if (!prev_fused_node_name.empty())
                        addMissingDep(exit_fused_name, prev_fused_node_name, GraphDependencyKind::DataFlow);
                }
            }
            else
            {
                exit_fused_name = exit_ar_name;
                graph.replaceNodeStage(
                    exit_ar_name,
                    std::make_unique<RetainedPrefillSPHCStage>(std::move(exit_p)));
                for (std::size_t d = 0u; d < w_orig_deps.size(); ++d)
                {
                    if (w_orig_deps[d] != exit_ar_name)
                        addMissingDep(exit_ar_name, w_orig_deps[d], w_orig_kinds[d]);
                }
            }

            if (exit_kind == ExitKind::FullWriteOnlyAllGather && !exit_already_reduced)
            {
                const bool was_terminal = (graph.terminalNode() == exit_write_name);
                auto *mut_w_node = graph.getNode(exit_write_name);
                mut_w_node->dependencies.clear();
                mut_w_node->dependency_kinds.clear();
                graph.addTypedDependency(exit_write_name, exit_fused_name, GraphDependencyKind::DataFlow);
                graph.removeNodeAndBypass(exit_write_name);
                if (was_terminal)
                    graph.setTerminalNode(exit_fused_name);
            }
            else if (exit_kind == ExitKind::FusedWriteNormAllGather)
            {
                // FusedWriteNormAllGather: fused (RS+)WriteOnly+TrunkAG at exit_fused_name -> plain BranchRMSNorm at exit_write_name.
                const auto rwn = std::get<Qwen4ExpPrimitiveStage::ResidualWriteBranchRMSNorm>(
                    w_stage->getParams().operation);
                Qwen4ExpPrimitiveStage::BranchRMSNorm norm_op{
                    rwn.hidden,
                    rwn.epsilon,
                    rwn.output,
                    rwn.gain,
                    rwn.normalized,
                    Qwen4ExpPrimitiveStage::DiagnosticInputPublication::None,
                    Qwen4ExpPrimitiveStage::BranchNormInputRole::Ordinary,
                    rwn.single_q8,
                };
                graph.replaceNodeStage(
                    exit_write_name,
                    std::make_unique<Qwen4ExpPrimitiveStage>(Qwen4ExpPrimitiveStage::Params{
                        .device_id = cfg.device,
                        .mpi_ctx = cfg.mpi_ctx,
                        .rows = saved_rows,
                        .operation = std::move(norm_op)}));
                auto *mut_w_node = graph.getNode(exit_write_name);
                mut_w_node->dependencies.clear();
                mut_w_node->dependency_kinds.clear();
                graph.addTypedDependency(exit_write_name, exit_fused_name, GraphDependencyKind::DataFlow);
            }
        }

        graph.validateDeclarativeInvariants();
        LOG_INFO("[Qwen4Exp SP-HC] Lowered " << sites.size() << " prefill HC sites on "
                                             << cfg.device.toString() << " (P=" << P << ", M=" << M
                                             << ", M_local=" << M_local << ", exit=" << static_cast<int>(exit_kind) << ")");
        PerfStatsCollector::addCounter(
            "qfn_sp_hc",
            "graphs_lowered",
            1.0,
            "setup",
            cfg.device.toString(),
            {{"sites", std::to_string(sites.size())},
             {"degree", std::to_string(P)},
             {"bucket_rows", std::to_string(M)}});
        return true;
    }
} // namespace llaminar2
