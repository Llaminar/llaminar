/**
 * @file ShortConv1dStage.cpp
 * @brief Implementation of causal depthwise conv1d + SiLU for GDN layers
 *
 * Delegates to ITensorShortConvolution kernel for the actual computation.
 * Stage handles tensor extraction, null checks, and buffer contract management.
 *
 * GPU path: The executor and TransferEngine prepare arena bindings on the
 * stage's explicit stream; this stage consumes device pointers only. No
 * H2D/D2H copies occur in the hot path.
 *
 * CPU path: Uses data() / mutable_data() host pointers.
 */

#include "ShortConv1dStage.h"
#include "kernels/common/HostRequestRows.h"
#include "kernels/common/SeatStateScope.h"
#ifdef HAVE_ROCM
#include "kernels/rocm/gdn/ROCmShortConvolution.h"
#endif
#include "kernels/common/CPURequestStateBankView.h"
#include "GDNSpeculativeWorkspaceContract.h"
#include "../../../execution/local_execution/device/DeviceWorkspaceManager.h"
#include "../../../execution/local_execution/device/WorkspaceDescriptor.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../tensors/Tensors.h"
#include "../../../tensors/TensorKernels.h"
#include "../../../utils/DebugEnv.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace llaminar2
{

    void ShortConv1dStage::updateDynamicParams(int pos_offset, int seq_len)
    {
        (void)pos_offset;
        if(std::holds_alternative<GDNPreparedQKBinding>(params_.qk_contract)&&seq_len!=1)
            throw std::invalid_argument("Scalar prepared GDN convolution cannot change captured row geometry");

        /*
         * ForwardInput::seq_len is the width of one request.  The short-conv
         * backend consumes a flattened [request, row] tensor, so preserve the
         * per-request width separately and reconstruct the total row count.
         * request_count is fixed by graph construction and is always positive
         * for a valid stage.
         */
        if (params_.requests_without_stride)
        {
            params_.seq_len = std::max(0, seq_len); // All rows. The kernel compares them with the rows of the requests.
            return;
        }
        params_.request_seq_len = seq_len;
        if (seq_len <= 0 ||
            params_.request_count <= 0 ||
            seq_len > std::numeric_limits<int>::max() / params_.request_count)
        {
            /*
             * `updateDynamicParams()` cannot return an error.  Publish an
             * unmistakably invalid total so execute() rejects the stage rather
             * than wrapping a positive request matrix into unrelated storage.
             */
            LOG_ERROR("[ShortConv1dStage] Invalid request-batched dynamic geometry: "
                      << "request_count=" << params_.request_count
                      << " request_seq_len=" << seq_len);
            params_.seq_len = 0;
            return;
        }
        params_.seq_len = params_.request_count * seq_len;
    }
    namespace
    {
        std::atomic<uint32_t> g_shortconv_workspace_slice_counter{0};
    }

    ShortConv1dStage::ShortConv1dStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          workspace_slice_id_(g_shortconv_workspace_slice_counter.fetch_add(1, std::memory_order_relaxed))
    {
        if(const auto *p=std::get_if<GDNPreparedQKBinding>(&params_.qk_contract))
        {
            const auto layout=p->layout();
            const auto *bank=dynamic_cast<const TensorBase*>(p->storage);
            if(!device().is_rocm()||!params_.kernel||params_.seq_len!=1||params_.request_count!=1||
                (params_.request_seq_len!=0&&params_.request_seq_len!=1)||
                params_.kernel_size!=4||!bank||bank->native_type()!=TensorType::FP32||bank->size_bytes()<layout.bytes||bank->home_device()!=device()||
                std::size_t(params_.channels)!=layout.elements+std::size_t(p->value_heads)*p->value_width)
                throw std::invalid_argument("Scalar prepared GDN convolution has an incomplete producer binding");
        }
    }

    WorkspaceRequirements ShortConv1dStage::getWorkspaceRequirements(int m, int n, int k) const
    {
        (void)n;
        (void)k;

        WorkspaceRequirements reqs;
        if (params_.channels <= 0)
            return reqs;

        /*
         * Workspace planners pass `m` in rows per request, while this stage's
         * tensors are flattened across requests. `params_.seq_len` already
         * carries that flattened graph shape, so it is the minimum safe row
         * capacity even when a dynamic planner supplies a smaller per-request
         * value.
         */
        const int max_seq_len = std::max(
            1,
            std::max(params_.seq_len, m > 0 ? m : 0));
        const int speculative_slot_rows = requestedSpeculativeStateSlotRows();
        if (speculative_slot_rows > 0 && params_.kernel_size > 1)
        {
            const int rows = std::min(speculative_slot_rows, max_seq_len);
            const auto footprint =
                gdn_workspace::shortConvStateFootprint(
                    rows,
                    std::max(1, params_.request_count),
                    params_.channels,
                    params_.kernel_size);
            reqs.buffers.push_back({speculativeStateSlotsBufferName(),
                                    footprint.slot_bytes,
                                    256,
                                    true,
                                    WorkspaceExecutionRegime::Any,
                                    params_.device_id.is_cpu()
                                        ? WorkspaceContentLifetime::SerialGraphFamily
                                        : WorkspaceContentLifetime::ParticipantExecution});
            if (params_.device_id.is_gpu())
            {
                reqs.buffers.push_back({speculativeStateWorkBufferName(),
                                        footprint.work_bytes,
                                        256,
                                        true});
            }
        }

        if (!params_.device_id.is_gpu())
            return reqs;

        if (params_.input == params_.output)
        {
            const size_t bytes = static_cast<size_t>(max_seq_len) *
                                 static_cast<size_t>(params_.channels) * sizeof(float);
            reqs.buffers.push_back({inplacePrefillScratchBufferName(), bytes, 256, true});
        }
        return reqs;
    }

    void ShortConv1dStage::bindWorkspace(DeviceWorkspaceManager *workspace)
    {
        bound_workspace_ = workspace;
        bindKernelWorkspace();
    }

    void ShortConv1dStage::unbindWorkspace()
    {
        bound_workspace_ = nullptr;
        bindKernelWorkspace();
    }

    void ShortConv1dStage::bindKernelWorkspace()
    {
        if (!params_.kernel)
            return;

        float *scratch = nullptr;
        int scratch_floats = 0;
        const std::string scratch_name = inplacePrefillScratchBufferName();
        if (bound_workspace_ && bound_workspace_->hasBuffer(scratch_name))
        {
            scratch = static_cast<float *>(bound_workspace_->getBuffer(scratch_name));
            const size_t available_floats =
                bound_workspace_->getBufferSize(scratch_name) / sizeof(float);
            scratch_floats = static_cast<int>(std::min<size_t>(
                available_floats,
                static_cast<size_t>(std::numeric_limits<int>::max())));
        }

        params_.kernel->bindScratchWorkspace(scratch, scratch_floats);

        const int capture_state_size = params_.channels * std::max(0, params_.kernel_size - 1);
        verifier_capture_state_size_bound_ = capture_state_size;

        const int speculative_slot_rows = requestedSpeculativeStateSlotRows();
        if (speculative_slot_rows <= 0)
        {
            // GDN kernels are owned by the hybrid KV cache and reused across
            // verifier and normal decode graphs. A normal decode graph must
            // actively clear verifier workspaces that may have been bound by a
            // previous all-position verifier graph; otherwise the shared
            // kernel keeps running against speculative state scratch and stops
            // publishing real recurrent state.
            clearKernelVerifierStateWorkspace();
            return;
        }

        verifier_capture_workspace_bound_ = false;
        speculative_state_work_bound_ = false;
        verifier_capture_rows_bound_ = 0;

        float *capture = nullptr;
        int capture_rows = 0;
        if (bound_workspace_ && bound_workspace_->hasBuffer(speculativeStateSlotsBufferName()))
        {
            const std::string capture_name = speculativeStateSlotsBufferName();
            capture = static_cast<float *>(bound_workspace_->getBuffer(capture_name));
            const size_t available_floats =
                bound_workspace_->getBufferSize(capture_name) / sizeof(float);
            if (capture_state_size > 0)
            {
                capture_rows = static_cast<int>(std::min<size_t>(
                    static_cast<size_t>(speculative_slot_rows),
                    available_floats / static_cast<size_t>(capture_state_size)));
            }
        }
        verifier_capture_workspace_bound_ =
            capture != nullptr && capture_rows > 0 && capture_state_size > 0;
        verifier_capture_rows_bound_ = capture_rows;
        params_.kernel->bindVerifierStateCaptureWorkspace(
            capture,
            capture_rows,
            capture_state_size);

        float *speculative_work = nullptr;
        int speculative_work_size = capture_state_size;
        if (bound_workspace_ && bound_workspace_->hasBuffer(speculativeStateWorkBufferName()))
        {
            const std::string work_name = speculativeStateWorkBufferName();
            const size_t available_floats =
                bound_workspace_->getBufferSize(work_name) / sizeof(float);
            const int required_work_slots =
                std::max(1, params_.request_count > 1 ? params_.request_count : 1);
            const size_t required_floats =
                static_cast<size_t>(required_work_slots) *
                static_cast<size_t>(std::max(0, capture_state_size));
            if (available_floats >= required_floats)
            {
                speculative_work = static_cast<float *>(bound_workspace_->getBuffer(work_name));
                speculative_work_size = static_cast<int>(std::min<size_t>(
                    available_floats,
                    static_cast<size_t>(std::numeric_limits<int>::max())));
            }
        }
        speculative_state_work_bound_ =
            speculative_work != nullptr || !params_.device_id.is_gpu();
        params_.kernel->bindSpeculativeStateWorkspace(
            speculative_work,
            speculative_work_size);
    }

    void ShortConv1dStage::clearKernelVerifierStateWorkspace()
    {
        verifier_capture_workspace_bound_ = false;
        speculative_state_work_bound_ = false;
        verifier_capture_rows_bound_ = 0;
        verifier_capture_state_size_bound_ =
            params_.channels * std::max(0, params_.kernel_size - 1);

        if (!params_.kernel)
            return;

        params_.kernel->bindVerifierStateCaptureWorkspace(
            nullptr,
            0,
            verifier_capture_state_size_bound_);
        params_.kernel->bindSpeculativeStateWorkspace(
            nullptr,
            verifier_capture_state_size_bound_);
    }

    int ShortConv1dStage::effectivePrefillSeqLen() const
    {
        if (params_.seq_len <= 0)
            return 0;
        if (!prefill_replay_params_set_ || prefill_effective_seq_len_ <= 0)
            return params_.seq_len;
        return std::clamp(prefill_effective_seq_len_, 1, params_.seq_len);
    }

    bool ShortConv1dStage::shouldUseScalarRealLengthContract() const
    {
        /*
         * A one-request graph bucket owns the ordinary scalar live state.  Its
         * device length is dynamic, but that does not make it a request-batched
         * transaction.  Keep it on forwardWithEffectiveSeqLen(), which commits
         * directly into the primary device state consumed by subsequent
         * decode.  The packed request-state bank belongs exclusively to true
         * multi-request execution.
         */
        return params_.seq_len > 1 && params_.request_count == 1 &&
               params_.request_seq_len == params_.seq_len &&
               params_.request_seq_lens_device != nullptr &&
               params_.kernel &&
               params_.kernel->supportsPaddedPrefillRealLength();
    }

    std::string ShortConv1dStage::workspaceStableId() const
    {
        const std::string role_prefix =
            params_.workspace_namespace.empty()
                ? std::string{}
                : params_.workspace_namespace + "_";
        if (params_.layer_idx >= 0)
        {
            const std::string layer_id = "layer" + std::to_string(params_.layer_idx);
            /*
             * Main GDN graphs historically name their buffers by layer only
             * (`..._layer0`).  Role namespaces are for sidecar/verifier graph
             * variants such as `MTP0_layer0`; when the namespace is already
             * the same layer identity, keep the stable main-graph name.
             */
            if (params_.workspace_namespace == layer_id)
                return layer_id;
            return role_prefix + layer_id;
        }
        return role_prefix + "slice" + std::to_string(workspace_slice_id_);
    }

    std::string ShortConv1dStage::inplacePrefillScratchBufferName() const
    {
        /*
         * Layers within one graph role are serialized and can reuse this large
         * in-place-preservation buffer. Independently replayable graph roles
         * need separate keys so one role cannot overwrite another role's
         * source rows while a long convolution is still consuming them.
         */
        if (params_.workspace_namespace.empty())
            return WS_INPLACE_PREFILL_SCRATCH;
        return std::string(WS_INPLACE_PREFILL_SCRATCH) + "_" +
               params_.workspace_namespace;
    }

    std::string ShortConv1dStage::speculativeStateSlotsBufferName() const
    {
        return std::string(WS_SPECULATIVE_STATE_SLOTS) + "_" + workspaceStableId();
    }

    std::string ShortConv1dStage::speculativeStateWorkBufferName() const
    {
        /*
         * Speculative work is transient scratch for one short-convolution stage.
         * Layers in a transformer graph are dependency-serialized, so one work
         * bank per graph role is sufficient. Persistent speculative state slots
         * remain layer-qualified because accepted-state publication consumes
         * every layer after verifier execution.
         */
        if (params_.workspace_namespace.empty())
            return WS_SPECULATIVE_STATE_WORK;
        return std::string(WS_SPECULATIVE_STATE_WORK) + "_" +
               params_.workspace_namespace;
    }

    int ShortConv1dStage::requestedSpeculativeStateSlotRows() const
    {
        return std::max(
            params_.speculative_state_slot_rows,
            params_.verifier_state_capture_rows);
    }

    void ShortConv1dStage::updatePrefillReplayParams(const PrefillReplayParams &replay)
    {
        prefill_replay_params_set_ = true;
        prefill_bucket_seq_len_ = replay.bucket_seq_len > 0 ? replay.bucket_seq_len : params_.seq_len;
        const int real_seq_len = replay.real_seq_len > 0 ? replay.real_seq_len : params_.seq_len;
        prefill_effective_seq_len_ = std::clamp(real_seq_len, 1, std::max(1, params_.seq_len));
    }

    bool ShortConv1dStage::supportsPaddedPrefillRealLengthContract() const
    {
        if (params_.device_id.is_gpu())
        {
            if (!params_.kernel || !params_.request_seq_lens_device)
                return false;
            if (params_.request_count <= 1)
                return params_.kernel->supportsPaddedPrefillRealLength();

            const int state_size =
                params_.channels * std::max(0, params_.kernel_size - 1);
            return params_.kernel->supportsRequestLiveStateBank(
                params_.request_count,
                state_size);
        }
        return params_.kernel && params_.kernel->supportsPaddedPrefillRealLength();
    }

    bool ShortConv1dStage::hasVerifierStateCapture() const
    {
        return params_.kernel &&
               verifierStateCaptureWorkspaceRequired() &&
               (params_.device_id.is_gpu() || params_.conv_state != nullptr);
    }

    bool ShortConv1dStage::verifierStateCaptureWorkspaceRequired() const
    {
        return requestedSpeculativeStateSlotRows() > 0 &&
               params_.kernel_size > 1;
    }

    bool ShortConv1dStage::ensureVerifierStateCaptureWorkspaceBound() const
    {
        if (!verifierStateCaptureWorkspaceRequired())
            return true;
        if (verifier_capture_workspace_bound_ && speculative_state_work_bound_)
            return true;

        LOG_ERROR("[ShortConv1dStage] Missing required verifier state capture workspace '"
                  << speculativeStateSlotsBufferName()
                  << "' or speculative state workspace '"
                  << speculativeStateWorkBufferName()
                  << "' (requested_rows=" << requestedSpeculativeStateSlotRows()
                  << ", bound_rows=" << verifier_capture_rows_bound_
                  << ", speculative_work_bound=" << speculative_state_work_bound_
                  << ", state_size=" << verifier_capture_state_size_bound_
                  << ", layer=" << params_.layer_idx
                  << ", device=" << params_.device_id.toString() << ")");
        return false;
    }

    const float *ShortConv1dStage::cpuVerifierStateCaptureSource() const
    {
        if (params_.device_id.is_gpu() ||
            verifier_capture_rows_bound_ <= 0 ||
            verifier_capture_state_size_bound_ <= 0)
        {
            return nullptr;
        }

        if (bound_workspace_ &&
            bound_workspace_->hasBuffer(speculativeStateSlotsBufferName()))
        {
            return static_cast<const float *>(
                bound_workspace_->getBuffer(speculativeStateSlotsBufferName()));
        }

        return nullptr;
    }

    bool ShortConv1dStage::restoreCPUVerifierStateCaptureRowDirect(int row)
    {
        const CPUVerifierStateRestorePlan plan =
            planCPUVerifierStateRestoreRow(row);
        if (!plan.ready())
            return false;

        /*
         * CPU short-conv publication copies from this stage's manager-owned
         * workspace binding. This keeps multi-layer publication parallel while
         * avoiding races through the shared backend kernel binding.
         */
        std::memcpy(
            plan.destination,
            plan.source,
            plan.bytes);
        return true;
    }

    CPUVerifierStateRestorePlan
    ShortConv1dStage::planCPUVerifierStateRestoreRow(int row)
    {
        if (params_.device_id.is_gpu())
            return {};
        if (!hasVerifierStateCapture() ||
            !ensureVerifierStateCaptureWorkspaceBound())
        {
            return {
                .status = CPUVerifierStateRestorePlanStatus::Invalid,
            };
        }
        if (row < 0)
        {
            return {
                .status = CPUVerifierStateRestorePlanStatus::NoOp,
            };
        }
        if (row >= verifier_capture_rows_bound_ ||
            verifier_capture_state_size_bound_ <= 0)
        {
            return {
                .status = CPUVerifierStateRestorePlanStatus::Invalid,
            };
        }

        const float *capture = cpuVerifierStateCaptureSource();
        if (!capture || !params_.conv_state)
        {
            return {
                .status = CPUVerifierStateRestorePlanStatus::Invalid,
            };
        }

        return {
            .status = CPUVerifierStateRestorePlanStatus::Ready,
            .destination = params_.conv_state,
            .source = capture +
                static_cast<size_t>(row) *
                    static_cast<size_t>(verifier_capture_state_size_bound_),
            .bytes = static_cast<size_t>(verifier_capture_state_size_bound_) *
                     sizeof(float),
        };
    }

    bool ShortConv1dStage::planCPUVerifierStateRestoreRows(const int *rows,int requests,
        std::vector<CPUVerifierStateRestorePlan> &plans)
    {
        if(params_.device_id.is_gpu() || !rows || requests<=0 || requests!=params_.request_count ||
            !hasVerifierStateCapture() || !ensureVerifierStateCaptureWorkspaceBound())return false;
        if(requests==1)return IComputeStage::planCPUVerifierStateRestoreRows(rows,requests,plans);
        const int state=params_.channels*std::max(0,params_.kernel_size-1);
        const auto live=cpuRequestStates(params_.serving_row_states,params_.kernel,params_.conv_state,requests,state);
        const auto *capture=cpuVerifierStateCaptureSource();
        if(!capture || live.empty() ||
            verifier_capture_state_size_bound_<state ||
            (params_.request_seq_lens_host && params_.request_seq_lens_host->size()!=std::size_t(requests)))return false;
        const std::vector<int> full_rows(params_.request_seq_lens_host ? 0 : static_cast<std::size_t>(requests),params_.request_seq_len);
        HostRequestRows layout_of_rows;
        if(!layout_of_rows.assign(params_.seq_len,params_.requests_without_stride ? 0 : params_.request_seq_len,
            params_.request_seq_lens_host ? *params_.request_seq_lens_host : full_rows))return false;
        // Only address metadata is borrowed from the current owner. No shared
        // backend workspace is rebound, and every request is checked before
        // the publisher can write any accepted state or clear capture bindings.
        for(int request=0;request<requests;++request) {
            const int row=rows[request],rows_used=layout_of_rows.live(request),first=layout_of_rows.first(request);
            if(row>=0 && (row<first || row>=first+rows_used || row>=verifier_capture_rows_bound_))return false;
            if(row<0)continue;
            const auto *selected=capture+std::size_t(row)*verifier_capture_state_size_bound_;
            for(auto *destination:live[std::size_t(request)])
                plans.push_back({.status=CPUVerifierStateRestorePlanStatus::Ready,
                    .destination=destination,.source=selected,.bytes=std::size_t(state)*sizeof(float)});
        }
        return true;
    }

    bool ShortConv1dStage::restoreVerifierStateCaptureRow(int row, void *stream)
    {
        if (!hasVerifierStateCapture())
            return false;
        if (!params_.device_id.is_gpu())
            return restoreCPUVerifierStateCaptureRowDirect(row);
        /*
         * The short-conv kernel is reused by verifier and normal decode graph
         * paths.  Publication is allowed to run after a different graph has
         * rebound or cleared the shared kernel workspace, so make the owning
         * stage's capture/work buffers current immediately before restoring the
         * accepted verifier row.
         */
        bindKernelWorkspace();
        if (!ensureVerifierStateCaptureWorkspaceBound())
            return false;
        // GPU publication restores the kernel-owned live bank on the verifier
        // stream. GPU graph params deliberately contain no host state pointer.
        return params_.kernel->restoreVerifierStateCaptureRow(
            nullptr,
            row,
            stream ? stream : gpuStream());
    }

    bool ShortConv1dStage::restoreVerifierStateCaptureRows(
        const int *host_row_indices,
        int request_count,
        void *stream)
    {
        if (!hasVerifierStateCapture() || params_.device_id.is_gpu() ||
            !host_row_indices || request_count <= 0 || !params_.kernel)
        {
            return false;
        }
        bindKernelWorkspace();
        if (!ensureVerifierStateCaptureWorkspaceBound())
            return false;
        return params_.kernel->restoreVerifierStateCaptureRows(
            params_.conv_state,
            host_row_indices,
            request_count,
            stream);
    }

    bool ShortConv1dStage::restoreVerifierStateCaptureRowFromDeviceIndex(
        std::span<const int> device_row_index_view,
        void *stream)
    {
        if (!deviceVerifierStateMetadataCovers(device_row_index_view, 1, 1)) return false;
        const int *device_row_index = device_row_index_view.data();
        if (!hasVerifierStateCapture() || !device_row_index || !stream)
            return false;
        // Device-indexed publication must also re-establish this stage's
        // workspace before the backend consumes the row index on stream.
        bindKernelWorkspace();
        if (!ensureVerifierStateCaptureWorkspaceBound())
            return false;
        if (DebugEnv::isTruthyEnv("LLAMINAR_MTP_PUBLICATION_DIAGNOSTICS"))
        {
            LOG_INFO("[MTPPublicationDiagnostics] phase=shortconv_restore_device_row"
                     << " layer=" << params_.layer_idx
                     << " device=" << params_.device_id.toString()
                     << " capture_rows=" << verifier_capture_rows_bound_
                     << " state_size=" << verifier_capture_state_size_bound_
                     << " stream=" << stream
                     << " row_ptr=" << static_cast<const void *>(device_row_index));
        }
        // The accepted row index and destination live bank are both resident.
        return params_.kernel->restoreVerifierStateCaptureRowFromDeviceIndex(
            nullptr,
            device_row_index,
            stream);
    }

    bool ShortConv1dStage::restoreVerifierStateCaptureRowsFromDeviceIndices(
        std::span<const int> device_row_indices_view,
        int request_count,
        int row_index_stride,
        void *stream)
    {
        if (!deviceVerifierStateMetadataCovers(device_row_indices_view, request_count, row_index_stride)) return false;
        const int *device_row_indices = device_row_indices_view.data();
        if (!hasVerifierStateCapture() ||
            !device_row_indices ||
            request_count <= 0 ||
            row_index_stride <= 0 ||
            !stream)
        {
            return false;
        }
        if (!params_.device_id.is_gpu())
        {
            /*
             * CPU request banks consume host row indices through
             * restoreVerifierStateCaptureRows(). Device pointers are never
             * adopted into the host publication path.
             */
            LOG_ERROR("[ShortConv1dStage] Device-indexed batch restore is GPU-only; CPU publication requires host rows");
            return false;
        }

        // Batched restore has the same shared-kernel ownership requirement as
        // scalar restore: bind this verifier graph's slots immediately before
        // launching the backend copy on the explicit stream.
        bindKernelWorkspace();
        if (!ensureVerifierStateCaptureWorkspaceBound())
            return false;
        if (DebugEnv::isTruthyEnv("LLAMINAR_MTP_PUBLICATION_DIAGNOSTICS"))
        {
            LOG_INFO("[MTPPublicationDiagnostics] phase=shortconv_restore_device_rows"
                     << " layer=" << params_.layer_idx
                     << " device=" << params_.device_id.toString()
                     << " request_count=" << request_count
                     << " row_index_stride=" << row_index_stride
                     << " capture_rows=" << verifier_capture_rows_bound_
                     << " state_size=" << verifier_capture_state_size_bound_
                     << " stream=" << stream
                     << " row_ptr=" << static_cast<const void *>(device_row_indices));
        }

        return params_.kernel->restoreVerifierStateCaptureRowsFromDeviceIndices(
            nullptr,
            0,
            device_row_indices,
            request_count,
            row_index_stride,
            stream);
    }

    bool ShortConv1dStage::restoreVerifierStateCaptureRequestTerminalRows(
        const int *device_request_seq_lens,
        int request_count,
        int request_row_width,
        void *stream)
    {
        if (!hasVerifierStateCapture() ||
            !params_.device_id.is_gpu() ||
            !device_request_seq_lens ||
            request_count <= 0 ||
            request_row_width <= 0 ||
            !stream)
        {
            return false;
        }

        bindKernelWorkspace();
        if (!ensureVerifierStateCaptureWorkspaceBound())
            return false;
        return params_.kernel->restoreVerifierStateCaptureRequestTerminalRows(
            /*dst_states=*/nullptr,
            device_request_seq_lens,
            request_count,
            request_row_width,
            stream);
    }

    bool ShortConv1dStage::requestBatchedTerminalStateCommittedDuringExecution(
        int request_count,
        int request_row_width) const
    {
        if (!params_.kernel ||
            request_count <= 1 ||
            request_row_width <= 0 ||
            params_.request_count != request_count ||
            params_.request_seq_len != request_row_width)
        {
            return false;
        }
        const int state_size =
            params_.channels * std::max(0, params_.kernel_size - 1);
        return params_.kernel->supportsRequestLiveStateBank(
                   request_count,
                   state_size) &&
               verifier_capture_rows_bound_ < request_count * request_row_width;
    }

    void ShortConv1dStage::clearVerifierStateCaptureBindingAfterPublication()
    {
        if (!params_.device_id.is_gpu())
            return;

        /*
         * The accepted short-conv state is now live in the backend-owned GPU
         * state vector.  Clear only the verifier capture/work binding so normal
         * decode continues from that live vector instead of treating the next row
         * as another speculative verifier row.
         */
        clearKernelVerifierStateWorkspace();
    }

    void ShortConv1dStage::prepareForRetainedTeam(IDeviceContext *)
    {
        if (cpuRetainedTeamMode() != CPURetainedTeamMode::CollectiveTeam)
            return;
        bindKernelWorkspace();
        (void)ensureVerifierStateCaptureWorkspaceBound();
    }

    bool ShortConv1dStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "ShortConv1dStage"))
            return false;

        if (!ensureRequiredPointers("ShortConv1dStage",
                                    {{"input", params_.input},
                                     {"output", params_.output},
                                     {"weight", params_.weight}}))
            return false;

        if (!params_.kernel)
        {
            LOG_ERROR("[ShortConv1dStage] kernel (ITensorShortConvolution) not set");
            return false;
        }

        // Bind stage stream to kernel before execution
        if (!::llaminar::v2::inLexicalWorkshare())
        {
            bindStageStream(params_.kernel);
            bindKernelWorkspace();
            if (!ensureVerifierStateCaptureWorkspaceBound())
                return false;
        }

        auto *input_base = requireTensorBasePtr(params_.input, "input");
        auto *output_base = requireTensorBasePtr(params_.output, "output");
        auto *weight_base = requireTensorBasePtr(params_.weight, "weight");

        if (!input_base || !output_base || !weight_base)
            return false;

        // =================================================================
        // GPU path: keep data on-device, pass device pointers to kernel
        // =================================================================
        if (device().is_gpu())
        {
            // Coherence is handled by the executor via bufferContract():
            //   - Arena inputs (GDN_QKV) via prepareForRead
            //   - Model weights (conv1d weight, bias) via contract.weight_tensors
            //   - Output (GDN_QKV) via prepareForWrite + markWritten
            const SeatStateScope seat_states(params_.serving_seats, params_.serving_drafts);
            const float *d_input = static_cast<const float *>(input_base->gpu_data_ptr());
            const float *d_weight = static_cast<const float *>(weight_base->gpu_data_ptr());
            float *d_output = static_cast<float *>(const_cast<TensorBase *>(output_base)->gpu_data_ptr());

            const float *d_bias = nullptr;
            if (params_.bias)
            {
                auto *bias_base = dynamic_cast<const TensorBase *>(params_.bias);
                if (bias_base)
                    d_bias = static_cast<const float *>(bias_base->gpu_data_ptr());
            }

            const bool request_batched =
                (params_.request_count > 1 || params_.serving_drafts) &&
                params_.request_seq_len > 0 &&
                params_.seq_len == params_.request_count * params_.request_seq_len;
            if ((params_.request_count > 1 || params_.serving_drafts) && !request_batched)
            {
                LOG_ERROR("[ShortConv1dStage] Request-batched GPU short-conv requires flattened "
                          "seq_len == request_count * request_seq_len"
                          << " (seq_len=" << params_.seq_len
                          << ", request_count=" << params_.request_count
                          << ", request_seq_len=" << params_.request_seq_len << ")");
                return false;
            }
            const int effective_seq_len = effectivePrefillSeqLen();
            const bool padded_effective_len =
                !request_batched &&
                params_.seq_len > 1 &&
                prefill_replay_params_set_ &&
                effective_seq_len < params_.seq_len;
            const bool use_scalar_real_length_contract =
                shouldUseScalarRealLengthContract();
            if (padded_effective_len && !use_scalar_real_length_contract)
            {
                LOG_ERROR("[ShortConv1dStage] Padded prefill requires a backend real-length contract");
                return false;
            }

            bool ok = false;
            if(const auto *p=std::get_if<GDNPreparedQKBinding>(&params_.qk_contract))
            {
                if(params_.seq_len!=1||params_.request_count!=1)
                    throw std::invalid_argument("Scalar prepared GDN convolution cannot change captured row geometry");
                auto execution=gpuExecution();execution.requirePreparedOutput(p->storage);
                auto *bank=dynamic_cast<TensorBase*>(p->storage);
                ok=params_.kernel->forwardPreparedQK({p->key_heads,p->value_heads,p->key_width,p->value_width,
                    p->normalize_qk,d_input,d_weight,d_bias,d_output,static_cast<float*>(bank->gpu_data_ptr())});
            }
            else if (request_batched)
            {
                const int state_size = params_.channels * std::max(0, params_.kernel_size - 1);
                if (!params_.request_seq_lens_device && !params_.serving_seats)
                {
                    LOG_ERROR("[ShortConv1dStage] GPU short-conv with dynamic real lengths requires device-owned request lengths");
                    return false;
                }
                if (!params_.kernel->supportsRequestLiveStateBank(params_.request_count, state_size))
                {
                    LOG_ERROR("[ShortConv1dStage] Backend lacks request-owned live conv-state bank for "
                              << params_.request_count << " requests");
                    return false;
                }
                ok = params_.kernel->forwardBatchedRequestsWithDeviceSeqLens(
                    d_input, d_weight, d_bias,
                    d_output, params_.conv_state,
                    params_.seq_len, params_.request_count, params_.request_seq_len,
                    params_.channels, params_.kernel_size,
                    params_.request_seq_lens_device,
                    /*apply_silu=*/true);
            }
            else if (use_scalar_real_length_contract)
            {
                /*
                 * The first element of the persistent request-length allocation
                 * is also the scalar request's graph-stable effective length.
                 * The backend reads it on device and commits only those rows
                 * into the primary live state; no request-bank handoff exists.
                 */
                const auto forward=[&](auto... operands) {
                    if(params_.verifier_kernel_policy!=LocalGPUExpertKernelPolicy::Generic) {
#ifdef HAVE_ROCM
                        auto* native=dynamic_cast<ROCmShortConvolution*>(params_.kernel);
                        if(!device().is_rocm()||!native)
                            throw std::logic_error("Qualified verifier convolution lost its original ROCm owner");
                        return native->forwardCountedWithPolicy(params_.verifier_kernel_policy,operands...);
#else
                        throw std::logic_error("Qualified verifier convolution requires ROCm compilation");
#endif
                    }
                    return params_.kernel->forwardWithEffectiveSeqLen(operands...);
                };
                ok = forward(
                    d_input, d_weight, d_bias,
                    d_output, params_.conv_state,
                    params_.seq_len, params_.channels, params_.kernel_size,
                    params_.request_seq_lens_device,
                    /*apply_silu=*/true);
            }
            else
            {
                ok = params_.kernel->forward(
                    d_input, d_weight, d_bias,
                    d_output, params_.conv_state,
                    params_.seq_len, params_.channels, params_.kernel_size,
                    /*apply_silu=*/true);
            }

            if (!ok)
            {
                LOG_ERROR("[ShortConv1dStage] GPU kernel forward() failed");
                return false;
            }

            LOG_TRACE("[ShortConv1dStage] GPU: seq_len=" << params_.seq_len
                                                         << " channels=" << params_.channels
                                                         << " effective_seq_len=" << effective_seq_len
                                                         << " kernel=" << params_.kernel_size
                                                         << (params_.seq_len == 1 ? " (decode)" : " (prefill)"));
            return true;
        }

        // =================================================================
        // CPU path: use host pointers
        // =================================================================
        const float *input_data = input_base->data();
        float *output_data = output_base->mutable_data();
        const float *weight_data = weight_base->data();

        const float *bias_data = nullptr;
        if (params_.bias)
        {
            auto *bias_base = dynamic_cast<TensorBase *>(const_cast<ITensor *>(params_.bias));
            if (bias_base)
                bias_data = bias_base->data();
        }

        if (!input_data || !output_data || !weight_data)
        {
            LOG_ERROR("[ShortConv1dStage] Null data pointer");
            return false;
        }

        const bool request_batched =
            params_.request_count > 1 &&
            (params_.requests_without_stride ||
             (params_.request_seq_len > 0 &&
              params_.seq_len == params_.request_count * params_.request_seq_len));
        const int request_stride = params_.requests_without_stride ? 0 : params_.request_seq_len;
        if (params_.request_count > 1 && !request_batched)
        {
            LOG_ERROR("[ShortConv1dStage] Request-batched CPU short-conv requires flattened "
                      "seq_len == request_count * request_seq_len");
            return false;
        }
        if (request_batched)
        {
            if (!params_.request_seq_lens_host ||
                static_cast<int>(params_.request_seq_lens_host->size()) <
                    params_.request_count)
            {
                LOG_ERROR("[ShortConv1dStage] Request-batched CPU short-conv requires host request lengths");
                return false;
            }
            const int state_size =
                params_.channels * std::max(0, params_.kernel_size - 1);
            if (!params_.kernel->supportsRequestLiveStateBank(
                    params_.request_count, state_size))
            {
                LOG_ERROR("[ShortConv1dStage] CPU backend lacks request-owned live conv-state storage");
                return false;
            }
            // Serving rows address persistent per-slot states for this call only.
            struct ServingRowStateBinding
            {
                ITensorShortConvolution *kernel = nullptr;
                ~ServingRowStateBinding()
                {
                    if (kernel)
                        (void)kernel->bindServingRowStates(nullptr);
                }
            } serving_row_binding;
            if (params_.serving_row_states)
            {
                if (!params_.kernel->bindServingRowStates(params_.serving_row_states))
                {
                    LOG_ERROR("[ShortConv1dStage] CPU kernel cannot address serving-row states");
                    return false;
                }
                serving_row_binding.kernel = params_.kernel;
            }
            const bool ok =
                params_.kernel->forwardBatchedRequestsWithHostSeqLens(
                    input_data, weight_data, bias_data,
                    output_data, params_.conv_state,
                    params_.seq_len, params_.request_count,
                    request_stride, params_.channels,
                    params_.kernel_size,
                    params_.request_seq_lens_host->data(),
                    /*apply_silu=*/true);
            if (!ok)
            {
                LOG_ERROR("[ShortConv1dStage] CPU grouped request kernel failed");
                return false;
            }
            return true;
        }

        const int effective_seq_len = effectivePrefillSeqLen();
        const int kernel_seq_len = params_.seq_len > 1 ? effective_seq_len : params_.seq_len;
        const bool padded_effective_len =
            params_.seq_len > 1 && prefill_replay_params_set_ && effective_seq_len < params_.seq_len;
        if (padded_effective_len && !supportsPaddedPrefillRealLengthContract())
        {
            LOG_ERROR("[ShortConv1dStage] Padded CPU prefill requires a real-length contract");
            return false;
        }

        bool ok = params_.kernel->forward(
            input_data, weight_data, bias_data,
            output_data, params_.conv_state,
            kernel_seq_len, params_.channels, params_.kernel_size,
            /*apply_silu=*/true);

        if (!ok)
        {
            LOG_ERROR("[ShortConv1dStage] Kernel forward() failed");
            return false;
        }

        if (kernel_seq_len < params_.seq_len)
        {
            const size_t first_pad = static_cast<size_t>(kernel_seq_len) * static_cast<size_t>(params_.channels);
            const size_t pad_count = static_cast<size_t>(params_.seq_len - kernel_seq_len) * static_cast<size_t>(params_.channels);
            OMP_SINGLE([&]() {
                std::memset(output_data + first_pad, 0, pad_count * sizeof(float));
            });
        }

        LOG_TRACE("[ShortConv1dStage] Executed: seq_len=" << params_.seq_len
                                                          << " effective_seq_len=" << kernel_seq_len
                                                          << " channels=" << params_.channels
                                                          << " kernel=" << params_.kernel_size
                                                          << (params_.seq_len == 1 ? " (decode)" : " (prefill)"));
        return true;
    }

    size_t ShortConv1dStage::estimatedFlops() const
    {
        const size_t S = static_cast<size_t>(params_.seq_len);
        const size_t C = static_cast<size_t>(params_.channels);
        const size_t K = static_cast<size_t>(params_.kernel_size);
        // Per output: K MAC + SiLU (4 ops)
        return S * C * (2 * K + 4);
    }

    size_t ShortConv1dStage::estimatedMemoryBytes() const
    {
        const size_t S = static_cast<size_t>(params_.seq_len);
        const size_t C = static_cast<size_t>(params_.channels);
        const size_t K = static_cast<size_t>(params_.kernel_size);
        return (S * C + C * K + S * C) * sizeof(float); // input + weight + output
    }

    bool ShortConv1dStage::supportsBackend(ComputeBackendType backend) const
    {
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
#ifdef HAVE_CUDA
        case ComputeBackendType::GPU_CUDA:
            return true;
#endif
#ifdef HAVE_ROCM
        case ComputeBackendType::GPU_ROCM:
            return true;
#endif
        default:
            return false;
        }
    }

    StageDumpInfo ShortConv1dStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        // The backing arena tensor is sized for the maximum sequence length;
        // snapshots need the logical rows touched by this stage execution.
        auto *out_base = dynamic_cast<const TensorBase *>(params_.output);
        if (out_base)
            info.addOutput("output", params_.output,
                           static_cast<size_t>(params_.seq_len),
                           static_cast<size_t>(params_.channels));

        return info;
    }

    StageBufferRequirements ShortConv1dStage::getBufferRequirements() const
    {
        return {};
    }

    StageBufferContract ShortConv1dStage::bufferContract() const
    {
        StageBufferContract contract;
        if (params_.input_buffer_id)
            contract.addInput(*params_.input_buffer_id);
        if (params_.output_buffer_id)
            contract.addOutput(*params_.output_buffer_id);
        if(const auto *p=std::get_if<GDNPreparedQKBinding>(&params_.qk_contract))
            contract.addOutput(p->buffer_id);
        // Conv weights are model parameters, not arena-managed
        if (params_.weight)
            contract.addWeight(const_cast<ITensor *>(params_.weight));
        if (params_.bias)
            contract.addWeight(const_cast<ITensor *>(params_.bias));
        return contract;
    }

} // namespace llaminar2
