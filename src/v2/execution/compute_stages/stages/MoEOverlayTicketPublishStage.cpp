/**
 * @file MoEOverlayTicketPublishStage.cpp
 * @brief Publish the original GPU-to-CPU ticket after exact stream-visible payload completion.
 *
 * The hosted publisher retains original CPU route coordinates. Its captured
 * device-only selection skips hidden rows no admitted host consumer needs.
 * The CPU still acquires the original mapped timeline and placement epoch.
 */

#include "MoEOverlayTicketPublishStage.h"
#include "backends/IEarlyPacketPublication.h"
#include "execution/moe/MoEOverlayHostedDispatchArena.h"
#include "kernels/IMoEKernel.h"
#include "kernels/KernelFactory.h"
#include "transfer/TransferEngine.h"

#include "../../../tensors/Tensors.h"
#include "../../../utils/Logger.h"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    namespace
    {
        bool isFP32Capacity(
            const TensorBase *tensor,
            size_t required_elements)
        {
            return tensor && tensor->native_type() == TensorType::FP32 &&
                   tensor->numel() >= required_elements;
        }
    } // namespace

    MoEOverlayTicketPublishStage::MoEOverlayTicketPublishStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (params_.retained_hosted_dispatch && params_.ticket_storage &&
            !params_.ticket_storage->isWorkspaceDeclaration())
            moe_kernel_ = llaminar::v2::kernels::KernelFactory::createMoEKernel(params_.device_id);
    }

    MoEOverlayTicketPublishStage::~MoEOverlayTicketPublishStage() = default;

    std::size_t MoEOverlayTicketPublishStage::cudaLiveArrivalSites() const noexcept
    {
        return params_.retained_hosted_dispatch && params_.bucket_rows > 1 ? 1u : 0u;
    }

    std::uint64_t MoEOverlayTicketPublishStage::graphCaptureVariantSignature() const
    {
        if (!params_.retained_hosted_dispatch) return 0u;
        const auto &hosted = *params_.retained_hosted_dispatch;
        std::uint64_t value = 14695981039346656037ull;
        const auto mix = [&](std::uint64_t word) { value = (value ^ word) * 1099511628211ull; };
        const auto pointer = [&](const void *ptr) { mix(reinterpret_cast<std::uintptr_t>(ptr)); };
        mix(params_.device_id.ordinal);
        mix(params_.layer_idx);
        mix(params_.bucket_rows);
        mix(params_.top_k);
        mix(params_.d_model);
        mix(hosted.placement.expert_count);
        if (!hosted.arena) throw std::logic_error("Hosted publish capture lacks its admitted operand arena");
        mix(hosted.arena->geometry().members);
        mix(hosted.arena->geometry().rosterOffset(params_.layer_idx));
        mix(hosted.arena->geometry().directoryOffset());
        for (const auto &bank : hosted.placement.banks)
        {
            pointer(bank.epoch);
            pointer(bank.route_participants);
        }
        pointer(hosted.placement.ticket);
        pointer(hosted.placement.status);
        pointer(hosted.arena->operands().deviceData());
        pointer(params_.ticket_storage.get());
        pointer(params_.active_row_count_device);
        // The native capture controller separately seals arena generations.
        pointer(params_.hidden);
        pointer(params_.routing_indices);
        pointer(params_.routing_weights);
        return value;
    }

    bool MoEOverlayTicketPublishStage::hasStaticTicketContract() const noexcept
    {
        if (!params_.device_id.is_gpu() || params_.layer_idx < 0 ||
            params_.bucket_rows <= 0 || params_.top_k <= 0 ||
            params_.d_model <= 0 || !params_.ticket_storage ||
            !params_.ticket_storage->isBound() ||
            !params_.ticket_storage->hasValidBoundIdentity() ||
            params_.ticket_storage->sourceDevice() != params_.device_id)
        {
            return false;
        }

        if (params_.retained_hosted_dispatch && (!params_.device_id.is_cuda() || !moe_kernel_ ||
            !params_.retained_hosted_dispatch->placement.valid() || !params_.retained_hosted_dispatch->arena))
            return false;

        const auto &ticket = params_.ticket_storage->ticket();
        if (!ticket.header ||
            ticket.header->layer_idx != params_.layer_idx ||
            ticket.header->bucket_row_capacity != params_.bucket_rows ||
            ticket.header->top_k != params_.top_k ||
            ticket.header->d_model != params_.d_model)
        {
            return false;
        }

        const size_t route_elements =
            static_cast<size_t>(params_.bucket_rows) *
            static_cast<size_t>(params_.top_k);
        const size_t hidden_elements =
            static_cast<size_t>(params_.bucket_rows) *
            static_cast<size_t>(params_.d_model);
        return isFP32Capacity(params_.routing_indices, route_elements) &&
               isFP32Capacity(params_.routing_weights, route_elements) &&
               isFP32Capacity(params_.hidden, hidden_elements);
    }

    bool MoEOverlayTicketPublishStage::hasFixedTicketContract() const noexcept
    {
        return hasStaticTicketContract() &&
               params_.routing_indices->gpu_data_ptr() &&
               params_.routing_weights->gpu_data_ptr() &&
               params_.hidden->gpu_data_ptr();
    }

    bool MoEOverlayTicketPublishStage::execute(IDeviceContext *ctx)
    {
        if (early_route_publication_)
            return early_route_publication_->recordConsumer(requireGPUStream(), [&] { return executePacket(ctx); });
        return executePacket(ctx);
    }

    /** @copydoc MoEOverlayTicketPublishStage::bindEarlyRoutePublication */
    void MoEOverlayTicketPublishStage::bindEarlyRoutePublication(
        std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows)
    {
        if (!params_.device_id.is_gpu() || params_.bucket_rows != 1 || !publication || early_route_publication_ ||
            (params_.active_row_count_device && params_.active_row_count_device != live_rows))
            throw std::invalid_argument("Early route publication requires the original single-row GPU ticket");
        params_.active_row_count_device = live_rows;
        early_route_publication_ = std::move(publication);
    }

    MoEOverlayDispatchTicketStorage::CapturedDevicePayload MoEOverlayTicketPublishStage::capturedPayload() const
    {
        if (!hasFixedTicketContract())
            throw std::invalid_argument("Hosted ticket payload requires the original fully bound arena");
        const auto rows = static_cast<std::size_t>(params_.bucket_rows);
        return {
            .logical_row_count = params_.active_row_count_device,
            .routing_indices = params_.routing_indices->gpu_data_ptr(),
            .routing_weights = params_.routing_weights->gpu_data_ptr(),
            .route_bytes = rows * params_.top_k * sizeof(float),
            .hidden_rows = params_.hidden->gpu_data_ptr(),
            .hidden_bytes = rows * params_.d_model * sizeof(float),
        };
    }

    MoEOverlayHostedDispatchPackLaunch MoEOverlayTicketPublishStage::boundNativeHostedDispatch() const
    {
        if (!params_.device_id.is_cuda() || !params_.retained_hosted_dispatch)
            throw std::invalid_argument("Resident hosted dispatch requires the original colocated CUDA ticket owner");
        const auto &h = *params_.retained_hosted_dispatch;
        return params_.ticket_storage->bindCapturedHostedDispatch(capturedPayload(), h.placement, *h.arena);
    }

    bool MoEOverlayTicketPublishStage::executePacket(IDeviceContext *ctx)
    {
        if (!ctx || ctx->deviceId() != params_.device_id ||
            !params_.device_id.is_gpu())
        {
            LOG_ERROR("[MoEOverlayTicketPublishStage] Exact GPU device context is required");
            return false;
        }
        void *const stream = requireGPUStream();
        if (!hasFixedTicketContract())
        {
            LOG_ERROR("[MoEOverlayTicketPublishStage] Invalid fixed-capacity ticket contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }

        auto &ticket = params_.ticket_storage->ticket();
        ticket.header->return_logical_row_count = 0;
        std::string publish_error;
        if (params_.retained_hosted_dispatch)
        {
            const auto launch = boundNativeHostedDispatch();
            if (!moe_kernel_->packMoEOverlayHostedDispatchTicket(MoEKernelLaunchContext{.stream = stream}, launch))
            {
                LOG_ERROR("[MoEOverlayTicketPublishStage] Device-owned hosted dispatch submitted no captured payload");
                return false;
            }
            // Single-row capture releases within the same CTA. A bulk graph
            // joins its exact hidden grid before the original release edge.
            if (params_.bucket_rows == 1) return true;
            if (params_.ticket_storage->enqueueCapturedPublication(stream, &publish_error)) return true;
            LOG_ERROR("[MoEOverlayTicketPublishStage] Device-owned hosted payload could not release: " << publish_error);
            return false;
        }
        if (!params_.ticket_storage->enqueueCapturedPayloadAndPublication(
                capturedPayload(), stream, &publish_error))
        {
            LOG_ERROR(
                "[MoEOverlayTicketPublishStage] Failed to enqueue fused mapped "
                "ticket payload and publication edge: "
                << publish_error);
            return false;
        }
        return true;
    }

    bool MoEOverlayTicketPublishStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return backend == ComputeBackendType::GPU_CUDA ||
               backend == ComputeBackendType::GPU_ROCM;
    }

    bool MoEOverlayTicketPublishStage::isGraphCapturable() const
    {
        return hasFixedTicketContract();
    }

    bool MoEOverlayTicketPublishStage::supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticTicketContract();
    }

    bool MoEOverlayTicketPublishStage::supportsLazyPrefillGraphCapturePreflight() const
    {
        /*
         * Arena publication deliberately follows cold graph preflight. Only
         * immutable capture geometry is knowable here; isGraphCapturable()
         * performs the later exact-address proof after workspace binding.
         */
        return hasStaticTicketContract();
    }

    bool MoEOverlayTicketPublishStage::supportsPaddedPrefillGraphCapturePreflight() const
    {
        return hasStaticTicketContract() &&
               supportsPaddedPrefillRealLengthContract();
    }

    bool MoEOverlayTicketPublishStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!ctx || ctx->deviceId() != params_.device_id || !stream)
        {
            LOG_ERROR(
                "[MoEOverlayTicketPublishStage] Capture preparation requires "
                "the exact GPU context and non-null capture stream");
            return false;
        }
        if (!hasStaticTicketContract())
        {
            LOG_ERROR(
                "[MoEOverlayTicketPublishStage] Capture preparation found an "
                "invalid static ticket contract: "
                << graphCaptureReadinessDebugString());
            return false;
        }

        setGPUStream(stream);
        if (!hasFixedTicketContract())
        {
            LOG_ERROR(
                "[MoEOverlayTicketPublishStage] Graph executor did not prebind "
                "the fixed arena endpoints before launch preparation: "
                << graphCaptureReadinessDebugString());
            return false;
        }
        std::string publication_error;
        if (!params_.ticket_storage->armCapturedPublication(
                &publication_error))
        {
            LOG_ERROR(
                "[MoEOverlayTicketPublishStage] Could not arm the exact "
                "GPU-to-host ticket publication edge: "
                << publication_error);
            return false;
        }
        return true;
    }

    std::string MoEOverlayTicketPublishStage::graphCaptureReadinessDebugString() const
    {
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.layer_idx
            << " bucket_rows=" << params_.bucket_rows
            << " top_k=" << params_.top_k
            << " d_model=" << params_.d_model
            << " ticket_bound="
            << (params_.ticket_storage && params_.ticket_storage->isBound()
                    ? "true"
                    : "false")
            << " ticket_identity="
            << (params_.ticket_storage &&
                        params_.ticket_storage->hasValidBoundIdentity()
                    ? "valid"
                    : "invalid")
            << " active_row_count_device="
            << (params_.active_row_count_device ? "true" : "false")
            << " hidden=" << (params_.hidden ? "true" : "false")
            << " routing_indices="
            << (params_.routing_indices ? "true" : "false")
            << " routing_weights="
            << (params_.routing_weights ? "true" : "false")
            << " device_storage="
            << (params_.hidden && params_.routing_indices &&
                        params_.routing_weights &&
                        params_.hidden->gpu_data_ptr() &&
                        params_.routing_indices->gpu_data_ptr() &&
                        params_.routing_weights->gpu_data_ptr()
                    ? "ready"
                    : "unbound");
        return out.str();
    }

    StageBufferRequirements
    MoEOverlayTicketPublishStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        if (params_.hidden)
        {
            requirements.addInput(
                "hidden",
                params_.hidden->shape(),
                toBufferTensorType(params_.hidden->native_type()));
        }
        if (params_.routing_indices)
        {
            requirements.addInput(
                "routing_indices",
                params_.routing_indices->shape(),
                toBufferTensorType(params_.routing_indices->native_type()));
        }
        if (params_.routing_weights)
        {
            requirements.addInput(
                "routing_weights",
                params_.routing_weights->shape(),
                toBufferTensorType(params_.routing_weights->native_type()));
        }
        return requirements;
    }

    StageBufferContract MoEOverlayTicketPublishStage::bufferContract() const
    {
        auto contract = StageBufferContract::build();
        if (params_.hidden && params_.hidden_buffer_id)
            contract.addInput(*params_.hidden_buffer_id, "FP32");
        if (params_.routing_indices && params_.routing_indices_buffer_id)
            contract.addInput(*params_.routing_indices_buffer_id, "FP32");
        if (params_.routing_weights && params_.routing_weights_buffer_id)
            contract.addInput(*params_.routing_weights_buffer_id, "FP32");
        return contract;
    }

    StageDumpInfo MoEOverlayTicketPublishStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.hidden)
        {
            info.addInput(
                "hidden",
                params_.hidden,
                static_cast<size_t>(params_.bucket_rows),
                static_cast<size_t>(params_.d_model));
        }
        if (params_.routing_indices)
        {
            info.addInput(
                "routing_indices",
                params_.routing_indices,
                static_cast<size_t>(params_.bucket_rows),
                static_cast<size_t>(params_.top_k));
        }
        if (params_.routing_weights)
        {
            info.addInput(
                "routing_weights",
                params_.routing_weights,
                static_cast<size_t>(params_.bucket_rows),
                static_cast<size_t>(params_.top_k));
        }
        info.addScalarInt("layer_idx", params_.layer_idx);
        info.addScalarInt("bucket_rows", params_.bucket_rows);
        info.addScalarInt("top_k", params_.top_k);
        info.addScalarInt("d_model", params_.d_model);
        info.addScalarBool(
            "device_logical_rows",
            params_.active_row_count_device != nullptr);
        return info;
    }

} // namespace llaminar2
