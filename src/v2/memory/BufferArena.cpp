/**
 * @file BufferArena.cpp
 * @brief Activation storage with preclaimed, root-lifetime CPU memory ownership.
 *
 * CPU roots claim the allocator-rounded physical extent before construction.
 * The common typed tensor declaration projects and materializes the same
 * physical root. Its actual aligned backing owns the allocation lease, including
 * when native views retain that backing beyond the arena lifetime. Retained
 * external roots project coherence from their canonical tensor; arena history
 * never becomes a second live authority for externally published GPU bytes.
 */

#include "BufferArena.h"
#include "CPUTensorStorageDeclaration.h"

#include "../transfer/TransferEngine.h"
#include "CoherenceTracker.h"
#include "config/CollectiveBackendType.h"
#include "execution/debug/BufferRole.h"
#include "tensors/TensorClasses.h"
#include "tensors/TensorFactory.h"
#include "tensors/ITensor.h"
#include "tensors/NativeTensorExtent.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "models/qwen/Qwen2BufferSpec.h"
#include "utils/Logger.h"
#include "utils/VramBillOfMaterials.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace llaminar2
{

    namespace
    {
        /**
         * @brief Project retained-root metadata without maintaining another live coherence state.
         * @param tensor Original canonical external root; these are metadata queries, never GPU probes.
         * @return A compatibility view. SYNCED/MAPPED have a valid host copy; exact transfer decisions still use the tensor state.
         * @throws std::invalid_argument For invalid canonical state or device authority without an actual GPU identity.
         */
        CoherenceState retainedRootCoherence(const TensorBase &tensor)
        {
            switch (tensor.coherenceState())
            {
            case TensorCoherenceState::HOST_ONLY:
            case TensorCoherenceState::HOST_AUTHORITATIVE:
            case TensorCoherenceState::SYNCED:
            case TensorCoherenceState::MAPPED:
                return {.authority=CoherenceState::HOST};
            case TensorCoherenceState::DEVICE_AUTHORITATIVE:
            {
                const auto device=tensor.current_device();
                if(!device || !device->is_gpu() || !device->is_valid())
                    throw std::invalid_argument("Retained external device authority requires its original GPU identity");
                return {.authority=CoherenceState::DEVICE,.authoritative_device=*device};
            }
            default:
                throw std::invalid_argument("Retained external root has an invalid canonical coherence state");
            }
        }
    }

    // =========================================================================
    // Internal helpers
    // =========================================================================

    size_t BufferArena::ensureSlotForRegistration(BufferId id)
    {
        const size_t idx = bufferIdSlotIndex(id);
        if (idx == static_cast<size_t>(-1))
            return static_cast<size_t>(-1);
        if (idx >= buffers_.size())
        {
            if (allocated_)
                return static_cast<size_t>(-1);
            buffers_.resize(idx + 1);
        }
        return idx;
    }

    BufferArena::ManagedBuffer &BufferArena::buf(BufferId id)
    {
        const size_t idx = bufferIdSlotIndex(id);
        if (idx >= buffers_.size())
        {
            LOG_ERROR("BufferArena::buf() - BufferId out of range: " << bufferName(id)
                                                                     << " (index=" << idx << ", max=" << buffers_.size() << ")");
        }
        assert(idx < buffers_.size() && "BufferId out of range");
        auto &b = buffers_[idx];
        if (!b.registered)
        {
            LOG_ERROR("BufferArena::buf() - Buffer not registered: " << bufferName(id)
                                                                     << " (index=" << idx << ")");
        }
        assert(b.registered && "Buffer not registered");
        return b;
    }

    const BufferArena::ManagedBuffer &BufferArena::buf(BufferId id) const
    {
        const size_t idx = bufferIdSlotIndex(id);
        if (idx >= buffers_.size())
        {
            LOG_ERROR("BufferArena::buf() - BufferId out of range: " << bufferName(id)
                                                                     << " (index=" << idx << ", max=" << buffers_.size() << ")");
        }
        assert(idx < buffers_.size() && "BufferId out of range");
        auto &b = buffers_[idx];
        if (!b.registered)
        {
            LOG_ERROR("BufferArena::buf() - Buffer not registered: " << bufferName(id)
                                                                     << " (index=" << idx << ")");
        }
        assert(b.registered && "Buffer not registered");
        return b;
    }

    ITensor *BufferArena::ManagedBuffer::tensor() const
    {
        if (owned_tensor)
            return owned_tensor.get();
        return external_tensor;
    }

    TensorBase *BufferArena::ManagedBuffer::tensorBase() const
    {
        if (owned_tensor)
            return owned_tensor.get();
        return dynamic_cast<TensorBase *>(external_tensor);
    }

    // =========================================================================
    // Registration
    // =========================================================================

    bool BufferArena::registerBuffer(BufferId id, size_t rows, size_t cols,
                                     const char *dtype, DeviceId device)
    {
        const size_t idx = ensureSlotForRegistration(id);
        if (idx == static_cast<size_t>(-1))
            return false;

        auto &b = buffers_[idx];
        if (b.registered)
        {
            LOG_WARN("BufferArena: buffer " << bufferName(id) << " already registered");
            return false;
        }

        b.registered = true;
        b.rows = rows;
        b.cols = cols;
        b.dtype = dtype;
        b.home_device = device;
        b.coherence = {}; // UNINITIALIZED
        return true;
    }

    bool BufferArena::registerBuffer(
        BufferId id,
        const BufferDescriptor &descriptor)
    {
        std::optional<TensorType> deviceOnly;
        if (descriptor.storage == BufferDescriptor::StoragePolicy::DeviceOnly)
        {
            if (!descriptor.device.is_gpu() || !config_.physical_memory_authority)
                throw std::invalid_argument("Device-only arena storage requires its admitted GPU physical authority");
            switch (descriptor.tensor_type)
            {
            case BufferTensorType::FP32: deviceOnly = TensorType::FP32; break;
            case BufferTensorType::INT32: deviceOnly = TensorType::INT32; break;
            default: throw std::invalid_argument("Device-only arena storage has an unsupported native dtype");
            }
        }
        if(descriptor.device.is_cpu())
        {
            const auto declaration=CPUTensorStorageDeclaration::fromDescriptor(
                descriptor,PhysicalMemoryOwner::ActivationArena);
            return registerBuffer(id,declaration.rows(),declaration.columns(),
                bufferTensorTypeToStr(declaration.dtype()),descriptor.device);
        }

        if (descriptor.shape.empty())
        {
            throw std::invalid_argument(
                "BufferArena: graph buffer '" + descriptor.name +
                "' must declare at least one shape dimension");
        }

        const size_t rows = descriptor.shape.front();
        if (rows == 0)
        {
            throw std::invalid_argument(
                "BufferArena: graph buffer '" + descriptor.name +
                "' has a zero-sized row dimension");
        }

        // A rank-one tensor is represented as [rows, 1]. For rank-two and
        // higher tensors, flatten every trailing logical axis into columns so
        // the arena's matrix representation preserves the complete capacity.
        size_t cols = 1;
        for (size_t axis = 1; axis < descriptor.shape.size(); ++axis)
        {
            const size_t dimension = descriptor.shape[axis];
            if (dimension == 0)
            {
                throw std::invalid_argument(
                    "BufferArena: graph buffer '" + descriptor.name +
                    "' has a zero-sized dimension at axis " +
                    std::to_string(axis));
            }
            if (cols > std::numeric_limits<size_t>::max() / dimension)
            {
                throw std::overflow_error(
                    "BufferArena: trailing shape product overflows for graph buffer '" +
                    descriptor.name + "'");
            }
            cols *= dimension;
        }

        if (rows > std::numeric_limits<size_t>::max() / cols)
        {
            throw std::overflow_error(
                "BufferArena: element count overflows for graph buffer '" +
                descriptor.name + "'");
        }

        if (!registerBuffer(id, rows, cols, bufferTensorTypeToStr(descriptor.tensor_type), descriptor.device))
            return false;
        buffers_[bufferIdSlotIndex(id)].device_only_type = deviceOnly;
        return true;
    }

    bool BufferArena::registerExternalBuffer(BufferId id, ITensor *tensor)
    {
        const size_t idx = ensureSlotForRegistration(id);
        if (idx == static_cast<size_t>(-1))
            return false;

        auto &b = buffers_[idx];
        if (b.registered)
        {
            LOG_WARN("BufferArena: buffer " << bufferName(id) << " already registered");
            return false;
        }

        b.registered = true;
        b.external_tensor = tensor;
        if (tensor)
        {
            b.rows = tensor->rows();
            b.cols = tensor->cols();
            // External buffers start as HOST-authoritative (weights loaded on CPU)
            b.coherence.authority = CoherenceState::HOST;
        }
        return true;
    }

    bool BufferArena::registerExternalBuffer(BufferId id, std::shared_ptr<TensorBase> tensor)
    {
        const size_t index = ensureSlotForRegistration(id);
        if (index == static_cast<size_t>(-1) || buffers_[index].registered || !tensor || tensor->is_view() ||
            tensor->transferStorageOwner() != tensor.get() || !tensor->size_bytes())
            return false;
        // No slot is published until every potentially throwing metadata read
        // completes. A failed registration cannot leave a dangling raw root.
        const auto rows = tensor->rows();
        const auto cols = tensor->cols();
        const auto coherence=retainedRootCoherence(*tensor);
        const auto current=tensor->current_device();
        const auto home=current && current->is_valid()?*current:DeviceId::cpu();
        auto &entry = buffers_[index];
        entry.retained_external = std::move(tensor);
        entry.external_tensor = entry.retained_external.get();
        entry.rows = rows;
        entry.cols = cols;
        entry.coherence = coherence; // Initial metadata only; live retained-root views always project the tensor.
        entry.home_device = home;
        entry.registered = true;
        return true;
    }

    bool BufferArena::bindExternalBuffer(BufferId id, ITensor *tensor)
    {
        const size_t idx = ensureSlotForRegistration(id);
        if (idx == static_cast<size_t>(-1) || !tensor)
            return false;

        auto &b = buffers_[idx];
        if (b.retained_external)
        {
            LOG_WARN("BufferArena: cannot rebind retained original external root " << bufferName(id));
            return false;
        }
        if (b.owned_tensor || (b.registered && !b.external_tensor))
        {
            LOG_WARN("BufferArena: cannot bind external tensor over arena-owned buffer "
                     << bufferName(id));
            return false;
        }

        b.registered = true;
        b.external_tensor = tensor;
        b.rows = tensor->rows();
        b.cols = tensor->cols();
        b.dtype = nullptr;
        b.coherence = {};
        if (auto *base = dynamic_cast<TensorBase *>(tensor);
            base && base->debugName().empty())
        {
            base->setDebugName(bufferName(id));
        }
        return true;
    }

    void BufferArena::registerAlias(BufferId a, BufferId b)
    {
        const size_t idx_a = ensureSlotForRegistration(a);
        const size_t idx_b = ensureSlotForRegistration(b);
        assert(idx_a < buffers_.size() && idx_b < buffers_.size());

        auto &ba = buffers_[idx_a];
        auto &bb = buffers_[idx_b];

        // Assign to same alias group
        if (ba.alias_group >= 0 && bb.alias_group >= 0)
        {
            // Both already in groups — merge by rewriting all of b's group to a's
            int old_group = bb.alias_group;
            int new_group = ba.alias_group;
            for (auto &buf : buffers_)
            {
                if (buf.alias_group == old_group)
                    buf.alias_group = new_group;
            }
        }
        else if (ba.alias_group >= 0)
        {
            bb.alias_group = ba.alias_group;
        }
        else if (bb.alias_group >= 0)
        {
            ba.alias_group = bb.alias_group;
        }
        else
        {
            // Neither in a group — create new
            int g = next_alias_group_++;
            ba.alias_group = g;
            bb.alias_group = g;
        }
    }

    // =========================================================================
    // Tensor creation helper
    // =========================================================================

    /// Map BufferId to buffer name string.
    static const char *bufferIdToBufferName(BufferId id)
    {
        switch (id)
        {
        case BufferId::ATTN_PROJ:
            return "attn_proj";
        case BufferId::FFN_OUTPUT:
            return "ffn_output";
        case BufferId::HIDDEN_STATE:
            return "current_hidden";
        case BufferId::LOGITS:
            return "logits";
        case BufferId::ALL_POSITION_LOGITS:
            return "all_position_logits";
        case BufferId::ALL_POSITION_LOGITS_LOCAL:
            return "all_position_logits_local";
        default:
            return nullptr;
        }
    }

    /// Map buffer name string (from BufferDescriptor/BufferNames) to BufferId.
    /// Returns BufferId::_COUNT if no mapping exists.
    BufferId BufferArena::bufferNameToId(const std::string &name)
    {
        // Layer-level activation buffers
        if (name == "residual")
            return BufferId::RESIDUAL;
        if (name == "normalized")
            return BufferId::NORMALIZED;
        if (name == "Q")
            return BufferId::Q_PROJ;
        if (name == "K")
            return BufferId::K_PROJ;
        if (name == "V")
            return BufferId::V_PROJ;
        if (name == "K_full_prefill")
            return BufferId::K_FULL_PREFILL;
        if (name == "V_full_prefill")
            return BufferId::V_FULL_PREFILL;
        if (name == "attn_output")
            return BufferId::ATTN_OUTPUT;
        if (name == "attn_proj")
            return BufferId::ATTN_PROJ;
        if (name == "workspace_scores")
            return BufferId::ATTN_SCORES_WORKSPACE;
        if (name == "workspace_context")
            return BufferId::ATTN_CONTEXT_WORKSPACE;
        if (name == "workspace_mask")
            return BufferId::GEMM_WORKSPACE; // reuse for mask
        if (name == "lm_head_input_row")
            return BufferId::LM_HEAD_INPUT_ROW;
        if (name == "lm_head_input_rows")
            return BufferId::LM_HEAD_INPUT_ROWS;
        if (name == "gate")
            return BufferId::GATE_PROJ;
        if (name == "up")
            return BufferId::UP_PROJ;
        if (name == "ffn_output")
            return BufferId::FFN_OUTPUT;
        if (name == "Q_rope")
            return BufferId::Q_ROPE;
        if (name == "K_rope")
            return BufferId::K_ROPE;
        if (name == "V_dequant")
            return BufferId::V_DEQUANT;
        if (name == "all_position_logits")
            return BufferId::ALL_POSITION_LOGITS;
        if (name == "all_position_logits_local")
            return BufferId::ALL_POSITION_LOGITS_LOCAL;

        // GDN (Gated Delta Network) buffers
        if (name == "gdn_qkv")
            return BufferId::GDN_QKV;
        if (name == "gdn_prepared_qk")
            return BufferId::GDN_PREPARED_QK;
        if (name == "gdn_recurrence_in")
            return BufferId::GDN_RECURRENCE_IN;
        if (name == "gdn_z")
            return BufferId::GDN_Z;
        if (name == "gdn_alpha")
            return BufferId::GDN_ALPHA;
        if (name == "gdn_beta")
            return BufferId::GDN_BETA;

        // FA (Full Attention) extended buffers
        if (name == "fa_q_raw")
            return BufferId::FA_Q_RAW;

        // MoE identities belong to the shared arena boundary so metadata-only
        // admission and model graph registration resolve the same schema.
        if (name == "moe_expert_indices")
            return BufferId::MOE_EXPERT_INDICES;
        if (name == "moe_expert_weights")
            return BufferId::MOE_EXPERT_WEIGHTS;
        if (name == "moe_combined_output")
            return BufferId::MOE_COMBINED_OUTPUT;
        if (name == "moe_canonical_route_contributions")
            return BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
        if (name == "moe_shared_expert_output")
            return BufferId::MOE_SHARED_EXPERT_OUTPUT;
        if (name == "moe_gate_scratch")
            return BufferId::MOE_GATE_SCRATCH;
        if (name == "moe_up_scratch")
            return BufferId::MOE_UP_SCRATCH;
        if (name == "fa_gate")
            return BufferId::FA_GATE;

        // Model-level buffers
        if (name == "current_hidden" || name == "hidden")
            return BufferId::HIDDEN_STATE;
        if (name == "logits")
            return BufferId::LOGITS;
        if (name == "logits_local")
            return BufferId::LOGITS_LOCAL;

        // Prefix cache staging buffers
        if (name == "prefix_k_staging")
            return BufferId::PREFIX_K_STAGING;
        if (name == "prefix_v_staging")
            return BufferId::PREFIX_V_STAGING;
        if (name == "prefix_hybrid_state_staging")
            return BufferId::PREFIX_HYBRID_STATE_STAGING;
        if (name == "prefix_mtp_k_staging")
            return BufferId::PREFIX_MTP_K_STAGING;
        if (name == "prefix_mtp_v_staging")
            return BufferId::PREFIX_MTP_V_STAGING;
        if (name == "prefix_terminal_hidden")
            return BufferId::PREFIX_TERMINAL_HIDDEN;
        if (name == "prefix_terminal_logits")
            return BufferId::PREFIX_TERMINAL_LOGITS;

        // MTP sidecar graph buffers
        if (name == "mtp_embedding")
            return BufferId::MTP_EMBEDDING;
        if (name == "mtp_norm_hidden")
            return BufferId::MTP_NORM_HIDDEN;
        if (name == "mtp_norm_embedding")
            return BufferId::MTP_NORM_EMBEDDING;
        if (name == "mtp_concat")
            return BufferId::MTP_CONCAT;
        if (name == "mtp_projected")
            return BufferId::MTP_PROJECTED;
        if (name == "mtp_hidden")
            return BufferId::MTP_HIDDEN;
        if (name == "mtp_q")
            return BufferId::MTP_Q_PROJ;
        if (name == "mtp_k")
            return BufferId::MTP_K_PROJ;
        if (name == "mtp_v")
            return BufferId::MTP_V_PROJ;
        if (name == "mtp_k_full_prefill")
            return BufferId::MTP_K_FULL_PREFILL;
        if (name == "mtp_v_full_prefill")
            return BufferId::MTP_V_FULL_PREFILL;
        if (name == "mtp_q_raw")
            return BufferId::MTP_FA_Q_RAW;
        if (name == "mtp_q_gate")
            return BufferId::MTP_FA_GATE;
        if (name == "mtp_q_rope")
            return BufferId::MTP_Q_ROPE;
        if (name == "mtp_k_rope")
            return BufferId::MTP_K_ROPE;
        if (name == "mtp_attn_output")
            return BufferId::MTP_ATTN_OUTPUT;
        if (name == "mtp_attn_proj")
            return BufferId::MTP_ATTN_PROJ;
        if (name == "mtp_gate")
            return BufferId::MTP_GATE_PROJ;
        if (name == "mtp_up")
            return BufferId::MTP_UP_PROJ;
        if (name == "mtp_ffn_output")
            return BufferId::MTP_FFN_OUTPUT;
        if (name == "mtp_logits")
            return BufferId::MTP_LOGITS;
        if (name == "mtp_logits_gathered")
            return BufferId::MTP_LOGITS_GATHERED;

        return BufferId::_COUNT; // sentinel: no mapping
    }

    /// Convert BufferTensorType enum to dtype string for registerBuffer().
    const char *BufferArena::bufferTensorTypeToStr(BufferTensorType type)
    {
        switch (type)
        {
        case BufferTensorType::FP32:
            return "FP32";
        case BufferTensorType::FP16:
            return "FP16";
        case BufferTensorType::BF16:
            return "BF16";
        case BufferTensorType::Q8_1:
            return "Q8_1";
        case BufferTensorType::Q8_0:
            return "Q8_0";
        case BufferTensorType::Q16_1:
            return "Q16_1";
        case BufferTensorType::INT32:
            return "INT32";
        default:
            return "FP32"; // safe default
        }
    }

    std::unique_ptr<TensorBase> BufferArena::createTensorForBuffer(
        const ManagedBuffer &b, BufferId id) const
    {
        std::vector<size_t> shape{b.rows, b.cols};
        if (b.home_device.is_cpu())
        {
            if (!b.dtype)
                throw std::invalid_argument("BufferArena CPU root requires an explicit native dtype");
            const CPUTensorStorageDeclaration declaration(b.rows,b.cols,
                CPUTensorStorageDeclaration::requireDtype(b.dtype),
                PhysicalMemoryOwner::ActivationArena,b.home_device);
            return declaration.materialize(config_.physical_memory_authority,config_.factory);
        }

        const std::string dtype = b.dtype ? std::string(b.dtype) : "FP32";
        const bool is_fp32 = dtype == "FP32";

        // ── Factory-based allocation (NUMA-aware, dtype-aware) ──────────
        if (config_.factory)
        {
            // Dispatch by dtype string
            if (is_fp32)
            {
                return config_.factory->createFP32(shape, b.home_device);
            }
            else if (dtype == "FP16")
            {
                return config_.factory->createFP16(shape);
            }
            else if (dtype == "BF16")
            {
                return config_.factory->createBF16(shape);
            }
            else if (dtype == "Q8_1")
            {
                return config_.factory->createQ8_1(shape, b.home_device);
            }
            else if (dtype == "Q16_1")
            {
                return config_.factory->createQ16_1(shape, b.home_device);
            }
            else if (dtype == "INT32")
            {
                return config_.factory->createINT32(shape);
            }
            else
            {
                LOG_DEBUG("[BufferArena] Unknown dtype '" << dtype
                                                          << "' for " << bufferName(id)
                                                          << ", defaulting to FP32");
                return config_.factory->createFP32(shape, b.home_device);
            }
        }

        // ── Fallback: direct FP32 construction (no factory, no NUMA) ────
        return std::make_unique<FP32Tensor>(shape, b.home_device);
    }

    // =========================================================================
    // Allocation
    // =========================================================================

    bool BufferArena::allocate()
    {
        if (allocated_)
        {
            LOG_WARN("BufferArena: already allocated");
            return false;
        }

        stats_.reset();

        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            auto &b = buffers_[i];
            if (!b.registered)
                continue;
            if (b.external_tensor)
                continue; // External — already has storage
            if (b.owned_tensor)
                continue; // Should not happen

            auto bid = slotIndexToBufferId(i);
            // Native CPU constructors adopt backing-owned leases; ordinary
            // shared ownership now preserves the exact physical owner naturally.
            std::shared_ptr<TensorBase> tensor;
            try
            {
                if (b.device_only_type)
                    tensor = TransferEngine::declareGPUActivationRoot({b.rows, b.cols}, *b.device_only_type,
                        b.home_device, config_.physical_memory_authority);
                else
                    tensor.reset(createTensorForBuffer(b,bid).release());
            }
            catch (const std::exception &error)
            {
                // Name the exact graph buffer whose materialization failed (a
                // physical admission failure must identify which declared
                // owner exceeded its BOM), then rethrow the original exception
                // unchanged so callers still observe its exact type.
                LOG_ERROR("[BufferArena] Materializing buffer '" << bufferName(bid) << "' rows=" << b.rows
                          << " cols=" << b.cols << " dtype=" << (b.dtype ? b.dtype : "?")
                          << " device=" << b.home_device.toString() << " failed: " << error.what());
                throw;
            }
            if (!tensor)
            {
                LOG_ERROR("[BufferArena] Failed to allocate buffer '"
                          << bufferName(bid) << "'");
                return false;
            }
            if (b.home_device.is_gpu() && tensor->isMapped())
            {
                throw std::logic_error(
                    "BufferArena: owned GPU graph buffer '" +
                    std::string(bufferName(bid)) +
                    "' resolved to mapped host storage; graph activations must "
                    "remain device-local and mapped transport pages must be "
                    "declared through TransferEngine");
            }

            size_t bytes = tensor->size_bytes();
            stats_.total_buffers++;
            stats_.total_bytes += bytes;

            b.owned_tensor = tensor;
            b.coherence.authority = CoherenceState::UNINITIALIZED;
            if (b.owned_tensor->debugName().empty())
                b.owned_tensor->setDebugName(bufferName(bid));
        }

        allocated_ = true;

        LOG_TRACE("[BufferArena] Allocated " << stats_.total_buffers << " buffers, "
                                             << (stats_.total_bytes / 1024.0 / 1024.0) << " MB total");
        return true;
    }

    void BufferArena::logAllocationSummary() const
    {
        if (!allocated_)
            return;

        // Collect registered buffers, sorted by size descending
        struct BufInfo
        {
            const char *name;
            size_t rows;
            size_t cols;
            const char *dtype;
            size_t bytes;
            std::string device;
            const char *ownership;
        };
        std::vector<BufInfo> infos;
        infos.reserve(stats_.total_buffers);

        size_t owned_bytes = 0;
        size_t external_bytes = 0;
        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            const auto &b = buffers_[i];
            if (!b.registered)
                continue;
            auto bid = slotIndexToBufferId(i);
            size_t bytes = 0;
            if (b.owned_tensor)
            {
                bytes = b.owned_tensor->size_bytes();
                owned_bytes += bytes;
            }
            else if (b.external_tensor)
            {
                bytes = b.external_tensor->size_bytes();
                external_bytes += bytes;
            }

            std::string device = b.home_device.is_valid() ? b.home_device.toString() : "CPU";
            if (auto *tensor = b.tensorBase())
            {
                if (auto current = tensor->current_device())
                    device = current->toString();
            }

            infos.push_back({bufferName(bid), b.rows, b.cols,
                             b.dtype ? b.dtype : "ext", bytes, device,
                             b.owned_tensor ? "arena" : "external"});
        }

        std::sort(infos.begin(), infos.end(),
                  [](const BufInfo &a, const BufInfo &b)
                  { return a.bytes > b.bytes; });

        if (vramBomEnabled())
        {
            logVramBomLine(
                "arena_summary",
                "buffers=" + std::to_string(infos.size()) +
                    " owned_bytes=" + std::to_string(owned_bytes) +
                    " owned_mib=" + vramBomMiB(owned_bytes) +
                    " external_bytes=" + std::to_string(external_bytes) +
                    " external_mib=" + vramBomMiB(external_bytes) +
                    " total_bytes=" + std::to_string(owned_bytes + external_bytes) +
                    " total_mib=" + vramBomMiB(owned_bytes + external_bytes));

            for (const auto &info : infos)
            {
                logVramBomLine(
                    "arena_buffer",
                    "device=" + info.device +
                        " name=" + info.name +
                        " ownership=" + info.ownership +
                        " rows=" + std::to_string(info.rows) +
                        " cols=" + std::to_string(info.cols) +
                        " dtype=" + info.dtype +
                        " " + vramBomBytes(info.bytes));
            }
        }

        // Find max name length for alignment
        size_t max_name = 6; // "Buffer" header
        for (const auto &info : infos)
            max_name = std::max(max_name, std::strlen(info.name));

        // Log header + each buffer
        std::ostringstream summary;
        summary << "Activation buffer allocation plan (" << infos.size() << " buffers, "
                << std::fixed << std::setprecision(1)
                << (stats_.total_bytes / (1024.0 * 1024.0)) << " MB total):\n";

        // Header
        summary << "  " << std::left << std::setw(static_cast<int>(max_name + 2)) << "Buffer"
                << std::right << std::setw(14) << "Shape"
                << std::setw(8) << "Dtype"
                << std::setw(12) << "Size (MB)"
                << "\n";
        summary << "  " << std::string(max_name + 2 + 14 + 8 + 12, '-') << "\n";

        // Rows
        for (const auto &info : infos)
        {
            std::string shape_str = std::to_string(info.rows) + "x" + std::to_string(info.cols);
            double mb = info.bytes / (1024.0 * 1024.0);
            summary << "  " << std::left << std::setw(static_cast<int>(max_name + 2)) << info.name
                    << std::right << std::setw(14) << shape_str
                    << std::setw(8) << info.dtype
                    << std::setw(12) << std::fixed << std::setprecision(1) << mb
                    << "\n";
        }

        LOG_TRACE("[BufferArena] " << summary.str());
        LOG_DEBUG("[BufferArena] " << allocationAddressMap());
    }

    std::string BufferArena::allocationAddressMap() const
    {
        if (!allocated_)
            return {};

        struct AddressInfo
        {
            const char *name = nullptr;
            size_t rows = 0;
            size_t cols = 0;
            const char *dtype = nullptr;
            size_t bytes = 0;
            std::string device;
            const char *address_space = nullptr;
            const char *ownership = nullptr;
            int alias_group = -1;
            uintptr_t begin = 0;
            uintptr_t end = 0;
            bool bound = false;
        };

        std::vector<AddressInfo> infos;
        infos.reserve(registeredCount());
        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            const auto &b = buffers_[i];
            if (!b.registered)
                continue;

            ITensor *tensor = b.tensor();
            const void *address = tensor ? tensor->gpu_data_ptr() : nullptr;
            const bool device_address = address != nullptr;
            if (!address && tensor)
                address = tensor->raw_data();

            std::string device = "CPU";
            if (auto *base = b.tensorBase())
            {
                if (const auto current = base->current_device();
                    current.has_value())
                {
                    device = current->toString();
                }
                else if (device_address && b.home_device.is_valid())
                {
                    device = b.home_device.toString();
                }
            }
            else if (device_address && b.home_device.is_valid())
            {
                device = b.home_device.toString();
            }

            const uintptr_t begin = reinterpret_cast<uintptr_t>(address);
            const size_t bytes = tensor ? tensor->size_bytes() : 0;
            const uintptr_t end =
                address && bytes <= std::numeric_limits<uintptr_t>::max() - begin
                    ? begin + bytes
                    : begin;
            infos.push_back(AddressInfo{
                .name = bufferName(slotIndexToBufferId(i)),
                .rows = b.rows,
                .cols = b.cols,
                .dtype = b.dtype ? b.dtype : "ext",
                .bytes = bytes,
                .device = std::move(device),
                .address_space = device_address ? "device" : "host",
                .ownership = b.owned_tensor ? "arena" : "external",
                .alias_group = b.alias_group,
                .begin = begin,
                .end = end,
                .bound = address != nullptr});
        }

        std::sort(
            infos.begin(),
            infos.end(),
            [](const AddressInfo &lhs, const AddressInfo &rhs)
            {
                if (lhs.device != rhs.device)
                    return lhs.device < rhs.device;
                if (lhs.bound != rhs.bound)
                    return lhs.bound > rhs.bound;
                if (lhs.begin != rhs.begin)
                    return lhs.begin < rhs.begin;
                if (lhs.end != rhs.end)
                    return lhs.end < rhs.end;
                return std::strcmp(lhs.name, rhs.name) < 0;
            });

        std::ostringstream output;
        output << "Allocation address map (half-open ranges; sorted per device):\n";
        std::string previous_device;
        uintptr_t previous_end = 0;
        bool have_previous = false;
        for (const auto &info : infos)
        {
            if (info.device != previous_device)
            {
                previous_device = info.device;
                previous_end = 0;
                have_previous = false;
                output << "  device=" << info.device << '\n';
            }

            output << "    name=" << info.name
                   << " ownership=" << info.ownership
                   << " space=" << info.address_space
                   << " shape=" << info.rows << 'x' << info.cols
                   << " dtype=" << info.dtype
                   << " bytes=" << info.bytes
                   << " alias_group=" << info.alias_group;
            if (!info.bound)
            {
                output << " range=[unbound] relation=unbound\n";
                continue;
            }

            output << " range=[0x" << std::hex << info.begin
                   << ",0x" << info.end << ')' << std::dec;
            if (!have_previous)
            {
                output << " relation=first";
            }
            else if (info.begin < previous_end)
            {
                output << " relation=overlap overlap_bytes="
                       << (previous_end - info.begin);
            }
            else
            {
                const uintptr_t gap = info.begin - previous_end;
                output << (gap == 0 ? " relation=adjacent"
                                    : " relation=gap")
                       << " gap_bytes=" << gap;
            }
            output << '\n';
            previous_end = std::max(previous_end, info.end);
            have_previous = true;
        }
        return output.str();
    }

    // =========================================================================
    // Runtime coherence
    // =========================================================================

    bool BufferArena::allocateDeviceStorage(BufferId id, DeviceId target)
    {
        auto &b = buf(id);
        TransferEngine::allocateDeviceStorage(b.tensorBase(), target);
        return true;
    }

    bool BufferArena::prepareForRead(BufferId id, DeviceId target, void *stream)
    {
        auto &b = buf(id);
        if(b.retained_external)
        {
            auto projection=retainedRootCoherence(*b.retained_external);
            return CoherenceTracker::prepareForRead(b.tensorBase(),projection,target,stream);
        }
        return CoherenceTracker::prepareForRead(b.tensorBase(), b.coherence, target, stream);
    }

    bool BufferArena::prepareForWrite(BufferId id, DeviceId target, void *stream)
    {
        auto &b = buf(id);
        if(b.retained_external)
        {
            auto projection=retainedRootCoherence(*b.retained_external);
            return CoherenceTracker::prepareForWrite(b.tensorBase(),projection,target,stream);
        }
        return CoherenceTracker::prepareForWrite(b.tensorBase(), b.coherence, target, stream);
    }

    void BufferArena::markWritten(BufferId id, DeviceId device, void *stream)
    {
        auto &b = buf(id);
        if(b.retained_external)
        {
            auto projection=retainedRootCoherence(*b.retained_external);
            CoherenceTracker::markWrittenWithEvent(b.tensorBase(),projection,device,stream);
            return;
        }
        CoherenceTracker::markWrittenWithEvent(b.tensorBase(), b.coherence, device, stream);
    }

    void BufferArena::markWrittenFlagsOnly(BufferId id, DeviceId device)
    {
        auto &b = buf(id);
        if(b.retained_external)
        {
            auto projection=retainedRootCoherence(*b.retained_external);
            CoherenceTracker::markWrittenFlagsOnly(b.tensorBase(),projection,device);
            return;
        }
        CoherenceTracker::markWrittenFlagsOnly(b.tensorBase(), b.coherence, device);
    }

    // =========================================================================
    // Borrow tracking
    // =========================================================================

    void BufferArena::acquireReadBorrow(BufferId id)
    {
#ifndef NDEBUG
        validateBorrowSafe(id, BufferAccess::READ);
#endif
        buf(id).active_read_borrows++;
    }

    void BufferArena::acquireWriteBorrow(BufferId id)
    {
#ifndef NDEBUG
        validateBorrowSafe(id, BufferAccess::WRITE);
#endif
        buf(id).active_write_borrow = true;
    }

    void BufferArena::releaseReadBorrow(BufferId id)
    {
        auto &b = buf(id);
        assert(b.active_read_borrows > 0 && "Releasing read borrow that wasn't acquired");
        b.active_read_borrows--;
    }

    void BufferArena::releaseWriteBorrow(BufferId id)
    {
        auto &b = buf(id);
        assert(b.active_write_borrow && "Releasing write borrow that wasn't acquired");
        b.active_write_borrow = false;
    }

    bool BufferArena::validateNoBorrowsActive() const
    {
        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            const auto &b = buffers_[i];
            if (!b.registered)
                continue;
            if (b.active_read_borrows > 0 || b.active_write_borrow)
            {
                LOG_ERROR("BufferArena: buffer " << bufferName(slotIndexToBufferId(i))
                                                 << " has active borrows (read=" << b.active_read_borrows
                                                 << " write=" << b.active_write_borrow << ")");
                return false;
            }
        }
        return true;
    }

    void BufferArena::validateBorrowSafe(BufferId id, BufferAccess access) const
    {
        const size_t idx = bufferIdSlotIndex(id);
        const auto &b = buffers_[idx];

        if (access == BufferAccess::READ)
        {
            // Read borrows can coexist with other reads, but not with writes
            if (b.active_write_borrow)
            {
                LOG_ERROR("BufferArena: READ borrow on " << bufferName(id)
                                                         << " while WRITE borrow is active");
                assert(false && "active write borrow conflicts with read borrow");
            }
            // Check alias group for write borrows
            if (b.alias_group >= 0 && aliasGroupHasWriteBorrow(b.alias_group, id))
            {
                LOG_ERROR("BufferArena: READ borrow on " << bufferName(id)
                                                         << " while aliased buffer has WRITE borrow");
                assert(false && "aliased buffer has active write borrow");
            }
        }
        else
        {
            // Write borrows conflict with everything
            if (b.active_read_borrows > 0)
            {
                LOG_ERROR("BufferArena: WRITE borrow on " << bufferName(id)
                                                          << " while " << b.active_read_borrows
                                                          << " READ borrows are active");
                assert(false && "active read borrow conflicts with write borrow");
            }
            if (b.active_write_borrow)
            {
                LOG_ERROR("BufferArena: WRITE borrow on " << bufferName(id)
                                                          << " while another WRITE borrow is active");
                assert(false && "double write borrow");
            }
            // Check alias group for any borrows
            if (b.alias_group >= 0 && aliasGroupHasAnyBorrow(b.alias_group, id))
            {
                LOG_ERROR("BufferArena: WRITE borrow on " << bufferName(id)
                                                          << " while aliased buffer has active borrow");
                assert(false && "aliased buffer has active borrow conflicts with write");
            }
        }
    }

    bool BufferArena::aliasGroupHasWriteBorrow(int group, BufferId exclude) const
    {
        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            if (slotIndexToBufferId(i) == exclude)
                continue;
            const auto &b = buffers_[i];
            if (b.registered && b.alias_group == group && b.active_write_borrow)
                return true;
        }
        return false;
    }

    bool BufferArena::aliasGroupHasAnyBorrow(int group, BufferId exclude) const
    {
        for (size_t i = 0; i < buffers_.size(); ++i)
        {
            if (slotIndexToBufferId(i) == exclude)
                continue;
            const auto &b = buffers_[i];
            if (b.registered && b.alias_group == group &&
                (b.active_read_borrows > 0 || b.active_write_borrow))
                return true;
        }
        return false;
    }

    // =========================================================================
    // Buffer access
    // =========================================================================

    void BufferArena::requireAccountedGPUActivationRoot(BufferId id, DeviceId device) const
    {
        const auto *root = dynamic_cast<const TensorBase *>(getTensor(id));
        if (!root || !config_.physical_memory_authority || !device.is_gpu())
            throw std::invalid_argument("Arena interval requires an admitted GPU root and its original authority");
        TransferEngine::instance().requireGPUActivationRoot(*root, *config_.physical_memory_authority, device);
    }

    ITensor *BufferArena::getTensor(BufferId id) const
    {
        if (!isRegistered(id))
            return nullptr;
        return buf(id).tensor();
    }

    std::shared_ptr<TensorBase> BufferArena::getSharedTensor(BufferId id) const
    {
        if (!isRegistered(id))
            return nullptr;
        const auto &entry = buf(id);
        return entry.owned_tensor ? entry.owned_tensor : entry.retained_external;
    }

    void *BufferArena::getDevicePtr(BufferId id, DeviceId target) const
    {
        const auto &b = buf(id);
        auto *t = b.tensorBase();
        if (!t)
            return nullptr;

        if (target.is_gpu())
        {
            return t->gpu_data_ptr();
        }
        else
        {
            // raw_data() is the public const accessor for host memory
            return const_cast<void *>(t->raw_data());
        }
    }

    size_t BufferArena::getRows(BufferId id) const
    {
        return buf(id).rows;
    }

    size_t BufferArena::getCols(BufferId id) const
    {
        return buf(id).cols;
    }

    // =========================================================================
    // Introspection
    // =========================================================================

    CoherenceState BufferArena::getCoherenceState(BufferId id) const
    {
        const auto &entry=buf(id);
        return entry.retained_external?retainedRootCoherence(*entry.retained_external):entry.coherence;
    }

    bool BufferArena::isRegistered(BufferId id) const
    {
        const size_t idx = bufferIdSlotIndex(id);
        if (idx >= buffers_.size())
            return false;
        return buffers_[idx].registered;
    }

    size_t BufferArena::registeredCount() const
    {
        size_t count = 0;
        for (const auto &b : buffers_)
        {
            if (b.registered)
                ++count;
        }
        return count;
    }

} // namespace llaminar2
