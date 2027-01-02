/**
 * @file CPURingKVCache.cpp
 * @brief Implementation of the ring-buffer KV cache for CPU-side transformer attention.
 *
 * This file contains all template method implementations for CPURingKVCache,
 * as well as the non-template factory functions. The template is explicitly
 * instantiated at the bottom of this file for all supported precisions.
 *
 * ## Key Concepts
 *
 * - **Ring buffer**: A fixed-size circular buffer where `head` points to the
 *   oldest token and `size` tracks the count of valid tokens. When full,
 *   new tokens overwrite the oldest.
 *
 * - **POSITION_MAJOR layout**: Each row = one token position, columns = all
 *   heads concatenated (`n_kv_heads * head_dim`). Simple row-level memcpy
 *   for append.
 *
 * - **HEAD_MAJOR layout**: Memory organized as `[head][position][head_dim]`.
 *   Requires per-head scatter/gather on append, but attention kernels can
 *   access each head's data contiguously.
 *
 * - **Quantized formats**: Q8_1 and Q16_1 store data as blocks rather than
 *   individual elements, so copy sizes are computed in terms of
 *   `blocks_per_row * sizeof(Block)` rather than `cols * sizeof(float)`.
 */

#include "CPURingKVCache.h"

#include "../kvcache/KVCacheLogicalBlockCodec.h"
#include "../kvcache/KVRingAppendPlan.h"
#include "../common/KVHadamardQ81Contract.h"
#include "attention/CPUAttentionKeyQ8.h"
#include "turboquant/TurboQuantQuantizeTQ4.h"
#include "turboquant/TurboQuantQuantizeTQ8.h"
#include "../../tensors/Q16QuantizeSIMD.h"
#include "../../tensors/SIMDHelpers.h"
#include "../../utils/KVCacheProfiler.h"
#include "../../utils/OpenMPUtils.h"
#include "../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cmath>

namespace llaminar2
{

#include "CPURingKVCacheAnchored.inl"
#include "utils/Logger.h"

    namespace
    {
        /**
         * @brief Convert a legacy integer device index to a typed DeviceId.
         *
         * Legacy convention used by older code paths:
         *   - 0 or negative → CPU
         *   - 1 → cuda:0, 2 → cuda:1, etc.
         *
         * @param legacy_idx  Legacy device index.
         * @return Corresponding DeviceId.
         */
        DeviceId deviceIdFromLegacyIndex(int legacy_idx)
        {
            if (legacy_idx <= 0)
            {
                return DeviceId::cpu();
            }
            return DeviceId::cuda(legacy_idx - 1);
        }
    }

    // =========================================================================
    // Constructors
    // =========================================================================
    // All constructors ultimately delegate to the "primary" constructor that
    // takes (n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device).
    // The simpler constructors set local_n_kv_heads = n_kv_heads (no sharding)
    // and then optionally apply per-layer device overrides.
    // =========================================================================

    /**
     * Non-sharded, uniform device constructor.
     * Delegates to the sharded constructor with local_n_kv_heads == n_kv_heads.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    CPURingKVCache<KPrecision, VPrecision>::CPURingKVCache(
        const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int head_dim, DeviceId device,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
        : CPURingKVCache(mpi_ctx, n_layers, batch_size, max_seq_len,
                         n_kv_heads, n_kv_heads, 0, head_dim,
                         device, layout_mode, value_context)
    {
    }

    /**
     * Non-sharded, per-layer device constructor.
     * First delegates to the uniform-device constructor (with CPU as default),
     * then overrides each layer's device from the attention_devices vector
     * and re-initializes layers on their target devices.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    CPURingKVCache<KPrecision, VPrecision>::CPURingKVCache(
        const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int head_dim, const std::vector<int> &attention_devices,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
        : CPURingKVCache(mpi_ctx, n_layers, batch_size, max_seq_len,
                         n_kv_heads, n_kv_heads, 0, head_dim,
                         DeviceId::cpu(), layout_mode, value_context)
    {
        // Only apply per-layer device overrides if enough entries are provided.
        if (attention_devices.size() >= static_cast<size_t>(n_layers_))
        {
            // Convert legacy integer indices to typed DeviceId values.
            for (int i = 0; i < n_layers_; ++i)
            {
                layer_devices_[i] = deviceIdFromLegacyIndex(attention_devices[i]);
            }
            // Re-initialize each layer's tensors on its assigned device.
            // This replaces the CPU tensors allocated by the delegated constructor.
            for (int layer = 0; layer < n_layers_; ++layer)
            {
                initialize_layer(layer, layer_devices_[layer]);
            }
        }
    }

    /**
     * Primary constructor — all other constructors eventually delegate here.
     *
     * Initializes all member variables and pre-allocates K/V tensors for every
     * (layer, sequence) pair. This is where the bulk of the memory allocation
     * happens. For a model with 24 layers, batch_size=1, max_seq_len=2048,
     * and kv_dim=128, this allocates 24 * 2 * 2 = 96 tensors.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    CPURingKVCache<KPrecision, VPrecision>::CPURingKVCache(
        const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int local_n_kv_heads, int kv_head_start,
        int head_dim, DeviceId device,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
        : n_layers_(n_layers), batch_size_(batch_size), max_seq_len_(max_seq_len), n_kv_heads_(n_kv_heads), local_n_kv_heads_(local_n_kv_heads), kv_head_start_(kv_head_start), head_dim_(head_dim), kv_dim_(local_n_kv_heads * head_dim), is_sharded_(local_n_kv_heads != n_kv_heads), layout_mode_(layout_mode), value_context_(value_context)
    {
        // TensorFactory handles device-aware allocation (CPU pinned, CUDA, etc.).
        tensor_factory_ = std::make_unique<TensorFactory>(mpi_ctx);

        // entries_ is a 2D vector: entries_[layer][seq_idx]
        entries_.resize(n_layers_);
        // All layers initially use the same device.
        layer_devices_.resize(n_layers_, device);

        // Pre-allocate K and V tensors for each (layer, sequence) pair.
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            initialize_layer(layer, layer_devices_[layer]);
        }
    }

    /**
     * Sharded, per-layer device constructor.
     * Same as primary but with per-layer device overrides from attention_devices.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    CPURingKVCache<KPrecision, VPrecision>::CPURingKVCache(
        const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int local_n_kv_heads, int kv_head_start,
        int head_dim, const std::vector<int> &attention_devices,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
        : CPURingKVCache(mpi_ctx, n_layers, batch_size, max_seq_len,
                         n_kv_heads, local_n_kv_heads, kv_head_start,
                         head_dim, DeviceId::cpu(), layout_mode, value_context)
    {
        // Apply per-layer device overrides if the vector is large enough.
        if (attention_devices.size() >= static_cast<size_t>(n_layers_))
        {
            for (int i = 0; i < n_layers_; ++i)
            {
                layer_devices_[i] = deviceIdFromLegacyIndex(attention_devices[i]);
            }
            // Re-initialize to allocate tensors on the correct per-layer devices.
            for (int layer = 0; layer < n_layers_; ++layer)
            {
                initialize_layer(layer, layer_devices_[layer]);
            }
        }
    }

    // =========================================================================
    // Private Helpers
    // =========================================================================

    /**
     * @brief Allocate a typed K tensor using compile-time dispatch.
     *
     * Delegates to CPUKVCacheTensor<KPrecision>::allocate().
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    std::shared_ptr<typename CPURingKVCache<KPrecision, VPrecision>::KTensorT> CPURingKVCache<KPrecision, VPrecision>::allocate_k_tensor(
        size_t rows, size_t cols, DeviceId device)
    {
        if constexpr (KPrecision == ActivationPrecision::AQ8)
            return std::make_shared<AttentionKeyQ8Tensor>(max_seq_len_, local_n_kv_heads_,
                                                        head_dim_, kv_layout(), device);
        else
            return detail::CPUKVCacheTensor<KPrecision>::allocate(*tensor_factory_, rows, cols, head_dim_, device);
    }

    /**
     * @brief Allocate a typed V tensor using compile-time dispatch.
     *
     * Delegates to CPUKVCacheTensor<VPrecision>::allocate().
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    std::shared_ptr<typename CPURingKVCache<KPrecision, VPrecision>::VTensorT> CPURingKVCache<KPrecision, VPrecision>::allocate_v_tensor(
        size_t rows, size_t cols, DeviceId device)
    {
        return detail::CPUKVCacheTensor<VPrecision>::allocate(*tensor_factory_, rows, cols, head_dim_, device);
    }

    /**
     * @brief Initialize K/V tensors for all sequences in a given layer.
     *
     * Tensor shape depends on the layout mode:
     *
     *   POSITION_MAJOR: K, V are [max_seq_len, kv_dim]
     *     where kv_dim = local_n_kv_heads * head_dim.
     *     One row per token position, all heads concatenated.
     *
     *   HEAD_MAJOR: K, V are [local_n_kv_heads * max_seq_len, head_dim]
     *     Logically [n_heads][max_seq_len][head_dim] packed into 2D.
     *     Each head's positions are contiguous for efficient per-head access.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    void CPURingKVCache<KPrecision, VPrecision>::initialize_layer(int layer, DeviceId device)
    {
        entries_[layer].resize(batch_size_);
        for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
        {
            auto &entry = entries_[layer][seq_idx];
            if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
            {
                // HEAD_MAJOR: rows = n_heads * max_seq_len, cols = head_dim
                entry.K = allocate_k_tensor(local_n_kv_heads_ * max_seq_len_, head_dim_, device);
                entry.V = allocate_v_tensor(local_n_kv_heads_ * max_seq_len_, head_dim_, device);
            }
            else
            {
                // POSITION_MAJOR: rows = max_seq_len, cols = kv_dim
                entry.K = allocate_k_tensor(max_seq_len_, kv_dim_, device);
                entry.V = allocate_v_tensor(max_seq_len_, kv_dim_, device);
            }
            if constexpr (KPrecision == ActivationPrecision::AQ8 &&
                          (VPrecision == ActivationPrecision::TQ4 || VPrecision == ActivationPrecision::TQ8))
            {
                if (!value_context_)
                    throw std::invalid_argument("CPU AQ8/TQ cache requires a model-owned value context");
                // The context is immutable model state, not another live cache ledger.
                entry.V->set_turboquant_context(&value_context_->for_layer(layer));
                entry.value_head_contexts.resize(local_n_kv_heads_);
                entry.V->turboquant_context()->resolve_layer_contexts(local_n_kv_heads_,
                    entry.value_head_contexts.data(), entry.value_head_contexts.size());
            }
            // Ring buffer starts empty.
            entry.head = 0;
            entry.size = 0;
        }
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    qwen4exp::QwenSparseKV CPURingKVCache<KPrecision, VPrecision>::acquireSparseAttentionNativeView(
        int layer, int sequence, const attention::AttentionDeviceParams *rows,
        attention::AttentionKeyCachePolicy policy, void *stream)
    {
        if (layer < 0 || layer >= n_layers_ || sequence < 0 || sequence >= batch_size_ ||
            head_dim_ != 256 || local_n_kv_heads_ < 1 || local_n_kv_heads_ > 2 || rows || stream || policy.transformsOnRead())
            throw std::invalid_argument("CPU selected KV view requires post-RoPE native D256 storage and host ring authority");
        const auto &entry = entries_[layer][sequence];
        const auto bank = [&]<ActivationPrecision Precision>(const auto &tensor, bool is_key) {
            qwen4exp::QwenSparseNativeBank result;
            result.data = tensor->raw_data();
            result.codec = tensor->native_type();
            const auto head_bytes = detail::CPUKVCacheTensor<Precision>::head_bytes(tensor.get(),kv_dim_,head_dim_);
            result.layout = layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR ?
                qwen4exp::QwenSparseNativeLayout::HeadMajor : qwen4exp::QwenSparseNativeLayout::TokenMajor;
            result.token_stride_bytes = layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR ? head_bytes : local_n_kv_heads_ * head_bytes;
            result.head_stride_bytes = layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR ? max_seq_len_ * head_bytes : head_bytes;
            if constexpr (Precision == ActivationPrecision::AQ8)
            {
                result.data = tensor->blocks();
                result.anchor = tensor->anchor().data();
            }
            if constexpr (Precision == ActivationPrecision::Q16_1)
                result.q16_block_size = static_cast<int>(q16_block_size_elements(tensor->q16_block_size()));
            if constexpr (Precision == ActivationPrecision::Q8_1)
            {
                const auto hpol = this->q81HadamardPolicy();
                result.q81_hadamard_basis = is_key ? hpol.k_basis : hpol.v_basis;
                result.q81_hadamard_rotary_dim = is_key ? hpol.rotary_dim : 0;
            }
            if constexpr (Precision == ActivationPrecision::TQ4 || Precision == ActivationPrecision::TQ8)
            {
                if (entry.value_head_contexts.size() != static_cast<std::size_t>(local_n_kv_heads_) ||
                    tensor->turboquant_context() != entry.V->turboquant_context())
                    throw std::invalid_argument("CPU selected TQ view requires construction-bound canonical per-head contexts");
                result.centroids = Precision == ActivationPrecision::TQ4 ? TQ4_CENTROIDS.data() : TQ8_CENTROIDS.data();
                for (int head = 0; head < local_n_kv_heads_; ++head)
                    result.rotations[head] = entry.value_head_contexts[head]->rotation().matrix.data();
            }
            return result;
        };
        return {.keys=bank.template operator()<KPrecision>(entry.K, true),
                .values=bank.template operator()<VPrecision>(entry.V, false),
                .addressing=qwen4exp::QwenSparseKVAddressing::FixedLogicalView,
                .logical_view={entry.head,max_seq_len_}, .key_policy=policy};
    }

    // =========================================================================
    // Token Counting and KV Retrieval
    // =========================================================================

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    int CPURingKVCache<KPrecision, VPrecision>::get_cached_tokens(int layer, int seq_idx) const
    {
        // Bounds check — return 0 for invalid indices rather than crashing.
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return 0;
        }
        return entries_[layer][seq_idx].size;
    }

    /**
     * @brief Mutable KV retrieval.
     *
     * Note: The returned tensors are the full pre-allocated ring buffers.
     * The caller must use `out_kv_len` (or `ring_head()`) to determine
     * which rows contain valid data and where the ring starts.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::get_kv(int layer, int seq_idx,
                                                        ITensor **out_k, ITensor **out_v,
                                                        int *out_kv_len)
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            // On failure, null out all output pointers for safety.
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = 0;
            return false;
        }

        auto &entry = entries_[layer][seq_idx];
        if (out_k)
            *out_k = entry.K.get();
        if (out_v)
            *out_v = entry.V.get();
        if (out_kv_len)
            *out_kv_len = entry.size;
        return true;
    }

    /** @brief Const overload — same logic, const pointers. */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::get_kv(int layer, int seq_idx,
                                                        const ITensor **out_k, const ITensor **out_v,
                                                        int *out_kv_len) const
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = 0;
            return false;
        }

        const auto &entry = entries_[layer][seq_idx];
        if (out_k)
            *out_k = entry.K.get();
        if (out_v)
            *out_v = entry.V.get();
        if (out_kv_len)
            *out_kv_len = entry.size;
        return true;
    }

    // =========================================================================
    // Individual K / V Accessors
    // =========================================================================
    // These are thin wrappers that return the raw K or V tensor pointer.
    // Prefer get_kv() which returns both in one call.

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    ITensor *CPURingKVCache<KPrecision, VPrecision>::get_k(int layer, int seq_idx)
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return nullptr;
        }
        return entries_[layer][seq_idx].K.get();
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    const ITensor *CPURingKVCache<KPrecision, VPrecision>::get_k(int layer, int seq_idx) const
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return nullptr;
        }
        return entries_[layer][seq_idx].K.get();
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    ITensor *CPURingKVCache<KPrecision, VPrecision>::get_v(int layer, int seq_idx)
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return nullptr;
        }
        return entries_[layer][seq_idx].V.get();
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    const ITensor *CPURingKVCache<KPrecision, VPrecision>::get_v(int layer, int seq_idx) const
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return nullptr;
        }
        return entries_[layer][seq_idx].V.get();
    }

    // =========================================================================
    // Explicit State-Lifetime Reset Operations
    // =========================================================================
    // These reset the ring buffer bookkeeping (head and size) WITHOUT freeing
    // the underlying tensor memory. This allows the cache to be reused across
    // inference sessions without reallocation.

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::resetRequestState(
        const StateResetContext &context)
    {
        if (!context.permitsRequestReset() ||
            context.execution_stream || !context.hasReason())
        {
            LOG_ERROR("[CPURingKVCache] Request-state reset requires a named CPU boundary with no GPU stream");
            return false;
        }
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
            {
                entries_[layer][seq_idx].head = 0;
                entries_[layer][seq_idx].size = 0;
            }
        }
        wrap_warned_ = false;
        clearQ81DataWritten();
        if(auto *aux=auxiliaryState())aux->reset({0,2147483647,0,batch_size_},context.execution_stream);
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::resetLayerSequenceState(
        int layer,
        int seq_idx,
        const StateResetContext &context)
    {
        if (!context.permitsLayerSequenceReset() ||
            context.execution_stream || !context.hasReason() ||
            layer < 0 || layer >= n_layers_ ||
            seq_idx < 0 || seq_idx >= batch_size_)
        {
            LOG_ERROR("[CPURingKVCache] Layer/sequence reset has invalid ownership"
                      << " layer=" << layer
                      << " seq_idx=" << seq_idx);
            return false;
        }
        entries_[layer][seq_idx].head = 0;
        entries_[layer][seq_idx].size = 0;
        if(auto *aux=auxiliaryState())aux->reset({modelLayerForAttentionStorage(layer),1,seq_idx,1},context.execution_stream);
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::resetSequenceState(
        int seq_idx,
        const StateResetContext &context)
    {
        if (!context.permitsSequenceReset() ||
            context.execution_stream || !context.hasReason() ||
            seq_idx < 0 || seq_idx >= batch_size_)
        {
            LOG_ERROR("[CPURingKVCache] Sequence-state reset has invalid ownership"
                      << " seq_idx=" << seq_idx);
            return false;
        }
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            entries_[layer][seq_idx].head = 0;
            entries_[layer][seq_idx].size = 0;
        }
        if(auto *aux=auxiliaryState())aux->reset({0,2147483647,seq_idx,1},context.execution_stream);
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::resetLayerState(
        int layer,
        const StateResetContext &context)
    {
        if (!context.permitsLayerReset() ||
            context.execution_stream || !context.hasReason() ||
            layer < 0 || layer >= n_layers_)
        {
            LOG_ERROR("[CPURingKVCache] Layer-state reset has invalid ownership"
                      << " layer=" << layer);
            return false;
        }
        for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
        {
            entries_[layer][seq_idx].head = 0;
            entries_[layer][seq_idx].size = 0;
        }
        if(auto *aux=auxiliaryState())aux->reset({modelLayerForAttentionStorage(layer),1,0,batch_size_},context.execution_stream);
        return true;
    }

    // =========================================================================
    // Append Operations
    // =========================================================================

    /**
     * Convenience overload: infers num_tokens from the K tensor's row count.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::append_kv(int layer, int seq_idx, const TensorBase *new_k, const TensorBase *new_v)
    {
        if (!new_k || !new_v)
        {
            return false;
        }
        return append_kv(layer, seq_idx, new_k, new_v, static_cast<int>(new_k->shape()[0]));
    }

    /**
     * Main append entry point. Validates bounds and types, then delegates
     * to append_kv_impl() for the actual data copy.
     *
     * The dynamic_cast is needed because the public API takes TensorBase*,
     * but the internal append logic needs the concrete typed tensor to access
     * typed_data() for precision-specific memcpy operations.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::append_kv(int layer, int seq_idx, const TensorBase *new_k, const TensorBase *new_v, int num_tokens)
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_ || !new_k || !new_v || num_tokens <= 0)
        {
            return false;
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
        {
            switch (head_dim_)
            {
            case 64: return append_anchored<64>(layer, seq_idx, new_k, new_v, num_tokens);
            case 128: return append_anchored<128>(layer, seq_idx, new_k, new_v, num_tokens);
            case 256: return append_anchored<256>(layer, seq_idx, new_k, new_v, num_tokens);
            default: throw std::invalid_argument("unsupported CPU AQ8 head dimension");
            }
        }

        // Downcast to the concrete tensor types for this cache's K/V precisions.
        const KTensorT *typed_k = dynamic_cast<const KTensorT *>(new_k);
        const VTensorT *typed_v = dynamic_cast<const VTensorT *>(new_v);
        if (!typed_k || !typed_v)
        {
            if constexpr (KPrecision == ActivationPrecision::FP16 && VPrecision == ActivationPrecision::FP16)
                return appendConvertedFP16(layer, seq_idx, *new_k, *new_v, num_tokens,
                    ConvertedAppendGeometry::Ordinary);
            if constexpr (KPrecision == ActivationPrecision::Q16_1 && VPrecision == ActivationPrecision::Q16_1)
                return appendConvertedQ16(layer, seq_idx, *new_k, *new_v, num_tokens,
                    ConvertedAppendGeometry::Ordinary);
            return false;
        }

        return append_kv_impl(layer, seq_idx, typed_k, typed_v, num_tokens);
    }

    /** @copydoc CPURingKVCache::appendConvertedFP16 */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::appendConvertedFP16(
        int layer, int seq_idx, const TensorBase &keys, const TensorBase &values,
        int rows, ConvertedAppendGeometry geometry)
        requires (KPrecision == ActivationPrecision::FP16 && VPrecision == ActivationPrecision::FP16)
    {
        auto &entry = entries_[layer][seq_idx];
        if (!entry.K || !entry.V || &keys == entry.K.get() || &keys == entry.V.get() ||
            &values == entry.K.get() || &values == entry.V.get())
            return false;

        /** @brief Borrowed FP32 producer rows prepared before touching the ring. */
        struct Source
        {
            const float *data;
            bool head_major;
        };

        // Authenticate both sources before taking mutable destination storage.
        const auto prepare = [&](const TensorBase &tensor) -> Source {
            if (tensor.shape().size() != 2)
                return {};
            if (tensor.cols() == static_cast<size_t>(kv_dim_) && tensor.rows() >= static_cast<size_t>(rows))
                return {tensor.fp32_data(), false};
            if (geometry == ConvertedAppendGeometry::Verifier &&
                tensor.cols() == static_cast<size_t>(head_dim_) &&
                tensor.rows() == static_cast<size_t>(local_n_kv_heads_) * rows)
                return {tensor.fp32_data(), true};
            return {};
        };
        const Source k = prepare(keys);
        const Source v = prepare(values);
        if (!k.data || !v.data)
            return false;

        auto *out_k = static_cast<uint16_t *>(entry.K->raw_mutable_data());
        auto *out_v = static_cast<uint16_t *>(entry.V->raw_mutable_data());
        if (!out_k || !out_v)
            return false;

        // Ordinary append historically drops excess source rows before
        // advancing the physical cursor. Verifier append advances as if every
        // serial row were appended, including any overwritten within this call.
        const int skipped = geometry == ConvertedAppendGeometry::Ordinary
            ? std::max(0, rows - max_seq_len_) : 0;
        const KVRingAppendPlan plan(max_seq_len_, entry.head, entry.size, rows - skipped);
        if (plan.overwrittenRows() > 0 && !wrap_warned_)
        {
            LOG_WARN("Context window full (" << max_seq_len_
                                             << " tokens). Sliding window is now overwriting oldest tokens. "
                                             << "Use -c <size> to increase context length.");
            wrap_warned_ = true;
        }

        const auto start = std::chrono::steady_clock::now();
        const auto convert = [&](const Source &source, uint16_t *out, int row, int dest) {
            if (layout_mode_ == KVCacheLayoutMode::POSITION_MAJOR && !source.head_major)
            {
                simd::convert_fp32_to_fp16(source.data + static_cast<size_t>(row) * kv_dim_,
                    out + static_cast<size_t>(dest) * kv_dim_, kv_dim_);
                return;
            }
            for (int head = 0; head < local_n_kv_heads_; ++head)
            {
                const auto src = source.head_major ? static_cast<size_t>(head) * rows + row
                                                     : static_cast<size_t>(row) * local_n_kv_heads_ + head;
                const auto dst = layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR
                    ? static_cast<size_t>(head) * max_seq_len_ + dest
                    : static_cast<size_t>(dest) * local_n_kv_heads_ + head;
                simd::convert_fp32_to_fp16(source.data + src * head_dim_, out + dst * head_dim_, head_dim_);
            }
        };
        const int first = plan.firstRetainedSourceRow();
        for (int i = 0; i < plan.retainedRows(); ++i)
        {
            const int row = first + i;
            const int dest = plan.destination(row);
            convert(k, out_k, row + skipped, dest);
            convert(v, out_v, row + skipped, dest);
        }
        entry.head = plan.headAfter();
        entry.size = plan.sizeAfter();
        KVCacheProfiler::record(KVCacheOpType::CONVERT_TO_FP16,
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count(),
            plan.retainedRows(), static_cast<std::uint64_t>(plan.retainedRows()) * kv_dim_ * 2u * sizeof(uint16_t));
        return true;
    }

    /** @copydoc CPURingKVCache::appendConvertedQ16 */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::appendConvertedQ16(
        int layer, int seq_idx, const TensorBase &keys, const TensorBase &values,
        int rows, ConvertedAppendGeometry geometry)
        requires (KPrecision == ActivationPrecision::Q16_1 && VPrecision == ActivationPrecision::Q16_1)
    {
        auto &entry = entries_[layer][seq_idx];
        if (!entry.K || !entry.V || &keys == entry.K.get() || &keys == entry.V.get() ||
            &values == entry.K.get() || &values == entry.V.get() || rows <= 0)
            return false;

        if (keys.native_type() != TensorType::FP32 || values.native_type() != TensorType::FP32)
            return false;

        const Q16BlockSize block_size = entry.K->q16_block_size();
        if (entry.V->q16_block_size() != block_size)
            return false;

        struct Source
        {
            const float *data = nullptr;
            bool head_major = false;
        };

        const auto prepare = [&](const TensorBase &tensor) -> Source {
            if (tensor.shape().size() != 2)
                return {};
            const bool row_major =
                tensor.cols() == static_cast<size_t>(kv_dim_) &&
                tensor.rows() >= static_cast<size_t>(rows);
            const bool head_major =
                geometry == ConvertedAppendGeometry::Verifier &&
                tensor.cols() == static_cast<size_t>(head_dim_) &&
                tensor.rows() == static_cast<size_t>(local_n_kv_heads_) * static_cast<size_t>(rows);
            if (!row_major && !head_major)
                return {};
            return {tensor.fp32_data(), head_major && !row_major};
        };

        const Source k = prepare(keys);
        const Source v = prepare(values);
        if (!k.data || !v.data)
            return false;

        const size_t block_elements = q16_block_size_elements(block_size);
        if (head_dim_ <= 0 || kv_dim_ <= 0 || local_n_kv_heads_ <= 0)
            return false;
        if (layout_mode_ == KVCacheLayoutMode::POSITION_MAJOR &&
            (k.head_major || v.head_major) &&
            (static_cast<size_t>(head_dim_) % block_elements) != 0)
            return false;

        void *raw_k = entry.K->raw_mutable_data();
        void *raw_v = entry.V->raw_mutable_data();
        if (!raw_k || !raw_v)
            return false;

        const int skipped = geometry == ConvertedAppendGeometry::Ordinary
            ? std::max(0, rows - max_seq_len_) : 0;
        const KVRingAppendPlan plan(max_seq_len_, entry.head, entry.size, rows - skipped);
        if (plan.overwrittenRows() > 0 && !wrap_warned_)
        {
            LOG_WARN("Context window full (" << max_seq_len_
                                             << " tokens). Sliding window is now overwriting oldest tokens. "
                                             << "Use -c <size> to increase context length.");
            wrap_warned_ = true;
        }

        const auto start = std::chrono::steady_clock::now();
        const int first = plan.firstRetainedSourceRow();
        const int retained = plan.retainedRows();
        const ISALevel isa = activeISALevel();
        // Callers inside a retained CPU team (e.g. grouped verifier / MTP0 shifted KV)
        // invoke non-anchored cache append from OMP_SINGLE; never enter nested OpenMP
        // worksharing or OMP_SINGLE when already inside an enclosing parallel region.
        const bool use_parallel = !::llaminar::v2::inLexicalWorkshare() && retained > 2;

        auto dispatch_encode = [&]<typename BlockType>() {
            constexpr size_t kBlockElems = BlockType::BLOCK_SIZE;
            auto *dst_k = static_cast<BlockType *>(raw_k);
            auto *dst_v = static_cast<BlockType *>(raw_v);

            if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
            {
                const size_t blocks_per_head =
                    (static_cast<size_t>(head_dim_) + kBlockElems - 1u) / kBlockElems;
                // Partition (is_v, head, retained_idx) so each thread writes consecutive
                // ring positions within a single head, avoiding false sharing across
                // non-64B-aligned Q16 block boundaries (e.g., 264 B for BLOCK_128).
                const size_t head_span = static_cast<size_t>(retained);
                const size_t bank_span = static_cast<size_t>(local_n_kv_heads_) * head_span;
                const size_t total_tasks = 2u * bank_span;

                auto encode_task = [&](size_t task) noexcept {
                    const bool is_v = task >= bank_span;
                    const size_t bank_task = is_v ? (task - bank_span) : task;
                    const int head = static_cast<int>(bank_task / head_span);
                    const int i = static_cast<int>(bank_task - static_cast<size_t>(head) * head_span);
                    const int plan_row = first + i;
                    const int src_row = plan_row + skipped;
                    const int dst_pos = plan.destination(plan_row);

                    const Source &src = is_v ? v : k;
                    BlockType *dst = is_v ? dst_v : dst_k;
                    const size_t src_head_row = src.head_major
                        ? static_cast<size_t>(head) * static_cast<size_t>(rows) + static_cast<size_t>(src_row)
                        : static_cast<size_t>(src_row) * static_cast<size_t>(local_n_kv_heads_) + static_cast<size_t>(head);
                    const float *src_ptr = src.data + src_head_row * static_cast<size_t>(head_dim_);
                    const size_t dst_block_base =
                        (static_cast<size_t>(head) * static_cast<size_t>(max_seq_len_) +
                         static_cast<size_t>(dst_pos)) * blocks_per_head;

                    for (size_t b = 0; b < blocks_per_head; ++b)
                    {
                        const size_t elem_off = b * kBlockElems;
                        const size_t count = std::min(kBlockElems, static_cast<size_t>(head_dim_) - elem_off);
                        q16_detail::quantizeQ16Block(src_ptr + elem_off, dst[dst_block_base + b], count, isa);
                    }
                };

                if (!use_parallel)
                {
                    for (size_t task = 0; task < total_tasks; ++task)
                        encode_task(task);
                }
                else
                {
                    ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                    for (size_t task = 0; task < total_tasks; ++task)
                        encode_task(task);
                }
            }
            else
            {
                const size_t blocks_per_row =
                    (static_cast<size_t>(kv_dim_) + kBlockElems - 1u) / kBlockElems;
                const size_t blocks_per_head =
                    static_cast<size_t>(head_dim_) / kBlockElems;
                const size_t bank_span = static_cast<size_t>(retained);
                const size_t total_tasks = 2u * bank_span;

                auto encode_row_task = [&](size_t task) noexcept {
                    const bool is_v = task >= bank_span;
                    const int i = static_cast<int>(is_v ? (task - bank_span) : task);
                    const int plan_row = first + i;
                    const int src_row = plan_row + skipped;
                    const int dst_pos = plan.destination(plan_row);

                    const Source &src = is_v ? v : k;
                    BlockType *dst = is_v ? dst_v : dst_k;
                    const size_t dst_block_base = static_cast<size_t>(dst_pos) * blocks_per_row;

                    if (!src.head_major)
                    {
                        const float *src_ptr = src.data + static_cast<size_t>(src_row) * static_cast<size_t>(kv_dim_);
                        for (size_t b = 0; b < blocks_per_row; ++b)
                        {
                            const size_t elem_off = b * kBlockElems;
                            const size_t count = std::min(kBlockElems, static_cast<size_t>(kv_dim_) - elem_off);
                            q16_detail::quantizeQ16Block(src_ptr + elem_off, dst[dst_block_base + b], count, isa);
                        }
                    }
                    else
                    {
                        for (int head = 0; head < local_n_kv_heads_; ++head)
                        {
                            const size_t src_head_row =
                                static_cast<size_t>(head) * static_cast<size_t>(rows) + static_cast<size_t>(src_row);
                            const float *src_ptr = src.data + src_head_row * static_cast<size_t>(head_dim_);
                            const size_t head_dst_base = dst_block_base + static_cast<size_t>(head) * blocks_per_head;
                            for (size_t b = 0; b < blocks_per_head; ++b)
                            {
                                const size_t elem_off = b * kBlockElems;
                                q16_detail::quantizeQ16Block(src_ptr + elem_off, dst[head_dst_base + b], kBlockElems, isa);
                            }
                        }
                    }
                };

                if (!use_parallel)
                {
                    for (size_t task = 0; task < total_tasks; ++task)
                        encode_row_task(task);
                }
                else
                {
                    ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                    for (size_t task = 0; task < total_tasks; ++task)
                        encode_row_task(task);
                }
            }
        };

        switch (block_size)
        {
        case Q16BlockSize::BLOCK_32:
            dispatch_encode.template operator()<Q16_1Block>();
            break;
        case Q16BlockSize::BLOCK_64:
            dispatch_encode.template operator()<Q16_1Block_64>();
            break;
        case Q16BlockSize::BLOCK_128:
            dispatch_encode.template operator()<Q16_1Block_128>();
            break;
        default:
            return false;
        }

        entry.head = plan.headAfter();
        entry.size = plan.sizeAfter();
        const size_t q16_row_bytes =
            detail::CPUKVCacheTensor<ActivationPrecision::Q16_1>::row_bytes(entry.K.get(), kv_dim_, head_dim_);
        KVCacheProfiler::record(
            KVCacheOpType::CONVERT_TO_Q16_1,
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count(),
            static_cast<std::uint64_t>(retained),
            static_cast<std::uint64_t>(retained) * q16_row_bytes * 2u);
        if (geometry == ConvertedAppendGeometry::Verifier)
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_kv_cache_grouped_verifier_append_calls",
                1.0,
                "verifier",
                "cpu",
                {{"k_format", activationPrecisionToString(KPrecision)},
                 {"v_format", activationPrecisionToString(VPrecision)},
                 {"verifier_rows", std::to_string(rows)},
                 {"source_k_layout", k.head_major ? "head_major" : "position_major"},
                 {"source_v_layout", v.head_major ? "head_major" : "position_major"},
                 {"destination_layout", layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR
                                            ? "head_major"
                                            : "position_major"},
                 {"commit_policy", "single_grouped_metadata_commit"}});
        }
        return true;
    }

    /**
     * @brief Core append implementation — handles both layout modes and all precisions.
     *
     * This is the heart of the ring buffer append logic. The algorithm:
     *
     * 1. Determine how many tokens to actually write (bounded by source size
     *    and ring capacity).
     * 2. If the source has more tokens than max_seq_len, skip the oldest ones
     *    from the source (only the most recent max_seq_len tokens matter).
     * 3. For each token, compute the destination position in the ring:
     *    - If the ring isn't full yet: write at `(head + size) % max_seq_len`
     *      and increment size.
     *    - If full: overwrite at `head` and advance head forward.
     * 4. Copy the token data using a precision-specific and layout-specific
     *    memcpy lambda.
     *
     * The two layout modes handle data differently:
     *
     *   POSITION_MAJOR: Each token is one contiguous row → single memcpy
     *   per token for K and V.
     *
     *   HEAD_MAJOR: Token data must be scattered across per-head blocks →
     *   one memcpy per head per token.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::append_kv_impl(int layer, int seq_idx, const KTensorT *new_k, const VTensorT *new_v, int num_tokens)
    {
        auto &entry = entries_[layer][seq_idx];

        KTensorT *dst_k = entry.K.get();
        VTensorT *dst_v = entry.V.get();
        if (!dst_k || !dst_v)
        {
            return false;
        }

        const size_t src_rows_k = new_k->rows();
        const size_t src_rows_v = new_v->rows();

        // Take the minimum of requested tokens and what's actually available.
        const int rows_to_take = std::min({num_tokens, static_cast<int>(src_rows_k), static_cast<int>(src_rows_v)});
        if (rows_to_take <= 0)
        {
            return true; // Nothing to append — not an error.
        }

        // If the source has more tokens than our ring capacity, skip the oldest.
        // For example, if max_seq_len=128 and we're asked to append 200 tokens,
        // we skip the first 72 and only write the last 128.
        const int src_start = std::max(0, rows_to_take - max_seq_len_);
        const int tokens_to_write = rows_to_take - src_start;

        // -----------------------------------------------------------------
        // Lambda: copy one token in POSITION_MAJOR layout.
        //
        // POSITION_MAJOR stores each token as a single contiguous row of
        // `kv_dim` elements (all heads concatenated). So copying a token
        // is a single memcpy of row_bytes (computed via the CPUKVCacheTensor
        // trait, which handles element, block, and turbo-quant strides).
        // K and V may have different byte sizes when using asymmetric precision.
        // -----------------------------------------------------------------
        using KTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VTrait = detail::CPUKVCacheTensor<VPrecision>;
        const size_t k_rb = KTrait::row_bytes(dst_k, kv_dim_, head_dim_);
        const size_t v_rb = VTrait::row_bytes(dst_v, kv_dim_, head_dim_);

        // -----------------------------------------------------------------
        // Main token-write loop: compute all ring destinations up front via
        // KVRingAppendPlan so prefill chunks can write disjoint slots in
        // parallel and publish ring metadata once.
        // -----------------------------------------------------------------
        const auto *sk = reinterpret_cast<const uint8_t *>(new_k->raw_data());
        const auto *sv = reinterpret_cast<const uint8_t *>(new_v->raw_data());
        auto *dk = reinterpret_cast<uint8_t *>(dst_k->raw_mutable_data());
        auto *dv = reinterpret_cast<uint8_t *>(dst_v->raw_mutable_data());
        if (!sk || !sv || !dk || !dv)
        {
            return false;
        }
        if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR &&
            (local_n_kv_heads_ <= 0 || head_dim_ <= 0))
        {
            return false;
        }

        const KVRingAppendPlan plan(max_seq_len_, entry.head, entry.size, tokens_to_write);
        if (plan.overwrittenRows() > 0 && !wrap_warned_)
        {
            LOG_WARN("Context window full (" << max_seq_len_
                                             << " tokens). Sliding window is now overwriting oldest tokens. "
                                             << "Use -c <size> to increase context length.");
            wrap_warned_ = true;
        }

        const size_t k_hb = KTrait::head_bytes(dst_k, kv_dim_, head_dim_);
        const size_t v_hb = VTrait::head_bytes(dst_v, kv_dim_, head_dim_);

        const int first = plan.firstRetainedSourceRow();
        const int retained = plan.retainedRows();
        // Never emit nested OpenMP worksharing when invoked from a caller's OMP_SINGLE
        // inside a retained CPU team (M=1..16 decode/verifier).
        const bool use_parallel = !::llaminar::v2::inLexicalWorkshare() && retained >= 16;

        if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
        {
            auto copy_head_pos = [&](int h, int i) noexcept {
                const int plan_row = first + i;
                const int src_row = src_start + plan_row;
                const int dst_pos = plan.destination(plan_row);
                const auto *src_k_head = sk + static_cast<size_t>(src_row) * k_rb + static_cast<size_t>(h) * k_hb;
                const auto *src_v_head = sv + static_cast<size_t>(src_row) * v_rb + static_cast<size_t>(h) * v_hb;
                auto *dst_k_head = dk + (static_cast<size_t>(h) * max_seq_len_ + static_cast<size_t>(dst_pos)) * k_hb;
                auto *dst_v_head = dv + (static_cast<size_t>(h) * max_seq_len_ + static_cast<size_t>(dst_pos)) * v_hb;
                std::memcpy(dst_k_head, src_k_head, k_hb);
                std::memcpy(dst_v_head, src_v_head, v_hb);
            };
            if (!use_parallel)
            {
                for (int i = 0; i < retained; ++i)
                    for (int h = 0; h < local_n_kv_heads_; ++h)
                        copy_head_pos(h, i);
            }
            else
            {
                const size_t total = static_cast<size_t>(local_n_kv_heads_) * static_cast<size_t>(retained);
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                for (size_t task = 0; task < total; ++task)
                {
                    const int h = static_cast<int>(task / static_cast<size_t>(retained));
                    const int i = static_cast<int>(task - static_cast<size_t>(h) * static_cast<size_t>(retained));
                    copy_head_pos(h, i);
                }
            }
        }
        else
        {
            auto copy_pos = [&](int i) noexcept {
                const int plan_row = first + i;
                const int src_row = src_start + plan_row;
                const int dst_pos = plan.destination(plan_row);
                std::memcpy(dk + static_cast<size_t>(dst_pos) * k_rb, sk + static_cast<size_t>(src_row) * k_rb, k_rb);
                std::memcpy(dv + static_cast<size_t>(dst_pos) * v_rb, sv + static_cast<size_t>(src_row) * v_rb, v_rb);
            };
            if (!use_parallel)
            {
                for (int i = 0; i < retained; ++i)
                    copy_pos(i);
            }
            else
            {
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                for (int i = 0; i < retained; ++i)
                    copy_pos(i);
            }
        }

        entry.head = plan.headAfter();
        entry.size = plan.sizeAfter();
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::appendVerifierRowsDecodeEquivalent(
        int layer,
        int seq_idx,
        const ITensor *K,
        const ITensor *V,
        int verifier_rows,
        void *gpu_stream)
    {
        (void)gpu_stream;
        if (layer < 0 || layer >= n_layers_ ||
            seq_idx < 0 || seq_idx >= batch_size_ ||
            verifier_rows < 2 ||
            !K || !V)
        {
            return false;
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
        {
            const auto *keys = dynamic_cast<const TensorBase *>(K);
            const auto *values = dynamic_cast<const TensorBase *>(V);
            switch (head_dim_)
            {
            case 64: return append_anchored<64>(layer, seq_idx, keys, values, verifier_rows);
            case 128: return append_anchored<128>(layer, seq_idx, keys, values, verifier_rows);
            case 256: return append_anchored<256>(layer, seq_idx, keys, values, verifier_rows);
            default: throw std::invalid_argument("unsupported CPU AQ8 verifier head dimension");
            }
        }

        const auto *new_k = dynamic_cast<const KTensorT *>(K);
        const auto *new_v = dynamic_cast<const VTensorT *>(V);
        if (!new_k || !new_v)
        {
            if constexpr (KPrecision == ActivationPrecision::FP16 && VPrecision == ActivationPrecision::FP16)
            {
                const auto *keys = dynamic_cast<const TensorBase *>(K);
                const auto *values = dynamic_cast<const TensorBase *>(V);
                if (keys && values)
                    return appendConvertedFP16(layer, seq_idx, *keys, *values, verifier_rows,
                        ConvertedAppendGeometry::Verifier);
            }
            if constexpr (KPrecision == ActivationPrecision::Q16_1 && VPrecision == ActivationPrecision::Q16_1)
            {
                const auto *keys = dynamic_cast<const TensorBase *>(K);
                const auto *values = dynamic_cast<const TensorBase *>(V);
                if (keys && values)
                    return appendConvertedQ16(layer, seq_idx, *keys, *values, verifier_rows,
                        ConvertedAppendGeometry::Verifier);
            }
            LOG_ERROR("[CPURingKVCache] Grouped verifier append type mismatch: K="
                      << K->dtype_name() << " V=" << V->dtype_name());
            return false;
        }

        auto &entry = entries_[layer][seq_idx];
        KTensorT *dst_k = entry.K.get();
        VTensorT *dst_v = entry.V.get();
        if (!dst_k || !dst_v || !new_k->raw_data() || !new_v->raw_data() ||
            !dst_k->raw_mutable_data() || !dst_v->raw_mutable_data())
        {
            return false;
        }

        using KTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VTrait = detail::CPUKVCacheTensor<VPrecision>;
        const size_t k_rb = KTrait::row_bytes(dst_k, kv_dim_, head_dim_);
        const size_t v_rb = VTrait::row_bytes(dst_v, kv_dim_, head_dim_);
        const size_t k_hb = KTrait::head_bytes(dst_k, kv_dim_, head_dim_);
        const size_t v_hb = VTrait::head_bytes(dst_v, kv_dim_, head_dim_);

        const auto source_layout = [&](const TensorBase *tensor,
                                       size_t row_bytes,
                                       size_t head_bytes,
                                       const char *label,
                                       bool *head_major_out) -> bool
        {
            if (!tensor || !head_major_out || tensor->shape().size() < 2)
            {
                return false;
            }

            const size_t rows = tensor->shape()[0];
            const size_t cols = tensor->shape()[1];
            const size_t row_major_cols = static_cast<size_t>(kv_dim_);
            const size_t head_major_rows = static_cast<size_t>(local_n_kv_heads_) *
                                           static_cast<size_t>(verifier_rows);
            const bool row_major = rows >= static_cast<size_t>(verifier_rows) &&
                                   cols == row_major_cols &&
                                   row_bytes > 0;
            const bool head_major = rows == head_major_rows &&
                                    cols == static_cast<size_t>(head_dim_) &&
                                    head_bytes > 0;
            if (!row_major && !head_major)
            {
                LOG_ERROR("[CPURingKVCache] Unsupported grouped verifier " << label
                                                                           << " source shape ["
                                                                           << rows << "," << cols
                                                                           << "] for rows=" << verifier_rows
                                                                           << " local_heads="
                                                                           << local_n_kv_heads_
                                                                           << " head_dim="
                                                                           << head_dim_);
                return false;
            }

            // Prefer head-major for the exact verifier source shape.  This is
            // what Qwen3.6 emits after grouped RoPE for Q16 KV rows.
            *head_major_out = head_major && !row_major;
            return true;
        };

        bool k_source_head_major = false;
        bool v_source_head_major = false;
        if (!source_layout(new_k, k_rb, k_hb, "K", &k_source_head_major) ||
            !source_layout(new_v, v_rb, v_hb, "V", &v_source_head_major))
        {
            return false;
        }

        const auto *src_k = reinterpret_cast<const uint8_t *>(new_k->raw_data());
        const auto *src_v = reinterpret_cast<const uint8_t *>(new_v->raw_data());
        auto *out_k = reinterpret_cast<uint8_t *>(dst_k->raw_mutable_data());
        auto *out_v = reinterpret_cast<uint8_t *>(dst_v->raw_mutable_data());

        auto source_head_ptr = [](const uint8_t *base,
                                  bool head_major,
                                  int token,
                                  int head,
                                  int verifier_rows,
                                  size_t row_bytes,
                                  size_t head_bytes) -> const uint8_t *
        {
            if (head_major)
            {
                const size_t src_row = static_cast<size_t>(head) *
                                           static_cast<size_t>(verifier_rows) +
                                       static_cast<size_t>(token);
                return base + src_row * head_bytes;
            }

            return base + static_cast<size_t>(token) * row_bytes +
                   static_cast<size_t>(head) * head_bytes;
        };

        /*
         * Derive every destination from one immutable base state. For rows that
         * fit before saturation, serial decode writes after the current visible
         * tail. Every remaining row overwrites the oldest slot and advances the
         * head. This closed form is the same transition as row-at-a-time decode,
         * but it needs no runtime-sized destination vector and therefore performs
         * no allocation or deallocation in the grouped verifier hot path.
         *
         * The live entry remains untouched until every native K/V copy has
         * completed. Publishing head and size together below is therefore the
         * single transactional metadata commit for the whole grouped operation.
         */
        const int base_head = entry.head;
        const int base_size = entry.size;
        const int rows_before_saturation = max_seq_len_ - base_size;
        const int overwritten_rows =
            std::max(0, verifier_rows - rows_before_saturation);
        const int next_head =
            (base_head + (overwritten_rows % max_seq_len_)) % max_seq_len_;
        const int next_size =
            std::min(max_seq_len_, base_size + verifier_rows);

        if (overwritten_rows > 0 && !wrap_warned_)
        {
            LOG_WARN("Context window full (" << max_seq_len_
                                             << " tokens). Sliding window is now overwriting oldest tokens. "
                                             << "Use -c <size> to increase context length.");
            wrap_warned_ = true;
        }

        for (int row = 0; row < verifier_rows; ++row)
        {
            const int dst_pos =
                row < rows_before_saturation
                    ? (base_head + base_size + row) % max_seq_len_
                    : (base_head + row - rows_before_saturation) % max_seq_len_;
            if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
            {
                for (int h = 0; h < local_n_kv_heads_; ++h)
                {
                    const uint8_t *src_k_head = source_head_ptr(
                        src_k, k_source_head_major, row, h, verifier_rows, k_rb, k_hb);
                    const uint8_t *src_v_head = source_head_ptr(
                        src_v, v_source_head_major, row, h, verifier_rows, v_rb, v_hb);
                    uint8_t *dst_k_head = out_k +
                                          (static_cast<size_t>(h) * max_seq_len_ +
                                           static_cast<size_t>(dst_pos)) *
                                              k_hb;
                    uint8_t *dst_v_head = out_v +
                                          (static_cast<size_t>(h) * max_seq_len_ +
                                           static_cast<size_t>(dst_pos)) *
                                              v_hb;
                    std::memcpy(dst_k_head, src_k_head, k_hb);
                    std::memcpy(dst_v_head, src_v_head, v_hb);
                }
            }
            else
            {
                uint8_t *dst_k_row = out_k + static_cast<size_t>(dst_pos) * k_rb;
                uint8_t *dst_v_row = out_v + static_cast<size_t>(dst_pos) * v_rb;
                for (int h = 0; h < local_n_kv_heads_; ++h)
                {
                    const uint8_t *src_k_head = source_head_ptr(
                        src_k, k_source_head_major, row, h, verifier_rows, k_rb, k_hb);
                    const uint8_t *src_v_head = source_head_ptr(
                        src_v, v_source_head_major, row, h, verifier_rows, v_rb, v_hb);
                    std::memcpy(dst_k_row + static_cast<size_t>(h) * k_hb,
                                src_k_head, k_hb);
                    std::memcpy(dst_v_row + static_cast<size_t>(h) * v_hb,
                                src_v_head, v_hb);
                }
            }
        }

        entry.head = next_head;
        entry.size = next_size;
        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_kv_cache_grouped_verifier_append_calls",
            1.0,
            "verifier",
            "cpu",
            {{"k_format", activationPrecisionToString(KPrecision)},
             {"v_format", activationPrecisionToString(VPrecision)},
             {"verifier_rows", std::to_string(verifier_rows)},
             {"source_k_layout", k_source_head_major ? "head_major" : "position_major"},
             {"source_v_layout", v_source_head_major ? "head_major" : "position_major"},
             {"destination_layout", layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR
                                        ? "head_major"
                                        : "position_major"},
             {"local_kv_heads", std::to_string(local_n_kv_heads_)},
             {"head_dim", std::to_string(head_dim_)},
             {"ring_size", std::to_string(entry.size)},
             {"ring_head", std::to_string(entry.head)},
             {"commit_policy", "single_grouped_metadata_commit"}});
        return true;
    }

    // =========================================================================
    // Batched Gather
    // =========================================================================

    /**
     * @brief Gather and linearize ring buffer contents into contiguous output tensors.
     *
     * This is the most complex operation in the KV cache. During batched inference,
     * the attention kernel needs all sequences' K/V data packed into a flat tensor.
     * This method:
     *
     * 1. Determines the maximum kv_len across all sequences.
     * 2. Validates that the output tensors are large enough.
     * 3. For each sequence, "unrolls" the ring buffer so tokens appear in
     *    logical order (oldest → newest), copying into the output tensor at
     *    row offset `seq_idx * max_kv_len + logical_position`.
     *
     * For HEAD_MAJOR source caches, the gather also transposes the data back
     * to POSITION_MAJOR format in the output (the attention kernel expects it).
     *
     * @return max_kv_len (the number of padded rows per sequence), or -1 on error.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    int CPURingKVCache<KPrecision, VPrecision>::gather_kv_batched(
        int layer,
        int num_sequences,
        TensorBase *out_k,
        TensorBase *out_v,
        std::vector<int> &out_kv_lens)
    {
        if (layer < 0 || layer >= n_layers_)
        {
            return -1;
        }
        if (num_sequences <= 0 || num_sequences > batch_size_)
        {
            return -1;
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
        {
            // A tensor has one request basis. Multiple requests must use native
            // request views, as production attention does, not merge anchors.
            if (num_sequences != 1)
                throw std::invalid_argument("AQ8 batched attention requires request-local native KV views");
            auto *keys = dynamic_cast<AttentionKeyQ8Tensor *>(out_k);
            auto *values = dynamic_cast<VTensorT *>(out_v);
            const auto &entry = entries_[layer][0];
            if (!keys || !values || keys->heads() != static_cast<size_t>(local_n_kv_heads_) ||
                keys->head_dim() != head_dim_ || keys->layout() != TensorLayout::KV_POS_HEAD_DIM ||
                keys->positions() < static_cast<size_t>(entry.size) ||
                values->shape() != keys->shape()) return -1;
            out_kv_lens.assign(1, entry.size);
            std::memcpy(keys->mutable_anchor().data(), entry.K->anchor().data(), keys->anchor_bytes());
            const size_t kb = keys->block_bytes();
            const size_t vb = detail::CPUKVCacheTensor<VPrecision>::head_bytes(entry.V.get(), kv_dim_, head_dim_);
            for (int row = 0; row < entry.size; ++row)
                for (int head = 0; head < local_n_kv_heads_; ++head)
                {
                    const size_t from = entry.K->block_index((entry.head + row) % max_seq_len_, head);
                    const size_t to = keys->block_index(row, head);
                    std::memcpy(keys->mutable_blocks() + to * kb, entry.K->blocks() + from * kb, kb);
                    std::memcpy(static_cast<uint8_t *>(values->raw_mutable_data()) + to * vb,
                                static_cast<const uint8_t *>(entry.V->raw_data()) + from * vb, vb);
                }
            return entry.size;
        }

        KTensorT *typed_k = dynamic_cast<KTensorT *>(out_k);
        VTensorT *typed_v = dynamic_cast<VTensorT *>(out_v);
        if (!typed_k || !typed_v)
        {
            return -1;
        }

        out_kv_lens.resize(num_sequences);
        int max_kv_len = 0;

        // First pass: collect per-sequence token counts and find the max.
        // The max_kv_len determines the stride in the output tensor.
        for (int seq_idx = 0; seq_idx < num_sequences; ++seq_idx)
        {
            const int kv_len = entries_[layer][seq_idx].size;
            out_kv_lens[seq_idx] = kv_len;
            max_kv_len = std::max(max_kv_len, kv_len);
        }

        if (max_kv_len == 0)
        {
            return 0;
        }

        // Validate output tensor dimensions.
        // Expected shape: [num_sequences * max_kv_len, kv_dim]
        const size_t expected_rows = static_cast<size_t>(num_sequences) * static_cast<size_t>(max_kv_len);
        const size_t expected_cols = static_cast<size_t>(kv_dim_);
        if (typed_k->shape().size() < 2 || typed_v->shape().size() < 2)
        {
            return -1;
        }
        if (typed_k->shape()[0] < expected_rows || typed_k->shape()[1] != expected_cols)
        {
            return -1;
        }
        if (typed_v->shape()[0] < expected_rows || typed_v->shape()[1] != expected_cols)
        {
            return -1;
        }

        // -----------------------------------------------------------------
        // Lambda: gather one tensor (K or V) for one sequence.
        //
        // Parameterized by row/head byte sizes so it works for both K and V
        // even when they have different precisions (asymmetric cache).
        // -----------------------------------------------------------------
        auto gather_tensor = [&](const TensorBase *src_tensor, TensorBase *dst_tensor, size_t g_rb, size_t g_hb, const EntryT &entry, int seq_idx, int kv_len) -> bool
        {
            if (!src_tensor || !dst_tensor || kv_len <= 0)
            {
                return true; // Empty sequence — nothing to gather.
            }

            const int head = entry.head;

            const auto *src = reinterpret_cast<const uint8_t *>(src_tensor->raw_data());
            auto *dst = reinterpret_cast<uint8_t *>(dst_tensor->raw_mutable_data());
            if (!src || !dst)
            {
                return false;
            }

            if (layout_mode_ == KVCacheLayoutMode::POSITION_MAJOR)
            {
                // POSITION_MAJOR: each ring slot is one contiguous row of g_rb bytes.
                for (int logical = 0; logical < kv_len; ++logical)
                {
                    const int phys = (head + logical) % max_seq_len_;
                    const size_t dst_row = static_cast<size_t>(seq_idx) * static_cast<size_t>(max_kv_len) + static_cast<size_t>(logical);
                    std::memcpy(dst + dst_row * g_rb, src + static_cast<size_t>(phys) * g_rb, g_rb);
                }
                return true;
            }

            // =============================================================
            // HEAD_MAJOR gather: transpose [head][pos][head_dim] →
            //   [pos][n_heads * head_dim] in the output.
            // =============================================================
            if (g_rb < static_cast<size_t>(local_n_kv_heads_) * g_hb)
            {
                return false; // Sanity: row must fit all heads.
            }

            for (int logical = 0; logical < kv_len; ++logical)
            {
                const int phys = (head + logical) % max_seq_len_;
                const size_t dst_row = static_cast<size_t>(seq_idx) * static_cast<size_t>(max_kv_len) + static_cast<size_t>(logical);
                auto *dst_row_ptr = dst + dst_row * g_rb;
                for (int h = 0; h < local_n_kv_heads_; ++h)
                {
                    const auto *src_head = src + (static_cast<size_t>(h) * max_seq_len_ + static_cast<size_t>(phys)) * g_hb;
                    std::memcpy(dst_row_ptr + static_cast<size_t>(h) * g_hb, src_head, g_hb);
                }
            }
            return true;
        };

        // Compute per-precision byte strides for K and V.
        using KGatherTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VGatherTrait = detail::CPUKVCacheTensor<VPrecision>;

        // Gather K and V for each sequence in the batch.
        for (int seq_idx = 0; seq_idx < num_sequences; ++seq_idx)
        {
            const auto &entry = entries_[layer][seq_idx];
            const int kv_len = out_kv_lens[seq_idx];
            if (kv_len <= 0)
            {
                continue; // Skip empty sequences.
            }

            // K gather — use K precision trait for byte strides.
            const size_t k_g_rb = KGatherTrait::row_bytes(entry.K.get(), kv_dim_, head_dim_);
            const size_t k_g_hb = KGatherTrait::head_bytes(entry.K.get(), kv_dim_, head_dim_);
            if (!gather_tensor(entry.K.get(), typed_k, k_g_rb, k_g_hb, entry, seq_idx, kv_len))
            {
                return -1;
            }

            // V gather — use V precision trait for byte strides.
            const size_t v_g_rb = VGatherTrait::row_bytes(entry.V.get(), kv_dim_, head_dim_);
            const size_t v_g_hb = VGatherTrait::head_bytes(entry.V.get(), kv_dim_, head_dim_);
            if (!gather_tensor(entry.V.get(), typed_v, v_g_rb, v_g_hb, entry, seq_idx, kv_len))
            {
                return -1;
            }
        }

        return max_kv_len;
    }

    // =========================================================================
    // Eviction
    // =========================================================================

    /**
     * @brief Evict oldest tokens from ALL sequences across ALL layers.
     *
     * This is a bulk eviction operation. Each sequence in each layer has
     * its oldest tokens discarded by advancing the ring head.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    void CPURingKVCache<KPrecision, VPrecision>::evict_oldest(int tokens_to_evict)
    {
        for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
        {
            evict_oldest_from_sequence(seq_idx, tokens_to_evict);
        }
    }

    /**
     * @brief Evict oldest tokens from one sequence across all layers.
     *
     * Advances ring head and decreases size uniformly across layers.
     * The underlying tensor data is NOT zeroed — it simply becomes
     * logically invalid and will be overwritten on the next append.
     *
     * The total_evicted_ counter tracks cumulative evictions for diagnostics.
     */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    void CPURingKVCache<KPrecision, VPrecision>::evict_oldest_from_sequence(int seq_idx, int tokens_to_evict)
    {
        if (seq_idx < 0 || seq_idx >= batch_size_ || tokens_to_evict <= 0)
        {
            return;
        }

        for (int layer = 0; layer < n_layers_; ++layer)
        {
            auto &entry = entries_[layer][seq_idx];
            // Don't evict more tokens than are actually cached.
            const int evict = std::min(tokens_to_evict, entry.size);
            if (evict <= 0)
            {
                continue;
            }

            // Advance head past the evicted tokens and shrink the valid range.
            entry.head = (entry.head + evict) % max_seq_len_;
            entry.size -= evict;
            total_evicted_ += evict;
        }
    }

    // =========================================================================
    // Device and Ring Diagnostics
    // =========================================================================

    /** @brief Returns the device where a given layer's KV tensors are stored. */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    DeviceId CPURingKVCache<KPrecision, VPrecision>::get_layer_device(int layer) const
    {
        if (layer < 0 || layer >= n_layers_)
        {
            return DeviceId::cpu(); // Safe fallback for OOB.
        }
        return layer_devices_[layer];
    }

    /** @brief Returns the ring head index (oldest valid token) for diagnostics/testing. */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    int CPURingKVCache<KPrecision, VPrecision>::ring_head(int layer, int seq_idx) const
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return 0;
        }
        return entries_[layer][seq_idx].head;
    }

    /** @brief Returns the ring size (number of valid tokens) for diagnostics/testing. */
    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    int CPURingKVCache<KPrecision, VPrecision>::ring_size(int layer, int seq_idx) const
    {
        if (layer < 0 || layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return 0;
        }
        return entries_[layer][seq_idx].size;
    }

    // =========================================================================
    // Logical KV Block IO
    // =========================================================================

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    typename IKVCache::KVCacheLogicalBlockLayout
    CPURingKVCache<KPrecision, VPrecision>::logicalBlockLayout(int global_layer, int token_count) const
    {
        KVCacheLogicalBlockLayout layout;
        layout.k_precision = KPrecision;
        layout.v_precision = VPrecision;
        layout.layout = kv_layout();
        layout.local_kv_heads = local_n_kv_heads_;
        layout.kv_head_start = kv_head_start_;
        layout.head_dim = head_dim_;

        const int local_layer = remapLayerIndex(global_layer);
        if (local_layer < 0 || local_layer >= n_layers_ || batch_size_ <= 0 || token_count <= 0)
        {
            if (local_layer >= 0 && local_layer < n_layers_)
            {
                layout.device_resident = !layer_devices_[local_layer].is_cpu();
            }
            return layout;
        }

        layout.device_resident = !layer_devices_[local_layer].is_cpu();

        const auto &entry = entries_[local_layer][0];
        using KTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VTrait = detail::CPUKVCacheTensor<VPrecision>;

        if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
        {
            layout.k_bytes = static_cast<size_t>(local_n_kv_heads_) *
                             static_cast<size_t>(token_count) *
                             KTrait::head_bytes(entry.K.get(), kv_dim_, head_dim_);
            layout.v_bytes = static_cast<size_t>(local_n_kv_heads_) *
                             static_cast<size_t>(token_count) *
                             VTrait::head_bytes(entry.V.get(), kv_dim_, head_dim_);
        }
        else
        {
            layout.k_bytes = static_cast<size_t>(token_count) *
                             KTrait::row_bytes(entry.K.get(), kv_dim_, head_dim_);
            layout.v_bytes = static_cast<size_t>(token_count) *
                             VTrait::row_bytes(entry.V.get(), kv_dim_, head_dim_);
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
            layout.k_bytes += entry.K->anchor_bytes();
        return layout;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    typename IKVCache::KVCacheSequenceState
    CPURingKVCache<KPrecision, VPrecision>::sequenceState(int global_layer, int seq_idx) const
    {
        const int local_layer = remapLayerIndex(global_layer);
        if (local_layer < 0 || local_layer >= n_layers_ || seq_idx < 0 || seq_idx >= batch_size_)
        {
            return {};
        }

        const auto &entry = entries_[local_layer][seq_idx];
        KVCacheSequenceState state;
        state.cached_tokens = entry.size;
        state.implementation_head = entry.head;
        state.wrapped = entry.head != 0;
        return state;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::exportLogicalBlock(
        const KVCacheLogicalBlockDescriptor &desc, void *dst_k, void *dst_v) const
    {
        if (desc.payload_domain !=
            KVCacheLogicalBlockPayloadDomain::Host)
        {
            LOG_ERROR("[CPURingKVCache::exportLogicalBlock] CPU cache refuses a device-domain prefix payload");
            return false;
        }
        const int local_layer = remapLayerIndex(desc.layer);
        if (local_layer < 0 || local_layer >= n_layers_ ||
            desc.seq_idx < 0 || desc.seq_idx >= batch_size_ ||
            desc.logical_token_start < 0 || desc.token_count < 0)
        {
            return false;
        }
        if (!layer_devices_[local_layer].is_cpu())
        {
            return false;
        }

        const auto &entry = entries_[local_layer][desc.seq_idx];
        if (desc.logical_token_start > entry.size ||
            desc.token_count > entry.size - desc.logical_token_start)
        {
            return false;
        }
        if (desc.token_count == 0)
        {
            return true;
        }
        if (!dst_k || !dst_v || !entry.K || !entry.V)
        {
            return false;
        }

        const auto *src_k = reinterpret_cast<const uint8_t *>(entry.K->raw_data());
        const auto *src_v = reinterpret_cast<const uint8_t *>(entry.V->raw_data());
        auto *out_k = reinterpret_cast<uint8_t *>(dst_k);
        auto *out_v = reinterpret_cast<uint8_t *>(dst_v);
        if (!src_k || !src_v)
        {
            return false;
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
        {
            // Every independently restorable block carries its request basis.
            // The block rows that follow remain in the declared native layout.
            std::memcpy(out_k, entry.K->anchor().data(), entry.K->anchor_bytes());
            out_k += entry.K->anchor_bytes();
            src_k = entry.K->blocks();
        }

        using KTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VTrait = detail::CPUKVCacheTensor<VPrecision>;
        const size_t k_rb = KTrait::row_bytes(entry.K.get(), kv_dim_, head_dim_);
        const size_t v_rb = VTrait::row_bytes(entry.V.get(), kv_dim_, head_dim_);
        const size_t k_hb = KTrait::head_bytes(entry.K.get(), kv_dim_, head_dim_);
        const size_t v_hb = VTrait::head_bytes(entry.V.get(), kv_dim_, head_dim_);
        const size_t k_payload_bytes = (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
                                           ? static_cast<size_t>(local_n_kv_heads_) *
                                                 static_cast<size_t>(desc.token_count) * k_hb
                                           : static_cast<size_t>(desc.token_count) * k_rb;
        const size_t v_payload_bytes = (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
                                           ? static_cast<size_t>(local_n_kv_heads_) *
                                                 static_cast<size_t>(desc.token_count) * v_hb
                                           : static_cast<size_t>(desc.token_count) * v_rb;
        auto canonicalize_export = [&]() -> bool
        {
            if (!kv_cache_codec::canonicalizeFloatingZeros(dst_k, k_payload_bytes, KPrecision) ||
                !kv_cache_codec::canonicalizeFloatingZeros(dst_v, v_payload_bytes, VPrecision))
            {
                LOG_ERROR("[CPURingKVCache::exportLogicalBlock] logical payload canonicalization failed");
                return false;
            }
            return true;
        };

        if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
        {
            for (int h = 0; h < local_n_kv_heads_; ++h)
            {
                for (int i = 0; i < desc.token_count; ++i)
                {
                    const int logical = desc.logical_token_start + i;
                    const int phys = (entry.head + logical) % max_seq_len_;
                    const size_t src_k_row = static_cast<size_t>(h) * static_cast<size_t>(max_seq_len_) + static_cast<size_t>(phys);
                    const size_t src_v_row = static_cast<size_t>(h) * static_cast<size_t>(max_seq_len_) + static_cast<size_t>(phys);
                    const size_t dst_row = static_cast<size_t>(h) * static_cast<size_t>(desc.token_count) + static_cast<size_t>(i);
                    std::memcpy(out_k + dst_row * k_hb, src_k + src_k_row * k_hb, k_hb);
                    std::memcpy(out_v + dst_row * v_hb, src_v + src_v_row * v_hb, v_hb);
                }
            }
            return canonicalize_export();
        }

        for (int i = 0; i < desc.token_count; ++i)
        {
            const int logical = desc.logical_token_start + i;
            const int phys = (entry.head + logical) % max_seq_len_;
            std::memcpy(out_k + static_cast<size_t>(i) * k_rb,
                        src_k + static_cast<size_t>(phys) * k_rb,
                        k_rb);
            std::memcpy(out_v + static_cast<size_t>(i) * v_rb,
                        src_v + static_cast<size_t>(phys) * v_rb,
                        v_rb);
        }

        return canonicalize_export();
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::importLogicalBlock(
        const KVCacheLogicalBlockDescriptor &desc, const void *src_k, const void *src_v)
    {
        if (desc.payload_domain !=
            KVCacheLogicalBlockPayloadDomain::Host)
        {
            LOG_ERROR("[CPURingKVCache::importLogicalBlock] CPU cache refuses a device-domain prefix payload");
            return false;
        }
        const int local_layer = remapLayerIndex(desc.layer);
        if (local_layer < 0 || local_layer >= n_layers_ ||
            desc.seq_idx < 0 || desc.seq_idx >= batch_size_ ||
            desc.logical_token_start < 0 || desc.token_count < 0 ||
            desc.logical_token_start > max_seq_len_ ||
            desc.token_count > max_seq_len_ - desc.logical_token_start)
        {
            return false;
        }
        if (!layer_devices_[local_layer].is_cpu())
        {
            return false;
        }

        auto &entry = entries_[local_layer][desc.seq_idx];
        if (desc.token_count == 0)
        {
            if (desc.logical_token_start == 0)
            {
                entry.head = 0;
                entry.size = 0;
            }
            return true;
        }
        if (!src_k || !src_v || !entry.K || !entry.V)
        {
            return false;
        }
        if (desc.logical_token_start > entry.size || entry.head != 0)
        {
            return false;
        }

        const auto *in_k = reinterpret_cast<const uint8_t *>(src_k);
        const auto *in_v = reinterpret_cast<const uint8_t *>(src_v);
        auto *dst_k = reinterpret_cast<uint8_t *>(entry.K->raw_mutable_data());
        auto *dst_v = reinterpret_cast<uint8_t *>(entry.V->raw_mutable_data());
        if (!dst_k || !dst_v)
        {
            return false;
        }

        if constexpr (KPrecision == ActivationPrecision::AQ8)
        {
            const size_t anchor_bytes = entry.K->anchor_bytes();
            // Prefix input is untrusted and may not be aligned. Validate the
            // complete basis and native key payload before changing live bytes.
            for (size_t offset = 0; offset < anchor_bytes; offset += sizeof(float))
            {
                float coordinate;
                std::memcpy(&coordinate, in_k + offset, sizeof(float));
                if (!std::isfinite(coordinate)) return false;
            }
            if (entry.size > 0 && std::memcmp(entry.K->anchor().data(), in_k, anchor_bytes) != 0)
                return false;
            const auto *payload = in_k + anchor_bytes;
            const size_t block_bytes = entry.K->block_bytes();
            for (size_t block = 0; block < static_cast<size_t>(desc.token_count) * local_n_kv_heads_; ++block)
            {
                float scale;
                const auto *native = payload + block * block_bytes;
                std::memcpy(&scale, native, sizeof(float));
                if (!std::isfinite(scale) || scale < 0.0f) return false;
                for (int coordinate = 0; coordinate < head_dim_; ++coordinate)
                    if (native[sizeof(float) + coordinate] == 128) return false;
            }
            if (entry.size == 0)
                std::memcpy(entry.K->mutable_anchor().data(), in_k, anchor_bytes);
            in_k = payload;
            dst_k = entry.K->mutable_blocks();
        }

        using KTrait = detail::CPUKVCacheTensor<KPrecision>;
        using VTrait = detail::CPUKVCacheTensor<VPrecision>;
        const size_t k_rb = KTrait::row_bytes(entry.K.get(), kv_dim_, head_dim_);
        const size_t v_rb = VTrait::row_bytes(entry.V.get(), kv_dim_, head_dim_);
        const size_t k_hb = KTrait::head_bytes(entry.K.get(), kv_dim_, head_dim_);
        const size_t v_hb = VTrait::head_bytes(entry.V.get(), kv_dim_, head_dim_);

        if (layout_mode_ == KVCacheLayoutMode::HEAD_MAJOR)
        {
            for (int h = 0; h < local_n_kv_heads_; ++h)
            {
                for (int i = 0; i < desc.token_count; ++i)
                {
                    const size_t src_row = static_cast<size_t>(h) * static_cast<size_t>(desc.token_count) + static_cast<size_t>(i);
                    const size_t dst_row = static_cast<size_t>(h) * static_cast<size_t>(max_seq_len_) +
                                           static_cast<size_t>(desc.logical_token_start + i);
                    std::memcpy(dst_k + dst_row * k_hb, in_k + src_row * k_hb, k_hb);
                    std::memcpy(dst_v + dst_row * v_hb, in_v + src_row * v_hb, v_hb);
                }
            }
        }
        else
        {
            for (int i = 0; i < desc.token_count; ++i)
            {
                const size_t dst_row = static_cast<size_t>(desc.logical_token_start + i);
                std::memcpy(dst_k + dst_row * k_rb,
                            in_k + static_cast<size_t>(i) * k_rb,
                            k_rb);
                std::memcpy(dst_v + dst_row * v_rb,
                            in_v + static_cast<size_t>(i) * v_rb,
                            v_rb);
            }
        }

        entry.head = 0;
        entry.size = std::max(entry.size, desc.logical_token_start + desc.token_count);
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::truncateSequence(int seq_idx, int cached_tokens, void *stream)
    {
        (void)stream;
        if (seq_idx < 0 || seq_idx >= batch_size_ || cached_tokens < 0 || cached_tokens > max_seq_len_)
        {
            return false;
        }

        for (int layer = 0; layer < n_layers_; ++layer)
        {
            if (cached_tokens > entries_[layer][seq_idx].size)
            {
                return false;
            }
        }

        for (int layer = 0; layer < n_layers_; ++layer)
        {
            auto &entry = entries_[layer][seq_idx];
            if (entry.size == cached_tokens)
            {
                continue;
            }
            if (cached_tokens == 0)
            {
                entry.head = 0;
            }
            entry.size = cached_tokens;
        }
        return true;
    }

    template <ActivationPrecision KPrecision, ActivationPrecision VPrecision>
    bool CPURingKVCache<KPrecision, VPrecision>::advanceExternalSequenceMetadata(int seq_idx, int added_tokens)
    {
        if (seq_idx < 0 || seq_idx >= batch_size_ || added_tokens < 0)
        {
            return false;
        }
        if (added_tokens == 0)
        {
            return true;
        }
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            auto &entry = entries_[layer][seq_idx];
            const int next = entry.size + added_tokens;
            if (next <= max_seq_len_)
            {
                entry.size = next;
            }
            else
            {
                const int overflow = next - max_seq_len_;
                entry.head = (entry.head + overflow) % max_seq_len_;
                entry.size = max_seq_len_;
            }
        }
        return true;
    }

    // =========================================================================
    // Factory Functions
    // =========================================================================
    // These type-erased factories allow runtime precision selection.
    // They map the ActivationPrecision enum to the correct template
    // instantiation. This is the pattern for creating a CPURingKVCache
    // when the precision is not known at compile time (e.g., parsed from
    // a model config file).
    // =========================================================================

    /**
     * @brief Factory: non-sharded cache, uniform device.
     */
    std::unique_ptr<ICPUKVCache> createCPURingKVCache(
        ActivationPrecision precision,
        const IMPIContext &mpi_ctx,
        int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int head_dim,
        DeviceId device,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
    {
        switch (precision)
        {
        case ActivationPrecision::FP32:
            return std::make_unique<CPURingKVCacheFP32>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::BF16:
            return std::make_unique<CPURingKVCacheBF16>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::FP16:
            return std::make_unique<CPURingKVCacheFP16>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::Q8_1:
            return std::make_unique<CPURingKVCacheQ8_1>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::Q16_1:
            return std::make_unique<CPURingKVCacheQ16_1>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::TQ4:
            return std::make_unique<CPURingKVCacheTQ>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::TQ8:
            return std::make_unique<CPURingKVCacheTQ8>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, device, layout_mode, value_context);
        default:
            LOG_ERROR("createCPURingKVCache: unsupported precision " << static_cast<int>(precision));
            return nullptr;
        }
    }

    /**
     * @brief Factory: non-sharded cache, per-layer device placement.
     */
    std::unique_ptr<ICPUKVCache> createCPURingKVCache(
        ActivationPrecision precision,
        const IMPIContext &mpi_ctx,
        int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int head_dim,
        const std::vector<int> &attention_devices,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
    {
        switch (precision)
        {
        case ActivationPrecision::FP32:
            return std::make_unique<CPURingKVCacheFP32>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::BF16:
            return std::make_unique<CPURingKVCacheBF16>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::FP16:
            return std::make_unique<CPURingKVCacheFP16>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::Q8_1:
            return std::make_unique<CPURingKVCacheQ8_1>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::Q16_1:
            return std::make_unique<CPURingKVCacheQ16_1>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::TQ4:
            return std::make_unique<CPURingKVCacheTQ>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::TQ8:
            return std::make_unique<CPURingKVCacheTQ8>(mpi_ctx, n_layers, batch_size, max_seq_len, n_kv_heads, head_dim, attention_devices, layout_mode, value_context);
        default:
            LOG_ERROR("createCPURingKVCache(attention_devices): unsupported precision " << static_cast<int>(precision));
            return nullptr;
        }
    }

    /**
     * @brief Factory: sharded cache for tensor parallelism, uniform device.
     */
    std::unique_ptr<ICPUKVCache> createShardedCPURingKVCache(
        ActivationPrecision precision,
        const IMPIContext &mpi_ctx,
        int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int local_n_kv_heads, int kv_head_start,
        int head_dim, DeviceId device,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
    {
        switch (precision)
        {
        case ActivationPrecision::FP32:
            return std::make_unique<CPURingKVCacheFP32>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::BF16:
            return std::make_unique<CPURingKVCacheBF16>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::FP16:
            return std::make_unique<CPURingKVCacheFP16>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::Q8_1:
            return std::make_unique<CPURingKVCacheQ8_1>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::Q16_1:
            return std::make_unique<CPURingKVCacheQ16_1>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                         n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::TQ4:
            return std::make_unique<CPURingKVCacheTQ>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                      n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        case ActivationPrecision::TQ8:
            return std::make_unique<CPURingKVCacheTQ8>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                       n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, device, layout_mode, value_context);
        default:
            LOG_ERROR("createShardedCPURingKVCache: unsupported precision " << static_cast<int>(precision));
            return nullptr;
        }
    }

    /**
     * @brief Factory: sharded cache for tensor parallelism, per-layer devices.
     */
    std::unique_ptr<ICPUKVCache> createShardedCPURingKVCache(
        ActivationPrecision precision,
        const IMPIContext &mpi_ctx,
        int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int local_n_kv_heads, int kv_head_start,
        int head_dim,
        const std::vector<int> &attention_devices,
        KVCacheLayoutMode layout_mode, const TurboQuantContext *value_context)
    {
        switch (precision)
        {
        case ActivationPrecision::FP32:
            return std::make_unique<CPURingKVCacheFP32>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::BF16:
            return std::make_unique<CPURingKVCacheBF16>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::FP16:
            return std::make_unique<CPURingKVCacheFP16>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::Q8_1:
            return std::make_unique<CPURingKVCacheQ8_1>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                        n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::Q16_1:
            return std::make_unique<CPURingKVCacheQ16_1>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                         n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::TQ4:
            return std::make_unique<CPURingKVCacheTQ>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                      n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        case ActivationPrecision::TQ8:
            return std::make_unique<CPURingKVCacheTQ8>(mpi_ctx, n_layers, batch_size, max_seq_len,
                                                       n_kv_heads, local_n_kv_heads, kv_head_start, head_dim, attention_devices, layout_mode, value_context);
        default:
            LOG_ERROR("createShardedCPURingKVCache(attention_devices): unsupported precision " << static_cast<int>(precision));
            return nullptr;
        }
    }

    // =========================================================================
    // Explicit Template Instantiations
    // =========================================================================
    // Because the template methods are defined in this .cpp file (not in the
    // header), we must explicitly instantiate all precision variants here.
    // Without these lines, the linker would fail with "undefined reference"
    // errors when other translation units try to use CPURingKVCache<FP32>, etc.
    // =========================================================================

    template class CPURingKVCache<ActivationPrecision::FP32>;
    template class CPURingKVCache<ActivationPrecision::AQ8, ActivationPrecision::Q8_1>;
    template class CPURingKVCache<ActivationPrecision::AQ8, ActivationPrecision::TQ4>;
    template class CPURingKVCache<ActivationPrecision::AQ8, ActivationPrecision::TQ8>;
    template class CPURingKVCache<ActivationPrecision::BF16>;
    template class CPURingKVCache<ActivationPrecision::FP16>;
    template class CPURingKVCache<ActivationPrecision::Q8_1>;
    template class CPURingKVCache<ActivationPrecision::Q16_1>;
    template class CPURingKVCache<ActivationPrecision::TQ4>;
    template class CPURingKVCache<ActivationPrecision::TQ8>;
    // Asymmetric TQ: TQ8 for K, TQ4 for V
    template class CPURingKVCache<ActivationPrecision::TQ8, ActivationPrecision::TQ4>;

} // namespace llaminar2
