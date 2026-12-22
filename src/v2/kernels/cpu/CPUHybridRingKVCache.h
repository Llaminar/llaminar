/**
 * @file CPUHybridRingKVCache.h
 * @brief Hybrid KV cache for CPU: KV entries only for FA layers, GDN state for GDN layers
 *
 * Inherits from CPURingKVCache and adds:
 * - Layer index remapping (global → compressed KV index for FA layers)
 * - Per-layer GDN state management (complete epoch history + conv state)
 *   Durable prefixes pack only live epoch records; local rollback keeps full images.
 *   Both preserve pending-update arithmetic without partial flushes.
 * - Memory savings by not allocating KV entries for GDN layers
 *
 * All KV cache operations are delegated to the parent CPURingKVCache with
 * remapped layer indices. GDN state is accessed via dedicated methods.
 *
 * @see HybridKVCacheConfig.h for HybridLayerMap and HybridGDNLayerState
 */

#pragma once

#include "CPURingKVCache.h"
#include "../HybridKVCacheConfig.h"
#include "../IHybridKVCache.h"
#include "../../tensors/TensorKernels.h"
#include "../../utils/OpenMPUtils.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace llaminar2
{

    /**
     * @brief CPU ring-buffer KV cache with hybrid FA/GDN layer support
     *
     * For a model with N total layers where only K are full-attention:
     * - Parent CPURingKVCache is constructed with n_layers=K (FA layers only)
     * - This class reports n_layers()=N (total layers)
     * - All layer-indexed KV methods remap to the compressed [0,K) space
     * - GDN layers return 0 cached tokens and no-op on append/clear
     *
     * @tparam KPrecision Activation storage format for K cache
     * @tparam VPrecision Activation storage format for V cache (defaults to KPrecision)
     */
    template <ActivationPrecision KPrecision = ActivationPrecision::FP32,
              ActivationPrecision VPrecision = KPrecision>
    class CPUHybridRingKVCache : public CPURingKVCache<KPrecision, VPrecision>,
                                 public IHybridKVCache
    {
        using Base = CPURingKVCache<KPrecision, VPrecision>;

    public:
        /** @copydoc IKVCache::acquireSparseAttentionNativeView */
        qwen4exp::QwenSparseKV acquireSparseAttentionNativeView(
            int layer, int sequence, const attention::AttentionDeviceParams *rows,
            attention::AttentionKeyCachePolicy policy, void *stream) override
        {
            const int local = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (local < 0) throw std::invalid_argument("Selected KV read requires a full-attention hybrid layer");
            return Base::acquireSparseAttentionNativeView(local,sequence,rows,policy,stream);
        }

        // =====================================================================
        // Constructors
        // =====================================================================

        /**
         * @brief Construct a non-sharded hybrid KV cache
         *
         * @param hybrid_config  Hybrid config with layer types and GDN params
         * @param mpi_ctx        MPI context for tensor allocation
         * @param n_layers       Total number of layers (FA + GDN)
         * @param batch_size     Maximum batch size
         * @param max_seq_len    Ring buffer capacity per sequence
         * @param n_kv_heads     Total number of KV attention heads
         * @param head_dim       Dimension of each attention head
         * @param device         Device placement (default: CPU)
         * @param layout_mode    Memory layout (default: POSITION_MAJOR)
         */
        CPUHybridRingKVCache(
            const HybridKVCacheConfig &hybrid_config,
            const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
            int n_kv_heads, int head_dim, DeviceId device = DeviceId::cpu(),
            KVCacheLayoutMode layout_mode = KVCacheLayoutMode::POSITION_MAJOR)
            : Base(mpi_ctx, hybrid_config.countKVLayers(), batch_size, max_seq_len,
                   n_kv_heads, head_dim, device, layout_mode),
              total_layers_(n_layers)
        {
            initHybrid(hybrid_config);
        }

        /**
         * @brief Construct a sharded hybrid KV cache (tensor parallelism)
         */
        CPUHybridRingKVCache(
            const HybridKVCacheConfig &hybrid_config,
            const IMPIContext &mpi_ctx, int n_layers, int batch_size, int max_seq_len,
            int n_kv_heads, int local_n_kv_heads, int kv_head_start,
            int head_dim, DeviceId device = DeviceId::cpu(),
            KVCacheLayoutMode layout_mode = KVCacheLayoutMode::POSITION_MAJOR)
            : Base(mpi_ctx, hybrid_config.countKVLayers(), batch_size, max_seq_len,
                   n_kv_heads, local_n_kv_heads, kv_head_start,
                   head_dim, device, layout_mode),
              total_layers_(n_layers)
        {
            initHybrid(hybrid_config);
        }

        // =====================================================================
        // IKVCache Overrides — Total Layer Count
        // =====================================================================

        int n_layers() const override { return total_layers_; }
        int num_layers() const override { return total_layers_; }
        int first_layer_index() const override { return first_layer_index_; }

        /** @brief Invert the canonical FA storage map for auxiliary reset scopes. */
        int modelLayerForAttentionStorage(int storageLayer) const override
        {
            for(int local=0;local<total_layers_;++local)
                if(layer_map_.toKVIndex(local)==storageLayer)
                    return first_layer_index_+local;
            throw std::invalid_argument("hybrid auxiliary reset names an invalid FA storage row");
        }


        // =====================================================================
        // IKVCache Overrides — Layer-Indexed Methods
        // =====================================================================

        int get_cached_tokens(int layer, int seq_idx = 0) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return 0; // GDN layer — no KV cache tokens
            return Base::get_cached_tokens(kv_idx, seq_idx);
        }

        bool get_kv(int layer, int seq_idx,
                    ITensor **out_k, ITensor **out_v,
                    int *out_kv_len = nullptr) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
            {
                if (out_k)
                    *out_k = nullptr;
                if (out_v)
                    *out_v = nullptr;
                if (out_kv_len)
                    *out_kv_len = 0;
                return false; // GDN layer
            }
            return Base::get_kv(kv_idx, seq_idx, out_k, out_v, out_kv_len);
        }

        bool get_kv(int layer, int seq_idx,
                    const ITensor **out_k, const ITensor **out_v,
                    int *out_kv_len = nullptr) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
            {
                if (out_k)
                    *out_k = nullptr;
                if (out_v)
                    *out_v = nullptr;
                if (out_kv_len)
                    *out_kv_len = 0;
                return false;
            }
            return Base::get_kv(kv_idx, seq_idx, out_k, out_v, out_kv_len);
        }

        ITensor *get_k(int layer, int seq_idx = 0) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return nullptr;
            return Base::get_k(kv_idx, seq_idx);
        }

        const ITensor *get_k(int layer, int seq_idx = 0) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return nullptr;
            return Base::get_k(kv_idx, seq_idx);
        }

        ITensor *get_v(int layer, int seq_idx = 0) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return nullptr;
            return Base::get_v(kv_idx, seq_idx);
        }

        const ITensor *get_v(int layer, int seq_idx = 0) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return nullptr;
            return Base::get_v(kv_idx, seq_idx);
        }

        bool append_kv(int layer, int seq_idx, const TensorBase *new_k, const TensorBase *new_v) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return true; // GDN layer — no-op
            return Base::append_kv(kv_idx, seq_idx, new_k, new_v);
        }

        bool append_kv(int layer, int seq_idx, const TensorBase *new_k, const TensorBase *new_v, int num_tokens) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return true; // GDN layer — no-op
            return Base::append_kv(kv_idx, seq_idx, new_k, new_v, num_tokens);
        }

        /**
         * @brief Forward grouped verifier KV publication through the hybrid layer map.
         *
         * Hybrid Qwen layers use global layer ids in graph stages, while the
         * base ring cache stores only full-attention layers in a compressed
         * index space.  This override keeps the Phase 9.8 grouped verifier
         * append contract aligned with ordinary append_kv().
         */
        bool appendVerifierRowsDecodeEquivalent(int layer,
                                                int seq_idx,
                                                const ITensor *K,
                                                const ITensor *V,
                                                int verifier_rows,
                                                void *gpu_stream = nullptr) override
        {
            (void)gpu_stream;
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return true; // GDN layer — no KV payload to publish.
            return Base::appendVerifierRowsDecodeEquivalent(
                kv_idx, seq_idx, K, V, verifier_rows, nullptr);
        }

        bool resetRequestState(
            const typename IKVCache::StateResetContext &context) override
        {
            if (!Base::resetRequestState(context))
                return false;
            for (auto &state : gdn_states_)
            {
                state.reset();
                if (!state.resetGPUKernelState(nullptr))
                    return false;
            }
            return true;
        }

        bool resetLayerSequenceState(
            int layer,
            int seq_idx,
            const typename IKVCache::StateResetContext &context) override
        {
            if (!context.permitsLayerSequenceReset() ||
                context.execution_stream || !context.hasReason() ||
                seq_idx < 0 || seq_idx >= this->batch_size())
            {
                return false;
            }
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
            {
                const int gdn_idx =
                    layer_map_.toGDNIndex(normalizeLayerIndex(layer));
                // Model-state layers own no cache payload: only their
                // auxiliary scope (if any) is reset here.
                if(!layer_map_.isModelState(normalizeLayerIndex(layer)) &&
                   (gdn_idx<0 || gdn_idx>=static_cast<int>(gdn_states_.size())))return false;
                if(auto *aux=this->auxiliaryState())aux->reset(
                    {first_layer_index_+normalizeLayerIndex(layer),1,seq_idx,1},context.execution_stream);
                return true;
            }
            return Base::resetLayerSequenceState(kv_idx, seq_idx, context);
        }

        bool resetLayerState(
            int layer,
            const typename IKVCache::StateResetContext &context) override
        {
            if (!context.permitsLayerReset() ||
                context.execution_stream || !context.hasReason())
            {
                return false;
            }
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx >= 0)
            {
                return Base::resetLayerState(kv_idx, context);
            }
            if (layer_map_.isModelState(normalizeLayerIndex(layer)))
            {
                // No cache payload exists for a model-state layer.
                if(auto *aux=this->auxiliaryState())aux->reset(
                    {first_layer_index_+normalizeLayerIndex(layer),1,0,this->request_capacity()},context.execution_stream);
                return true;
            }
            int gdn_idx = layer_map_.toGDNIndex(normalizeLayerIndex(layer));
            if (gdn_idx < 0 || gdn_idx >= static_cast<int>(gdn_states_.size()))
                return false;
            gdn_states_[gdn_idx].reset();
            if (!gdn_states_[gdn_idx].resetGPUKernelState(nullptr))
            {
                return false;
            }
            if(auto *aux=this->auxiliaryState())aux->reset(
                {first_layer_index_+normalizeLayerIndex(layer),1,0,this->request_capacity()},context.execution_stream);
            return true;
        }

        typename IKVCache::KVCacheLogicalBlockLayout logicalBlockLayout(int global_layer, int token_count) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(global_layer));
            if (kv_idx < 0)
                return {};
            return Base::logicalBlockLayout(baseLayerIndexForKVIndex(kv_idx), token_count);
        }

        typename IKVCache::KVCacheSequenceState sequenceState(int global_layer, int seq_idx) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(global_layer));
            if (kv_idx < 0)
                return {};
            return Base::sequenceState(baseLayerIndexForKVIndex(kv_idx), seq_idx);
        }

        bool exportLogicalBlock(const IKVCache::KVCacheLogicalBlockDescriptor &desc,
                                void *dst_k,
                                void *dst_v) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(desc.layer));
            if (kv_idx < 0)
                return false;
            auto remapped = desc;
            remapped.layer = baseLayerIndexForKVIndex(kv_idx);
            return Base::exportLogicalBlock(remapped, dst_k, dst_v);
        }

        bool importLogicalBlock(const IKVCache::KVCacheLogicalBlockDescriptor &desc,
                                const void *src_k,
                                const void *src_v) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(desc.layer));
            if (kv_idx < 0)
                return false;
            auto remapped = desc;
            remapped.layer = baseLayerIndexForKVIndex(kv_idx);
            return Base::importLogicalBlock(remapped, src_k, src_v);
        }

        bool truncateSequence(int seq_idx, int cached_tokens, void *stream = nullptr) override
        {
            return Base::truncateSequence(seq_idx, cached_tokens, stream);
        }

        int gather_kv_batched(int layer, int num_sequences,
                              TensorBase *out_k, TensorBase *out_v,
                              std::vector<int> &out_kv_lens) override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return -1; // GDN layer
            return Base::gather_kv_batched(kv_idx, num_sequences, out_k, out_v, out_kv_lens);
        }

        DeviceId get_layer_device(int layer) const override
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return DeviceId::cpu(); // GDN state is on CPU
            return Base::get_layer_device(kv_idx);
        }

        int ring_head(int layer, int seq_idx = 0) const
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return 0;
            return Base::ring_head(kv_idx, seq_idx);
        }

        int ring_size(int layer, int seq_idx = 0) const
        {
            int kv_idx = layer_map_.toKVIndex(normalizeLayerIndex(layer));
            if (kv_idx < 0)
                return 0;
            return Base::ring_size(kv_idx, seq_idx);
        }

        // =====================================================================
        // GDN State Access
        // =====================================================================

        /// Check if a layer is a GDN layer
        bool isGDNLayer(int layer) const override
        {
            const int local_layer = normalizeLayerIndex(layer);
            return local_layer >= 0 && local_layer < total_layers_ &&
                   layer_map_.isGDN(local_layer);
        }

        /// Check if a layer is a full-attention layer
        bool isFullAttentionLayer(int layer) const override
        {
            return layer_map_.isFullAttention(normalizeLayerIndex(layer));
        }

        /// Get GDN state for a layer (nullptr if FA layer)
        HybridGDNLayerState *getGDNSequenceState(int layer, int seq_idx) override
        {
            if (seq_idx == 0)
                return getGDNState(layer);
            const int gdn_idx = layer_map_.toGDNIndex(normalizeLayerIndex(layer));
            if (gdn_idx < 0 || seq_idx < 1 || seq_idx > static_cast<int>(sequence_gdn_states_.size()))
                return nullptr;
            auto &states = sequence_gdn_states_[static_cast<size_t>(seq_idx - 1)];
            return gdn_idx < static_cast<int>(states.size()) ? &states[static_cast<size_t>(gdn_idx)] : nullptr;
        }

        /**
         * @brief Retire one sequence: its KV rows and, for sequences other than
         *        request zero's live state, its recurrent and conv state.
         */
        bool resetSequenceState(
            int seq_idx,
            const typename IKVCache::StateResetContext &context) override
        {
            if (!Base::resetSequenceState(seq_idx, context))
                return false;
            if (seq_idx >= 1 && seq_idx <= static_cast<int>(sequence_gdn_states_.size()))
                for (auto &state : sequence_gdn_states_[static_cast<size_t>(seq_idx - 1)])
                {
                    std::fill(state.recurrence_state.begin(), state.recurrence_state.end(), 0.0f);
                    std::fill(state.conv_state.begin(), state.conv_state.end(), 0.0f);
                }
            else if (seq_idx == 0)
                for (auto &state : gdn_states_)
                {
                    std::fill(state.recurrence_state.begin(), state.recurrence_state.end(), 0.0f);
                    std::fill(state.conv_state.begin(), state.conv_state.end(), 0.0f);
                }
            return true;
        }

        HybridGDNLayerState *getGDNState(int layer) override
        {
            int gdn_idx = layer_map_.toGDNIndex(normalizeLayerIndex(layer));
            if (gdn_idx < 0)
                return nullptr;
            return &gdn_states_[gdn_idx];
        }

        const HybridGDNLayerState *getGDNState(int layer) const override
        {
            int gdn_idx = layer_map_.toGDNIndex(normalizeLayerIndex(layer));
            if (gdn_idx < 0)
                return nullptr;
            return &gdn_states_[gdn_idx];
        }

        /// Get mutable recurrence state pointer for a GDN layer
        float *getRecurrenceState(int layer) override
        {
            auto *state = getGDNState(layer);
            return state ? state->recurrence_state.data() : nullptr;
        }

        /// Get mutable conv state pointer for a GDN layer
        float *getConvState(int layer) override
        {
            auto *state = getGDNState(layer);
            return state ? state->conv_state.data() : nullptr;
        }

        // =====================================================================
        // GDN Kernel Access
        // =====================================================================

        /// Get short convolution kernel for a GDN layer (nullptr if FA)
        ITensorShortConvolution *getConvKernel(int layer) override
        {
            auto *state = getGDNState(layer);
            return state ? state->conv_kernel.get() : nullptr;
        }

        /// Get gated delta net recurrence kernel for a GDN layer (nullptr if FA)
        ITensorGatedDeltaNet *getRecurrenceKernel(int layer) override
        {
            auto *state = getGDNState(layer);
            return state ? state->rec_kernel.get() : nullptr;
        }

        /// Reset all GDN states (for new sequence)
        void resetGDNStates() override
        {
            for (auto &state : gdn_states_)
            {
                state.reset();
                state.resetGPUKernelState();
            }
        }

        /// Number of KV cache (FA) layers
        int kvLayerCount() const override { return layer_map_.kvLayerCount(); }

        /// Number of GDN layers
        int gdnLayerCount() const override { return layer_map_.gdnLayerCount(); }

        /// Total GDN state memory in bytes
        size_t gdnMemoryBytes() const override
        {
            size_t total = 0;
            for (const auto &state : gdn_states_)
                total += state.cpuMemoryBytes();
            return total;
        }

        HybridPrefixStateMetadata hybridPrefixStateMetadata() const override
        {
            return buildHybridPrefixStateMetadata();
        }

        /** @copydoc IHybridKVCache::hybridPrefixHostPayloadBytes */
        std::optional<size_t> hybridPrefixHostPayloadBytes(
            const HybridPrefixStateDescriptor &desc) const override
        {
            const auto metadata = buildHybridPrefixStateMetadata();
            if (desc.seq_idx < 0 || !hybridPrefixStateLayoutsMatch(metadata, desc)) return std::nullopt;
            if (!desc.include_host_state || metadata.host_bytes == 0) return size_t{0};
            if (desc.purpose == HybridPrefixStatePurpose::LocalCheckpoint) return metadata.host_bytes;
            try { return packedHostStateBytes(/*capacity=*/false); }
            catch (const std::invalid_argument &) { return std::nullopt; }
            catch (const std::overflow_error &) { return std::nullopt; }
        }

        /** @copydoc IHybridKVCache::exportHybridPrefixState */
        bool exportHybridPrefixState(
            const HybridPrefixStateDescriptor &desc,
            void *dst_host,
            void *dst_device) const override
        {
            if (desc.seq_idx < 0)
                return false;

            HybridPrefixStateMetadata metadata = buildHybridPrefixStateMetadata();
            if (!hybridPrefixStateLayoutsMatch(metadata, desc))
                return false;
            const bool needs_host = desc.include_host_state && metadata.host_bytes > 0;
            const bool needs_device = desc.include_device_state && metadata.device_bytes > 0;
            if ((needs_host && !dst_host) ||
                (needs_device && !dst_device))
            {
                return false;
            }

            const auto bytes = hybridPrefixHostPayloadBytes(desc);
            if (!bytes || desc.host_payload_bytes != *bytes ||
                (needs_host && !hostPayloadDisjoint(dst_host, *bytes))) return false;
            if (needs_host && desc.purpose == HybridPrefixStatePurpose::DurablePrefix)
                return !needs_device && exportPackedHostState(dst_host, *bytes);

            auto *host_cursor = needs_host ? reinterpret_cast<uint8_t *>(dst_host) : nullptr;
            auto *device_cursor = needs_device ? reinterpret_cast<uint8_t *>(dst_device) : nullptr;
            return exportHybridStatePayload(
                host_cursor,
                device_cursor,
                desc.stream,
                desc.include_host_state,
                desc.include_device_state);
        }

        /**
         * @copydoc IKVCache::importModelStateFrontier
         * @details CPU model-state frontiers are the orchestrator's positions,
         * which the restore publishes itself; the cache has no frontier rows.
         */
        bool importModelStateFrontier(int seq_idx, int tokens, void *stream) override
        {
            return layer_map_.kvLayerCount() == 0 && layer_map_.gdnLayerCount() == 0 && !stream &&
                   seq_idx >= 0 && seq_idx < this->request_capacity() && tokens >= 0 && tokens <= this->max_seq_len();
        }

        /** @copydoc IHybridKVCache::importHybridPrefixState */
        bool importHybridPrefixState(
            const HybridPrefixStateDescriptor &desc,
            const void *src_host,
            const void *src_device) override
        {
            if (desc.seq_idx < 0)
                return false;

            HybridPrefixStateMetadata metadata = buildHybridPrefixStateMetadata();
            if (!hybridPrefixStateLayoutsMatch(metadata, desc))
                return false;
            const bool needs_host = desc.include_host_state && metadata.host_bytes > 0;
            const bool needs_device = desc.include_device_state && metadata.device_bytes > 0;
            if ((needs_host && !src_host) ||
                (needs_device && !src_device))
            {
                return false;
            }

            // Import trusts the authored source extent, never the destination's
            // current phases. Local physical images retain their original size.
            const bool local = desc.purpose == HybridPrefixStatePurpose::LocalCheckpoint;
            const size_t capacity = local ? metadata.host_bytes : metadata.host_serialized_capacity_bytes;
            if ((!needs_host && desc.host_payload_bytes != 0) ||
                (needs_host && (desc.host_payload_bytes == 0 || desc.host_payload_bytes > capacity ||
                                !hostPayloadDisjoint(src_host, desc.host_payload_bytes)))) return false;
            if (needs_host && !local)
                return !needs_device && importPackedHostState(src_host, desc.host_payload_bytes);
            if (needs_host && desc.host_payload_bytes != metadata.host_bytes) return false;

            const auto *host_cursor = needs_host ? reinterpret_cast<const uint8_t *>(src_host) : nullptr;
            const auto *device_cursor = needs_device ? reinterpret_cast<const uint8_t *>(src_device) : nullptr;
            return importHybridStatePayload(
                host_cursor,
                device_cursor,
                desc.stream,
                desc.include_host_state,
                desc.include_device_state);
        }

        /// Access the layer map
        const HybridLayerMap &layerMap() const { return layer_map_; }

    private:
        int total_layers_;
        int first_layer_index_ = 0;
        HybridLayerMap layer_map_;
        std::vector<HybridGDNLayerState> gdn_states_;
        /// Recurrent/conv state of sequences 1..batch_size-1 (serving slots);
        /// sequence 0 is gdn_states_. Each holds CPU vectors only (no kernels).
        std::vector<std::vector<HybridGDNLayerState>> sequence_gdn_states_;

        struct HostStateCopySpan
        {
            uint8_t *dst = nullptr;
            const uint8_t *src = nullptr;
            size_t bytes = 0;
        };

        static constexpr size_t kParallelHostStateCopyThresholdBytes = 1u << 20;

        static bool copyHostStateSpans(const std::vector<HostStateCopySpan> &spans)
        {
            size_t total_bytes = 0;
            for (const auto &span : spans)
            {
                if (span.bytes == 0)
                    continue;
                if (!span.dst || !span.src)
                    return false;
                total_bytes += span.bytes;
            }

            if (total_bytes == 0)
                return true;

            const bool parallel =
                total_bytes >= kParallelHostStateCopyThresholdBytes &&
                spans.size() > 1;
            auto copy_work = [&]()
            {
#pragma omp for schedule(static)
                for (int i = 0; i < static_cast<int>(spans.size()); ++i)
                {
                    const auto &span = spans[static_cast<size_t>(i)];
                    if (span.bytes > 0)
                        std::memcpy(span.dst, span.src, span.bytes);
                }
            };
            OMP_WORKSHARE_REGION_IF(copy_work, parallel);
            return true;
        }

        int normalizeLayerIndex(int layer) const
        {
            if (layer >= first_layer_index_ &&
                layer < first_layer_index_ + total_layers_)
            {
                return layer - first_layer_index_;
            }
            return layer;
        }

        int baseLayerIndexForKVIndex(int kv_idx) const
        {
            return first_layer_index_ + kv_idx;
        }

        HybridPrefixStateMetadata buildHybridPrefixStateMetadata() const
        {
            HybridPrefixStateMetadata metadata;
            metadata.total_layers = total_layers_;
            metadata.gdn_layers = layer_map_.gdnLayerCount();
            metadata.host_bytes = gdnMemoryBytes();
            if (metadata.host_bytes > 0)
            {
                metadata.host_encoding = HybridPrefixHostEncoding::CPUFixedEpochPackedV2;
                metadata.host_serialized_capacity_bytes = packedHostStateBytes(/*capacity=*/true);
            }

            for (int layer = 0; layer < total_layers_; ++layer)
            {
                const int gdn_idx = layer_map_.toGDNIndex(layer);
                if (gdn_idx < 0)
                    continue;
                const auto &state = gdn_states_[static_cast<size_t>(gdn_idx)];
                if (state.recurrence_layout != metadata.host_recurrence_layout)
                    throw std::logic_error("CPU hybrid GDN state/layout authority changed");
                if (state.conv_kernel)
                    metadata.device_bytes += state.conv_kernel->stateBytes();
                if (state.rec_kernel)
                    metadata.device_bytes += state.rec_kernel->stateBytes();
            }
            metadata.has_device_kernel_state = metadata.device_bytes > 0;
            return metadata;
        }

        /**
         * @brief Add checked section bytes using the existing owner's exact geometry.
         * @param left Accumulated bounded byte count.
         * @param right Next complete live/header span.
         * @return Checked sum; no capacity admission or allocation is performed.
         * @throws std::overflow_error For an unrepresentable section.
         */
        static size_t prefixAdd(size_t left, size_t right)
        {
            if (right > std::numeric_limits<size_t>::max() - left)
                throw std::overflow_error("CPU GDN prefix extent overflow");
            return left + right;
        }

        /**
         * @brief Project stable maximum or actual packed bytes from the same typed owner.
         * @param capacity True selects the immutable maximum phase7; false reads actual phases.
         * @return Entire CPU host section including immutable geometry headers and live convolution.
         * @throws std::invalid_argument For malformed source geometry/phase.
         * @throws std::overflow_error For an unrepresentable sum.
         */
        size_t packedHostStateBytes(bool capacity) const
        {
            if (gdn_states_.empty()) return 0;
            size_t bytes = sizeof(CPUGDNPrefixSectionHeader);
            for (const auto &state : gdn_states_)
            {
                const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
                if (state.recurrence_state.size() != static_cast<size_t>(layout.floats()))
                    throw std::invalid_argument("CPU GDN prefix state extent changed");
                bytes = prefixAdd(bytes, sizeof(CPUGDNPrefixLayerHeader));
                bytes = prefixAdd(bytes, capacity ? layout.packedPrefixCapacityBytes()
                                                 : layout.packedPrefixBytes(state.recurrence_state.data()));
                bytes = prefixAdd(bytes, state.conv_state.size() * sizeof(float));
            }
            return bytes;
        }

        /**
         * @brief Reject full-section overlap with every original CPU state bank before access.
         * @param payload Bounded serialized source or destination.
         * @param bytes Its exact declared extent.
         * @return True only for finite address ranges disjoint from all full physical live banks.
         */
        bool hostPayloadDisjoint(const void *payload, size_t bytes) const noexcept
        {
            const auto begin = reinterpret_cast<std::uintptr_t>(payload);
            if (!payload || bytes > std::numeric_limits<std::uintptr_t>::max() - begin) return false;
            const auto end = begin + bytes;
            for (const auto &state : gdn_states_)
                for (const auto *bank : {&state.recurrence_state, &state.conv_state})
                {
                    const auto first = reinterpret_cast<std::uintptr_t>(bank->data());
                    const auto count = bank->size() * sizeof(float);
                    if (count > std::numeric_limits<std::uintptr_t>::max() - first ||
                        (count && begin < first + count && first < end)) return false;
                }
            return true;
        }

        /**
         * @brief Serialize only original phase/checkpoint/live history, after whole-source admission.
         * @param destination Disjoint bounded CPU destination.
         * @param bytes Exact size already projected from all source phases.
         * @return False before writes for malformed source; true after all declared bytes are copied.
         */
        bool exportPackedHostState(void *destination, size_t bytes) const
        {
            if (bytes != packedHostStateBytes(/*capacity=*/false)) return false;
            auto *base = static_cast<uint8_t *>(destination);
            const CPUGDNPrefixSectionHeader section{CPUGDNStateLayout::kPrefixMagic,
                CPUGDNStateLayout::kPrefixVersion, first_layer_index_, static_cast<uint32_t>(total_layers_),
                static_cast<uint32_t>(gdn_states_.size()), static_cast<uint64_t>(bytes)};
            std::vector<CPUGDNPrefixLayerHeader> headers;
            headers.reserve(gdn_states_.size());
            std::vector<HostStateCopySpan> spans;
            spans.push_back({base, reinterpret_cast<const uint8_t *>(&section), sizeof(section)});
            size_t cursor = sizeof(section);
            for (int local = 0; local < total_layers_; ++local)
            {
                const int index = layer_map_.toGDNIndex(local);
                if (index < 0) continue;
                const auto &state = gdn_states_[static_cast<size_t>(index)];
                const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
                headers.push_back({first_layer_index_ + local, static_cast<uint32_t>(state.n_v_heads),
                    static_cast<uint32_t>(state.d_k), static_cast<uint32_t>(state.d_v),
                    static_cast<uint64_t>(layout.packedPrefixBytes(state.recurrence_state.data())),
                    static_cast<uint64_t>(state.conv_state.size() * sizeof(float))});
                spans.push_back({base + cursor, reinterpret_cast<const uint8_t *>(&headers.back()), sizeof(headers.back())});
                cursor += sizeof(headers.back());
                for (int head = 0; head < state.n_v_heads; ++head)
                {
                    const float *source = state.recurrence_state.data() + static_cast<size_t>(head) * layout.headFloats();
                    const size_t count = layout.packedHeadBytes(CPUGDNStateLayout::prefixPhase(std::bit_cast<uint32_t>(*source)));
                    spans.push_back({base + cursor, reinterpret_cast<const uint8_t *>(source), count});
                    cursor += count;
                }
                const size_t conv_bytes = state.conv_state.size() * sizeof(float);
                if (conv_bytes) spans.push_back({base + cursor,
                    reinterpret_cast<const uint8_t *>(state.conv_state.data()), conv_bytes});
                cursor += conv_bytes;
            }
            return cursor == bytes && spans.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                   copyHostStateSpans(spans);
        }

        /**
         * @brief Parse every bounded layer/head before atomically committing disjoint live spans.
         * @param source Immutable source retained by the existing archive owner throughout import.
         * @param bytes Exact declared record bytes; truncation and trailing capacity are rejected.
         * @return False without any destination mutation on malformed metadata; otherwise true.
         * @details Only inactive raw records are zeroed. Checkpoints/live records
         * retain original bits and no pending epoch is flushed or materialized.
         */
        bool importPackedHostState(const void *source, size_t bytes)
        {
            if (bytes < sizeof(CPUGDNPrefixSectionHeader)) return false;
            const auto *base = static_cast<const uint8_t *>(source);
            CPUGDNPrefixSectionHeader section{};
            std::memcpy(&section, base, sizeof(section));
            if (section.magic != CPUGDNStateLayout::kPrefixMagic ||
                section.version != CPUGDNStateLayout::kPrefixVersion || section.first_layer != first_layer_index_ ||
                section.total_layers != static_cast<uint32_t>(total_layers_) ||
                section.gdn_layers != gdn_states_.size() || section.bytes != bytes) return false;
            std::vector<HostStateCopySpan> spans, inactive;
            size_t cursor = sizeof(section);
            for (int local = 0; local < total_layers_; ++local)
            {
                const int index = layer_map_.toGDNIndex(local);
                if (index < 0) continue;
                auto &state = gdn_states_[static_cast<size_t>(index)];
                const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
                if (bytes - cursor < sizeof(CPUGDNPrefixLayerHeader)) return false;
                CPUGDNPrefixLayerHeader header{};
                std::memcpy(&header, base + cursor, sizeof(header));
                cursor += sizeof(header);
                if (header.global_layer != first_layer_index_ + local || header.heads != static_cast<uint32_t>(state.n_v_heads) ||
                    header.key_width != static_cast<uint32_t>(state.d_k) || header.value_width != static_cast<uint32_t>(state.d_v) ||
                    header.conv_bytes != state.conv_state.size() * sizeof(float) ||
                    header.recurrence_bytes > bytes - cursor) return false;
                const size_t recurrence_bytes = static_cast<size_t>(header.recurrence_bytes);
                if (!layout.validPackedPrefix(std::span<const std::byte>(
                        reinterpret_cast<const std::byte *>(base + cursor), recurrence_bytes))) return false;
                for (int head = 0; head < state.n_v_heads; ++head)
                {
                    uint32_t phase_word;
                    std::memcpy(&phase_word, base + cursor, sizeof(phase_word));
                    const size_t count = layout.packedHeadBytes(CPUGDNStateLayout::prefixPhase(phase_word));
                    auto *target = reinterpret_cast<uint8_t *>(state.recurrence_state.data() +
                                                             static_cast<size_t>(head) * layout.headFloats());
                    spans.push_back({target, base + cursor, count});
                    const size_t tail = static_cast<size_t>(layout.headFloats()) * sizeof(float) - count;
                    if (tail) inactive.push_back({target + count, nullptr, tail});
                    cursor += count;
                }
                if (header.conv_bytes > bytes - cursor) return false;
                if (header.conv_bytes) spans.push_back({reinterpret_cast<uint8_t *>(state.conv_state.data()),
                    base + cursor, static_cast<size_t>(header.conv_bytes)});
                cursor += static_cast<size_t>(header.conv_bytes);
            }
            if (cursor != bytes || spans.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return false;
            // All headers, phases, source bounds and cross-bank aliases passed.
            // These small tail clears never scan or rewrite a checkpoint matrix.
            for (const auto &tail : inactive) std::memset(tail.dst, 0, tail.bytes);
            return copyHostStateSpans(spans);
        }

        bool exportHybridStatePayload(
            uint8_t *&host_cursor,
            uint8_t *&device_cursor,
            void *stream,
            bool include_host_state = true,
            bool include_device_state = true) const
        {
            std::vector<HostStateCopySpan> host_spans;
            uint8_t *host_base = host_cursor;
            size_t host_offset = 0;
            for (int layer = 0; layer < total_layers_; ++layer)
            {
                const int gdn_idx = layer_map_.toGDNIndex(layer);
                if (gdn_idx < 0)
                    continue;
                const auto &state = gdn_states_[static_cast<size_t>(gdn_idx)];

                const size_t recurrence_bytes = state.recurrence_state.size() * sizeof(float);
                const size_t conv_bytes = state.conv_state.size() * sizeof(float);
                if (include_host_state && recurrence_bytes > 0)
                {
                    if (!host_base)
                        return false;
                    host_spans.push_back(
                        HostStateCopySpan{
                            host_base + host_offset,
                            reinterpret_cast<const uint8_t *>(state.recurrence_state.data()),
                            recurrence_bytes});
                    host_offset += recurrence_bytes;
                }
                if (include_host_state && conv_bytes > 0)
                {
                    if (!host_base)
                        return false;
                    host_spans.push_back(
                        HostStateCopySpan{
                            host_base + host_offset,
                            reinterpret_cast<const uint8_t *>(state.conv_state.data()),
                            conv_bytes});
                    host_offset += conv_bytes;
                }

                if (include_device_state && state.conv_kernel)
                {
                    const size_t bytes = state.conv_kernel->stateBytes();
                    if (bytes > 0)
                    {
                        if (!state.conv_kernel->exportState(nullptr, device_cursor, stream))
                            return false;
                        device_cursor += bytes;
                    }
                }
                if (include_device_state && state.rec_kernel)
                {
                    const size_t bytes = state.rec_kernel->stateBytes();
                    if (bytes > 0)
                    {
                        if (!state.rec_kernel->exportState(nullptr, device_cursor, stream))
                            return false;
                        device_cursor += bytes;
                    }
                }
            }
            if (include_host_state)
            {
                if (!copyHostStateSpans(host_spans))
                    return false;
                host_cursor = host_base + host_offset;
            }
            return true;
        }

        bool importHybridStatePayload(
            const uint8_t *&host_cursor,
            const uint8_t *&device_cursor,
            void *stream,
            bool include_host_state = true,
            bool include_device_state = true)
        {
            std::vector<HostStateCopySpan> host_spans;
            const uint8_t *host_base = host_cursor;
            size_t host_offset = 0;
            for (int layer = 0; layer < total_layers_; ++layer)
            {
                const int gdn_idx = layer_map_.toGDNIndex(layer);
                if (gdn_idx < 0)
                    continue;
                auto &state = gdn_states_[static_cast<size_t>(gdn_idx)];

                const size_t recurrence_bytes = state.recurrence_state.size() * sizeof(float);
                const size_t conv_bytes = state.conv_state.size() * sizeof(float);
                if (include_host_state && recurrence_bytes > 0)
                {
                    if (!host_base)
                        return false;
                    host_spans.push_back(
                        HostStateCopySpan{
                            reinterpret_cast<uint8_t *>(state.recurrence_state.data()),
                            host_base + host_offset,
                            recurrence_bytes});
                    host_offset += recurrence_bytes;
                }
                if (include_host_state && conv_bytes > 0)
                {
                    if (!host_base)
                        return false;
                    host_spans.push_back(
                        HostStateCopySpan{
                            reinterpret_cast<uint8_t *>(state.conv_state.data()),
                            host_base + host_offset,
                            conv_bytes});
                    host_offset += conv_bytes;
                }

                if (include_device_state && state.conv_kernel)
                {
                    const size_t bytes = state.conv_kernel->stateBytes();
                    if (bytes > 0)
                    {
                        if (!state.conv_kernel->importState(nullptr, device_cursor, stream))
                            return false;
                        device_cursor += bytes;
                    }
                }
                if (include_device_state && state.rec_kernel)
                {
                    const size_t bytes = state.rec_kernel->stateBytes();
                    if (bytes > 0)
                    {
                        if (!state.rec_kernel->importState(nullptr, device_cursor, stream))
                            return false;
                        device_cursor += bytes;
                    }
                }
            }
            if (include_host_state)
            {
                if (!copyHostStateSpans(host_spans))
                    return false;
                host_cursor = host_base + host_offset;
            }
            return true;
        }

        void initHybrid(const HybridKVCacheConfig &config)
        {
            first_layer_index_ = config.first_layer_index;
            layer_map_.build(config.layer_types);

            // Initialize GDN states
            const int n_gdn = layer_map_.gdnLayerCount();
            if (n_gdn <= 0)
                return;

            const HybridGDNStateGeometry geometry =
                config.gdnStateGeometry();

            if (geometry.recurrence_layout != GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                throw std::invalid_argument(
                    "CPU hybrid cache requires its implemented key-major recurrence layout");
            gdn_states_.resize(n_gdn);
            for (auto &state : gdn_states_)
            {
                state.n_v_heads = geometry.local_value_heads;
                state.n_k_heads = geometry.local_key_heads;
                state.recurrence_layout = geometry.recurrence_layout;
                state.d_k = geometry.d_k;
                state.d_v = geometry.d_v;
                state.conv_kernel_size = config.gdn_conv_kernel_size;
                state.full_recurrence_state_size =
                    geometry.cpuFullRecurrenceStateFloats();
                state.full_conv_state_size =
                    geometry.full_conv_state_floats;
                state.initializeCPUState(geometry.local_qkv_dim);
            }
            // One independent recurrent/conv state per additional admitted
            // sequence (continuous-batching slots). RecurrentLiveState is
            // admitted for every sequence (KernelFactory claims batch_size x).
            sequence_gdn_states_.assign(static_cast<size_t>(std::max(0, this->batch_size() - 1)), {});
            for (auto &sequence : sequence_gdn_states_)
            {
                sequence.resize(static_cast<size_t>(n_gdn));
                for (auto &state : sequence)
                {
                    state.n_v_heads = geometry.local_value_heads;
                    state.n_k_heads = geometry.local_key_heads;
                    state.recurrence_layout = geometry.recurrence_layout;
                    state.d_k = geometry.d_k;
                    state.d_v = geometry.d_v;
                    state.conv_kernel_size = config.gdn_conv_kernel_size;
                    state.full_recurrence_state_size = geometry.cpuFullRecurrenceStateFloats();
                    state.full_conv_state_size = geometry.full_conv_state_floats;
                    state.initializeCPUState(geometry.local_qkv_dim);
                }
            }

            LOG_DEBUG("[CPUHybridRingKVCache] Created: " << total_layers_ << " total layers, "
                                                         << layer_map_.kvLayerCount() << " KV (FA), "
                                                         << n_gdn << " GDN. "
                                                         << "GDN state: " << (gdnMemoryBytes() / 1024) << " KB");
        }
    };

    // =========================================================================
    // Convenience Type Aliases
    // =========================================================================

    using CPUHybridRingKVCacheFP32 = CPUHybridRingKVCache<ActivationPrecision::FP32>;
    using CPUHybridRingKVCacheBF16 = CPUHybridRingKVCache<ActivationPrecision::BF16>;
    using CPUHybridRingKVCacheFP16 = CPUHybridRingKVCache<ActivationPrecision::FP16>;
    using CPUHybridRingKVCacheQ8_1 = CPUHybridRingKVCache<ActivationPrecision::AQ8, ActivationPrecision::Q8_1>;
    using CPUHybridRingKVCacheQ16_1 = CPUHybridRingKVCache<ActivationPrecision::Q16_1>;
    using CPUHybridRingKVCacheTQ4 = CPUHybridRingKVCache<ActivationPrecision::TQ4>;
    using CPUHybridRingKVCacheTQ8 = CPUHybridRingKVCache<ActivationPrecision::TQ8>;
    using CPUHybridRingKVCacheTQ = CPUHybridRingKVCache<ActivationPrecision::TQ8, ActivationPrecision::TQ4>;

} // namespace llaminar2
