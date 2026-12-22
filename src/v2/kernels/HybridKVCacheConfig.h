/**
 * @file HybridKVCacheConfig.h
 * @brief Configuration and GDN state for hybrid KV caches
 *
 * Hybrid KV caches are specialized subclasses of the standard ring buffer
 * KV caches (CPU, CUDA, ROCm) that support models with heterogeneous layer
 * types, such as Qwen 3.5 which mixes full-attention (FA) layers with
 * Gated Delta Network (GDN) layers.
 *
 * Key design:
 * - FA layers use the standard KV cache (inherited from the parent class)
 * - GDN layers store bounded recurrence + conv state (O(1) per layer)
 * - CPU recurrence snapshots retain epoch phase and raw history without flushing
 * - The parent cache is constructed with only the FA layer count, saving
 *   memory by not allocating KV entries for GDN layers
 * - All layer-indexed methods remap global layer indices to compressed
 *   KV cache indices for FA layers
 *
 * @see CPUHybridRingKVCache, CUDAHybridRingKVCache, ROCmHybridRingKVCache
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "GDNDeviceStateBinding.h"
#include "HybridGDNStateGeometry.h"
#include "../utils/Logger.h"

namespace llaminar2
{
    class ITensorShortConvolution;
    class ITensorGatedDeltaNet;

    /**
     * @brief Per-layer GDN state (recurrence + short conv) for hybrid caches
     *
     * This state is fixed-size O(1) per layer regardless of sequence length:
     * - Recurrence state: CPU fixed-epoch checkpoint/history or device dense matrix
     * - Conv state: causal convolution sliding window of (kernel-1) tokens
     *
     * CPU backends store the live state in the FP32 vectors below. GPU
     * backends leave those vectors empty and keep the only live copies in the
     * short-convolution and recurrence kernel objects. The explicit element
     * counts describe the participant-local bank without requiring a host
     * allocation, which prevents graph construction from accidentally treating
     * a stale host vector as authoritative GPU state.
     *
     * The --kv-cache-precision flag has no effect on GDN state precision.
     */
    struct HybridGDNLayerState
    {
        int n_v_heads = 0; ///< Value head count (recurrence runs with this)
        int n_k_heads = 0; ///< Key head count (for QKV split)
        int d_k = 0;       ///< Key/query dimension per head
        int d_v = 0;       ///< Value dimension per head
        int conv_kernel_size = 0;

        /// Participant-local recurrence bank size in FP32 elements.
        int local_recurrence_state_size = 0;

        /// Participant-local short-convolution bank size in FP32 elements.
        int local_conv_state_size = 0;

        /**
         * @brief Full decode-bank recurrence size in FP32 elements.
         *
         * Tensor-parallel GDN execution can keep two GPU-resident state banks:
         * the local bank used by suffix prefill and the full bank used by
         * decode. The host recurrence_state vector deliberately stores the
         * local logical state, so the full size must be tracked separately
         * instead of inferred from whichever GPU bank is currently active.
         */
        int full_recurrence_state_size = 0;

        /**
         * @brief Full decode-bank short-conv size in FP32 elements.
         *
         * This is the qkv_dim_full * (kernel_size - 1) shape captured in
         * prefix payload device sections. Keeping it explicit lets restore
         * paths allocate and import the full bank even when the target cache is
         * fresh and only has the local bank resident.
         */
        int full_conv_state_size = 0;

        /// CPU-owned complete checkpoint/phase/raw-history bank (CPUGDNStateLayout).
        /// GPU caches deliberately leave this vector empty.
        std::vector<float> recurrence_state;

        /// CPU-owned short-convolution state: [qkv_dim, kernel-1] (FP32).
        /// GPU caches deliberately leave this vector empty.
        std::vector<float> conv_state;

        /// Kernel instances for this layer (owned by the cache)
        std::shared_ptr<ITensorShortConvolution> conv_kernel;
        std::shared_ptr<ITensorGatedDeltaNet> rec_kernel;

        /**
         * @brief Cache-owned device slices bound into the short-conv kernel.
         *
         * CPU caches leave this empty. CUDA and ROCm caches populate it from
         * HybridGDNDeviceStateArena before KernelFactory creates the kernel.
         */
        GDNDeviceStateBinding conv_device_state;

        /**
         * @brief Cache-owned device slices bound into the recurrence kernel.
         */
        GDNDeviceStateBinding recurrence_device_state;
        GDNRecurrenceStateLayout recurrence_layout =
            GDNRecurrenceStateLayout::KeyMajorValueContiguous; ///< Authoritative recurrence bank
                                                               ///< orientation.

        /**
         * @brief Initialize the CPU-owned live state vectors.
         *
         * GPU caches call @ref initializeShape instead; their cache-owned arena
         * materializes the live device banks under the existing authority.
         */
        void initializeCPUState(int qkv_dim)
        {
            initializeShape(qkv_dim);
            local_recurrence_state_size = CPUGDNStateLayout(n_v_heads, d_k, d_v).floats();
            recurrence_state.assign(
                static_cast<size_t>(local_recurrence_state_size), 0.0f);

            conv_state.assign(
                static_cast<size_t>(local_conv_state_size), 0.0f);
        }

        /**
         * @brief Record local bank dimensions without allocating host storage.
         *
         * This is the GPU initialization path. The shape remains available to
         * graph planning, prefix serialization, and device-bank allocation,
         * while the empty vectors make accidental host-state adoption visible.
         */
        void initializeShape(int qkv_dim)
        {
            local_recurrence_state_size = n_v_heads * d_k * d_v;
            local_conv_state_size = conv_kernel_size > 1
                                        ? qkv_dim * (conv_kernel_size - 1)
                                        : 0;
            recurrence_state.clear();
            conv_state.clear();
        }

        /// Reset host-side state to zero (for new sequence)
        /// NOTE: GPU kernel state must be reset separately via resetGPUKernelState()
        void reset()
        {
            std::fill(recurrence_state.begin(), recurrence_state.end(), 0.0f);
            std::fill(conv_state.begin(), conv_state.end(), 0.0f);
        }

        /// Reset GPU-resident kernel state (call after reset() for GPU backends)
        /// Requires full ITensorShortConvolution/ITensorGatedDeltaNet definitions.
        bool resetGPUKernelState(void *stream = nullptr);

        /// Total CPU-owned live-state memory in bytes.
        size_t cpuMemoryBytes() const
        {
            return (recurrence_state.size() + conv_state.size()) * sizeof(float);
        }

        /// Participant-local logical state size independent of memory residence.
        size_t localStateBytes() const
        {
            return (static_cast<size_t>(local_recurrence_state_size) +
                    static_cast<size_t>(local_conv_state_size)) *
                   sizeof(float);
        }
    };

    /**
     * @brief Typed per-layer state ownership of a hybrid cache.
     *
     * Strings exist only at the GraphConfig/HybridKVCacheConfig boundary;
     * everything behind HybridLayerMap uses this enum.
     */
    enum class HybridLayerKind : std::uint8_t
    {
        FullAttention, ///< "full_attention": KV payload in the canonical ring cache.
        GDN,           ///< "gdn": cache-owned recurrence + short-conv state.
        ModelState,    ///< "model_state": no cache payload; the model owns the layer's
                       ///< attention state in its arena banks (DeepSeek-V4). The cache
                       ///< still owns the sequence frontier.
    };

    /** @brief Canonical config token of a model-owned-state layer. */
    inline constexpr const char *kHybridModelStateLayerType = "model_state";

    /**
     * @brief Parse a layer-type token; unknown tokens are a fatal configuration error.
     * @throws std::invalid_argument for anything but the three canonical tokens.
     */
    inline HybridLayerKind parseHybridLayerKind(const std::string &type)
    {
        if (type == "full_attention")
            return HybridLayerKind::FullAttention;
        if (type == "gdn")
            return HybridLayerKind::GDN;
        if (type == kHybridModelStateLayerType)
            return HybridLayerKind::ModelState;
        throw std::invalid_argument("Hybrid KV cache layer type '" + type +
                                    "' is not full_attention, gdn or model_state");
    }

    /**
     * @brief Configuration for creating a hybrid KV cache
     *
     * Extends the standard KVCacheConfig with layer type information and
     * GDN state sizing parameters.
     */
    struct HybridKVCacheConfig
    {
        /// Per-layer type: "full_attention", "gdn" or "model_state" (see
        /// HybridLayerKind). Size must equal total n_layers for single-device
        /// caches, or the local stage layer count for PP stage-local caches.
        std::vector<std::string> layer_types;

        /// Global index of layer_types[0]. Non-zero for PP stage-local caches.
        int first_layer_index = 0;

        // GDN state sizing (from GGUF ssm.* metadata)
        int gdn_conv_kernel_size = 0; ///< Short conv kernel width (e.g. 4)
        int gdn_state_size = 0;       ///< Recurrence state dim (d_k = d_v)
        int gdn_inner_size = 0;       ///< Inner projection size
        int gdn_group_count = 0;      ///< Key head count (ssm.group_count)
        int gdn_time_step_rank = 0;   ///< Value head count (ssm.time_step_rank)

        /// First global attention head owned by this participant.
        int local_head_start = 0;

        /// TP-aware local head count (0 = use full n_heads, no sharding)
        int local_n_heads = 0;
        int n_heads = 0; ///< Total attention head count

        /// Device for GDN kernel instances (convolution + recurrence)
        int device_type = 0;    ///< KernelFactory device type enum
        int device_ordinal = 0; ///< Device index within the type
        GDNRecurrenceStateLayout recurrence_layout =
            GDNRecurrenceStateLayout::KeyMajorValueContiguous; ///< Internal immutable cache format,
                                                               ///< not a CLI mode.
        /// Retain a distinct full-width GDN bank alongside the TP-local bank.
        /// True only for phase-split replicated dense decode; standard TP>1 keeps
        /// both prefill and decode strictly TP-local (single-bank geometry).
        bool retain_distinct_full_bank = true;

        /// Returns true if this config represents a hybrid model
        bool isHybrid() const { return !layer_types.empty(); }

        /**
         * @brief Resolve the sole GDN shape used by planning and allocation.
         *
         * Keeping physical-memory authority out of this value is deliberate:
         * model geometry is immutable configuration, whereas the top-level
         * KV-cache transaction carries the one rank-bound allocation ledger.
         *
         * @return Validated local/full state geometry.
         */
        [[nodiscard]] HybridGDNStateGeometry gdnStateGeometry() const
        {
            return HybridGDNStateGeometry::resolve(n_heads,
                                                   local_head_start,
                                                   local_n_heads,
                                                   gdn_group_count,
                                                   gdn_time_step_rank,
                                                   gdn_state_size,
                                                   gdn_inner_size,
                                                   gdn_conv_kernel_size,
                                                   recurrence_layout,
                                                   retain_distinct_full_bank);
        }

        /// Count the number of full-attention layers
        int countKVLayers() const { return countLayers(HybridLayerKind::FullAttention); }

        /** @return Number of recurrent/GDN layers in this cache shard. */
        int countGDNLayers() const { return countLayers(HybridLayerKind::GDN); }

        /** @return Number of layers whose state is owned by the model's own banks. */
        int countModelStateLayers() const { return countLayers(HybridLayerKind::ModelState); }

        /** @return Layers of @p kind; throws on an unknown layer-type token. */
        int countLayers(HybridLayerKind kind) const
        {
            int count = 0;
            for (const auto &t : layer_types)
                if (parseHybridLayerKind(t) == kind)
                    ++count;
            return count;
        }
    };

    /**
     * @brief Layer mapping utility for hybrid KV caches
     *
     * Provides bidirectional mapping between global layer indices (0..n_layers-1)
     * and compressed KV cache layer indices (0..kv_layer_count-1). Model-state
     * layers have neither a KV nor a GDN index.
     *
     * Example for Qwen 3.5 4B with 36 layers, full_attention_interval=4:
     *   Global:  0  1  2  3  4  5  6  7  8  ...  35
     *   Type:    G  G  G  FA G  G  G  FA G  ...  FA
     *   KV idx:  -  -  -  0  -  -  -  1  -  ...  8
     *   GDN idx: 0  1  2  -  3  4  5  -  6  ...  -
     */
    class HybridLayerMap
    {
    public:
        HybridLayerMap() = default;

        /**
         * @brief Build the layer mapping from layer type strings
         * @param layer_types Per-layer type tokens (parseHybridLayerKind)
         * @throws std::invalid_argument on an unknown token
         */
        void build(const std::vector<std::string> &layer_types)
        {
            const int n = static_cast<int>(layer_types.size());
            global_to_kv_.assign(n, -1);
            global_to_gdn_.assign(n, -1);
            kinds_.assign(n, HybridLayerKind::FullAttention);

            int kv_idx = 0;
            int gdn_idx = 0;
            int model_state = 0;
            for (int i = 0; i < n; ++i)
            {
                kinds_[i] = parseHybridLayerKind(layer_types[i]);
                switch (kinds_[i])
                {
                case HybridLayerKind::FullAttention:
                    global_to_kv_[i] = kv_idx++;
                    break;
                case HybridLayerKind::GDN:
                    global_to_gdn_[i] = gdn_idx++;
                    break;
                case HybridLayerKind::ModelState:
                    ++model_state;
                    break;
                }
            }
            n_total_ = n;
            n_kv_ = kv_idx;
            n_gdn_ = gdn_idx;
            n_model_state_ = model_state;

            LOG_DEBUG("[HybridLayerMap] Built mapping: " << n_total_ << " total layers, "
                                                         << n_kv_ << " KV (FA), " << n_gdn_ << " GDN, "
                                                         << n_model_state_ << " model-state");
        }

        /// Typed kind of a global layer (throws outside the map)
        HybridLayerKind kind(int global_layer) const
        {
            if (global_layer < 0 || global_layer >= n_total_)
                throw std::out_of_range("HybridLayerMap layer index is outside the cache");
            return kinds_[global_layer];
        }

        /// Check if a global layer is a GDN (recurrent) layer
        bool isGDN(int global_layer) const
        {
            return global_layer >= 0 && global_layer < n_total_ &&
                   kinds_[global_layer] == HybridLayerKind::GDN;
        }

        /// Check if a global layer's state is model-owned
        bool isModelState(int global_layer) const
        {
            return global_layer >= 0 && global_layer < n_total_ &&
                   kinds_[global_layer] == HybridLayerKind::ModelState;
        }

        /// Map global layer index to KV cache index (-1 if GDN layer)
        int toKVIndex(int global_layer) const
        {
            if (global_layer < 0 || global_layer >= n_total_)
                return -1;
            return global_to_kv_[global_layer];
        }

        /// Map global layer index to GDN state index (-1 if FA layer)
        int toGDNIndex(int global_layer) const
        {
            if (global_layer < 0 || global_layer >= n_total_)
                return -1;
            return global_to_gdn_[global_layer];
        }

        /// Check if a global layer is a full-attention layer
        bool isFullAttention(int global_layer) const
        {
            if (global_layer < 0 || global_layer >= n_total_)
                return false;
            return kinds_[global_layer] == HybridLayerKind::FullAttention;
        }

        int totalLayers() const { return n_total_; }
        int kvLayerCount() const { return n_kv_; }
        int gdnLayerCount() const { return n_gdn_; }
        int modelStateLayerCount() const { return n_model_state_; }

    private:
        std::vector<int> global_to_kv_;  ///< Global layer → KV cache index (-1 for GDN)
        std::vector<int> global_to_gdn_; ///< Global layer → GDN state index (-1 for FA)
        std::vector<HybridLayerKind> kinds_; ///< Typed kind of every layer
        int n_total_ = 0;
        int n_kv_ = 0;
        int n_gdn_ = 0;
        int n_model_state_ = 0;
    };

} // namespace llaminar2
