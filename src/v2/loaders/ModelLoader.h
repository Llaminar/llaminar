/**
 * @file ModelLoader.h
 * @brief Streamlined GGUF model loader for Llaminar V2
 * @author David Sanftenberg
 *
 * Loads transformer models from GGUF format files with:
 *  - Essential GGUF parsing (magic, version, metadata, tensor info)
 *  - Core quantization formats (F32, F16, Q4_0, Q6_K, Q8_0, IQ4_NL)
 *  - Simple tensor loading API for pipeline integration
 *  - Device-aware tensor creation (CPU, CUDA, ROCm)
 *  - Exact native 3D expert K-block/N-row projection into retained compact storage
 *  - INT8 dequantization mode (for AVX512-VNNI / CUDA INT8 GEMM)
 *
 * Simplified from V1 ModelLoader (3870 lines) to focus on:
 *  - Essential GGUF features (no MPI column slicing, no caching)
 *  - V2 architecture patterns (device affinity, ITensor interfaces)
 *  - Common quantization formats (excludes rare IQ variants)
 *
 * Key Differences from V1:
 *  - No MPI column sharding (V2 uses different distribution strategy)
 *  - No tensor caching (pipelines manage weight lifecycle)
 *  - Optional dequantization to INT8 (when --weight-precision int8 is set)
 *  - Returns V2 TensorBase (with device affinity, ITensor interfaces)
 */

#pragma once

#include "IModelLoader.h" // Interface
#include "MmapRegion.h"   // RAII mmap wrapper for zero-copy loading
#include "ModelPayloadAccessPattern.h"
#include "DrafterDirectory.h"
#include "SharedPredictorGGUFSource.h"
#include "../backends/DeviceId.h"
#include "../execution/config/RuntimeConfig.h" // for WeightPrecision
#include "../tensors/TensorFactory.h"          // for owned_factory_
#include <atomic>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llaminar2
{

    // Forward declarations
    class TensorBase;
    class IMPIContext;
    class Qwen4ExpSidecarManifest;
    struct ImmutableRowTableSource;
    namespace deepseek4 { class DeepSeekV4DrafterManifest; }
    class NemoChonkSidecarManifest;

    // =============================================================================
    // GGUF TYPE DEFINITIONS
    // =============================================================================

    /**
     * @brief GGUF metadata value types
     */
    enum class GGUFValueType : uint32_t
    {
        UINT8 = 0,
        INT8 = 1,
        UINT16 = 2,
        INT16 = 3,
        UINT32 = 4,
        INT32 = 5,
        FLOAT32 = 6,
        BOOL = 7,
        STRING = 8,
        ARRAY = 9,
        UINT64 = 10,
        INT64 = 11,
        FLOAT64 = 12
    };

    /**
     * @brief GGUF tensor types (quantization formats)
     *
     * V2 supports subset of V1 formats (common formats only):
     *  - F32: Unquantized 32-bit float (baseline)
     *  - F16: Half precision 16-bit float (2× compression)
     *  - Q4_0: 4-bit quantization (8× compression)
     *  - Q6_K: 6-bit K-quant (5.3× compression)
     *  - Q8_0: 8-bit quantization (4× compression)
     *  - IQ4_NL: 4-bit importance-weighted quantization
     *
     * Also defined but not yet implemented (will log warning on load):
     *  - Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q8_K
     *  - IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M
     */
    enum class GGUFTensorType : uint32_t
    {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        BF16 = 30,
        Q4_1 = 3,
        Q5_0 = 6,
        Q5_1 = 7,
        Q8_0 = 8,
        Q2_K = 10,
        Q3_K = 11,
        Q4_K = 12,
        Q5_K = 13,
        Q6_K = 14,
        Q8_K = 15,
        IQ2_XXS = 16,
        IQ2_XS = 17,
        IQ3_XXS = 18,
        IQ1_S = 19,
        IQ4_NL = 20,
        IQ3_S = 21,
        IQ2_S = 22,
        IQ4_XS = 23,
        I32 = 26, ///< Integer tables such as DeepSeek-V4 token-id hash routing.
        IQ1_M = 29,
        MXFP4 = 39, ///< OCP MXFP4: E8M0 exponent + 32 FP4 E2M1 codes (17 bytes / 32 values).
        Q2_0 = 42
    };

    /**
     * @brief GGUF metadata value (variant type)
     */
    struct GGUFValue
    {
        GGUFValueType type;
        std::vector<uint8_t> data;
        uint64_t array_length = 0; // For ARRAY type, stores number of elements

        /// Exact on-disk element subtype; absent for scalar values.
        std::optional<GGUFValueType> array_element_type;

        // String array storage (for tokenizer vocabulary, merges, etc.)
        std::vector<std::string> string_array_value;

        // Typed accessors
        uint32_t asUInt32() const;
        uint64_t asUInt64() const;
        /** @brief Read an integer scalar exactly; reject negative, malformed, or non-integer values. */
        uint64_t asUInt64Checked() const;
        /** @brief Widen an integer array exactly; reject negative elements and malformed payloads. */
        std::vector<uint64_t> asUInt64Array() const;
        /** @brief Read signed integer elements exactly; reject unsigned values above INT64_MAX. */
        std::vector<int64_t> asInt64Array() const;
        float asFloat32() const;
        std::string asString() const;
        uint64_t asArrayLength() const { return array_length; }
        const std::vector<std::string> &asStringArray() const { return string_array_value; }
    };

    /**
     * @brief Resolve a supported native GGUF weight type, including floating point.
     * @throws std::invalid_argument for runtime-only or unsupported source formats.
     */
    TensorType ggufToTensorType(GGUFTensorType type);

    /**
     * @brief GGUF tensor metadata
     */
    struct GGUFTensorInfo
    {
        std::string name;
        std::vector<uint64_t> dimensions;
        GGUFTensorType type;
        uint64_t offset;     // Byte offset from data_offset (NOT file start!)
        uint64_t size_bytes; // Total size in bytes
        uint16_t split_idx;  // Index of split file containing this tensor (0 = main file)

        // Helper methods
        bool isQuantized() const;
        size_t getTypeSize() const;  // Bytes per block
        size_t getBlockSize() const; // Elements per block
    };

    /**
     * @brief Parsed GGUF model metadata
     */
    struct GGUFModel
    {
        // Header
        uint32_t version = 0;
        uint64_t tensor_count = 0;
        uint64_t metadata_kv_count = 0;
        uint32_t alignment = 32;

        // Metadata
        std::string architecture;      // "qwen2", "llama", etc.
        uint64_t context_length = 0;   // max_position_embeddings
        uint64_t embedding_length = 0; // hidden_size (d_model)
        uint64_t block_count = 0;      // num_hidden_layers
        uint64_t head_count = 0;       // num_attention_heads
        uint64_t head_count_kv = 0;    // num_key_value_heads (GQA)
        uint64_t key_length = 0;       // attention.key_length (head_dim); 0 = use d_model/n_heads
        uint64_t value_length = 0;     // attention.value_length; 0 = use key_length
        uint64_t vocab_size = 0;       // vocabulary size
        float rope_theta = 10000.0f;   // RoPE base frequency
        float rms_norm_eps = 1e-6f;    // RMSNorm epsilon (default 1e-6 for Qwen2/LLaMA)

        std::map<std::string, GGUFValue> metadata;
        std::vector<GGUFTensorInfo> tensors;
        std::unordered_map<std::string, size_t> tensor_index;

        uint64_t data_offset = 0; // Byte offset to tensor data region

        // Multi-part GGUF support
        uint16_t split_count = 1;                 // Number of split files (1 = no split)
        uint16_t split_no = 0;                    // This file's split index (0-based)
        std::vector<std::string> split_paths;     // Paths to all split files
        std::vector<uint64_t> split_data_offsets; // Data offset for each split

        // Helper methods
        void rebuildTensorIndex();
        bool hasMetadata(const std::string &key) const;
        GGUFTensorInfo *findTensor(const std::string &name);
        const GGUFTensorInfo *findTensor(const std::string &name) const;
    };

    /**
     * @brief Resolve the dense FFN width shared by graph construction and memory planning.
     *
     * This is the single authority for `d_ff`: graph configuration
     * (`IModelLoader::feedForwardLength`) and `ModelMemoryProfile` both call it,
     * so admitted and registered arena roots always use one width. Precedence:
     * `<arch>.feed_forward_length`, then the MoE shared-expert width, then the
     * routed-expert width, then the dense `blk.N.ffn_gate.weight` /
     * `blk.N.ffn_up.weight` row count. Router (`ffn_gate_inp`), shared-expert
     * and packed-expert tensors are deliberately not dense FFN evidence: the
     * router's expert axis once masqueraded as `d_ff` and under-admitted the
     * Qwen3.6-35B-A3B CPU arena.
     * @param model Parsed GGUF metadata and tensor directory.
     * @return Dense FFN width, or 0 when the source declares none.
     */
    uint64_t ggufFeedForwardLength(const GGUFModel &model);

    // =============================================================================
    // GGUF LOADER
    // =============================================================================

    /**
     * @brief Streamlined GGUF model loader for V2
     *
     * Implements IModelLoader interface for production GGUF file loading.
     *
     * Usage:
     *   ModelLoader loader;
     *   if (!loader.loadModel("model.gguf")) { error(); }
     *   auto embedding = loader.loadTensor("token_embd.weight", device_idx);
     *   auto wq = loader.loadTensor("blk.0.attn_q.weight", device_idx);
     */
    class ModelLoader : public IModelLoader
    {
    public:
        /**
         * @brief Construct ModelLoader with optional TensorFactory
         * @param factory TensorFactory for NUMA-aware tensor creation (optional)
         */
        explicit ModelLoader(TensorFactory *factory = nullptr);
        /** @brief Retire predictor/target file resources before their shared tensor factory. */
        ~ModelLoader() override;

        /**
         * @brief Enable or disable mmap-based file loading
         *
         * When enabled (default), the GGUF file is memory-mapped during loadModel().
         * GPU targets use demand paging; CPU targets may prefault for NUMA-local
         * access. Native quantized tensors and contiguous slices can then reference
         * the mapping directly without anonymous host copies.
         *
         * When disabled (--no-mmap), falls back to the original ifstream + file_mutex_
         * path. This mode may require host memory proportional to the materialized
         * weights and is therefore not the bounded-memory GPU loading path.
         *
         * Must be called BEFORE loadModel().
        */
        void setUseMmap(bool use_mmap) { use_mmap_ = use_mmap; }

        /**
         * @brief Report whether this loader uses file-backed mapped tensors.
         *
         * Model loading policy is applied before the GGUF is opened. Consumers
         * that size transient host-memory requirements must query the effective
         * loader state instead of carrying a second copy of the configuration:
         * a GPU mmap load can stream through the bounded pinned staging ring,
         * while the non-mmap path materializes ordinary host allocations.
         *
         * @return true when tensor payloads are backed by the model-file mmap.
         */
        [[nodiscard]] bool usesMmap() const noexcept { return use_mmap_; }

        /**
         * @brief Skip page cache eviction during NUMA mmap
         *
         * When enabled, MmapRegion::create() will NOT call POSIX_FADV_DONTNEED
         * before the NUMA first-touch loop. Use this in multi-rank mode after
         * MmapRegion::prepopulatePageCache() has warmed the page cache, so that
         * the first-touch loop faults from cache (fast) instead of disk (slow).
         *
         * Must be called BEFORE loadModel().
         */
        void setSkipMmapCacheEviction(bool skip) { skip_mmap_cache_eviction_ = skip; }

        /**
         * @brief Declare how the caller will consume GGUF tensor payloads.
         *
         * Dense CPU inference receives NUMA-bound eager residency. Device
         * staging and sparse selection remain demand-paged so initialization
         * never reads unrelated model bytes. Must be called before loadModel().
         *
         * @param pattern Payload lifetime and access-density contract.
         */
        void setPayloadAccessPattern(ModelPayloadAccessPattern pattern)
        {
            payload_access_pattern_ = pattern;
        }

        /**
         * @brief Check if mmap is active (file successfully memory-mapped)
         */
        bool isMmapActive() const { return mmap_region_ != nullptr; }

        /**
         * @brief Get shared_ptr to the mmap region for a given tensor
         *
         * Tensors hold this to keep the mmap alive for zero-copy access.
         * Returns the appropriate region for split files.
         */
        std::shared_ptr<MmapRegion> getMmapRegion(const GGUFTensorInfo *info) const
        {
            if (predictor_loader_ && info && predictor_loader_->hasTensor(info->name))
                return predictor_loader_->getMmapRegion(info);
            if (!mmap_region_)
                return nullptr;
            if (model_.split_count > 1 && info->split_idx > 0)
            {
                size_t idx = info->split_idx - 1;
                return (idx < split_mmap_regions_.size()) ? split_mmap_regions_[idx] : nullptr;
            }
            return mmap_region_;
        }

        /**
         * @brief Load GGUF file and parse metadata
         * @param file_path Path to .gguf model file
         * @return true if successful, false on error
         */
        bool loadModel(const std::string &file_path);

        /**
         * @brief Authenticate and bind one explicit shared predictor before any tensor materialization.
         * @param source User-selected GGUF path; its original directory remains separate.
         * @param materialization Explicit active or metadata-only source usage, sealed with the identity.
         * @throws std::logic_error If already bound, unloaded, or payload loading has begun.
         * @throws std::invalid_argument If exact source metadata/roles are incompatible.
         */
        void bindSharedPredictor(const SharedPredictorGGUFSource &source,
            SharedPredictorMaterialization materialization,
            bool repack_q4_0 = false);

        /**
         * @brief Bind the drafter packed inside this target, as its own directory over the same files.
         * @param materialization Active, or metadata-only when speculation is off.
         * @throws std::invalid_argument If the embedded directory is incomplete or belongs to another target.
         */
        void bindEmbeddedDrafter(SharedPredictorMaterialization materialization);

        /**
         * @brief Resolve and bind the one drafter source of a request.
         * @param external Explicit `--mtp-model`; it replaces an embedded drafter as a whole.
         * @param materialization Active, or metadata-only when speculation is off.
         * @param repack_q4_0 Qwen predictor repack policy; rejected for DeepSeek-V4 drafters.
         * @details Without either source nothing is bound. Tensors of two sources never mix.
         */
        void bindRequestedDrafter(const std::optional<SharedPredictorGGUFSource> &external,
            SharedPredictorMaterialization materialization, bool repack_q4_0 = false);

        /** @return Whether the loaded target file packs a drafter, bound or not. */
        bool embedsDrafter() const noexcept { return embeds_drafter_ && directory_view_ == GGUFDirectoryView::Target; }

        /** @return Origin of the bound V4 drafter, or nullopt without one. */
        std::optional<DrafterOrigin> drafterOrigin() const noexcept;

        /** @brief Permanently seal metadata-time source selection before weight admission/preparation. */
        void sealTensorSources() override;

        /** @return Ordered complete main shard set followed by the explicitly selected predictor shards. */
        std::vector<std::string> artifactPaths() const;

        /** @return Canonical immutable-row-table file/offset/geometry descriptor for per_layer_token_embd.weight. */
        ImmutableRowTableSource immutableRowTableSource() const;

        /** @return Original Flash Next predictor directory paired with predictorManifest(), or nullptr. */
        const GGUFModel *ggufPredictorDirectory() const noexcept override;

        /** @return Sealed active/inactive preparation policy for the admitted source. */
        SharedPredictorMaterialization predictorMaterialization() const noexcept { return predictor_materialization_; }
        /** @return True iff external shared predictor Q8_0 matrices are repacked to Q4_0 at load (Track 77 Lever C). */
        bool predictorRepackQ4_0() const noexcept { return predictor_repack_q4_0_; }
        /**
         * @brief Authenticate the retained original predictor before a runner borrows the model.
         * @param requested Exact authored source, or absence for a main-only model.
         * @param materialization Active/inactive preparation required by the original MTP capacity.
         * @param repack_q4_0 Required Track 77 Lever C Q8_0->Q4_0 repack policy.
         * @throws std::invalid_argument For changed source presence/path or preparation policy.
         * @note Uses the child loader's original file path; split directories describe shards,
         *       and are legitimately empty for an unsplit predictor. No file is reopened.
         */
        void requireSharedPredictorSource(const std::optional<SharedPredictorGGUFSource>& requested,
            SharedPredictorMaterialization materialization,
            bool repack_q4_0 = false) const;


        /** @return Recurrent Qwen4Exp predictor manifest, or nullptr. */
        const Qwen4ExpSidecarManifest *predictorManifest() const noexcept override;
        /** @return Authenticated NemoChonk MTP sidecar manifest, or nullptr. */
        const NemoChonkSidecarManifest *nemoChonkPredictorManifest() const noexcept override;

        /** @return Authenticated DSpark pair, including for metadata-only binding, or nullptr. */
        const deepseek4::DeepSeekV4DrafterManifest *drafterManifest() const noexcept;

        /** @return Startup-sealed ordered target/draft filesystem revision, absent without a pair. */
        std::optional<std::string_view> drafterArtifactIdentity() const noexcept;

        /**
         * @brief Borrow the original separate loader for DSpark weight quotation and preparation.
         * @return Sealed draft source, whose lifetime is owned by this target loader.
         * @throws std::logic_error If the target does not own an active DSpark source.
         * @note DSpark block names overlap the main directory and never enter its name lookup.
         */
        ModelLoader &requireActiveDrafterSource();


        /**
         * @brief Initialize a minimal valid model structure for testing
         *
         * Creates a dummy GGUFModel with valid defaults to prevent accessing
         * uninitialized memory in unit tests. Does not load any actual file.
         */
        void initializeTestModel(uint32_t block_count = 1);

        // =========================================================================
        // IModelLoader Implementation
        // =========================================================================

        /**
         * @brief Check if model has been loaded
         */
        bool isLoaded() const override { return loaded_; }

        /**
         * @brief Check if a tensor exists in the model
         * @param tensor_name Name of tensor to check
         * @return true if tensor exists, false otherwise
         */
        bool hasTensor(const std::string &tensor_name) const override;

        /** @copydoc IModelLoader::nativeWeightSourcePlacement */
        CPUStoragePlacement nativeWeightSourcePlacement() const override;

        /** @copydoc IModelLoader::nativeWeightSourceGeometry */
        NativeWeightSourceGeometry nativeWeightSourceGeometry(const std::string &name) override;

        /** @copydoc IModelLoader::nativeWeightSourceFileLocation */
        std::optional<NativeWeightSourceFileLocation>
        nativeWeightSourceFileLocation(const std::string &name) const override;

        /** @copydoc IModelLoader::readNativeWeightSourceWindow */
        void readNativeWeightSourceWindow(
            const std::string &name, const NativeWeightSourceWindow &window,
            std::span<std::byte> destination) override;

        /**
         * @brief Get tensor shape without loading the full tensor
         * @param name Tensor name
         * @return Optional vector of dimensions, or std::nullopt if tensor not found
         */
        std::optional<std::vector<size_t>> getTensorShape(const std::string &name) const override;

        /**
         * @brief Get parsed model metadata
         */
        const GGUFModel &getModel() const { return model_; }

        /** @return Original immutable tensor descriptor from its physical artifact, or nullptr. */
        const GGUFTensorInfo *tensorInfo(const std::string &name) const;

        /** @brief Return the exact immutable source directory without materialization. */
        const GGUFModel *ggufDirectory() const noexcept override { return &model_; }

        /**
         * @brief Load tensor from GGUF file with new weight precision API
         * @param tensor_name Name of tensor (e.g., "token_embd.weight", "blk.0.attn_q.weight")
         * @param device Device for tensor placement (default: CPU)
         * @param weight_precision How to load the weight:
         *       - NATIVE: Keep in original GGUF format (default, dequantize on-the-fly)
         *       - CONVERT_TO_FP32: Dequantize to FP32 at load time
         *       - CONVERT_TO_BF16: Dequantize to BF16 at load time
         *       - CONVERT_TO_FP16: Dequantize to FP16 at load time
         *       - CONVERT_TO_INT8: Dequantize to INT8 at load time
         * @return Tensor with appropriate type or nullptr on error
         */
        std::shared_ptr<TensorBase> loadTensor(const std::string &tensor_name,
                                               DeviceId device = DeviceId::cpu(),
                                               WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        /**
         * @brief Load a row slice of a tensor from GGUF file (memory-efficient)
         *
         * Only reads the bytes for rows [row_start, row_end) from the GGUF file,
         * creating a tensor with shape [row_end - row_start, cols]. This is used
         * for tensor parallelism to avoid loading full weights on each MPI rank.
         *
         * @param tensor_name Name of tensor (e.g., "blk.0.attn_output.weight")
         * @param row_start First row to load (0-indexed)
         * @param row_end One past the last row to load
         * @param device Device for tensor placement (default: CPU)
         * @param weight_precision How to load the weight (NATIVE recommended)
         * @return Tensor with shape [row_end - row_start, cols] or nullptr on error
         *
         * @note Only works for 2D weight matrices
         * @note row_start must be aligned to block boundaries for quantized tensors
         */
        std::shared_ptr<TensorBase> loadTensorRowSlice(const std::string &tensor_name,
                                                       size_t row_start, size_t row_end,
                                                       DeviceId device = DeviceId::cpu(),
                                                       WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        /**
         * @brief Load a column slice of a tensor from GGUF file (memory-efficient)
         *
         * Reads only the columns [col_start, col_end) from the GGUF file for each row,
         * creating a tensor with shape [rows, col_end - col_start]. This is used for
         * column-parallel tensor parallelism (e.g., FFN Gate/Up/Down weights).
         *
         * For quantized tensors, col_start and col_end must be aligned to block boundaries.
         * The function reads row-by-row, extracting only the needed blocks per row.
         *
         * @param tensor_name Name of tensor (e.g., "blk.0.ffn_down.weight")
         * @param col_start First column to load (0-indexed, block-aligned for quantized)
         * @param col_end One past the last column to load (block-aligned for quantized)
         * @param device Device for tensor placement (default: CPU)
         * @param weight_precision How to load the weight (NATIVE recommended)
         * @return Tensor with shape [rows, col_end - col_start] or nullptr on error
         *
         * @note Only works for 2D weight matrices
         * @note For quantized tensors, col_start/col_end must be multiples of block_size
         */
        std::shared_ptr<TensorBase> loadTensorColumnSlice(const std::string &tensor_name,
                                                          size_t col_start, size_t col_end,
                                                          DeviceId device = DeviceId::cpu(),
                                                          WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        /**
         * @brief Load an expert slice of a 3D MoE tensor from GGUF file
         *
         * Reads only experts [expert_start, expert_end) from a 3D tensor with shape
         * [ne0, ne1, num_experts]. Each expert's data is contiguous in memory, so this
         * reads a single contiguous byte range. Returns a 3D tensor with shape
         * [ne0, ne1, expert_end - expert_start].
         *
         * @param tensor_name Name of tensor (e.g., "blk.0.ffn_gate_exps.weight")
         * @param expert_start First expert to load (0-indexed)
         * @param expert_end One past the last expert to load
         * @param device Device for tensor placement (default: CPU)
         * @param weight_precision How to load the weight (NATIVE recommended)
         * @return Tensor with shape [ne0, ne1, local_count] or nullptr on error
         */
        std::shared_ptr<TensorBase> loadTensorExpertSlice(const std::string &tensor_name,
                                                          size_t expert_start, size_t expert_end,
                                                          DeviceId device = DeviceId::cpu(),
                                                          WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        /**
         * @brief Pack an explicit sorted expert-ID selection from a 3D GGUF tensor.
         *
         * Contiguous selections retain the zero-copy slice path. Discontiguous
         * selections coalesce adjacent source IDs and copy those spans into one
         * NUMA-local packed tensor whose slot order matches @p expert_ids.
         */
        std::shared_ptr<TensorBase> loadTensorExpertSelection(
            const std::string &tensor_name,
            const std::vector<size_t> &expert_ids,
            DeviceId device = DeviceId::cpu(),
            WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        /** @copydoc IModelLoader::loadTensorExpertProjectionSlice */
        std::shared_ptr<TensorBase> loadTensorExpertProjectionSlice(
            const std::string &tensor_name, const WeightSliceSpec &slice,
            DeviceId device = DeviceId::cpu(),
            WeightPrecision weight_precision = WeightPrecision::NATIVE) override;

        // =========================================================================
        // IModelLoader - Metadata Accessors
        // =========================================================================

        std::vector<std::string> tensorNames() const override;
        /** @return Main inventory plus consumed predictor roles; dense exported indexers remain discoverable only. */
        std::vector<std::string> materializationNames() const override;
        std::string architecture() const override { return model_.architecture; }
        size_t tensorCount() const override;
        size_t totalBytes() const override;

        int getInt(const std::string &key, int default_val = 0) const override;
        uint64_t getUInt64(const std::string &key, uint64_t default_val = 0) const override;
        float getFloat(const std::string &key, float default_val = 0.0f) const override;
        std::string getString(const std::string &key, const std::string &default_val = "") const override;

        // Convenience accessors (common hyperparameters)
        uint64_t blockCount() const override { return model_.block_count; }
        uint64_t embeddingLength() const override { return model_.embedding_length; }
        uint64_t headCount() const override { return model_.head_count; }
        uint64_t headCountKV() const override { return model_.head_count_kv; }
        uint64_t vocabSize() const override { return model_.vocab_size; }
        uint64_t contextLength() const override { return model_.context_length; }
        uint64_t feedForwardLength() const override { return ggufFeedForwardLength(model_); }
        uint64_t keyLength() const override { return model_.key_length; }
        float ropeTheta() const override { return model_.rope_theta; }
        float rmsNormEps() const override { return model_.rms_norm_eps; }

        void releaseMmapRegions() override
        {
            if (predictor_loader_) predictor_loader_->releaseMmapRegions();
            if (mmap_region_)
            {
                LOG_DEBUG("[ModelLoader] Releasing mmap region ("
                          << (mmap_region_->size() / (1024 * 1024)) << " MB)");
                mmap_region_.reset();
            }
            for (auto &region : split_mmap_regions_)
            {
                if (region)
                {
                    LOG_DEBUG("[ModelLoader] Releasing split mmap region ("
                              << (region->size() / (1024 * 1024)) << " MB)");
                    region.reset();
                }
            }
            split_mmap_regions_.clear();
        }

        size_t adviseMmapDontneed() override
        {
            size_t total = predictor_loader_ ? predictor_loader_->adviseMmapDontneed() : 0;
            if (mmap_region_)
            {
                total += mmap_region_->adviseDontneed();
            }
            for (auto &region : split_mmap_regions_)
            {
                if (region)
                    total += region->adviseDontneed();
            }
            if (total > 0)
            {
                LOG_DEBUG("[ModelLoader] Advised DONTNEED on durable mmap regions ("
                          << (total / (1024 * 1024)) << " MB)");
            }
            return total;
        }

    private:
        /**
         * @brief Share original expert selection storage and copying with exact projection slices.
         * @param tensor_name Original sealed source tensor.
         * @param expert_ids Sorted unique original expert slots, never participant ownership.
         * @param projection Null only for the existing complete-expert API; otherwise explicit full-source coordinates.
         * @param device Existing target placement.
         * @param weight_precision Original caller precision; projection slices require NATIVE.
         * @return The sole final owned native storage, with no hidden parent materialization.
         */
        std::shared_ptr<TensorBase> loadTensorExpertSelectionImpl(
            const std::string &tensor_name, const std::vector<size_t> &expert_ids,
            const WeightSliceSpec *projection, DeviceId device, WeightPrecision weight_precision);

        // Tensor factory (created internally if not provided)
        TensorFactory *factory_;
        std::unique_ptr<TensorFactory> owned_factory_; // Owned factory if created internally
        std::shared_ptr<IMPIContext> owned_mpi_ctx_;   // Owned MPI context for owned factory

        // Parsing helpers
        bool parseHeader();
        bool parseMetadata();
        bool parseTensorInfo();
        void extractModelMetadata();

        // Multi-part GGUF helpers
        bool loadSplitFiles();
        std::string generateSplitPath(const std::string &base_path, uint16_t split_no, uint16_t split_count);
        bool parseSplitPath(const std::string &split_path, std::string &prefix, uint16_t &split_no, uint16_t &split_count);

        // INT8 dequantization helpers
        std::shared_ptr<TensorBase> dequantizeToINT8(
            const GGUFTensorInfo *info,
            const std::vector<size_t> &shape,
            const std::vector<uint8_t> &raw);

        // FP32 dequantization (comprehensive support for all quantized formats)
        std::shared_ptr<TensorBase> dequantizeToFP32(
            const GGUFTensorInfo *info,
            const std::vector<size_t> &shape,
            const std::vector<uint8_t> &raw);

        void dequantizeIQ4_NLToFP32(
            const std::vector<uint8_t> &raw,
            std::vector<float> &fp32_buffer,
            const std::vector<size_t> &shape);
        void dequantizeQ8_0ToFP32(
            const std::vector<uint8_t> &raw,
            std::vector<float> &fp32_buffer,
            const std::vector<size_t> &shape);
        void dequantizeQ4_0ToFP32(
            const std::vector<uint8_t> &raw,
            std::vector<float> &fp32_buffer,
            const std::vector<size_t> &shape);
        void dequantizeQ6_KToFP32(
            const std::vector<uint8_t> &raw,
            std::vector<float> &fp32_buffer,
            const std::vector<size_t> &shape);

        // Low-level readers
        template <typename T>
        bool readValue(T &value);
        bool readString(std::string &str);
        bool readArray(GGUFValue &value);

        /**
         * @brief Seal the source set and select the original owner for a native tensor operation.
         * @return Predictor loader only for its authenticated original names; nullptr means main.
         *
         * Binding and sealing share one lock, so a materialization cannot race source replacement.
         */
        ModelLoader *sealAndSelectTensorSource(const std::string &name);

        // Source binding is a metadata-only startup transaction. Both loaders share factory_.
        mutable std::mutex source_mutex_;
        std::atomic<bool> tensor_sources_sealed_{false};
        SharedPredictorMaterialization predictor_materialization_ = SharedPredictorMaterialization::Inactive;
        bool predictor_repack_q4_0_ = false;
        std::unordered_map<std::string, GGUFTensorInfo> repacked_q4_0_tensor_infos_;
        std::unique_ptr<ModelLoader> predictor_loader_;
        std::unique_ptr<Qwen4ExpSidecarManifest> predictor_manifest_;
        /**
         * @brief Read evenly spaced rows of borrowed tables as BF16 bytes for checkpoint identity.
         * @return nullopt if a table is absent or its encoding does not hold BF16 exactly;
         *         an empty string if an F32 table holds values BF16 cannot.
         */
        std::optional<std::string> sampledBF16Rows(std::span<const char *const> names, std::uint64_t rows) const;

        GGUFDirectoryView directory_view_ = GGUFDirectoryView::Target; ///< Fixed before loadModel().
        bool embeds_drafter_ = false;                                   ///< The container holds both directories.
        std::optional<DrafterArtifactManifest> drafter_record_;         ///< Exporter record of this container.
        struct DrafterSource;
        std::unique_ptr<DrafterSource> drafter_source_; ///< Separate namespace, not routed by main tensor name.
        std::unique_ptr<NemoChonkSidecarManifest> nemochonk_predictor_manifest_;

        /** @brief Transcode a loaded Q8_0 tensor into a genuine Q4_0Tensor for Track 77 Lever C. */
        std::shared_ptr<TensorBase> maybeRepackQ8ToQ4_0(
            const std::string &tensor_name,
            std::shared_ptr<TensorBase> loaded,
            WeightPrecision requested_precision);

        // State
        bool loaded_ = false;
        std::string file_path_;
        std::ifstream file_stream_;
        std::vector<std::ifstream> split_streams_; // Additional file streams for multi-part GGUF
        std::vector<int> read_fds_;                // Lock-free POSIX pread() descriptors per split (0 = main file)
        GGUFModel model_;
        mutable std::mutex file_mutex_; // Protects file_stream_ and split_streams_ for thread-safety

        /** @brief Close all owned POSIX read descriptors without throwing. */
        void closeReadFds() noexcept;

        // mmap state (when use_mmap_ is true)
        bool use_mmap_ = true;
        bool skip_mmap_cache_eviction_ = false;
        ModelPayloadAccessPattern payload_access_pattern_ =
            ModelPayloadAccessPattern::DenseCpuResident;
        std::shared_ptr<MmapRegion> mmap_region_;                     // Main file mmap (shared for zero-copy tensors)
        std::vector<std::shared_ptr<MmapRegion>> split_mmap_regions_; // Split file mmaps

        /**
         * @brief Get pointer into mmap'd region for a tensor's data
         * @param info Tensor metadata (contains offset and split_idx)
         * @return Pointer to tensor data in mmap region, or nullptr if not mmap'd
         */
        const uint8_t *getMmapPtr(const GGUFTensorInfo *info) const;
        /** @return Whether a card takes the BF16 words of this tensor from the mapped file. Beside the n-gram table of DeepSeek-V4.1 a host has no room for copies. */
        bool uploadsMappedBF16(const GGUFTensorInfo &info, DeviceId device) const;

        /**
         * @brief Get the data offset for a tensor's split file
         * @param info Tensor metadata
         * @return Data offset for the file containing this tensor
         */
        uint64_t getDataOffset(const GGUFTensorInfo *info) const;
    };

    // =============================================================================
    // TEMPLATE IMPLEMENTATIONS
    // =============================================================================

    template <typename T>
    bool ModelLoader::readValue(T &value)
    {
        return file_stream_.read(reinterpret_cast<char *>(&value), sizeof(T)).good();
    }

} // namespace llaminar2
