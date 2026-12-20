/**
 * @file NemoChonkAuxiliaryState.h
 * @brief Cache-owned prefix archive, restore, and reset of NemoChonk arena state banks.
 *
 * NemoChonk executes inside persistent cooperative megakernels backed by five
 * arena-owned state tensors:
 *  - Per-token append-only MQA-DSA banks (`NEMOCHONK_MQA_K_CACHE`,
 *    `NEMOCHONK_MQA_V_CACHE`, `NEMOCHONK_IDX_K_CACHE`), archived per logical
 *    token block in `exportBlock`/`importBlock`;
 *  - End-of-prefix GDP recurrent banks (`NEMOCHONK_GDP_CONV_STATE`,
 *    `NEMOCHONK_GDP_RECURRENCE_STATE`), archived at the prefix frontier in
 *    `exportEndpoint`/`importEndpoint` and zeroed on explicit cache `reset()`.
 *
 * No extra GPU/CPU memory is allocated by this owner; it borrows the already
 * admitted persistent arena tensors and transfers exact live extents on the
 * caller's explicit stream.
 */
#pragma once

#include "../../kernels/kvcache/CacheAuxiliaryState.h"

#include <cstddef>
#include <vector>

namespace llaminar2
{
class TensorBase;

/** @brief Borrowed NemoChonk arena state banks attached once to the canonical cache. */
class NemoChonkAuxiliaryState final : public ICacheAuxiliaryState
{
public:
    /** @brief Mapping from one global model layer to its slot in the MQA/IDX cache banks. */
    struct MQALayerSlot
    {
        int global_layer = 0; ///< Global model layer index.
        int mqa_slot = 0;     ///< Contiguous slot in NEMOCHONK_MQA_{K,V}_CACHE and NEMOCHONK_IDX_K_CACHE.
    };

    /** @brief Already-admitted arena owners and immutable dimensions. */
    struct Params
    {
        IKVCache &cache;                      ///< Canonical frontier owner this extension attaches to.
        DeviceId device;                      ///< Execution device that owns the arena banks.
        int max_seq_len = 0;                  ///< Per-slot token capacity of MQA/IDX cache banks.
        int mqa_head_dim = 256;               ///< Elements per token in K and V caches (FP32).
        int idx_head_dim = 128;               ///< Elements per token in indexer K cache (FP32).
        TensorBase *gdp_conv_state = nullptr; ///< NEMOCHONK_GDP_CONV_STATE (all local GDP layers).
        TensorBase *gdp_rec_state = nullptr;  ///< NEMOCHONK_GDP_RECURRENCE_STATE (all local GDP layers).
        TensorBase *mqa_k_cache = nullptr;    ///< NEMOCHONK_MQA_K_CACHE [slots, max_seq_len, mqa_head_dim].
        TensorBase *mqa_v_cache = nullptr;    ///< NEMOCHONK_MQA_V_CACHE [slots, max_seq_len, mqa_head_dim].
        TensorBase *idx_k_cache = nullptr;    ///< NEMOCHONK_IDX_K_CACHE [slots, max_seq_len, idx_head_dim].
        std::vector<MQALayerSlot> mqa_layers; ///< Global MQA layers owned by this participant.
    };

    explicit NemoChonkAuxiliaryState(Params params);

    /** @return Maximum block archive bytes across all owned MQA layers for @p block_size tokens. */
    std::size_t maximumBlockBytes(int block_size) const noexcept;

    /** @return Endpoint archive bytes (GDP conv + recurrence state). */
    std::size_t endpointBytes() const noexcept;

    const IKVCache &cache() const noexcept override { return params_.cache; }
    void initialize(void *exactStream) override;
    void requireReady(void *exactStream) const override;
    CacheAuxiliaryStateKind kind() const noexcept override { return CacheAuxiliaryStateKind::NemoChonk; }
    DeviceId device() const noexcept override { return params_.device; }
    std::size_t checkpointCapacity(int sequence) const override;
    std::size_t blockArchiveBytes(CacheAuxiliaryBlockRange range) const override;
    void reset(CacheAuxiliaryResetRange range, void *exactStream) override;
    void captureCheckpoint(int sequence, CacheAuxiliaryMemory destination, void *exactStream) const override;
    void restoreCheckpoint(int sequence, CacheAuxiliaryMemory source, void *exactStream) override;
    std::size_t endpointArchiveBytes(int sequence, int logicalTokens) const override;
    void exportEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory destination,
                        void *exactStream) const override;
    void importEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory source, void *exactStream) override;
    void exportBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory destination,
                     void *exactStream) const override;
    void importBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory source, void *exactStream) override;

private:
    int mqaSlotForLayer(int globalLayer) const noexcept;
    std::byte *tensorBase(TensorBase *tensor) const;
    void copyBytes(std::byte *archive, std::byte *bank, std::size_t bytes, CacheAuxiliaryMemoryDomain domain,
                   bool exporting, void *stream) const;
    void publishAll(void *stream) const;
    void requireArchive(int sequence, const CacheAuxiliaryMemory &memory, std::size_t bytes) const;

    Params params_;
    std::vector<TensorBase *> owners_;
    bool initialized_ = false;
};

} // namespace llaminar2
