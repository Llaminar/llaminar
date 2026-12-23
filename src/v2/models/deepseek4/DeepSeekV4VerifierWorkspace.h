/**
 * @file DeepSeekV4VerifierWorkspace.h
 * @brief Resolved pending and scratch roots for the exact-width target verifier family.
 *
 * The accepted-prefix publisher may read any layer's pending record after
 * the last verifier layer. Ordinary per-layer sparse/indexer work has ended
 * at that point and shares the same roots across the serial family. This
 * class quotes and names roots only; PhysicalMemoryAuthority admits them.
 */
#pragma once

#include "DeepSeekV4SpeculativeBankLayout.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"
#include "memory/GraphArenaStorageLayout.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Authenticated row and participant geometry bound before graph construction. */
struct DeepSeekV4VerifierWorkspaceGeometry
{
    DeviceId device;  ///< Actual consumer for these pending roots.
    int maxRows;      ///< Largest retained anchor plus proposal width, not execution extent.
    int heads;        ///< Actual local attention heads.
    int headDim;      ///< Original packed KV channels.
    int indexerTopK;  ///< Original selected ID stride, independent of live count.
};

/** @brief Typed layer interval addressing a disjoint pending arena root. */
struct DeepSeekV4PendingArenaView
{
    BufferId root;                 ///< Stable identity used by both producer and prefix writer.
    DeepSeekV4PendingBankView view; ///< Checked offset and native stride; allocation size only.
};

/** @brief Bytes of the root that keeps replaced committed state. */
struct DeepSeekV4ReplacedStateView
{
    BufferId root;
    std::size_t byteOffset, bytes;
};

/** @brief Independent root inventory for one participant's serial verifier family. */
class DeepSeekV4VerifierWorkspace final
{
public:
    /**
     * @brief Build exactly the BOM and binding view used by the verifier stages.
     * @param target Original participant bank geometry in its local layer order.
     * @param geometry Exact model and retained row policy, independent of live frontier.
     * @throws std::invalid_argument For unsupported backend or incomplete target geometry.
     * @throws std::overflow_error If an arena descriptor cannot represent the allocation.
     */
    DeepSeekV4VerifierWorkspace(const DeepSeekV4ArchiveGeometry &target, DeepSeekV4VerifierWorkspaceGeometry geometry)
        : geometry_(geometry), pending_(target, geometry.maxRows)
    {
        if (!geometry.device.is_valid() || (!geometry.device.is_cpu() && !geometry.device.is_cuda()) ||
            geometry.heads <= 0 || geometry.headDim <= 0 || geometry.headDim > kMaxHeadDim || geometry.indexerTopK < 0)
            throw std::invalid_argument("DeepSeek-V4 verifier workspace requires original native geometry");
        const auto rows = static_cast<std::size_t>(geometry.maxRows);
        for (std::size_t i = 0; i < roots_.size(); ++i)
        {
            const auto bank = static_cast<DeepSeekV4PendingBank>(i);
            const auto bytes = pending_.rootBytes(bank);
            if (!bytes) continue;
            const auto type = bank == DeepSeekV4PendingBank::Raw || bank == DeepSeekV4PendingBank::AttentionPool ||
                bank == DeepSeekV4PendingBank::IndexerPool ? BufferTensorType::INT32 : BufferTensorType::FP32;
            // Pool records have word-aligned strides. Projection rows retain
            // their original float extent; no extra per-layer padding is born.
            add(roots_[i], 1, bytes / sizeof(std::uint32_t), type, BufferRole::INOUT);
        }
        if (geometry.device.is_cuda())
        {
            add(BufferId::DSPARK_VERIFY_ATTN_PARTIALS, 1,
                quoteCUDADeepSeekV4VerifierSparsePartialFloats(geometry.maxRows, geometry.heads, geometry.headDim),
                BufferTensorType::FP32);
            // Verifier rows that run as decode rows write the committed bank. The descriptors of all layers come first, then per layer
            // what its rows replace (DeepSeekV4VerifierUndo.h). About 65 KB per layer with a shortlist and six rows.
            std::size_t at = (target.layers.size() * sizeof(VerifierUndoLayer) + 15u) / 16u * 16u;
            replaced_.reserve(target.layers.size());
            for (const auto &layer : target.layers)
            {
                const auto bytes = rows * verifierUndoStride(static_cast<std::uint32_t>(target.kvEntryBytes),
                    static_cast<std::uint32_t>(layer.compressorWidth), static_cast<std::uint32_t>(layer.indexerWidth));
                replaced_.push_back({BufferId::DSPARK_VERIFY_REPLACED_STATE, at, bytes});
                at += bytes;
            }
            add(BufferId::DSPARK_VERIFY_REPLACED_STATE, 1, at / sizeof(std::uint32_t), BufferTensorType::INT32, BufferRole::INOUT);
        }
        if (std::ranges::any_of(target.layers, [](const auto &layer) { return layer.ratio == 4; }))
        {
            if (geometry.indexerTopK == 0)
                throw std::invalid_argument("DeepSeek-V4 CSA verifier requires its original indexer stride");
            const auto topK = static_cast<std::size_t>(geometry.indexerTopK);
            add(BufferId::DSPARK_VERIFY_IDX_SELECTED, rows, topK, BufferTensorType::INT32);
            const auto total = quoteDeepSeekV4VerifierIndexerScoreFloats(geometry.maxRows, target.contextTokens);
            if (total) add(BufferId::DSPARK_VERIFY_IDX_SCORES, rows, total / rows, BufferTensorType::FP32);
        }
    }

    /** @return Actual registered declarations, excluding absent banks and backend-only scratch. */
    [[nodiscard]] std::span<const GraphArenaStorageEntry> entries() const noexcept { return entries_; }
    /** @return Exact immutable family and participant binding used to build these declarations. */
    [[nodiscard]] const DeepSeekV4VerifierWorkspaceGeometry &geometry() const noexcept { return geometry_; }
    /** @return Original pending layer subview; an absent bank has zero capacity and no registered root. */
    [[nodiscard]] DeepSeekV4PendingArenaView pending(std::size_t layer, DeepSeekV4PendingBank bank) const
    {
        return {roots_.at(static_cast<std::size_t>(bank)), pending_.view(layer, bank)};
    }
    /** @return Where layer @p layer keeps what its rows replace. CUDA only. */
    [[nodiscard]] DeepSeekV4ReplacedStateView replacedState(std::size_t layer) const { return replaced_.at(layer); }
    /** @return Where the descriptors of all layers are stored for the restore launch. CUDA only. */
    [[nodiscard]] DeepSeekV4ReplacedStateView replacedStateTable() const
    {
        if (replaced_.empty()) throw std::logic_error("DeepSeek-V4 verifier workspace keeps no replaced state on this device");
        return {BufferId::DSPARK_VERIFY_REPLACED_STATE, 0u, replaced_.size() * sizeof(VerifierUndoLayer)};
    }
    /** @return Checked common physical geometry for the verifier and its accepted-prefix publisher. */
    [[nodiscard]] const DeepSeekV4SpeculativeBankLayout &bankLayout() const noexcept { return pending_; }

private:
    /** @brief Declare a nonempty native FP32/INT32 root, with exact representable byte extent. */
    void add(BufferId id, std::size_t rows, std::size_t columns, BufferTensorType type,
        BufferRole role = BufferRole::SCRATCH)
    {
        if (!rows || !columns || rows > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t) / columns)
            throw std::overflow_error("DeepSeek-V4 verifier arena root extent");
        entries_.push_back({id, {.name = bufferIdName(id), .role = role, .shape = {rows, columns},
                                 .tensor_type = type, .device = geometry_.device}});
    }

    static constexpr std::array<BufferId, static_cast<std::size_t>(DeepSeekV4PendingBank::Count)> roots_{
        BufferId::DSPARK_VERIFY_PENDING_RAW, BufferId::DSPARK_VERIFY_PENDING_ATTN_POOL,
        BufferId::DSPARK_VERIFY_PENDING_IDX_POOL, BufferId::DSPARK_VERIFY_PENDING_ATTN_KV,
        BufferId::DSPARK_VERIFY_PENDING_ATTN_SCORE, BufferId::DSPARK_VERIFY_PENDING_IDX_KV,
        BufferId::DSPARK_VERIFY_PENDING_IDX_SCORE};
    DeepSeekV4VerifierWorkspaceGeometry geometry_;
    DeepSeekV4SpeculativeBankLayout pending_;
    std::vector<DeepSeekV4ReplacedStateView> replaced_;
    std::vector<GraphArenaStorageEntry> entries_;
};
} // namespace llaminar2::deepseek4
