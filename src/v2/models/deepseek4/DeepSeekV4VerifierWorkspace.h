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

#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4SpeculativeBankLayout.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"
#include "memory/GraphArenaStorageLayout.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Where the rows of a grouped target forward keep the attention state that they produce. */
enum class DeepSeekV4VerifierRows : std::uint8_t
{
    TentativeBanks, ///< Pending records beside the committed banks; the accepted prefix is published afterwards.
    DecodeRows      ///< The committed banks themselves, as ordinary decode rows; rows that are not committed are restored.
};

/** @brief Authenticated row and participant geometry bound before graph construction. */
struct DeepSeekV4VerifierWorkspaceGeometry
{
    DeviceId device;  ///< Actual consumer for these pending roots.
    int maxRows;      ///< Largest retained anchor plus proposal width, not execution extent.
    int heads;        ///< Actual local attention heads.
    int headDim;      ///< Original packed KV channels.
    int indexerTopK;  ///< Original selected ID stride, independent of live count.
    bool decodeRows = false; ///< CUDA: the rows run as ordinary decode rows (DeepSeekV4VerifierUndo.h) and need their persistent memory.
    bool servingUndo = false; ///< CUDA: single-device serving exact pre-sum rows keep replaced-state descriptors/banks without Hopper decode-flow banks.
};

/** @brief Typed layer interval addressing a disjoint pending arena root. */
struct DeepSeekV4PendingArenaView
{
    BufferId root;                 ///< Stable identity used by both producer and prefix writer.
    DeepSeekV4PendingBankView view; ///< Checked offset and native stride; allocation size only.
};

/** @brief An interval of the root that verifier rows use when they run as decode rows. */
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
            add(deepseek4::DSPARK_VERIFY_ATTN_PARTIALS, 1,
                quoteCUDADeepSeekV4VerifierSparsePartialFloats(geometry.maxRows, geometry.heads, geometry.headDim),
                BufferTensorType::FP32);
        }
        if (geometry.decodeRows || geometry.servingUndo)
        {
            if (!geometry.device.is_cuda()) throw std::invalid_argument("DeepSeek-V4 verifier rows run as decode rows on CUDA only");
            // Verifier rows that write per-seat/committed banks (DeepSeekV4VerifierUndo.h) keep their descriptors and
            // replaced-state slots in one root; Hopper decode-flow rows also store per-row post/pre dataflow banks.
            constexpr auto root = deepseek4::DSPARK_VERIFY_DECODE_ROWS;
            auto take = [&, at = std::size_t{0}](std::size_t bytes, std::size_t alignment) mutable {
                at = (at + alignment - 1u) / alignment * alignment;
                const DeepSeekV4ReplacedStateView view{root, at, bytes};
                at += bytes;
                end_ = at;
                return view;
            };
            descriptors_ = take(target.layers.size() * sizeof(VerifierUndoLayer), 16u);
            replaced_.reserve(target.layers.size());
            for (const auto &layer : target.layers)
            {
                replaced_.push_back(take(rows * verifierUndoStride(static_cast<std::uint32_t>(target.kvEntryBytes),
                    static_cast<std::uint32_t>(layer.compressorWidth), static_cast<std::uint32_t>(layer.indexerWidth)), 16u));
            }
            if (geometry.decodeRows)
            {
                postScratch_ = take(rows * decode_flow::kPostRowScratchBytes, 32u);
                // The banks need 256 bytes of alignment in memory, which the offset of a root does not give: one spare unit lets the stage align.
                postBanks_ = take((rows + 1u) * sizeof(decode_flow::PostAttentionBank), 256u);
                // The first grid also computes its rows at the same time: one bank per row, then the rounded inputs. 256 spare bytes for the same alignment.
                preBank_ = take(rows * decode_flow::kPreRowBytes + 256u, 256u);
            }
            else if (geometry.servingUndo)
            {
                // Staged packed raw records for the live rows of one serving layer so attention never sees later draft rows overwrite ring[pos % window] at pos >= window.
                preBank_ = take(rows * target.kvEntryBytes, 256u);
            }
            add(root, 1, (end_ + sizeof(std::uint32_t) - 1u) / sizeof(std::uint32_t), BufferTensorType::INT32, BufferRole::INOUT);
        }
        if (std::ranges::any_of(target.layers, [](const auto &layer) { return layer.ratio == 4; }))
        {
            if (geometry.indexerTopK == 0)
                throw std::invalid_argument("DeepSeek-V4 CSA verifier requires its original indexer stride");
            const auto topK = static_cast<std::size_t>(geometry.indexerTopK);
            add(deepseek4::DSPARK_VERIFY_IDX_SELECTED, rows, topK, BufferTensorType::INT32);
            const auto total = quoteDeepSeekV4VerifierIndexerScoreFloats(geometry.maxRows, target.contextTokens);
            if (total) add(deepseek4::DSPARK_VERIFY_IDX_SCORES, rows, total / rows, BufferTensorType::FP32);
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
    /** @return Where layer @p layer keeps what its rows replace. With decodeRows only, like the next three. */
    [[nodiscard]] DeepSeekV4ReplacedStateView replacedState(std::size_t layer) const { return replaced_.at(layer); }
    /** @return Where the descriptors of all layers are stored for the restore launch. */
    [[nodiscard]] DeepSeekV4ReplacedStateView replacedStateTable() const
    {
        if (replaced_.empty()) throw std::logic_error("DeepSeek-V4 verifier workspace keeps no replaced state on this device");
        return descriptors_;
    }
    /** @return Scratch of the second grid, kPostRowScratchBytes per row; and its banks, with one spare bank for alignment. */
    [[nodiscard]] DeepSeekV4ReplacedStateView postScratch() const noexcept { return postScratch_; }
    [[nodiscard]] DeepSeekV4ReplacedStateView postBanks() const noexcept { return postBanks_; }
    /** @return The banks of the first grid, one per row, with 256 spare bytes for alignment. */
    [[nodiscard]] DeepSeekV4ReplacedStateView preBank() const noexcept { return preBank_; }
    /** @return Checked common physical geometry for the verifier and its accepted-prefix publisher. */
    [[nodiscard]] const DeepSeekV4SpeculativeBankLayout &bankLayout() const noexcept { return pending_; }

private:
    /** @brief Declare a nonempty native FP32/INT32 root, with exact representable byte extent. */
    void add(BufferId id, std::size_t rows, std::size_t columns, BufferTensorType type,
        BufferRole role = BufferRole::SCRATCH)
    {
        if (!rows || !columns || rows > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t) / columns)
            throw std::overflow_error("DeepSeek-V4 verifier arena root extent");
        entries_.push_back({id, {.name = deepseek4::bufferIdName(id), .role = role, .shape = {rows, columns},
                                 .tensor_type = type, .device = geometry_.device}});
    }

    static constexpr std::array<BufferId, static_cast<std::size_t>(DeepSeekV4PendingBank::Count)> roots_{
        deepseek4::DSPARK_VERIFY_PENDING_RAW, deepseek4::DSPARK_VERIFY_PENDING_ATTN_POOL,
        deepseek4::DSPARK_VERIFY_PENDING_IDX_POOL, deepseek4::DSPARK_VERIFY_PENDING_ATTN_KV,
        deepseek4::DSPARK_VERIFY_PENDING_ATTN_SCORE, deepseek4::DSPARK_VERIFY_PENDING_IDX_KV,
        deepseek4::DSPARK_VERIFY_PENDING_IDX_SCORE};
    DeepSeekV4VerifierWorkspaceGeometry geometry_;
    DeepSeekV4SpeculativeBankLayout pending_;
    std::vector<DeepSeekV4ReplacedStateView> replaced_;
    DeepSeekV4ReplacedStateView descriptors_{}, postScratch_{}, postBanks_{}, preBank_{};
    std::size_t end_ = 0;
    std::vector<GraphArenaStorageEntry> entries_;
};
} // namespace llaminar2::deepseek4
