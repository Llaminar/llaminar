/**
 * @file ROCmDeepSeekV4NativeAttention.h
 * @brief Native prefill/decode attention and raw-ring publication with exact device-issued geometry.
 *
 * HIP graphs have no device-updated work nodes, so this program follows the
 * retained-transaction family contract: every live-count class of the
 * original attention region is captured as one complete immutable transaction
 * (counting prefill rows admitted at capture; decode split chunks and
 * cooperative shortlist classes enumerated from the device-owned position
 * domain). The device controller publishes the immutable scheduler ticket and
 * the hosted executor submits the named retained transaction; no work node is
 * edited at replay and no host readback decides geometry.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <memory>
#include <optional>

namespace llaminar2::deepseek4::rocm
{
    /** @brief Phase owns arithmetic and control geometry, not an inference from storage shape. */
    enum class NativeAttentionPhase : std::uint8_t { CountedPrefill, FixedDecodePosition };

    /** @brief Original attention/state roles; a missing indexer is valid only for W/HCA. */
    struct NativeAttentionBinding
    {
        DeviceRowRange rows;
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        std::optional<IndexerTopKArgs> indexer;
        NativeAttentionPhase phase = NativeAttentionPhase::CountedPrefill;
    };

    /** @brief One immutable decode-split chunk count class (position-derived prefix). */
    enum class DecodeAttentionChunkClass : std::uint8_t { Chunks1, Chunks2, Chunks3, Chunks4 };

    /** @brief Exact admitted score/shortlist classes: zero (none) plus power-of-two buckets. */
    static constexpr int kShortlistBucketBits = 8; ///< Covers resident grids up to 256 CTAs.

    /** @brief One immutable captured member of the retained attention family. */
    struct NativeAttentionClass
    {
        unsigned rows = 0u;        ///< Prefill row-bucket extent (decode: 1); 0 = decode domain.
        unsigned scoreBlocks = 0u; ///< Cooperative shortlist grid extent (0 = no CSA).
        unsigned chunks = 1u;      ///< Decode split chunk prefix extent (prefill: 1).
    };

    /** @brief Enumerate the bounded decode family member count (chunks classes x shortlist buckets). */
    [[nodiscard]] constexpr std::size_t decodeAttentionFamilyCount() noexcept { return 4 * (kShortlistBucketBits + 1); }

    /** @brief Power-of-two row bucket covering @p rows, clamped to the admitted capacity. */
    [[nodiscard]] constexpr unsigned rowBucket(unsigned rows, unsigned capacity) noexcept
    {
        if (!rows) return 0u;
        unsigned bucket = 1u;
        while (bucket < rows && bucket < capacity) bucket <<= 1u;
        return bucket < rows ? capacity : bucket;
    }

    /** @brief Power-of-two shortlist bucket covering @p blocks, or 0 when no shortlist class is needed. */
    [[nodiscard]] constexpr unsigned shortlistBucket(unsigned blocks) noexcept
    {
        if (!blocks) return 0u;
        unsigned bucket = 1u;
        while (bucket < blocks && bucket < (1u << kShortlistBucketBits)) bucket <<= 1u;
        return bucket;
    }

    /** @brief Prepared graph-only attention chain, with no manufactured storage or launch arguments. */
    class NativeAttentionProgram final
    {
    public:
        /** @brief Authenticate original row aliases, geometry and loaded cooperative residency. */
        [[nodiscard]] static NativeAttentionProgram prepare(DeviceId device, const NativeAttentionBinding &binding,
            std::uint64_t workspaceGeneration);
        /** @brief Record the exact admitted family member behind one native capture. */
        void record(void *stream, std::uint64_t workspaceGeneration, const NativeAttentionClass &cls) const;
    private:
        struct Impl;
        /** @brief Retain the immutable native arguments and exact observed program resources. */
        explicit NativeAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
