/** @file DeepSeekV4QueryFP8Planes.h
 * @brief Participant-local query weight geometry and immutable pool lifetime.
 *
 * Prefill and serial decode have different physical operands. The retained
 * BF16 GEMM remains the decode source; the same prepared binding also owns a
 * losslessly encoded prefill operand. Both payloads are priced at admission.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include <array>
#include <charconv>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>

namespace llaminar2 { class LoadOrchestrator; }
namespace llaminar2::deepseek4
{
    enum class QueryFP8Role : std::uint8_t { Main, Indexer };

    /** @brief Match complete original layer names, not an ambiguous q_b suffix. */
    struct QueryFP8Identity
    {
        int layer;
        QueryFP8Role role;
        constexpr bool operator==(const QueryFP8Identity &) const = default;

        [[nodiscard]] static std::optional<QueryFP8Identity> parse(std::string_view name)
        {
            if (!name.starts_with("blk.")) return std::nullopt;
            name.remove_prefix(4);
            const auto dot = name.find('.');
            // Signed from_chars accepts "-0". Reject it before it can alias layer zero.
            if (!dot || dot == name.npos || name.front() == '-' || (dot > 1 && name.front() == '0'))
                return std::nullopt;
            int layer = -1;
            const auto [end, error] = std::from_chars(name.data(), name.data() + dot, layer);
            if (error != std::errc{} || end != name.data() + dot || layer < 0) return std::nullopt;
            name.remove_prefix(dot + 1);
            if (name == "attn_q_b.weight") return QueryFP8Identity{layer, QueryFP8Role::Main};
            if (name == "indexer.attn_q_b.weight") return QueryFP8Identity{layer, QueryFP8Role::Indexer};
            return std::nullopt;
        }
    };

    /** @brief E4M3 codes followed immediately by the biased exponent of each K128×N128 block. */
    class QueryFP8Layout final
    {
        unsigned rows_;
    public:
        static constexpr unsigned reduction = 1024;
        static constexpr unsigned tileRows = 256;
        static constexpr unsigned recordBytes = 16;
        static constexpr unsigned packRows = 4096;

        /** @brief Reject truncated dimensions and record counts before any allocation. */
        explicit constexpr QueryFP8Layout(std::size_t rows, std::size_t width) : rows_(static_cast<unsigned>(rows))
        {
            if (!rows || rows != rows_ || rows % tileRows || width != reduction ||
                rows > std::numeric_limits<std::size_t>::max() / (2 * reduction) ||
                plane().bytes() / recordBytes > std::numeric_limits<int>::max())
                throw std::invalid_argument("DeepSeek-V4 prefill FP8 query requires complete N256 x K1024 panels");
        }
        [[nodiscard]] constexpr unsigned rows() const { return rows_; }
        [[nodiscard]] constexpr auto plane() const -> SharedFP8Geometry::WeightPlane
        {
            return SharedFP8Geometry::weightPlane(rows_, reduction);
        }
        [[nodiscard]] constexpr int records() const { return static_cast<int>(plane().bytes() / recordBytes); }
    };
    static_assert(QueryFP8Layout(256,1024).plane().bytes() % QueryFP8Layout::recordBytes == 0);
    // Shared and query packing serialize on the same PMA source transaction.
    static_assert(QueryFP8Layout::packRows * QueryFP8Layout::reduction * sizeof(std::uint16_t)
                  <= SharedFP8Geometry::packSourceAndScratchBytes());

    /** @brief Host-only prepared view. The retaining handle outlives the captured tensor maps. */
    struct QueryFP8PreparedOwner
    {
        QueryFP8Identity identity;
        QueryFP8Layout layout;
        int ordinal;
        const std::uint8_t *codes;
        std::shared_ptr<const LoadOrchestrator> pool;

        [[nodiscard]] const std::uint8_t *exponents() const { return codes + layout.plane().codes; }
        void requireBinding(QueryFP8Identity expected, int device, std::size_t n, std::size_t k) const
        {
            if (!pool || !codes || reinterpret_cast<std::uintptr_t>(codes) % 128u || ordinal != device ||
                expected != identity || n != layout.rows() || k != QueryFP8Layout::reduction)
                throw std::invalid_argument("DeepSeek-V4 prefill FP8 query lost its exact immutable weight binding");
        }
    };

    /** @brief The counted query wave orders its main projection before its optional indexer. */
    using QueryFP8Owners = std::array<std::shared_ptr<const QueryFP8PreparedOwner>, 2>;
}
