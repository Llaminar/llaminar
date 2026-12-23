/** @file DeepSeekV4ProjectionFP8Planes.h
 * @brief Exact FP8 form of the attention projections: identity, geometry and immutable pool lifetime.
 *
 * The checkpoint stores these matrices as E4M3 codes with one power of two per block of 128 x 128. A BF16 file holds the same values in twice
 * the bytes. The counted query wave of prefill reads query B and the index query in this form, the decode dataflow reads all six matrices.
 * The BF16 matrix stays the operand of every other program. Both payloads are priced at admission.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include <array>
#include <charconv>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

namespace llaminar2 { class LoadOrchestrator; }
namespace llaminar2::deepseek4
{
    enum class ProjectionFP8Role : std::uint8_t { QueryB, IndexQueryB, QueryA, RawKV, OutputA, OutputB };
    /** @return Whether only the decode dataflow reads this plane. Prefill keeps the BF16 operand of these roles. */
    [[nodiscard]] constexpr bool servesDecodeOnly(ProjectionFP8Role role) noexcept
    {
        return role != ProjectionFP8Role::QueryB && role != ProjectionFP8Role::IndexQueryB;
    }

    /** @brief Match complete original layer names, not an ambiguous q_b suffix. */
    struct ProjectionFP8Identity
    {
        int layer;
        ProjectionFP8Role role;
        constexpr bool operator==(const ProjectionFP8Identity &) const = default;

        [[nodiscard]] static std::optional<ProjectionFP8Identity> parse(std::string_view name)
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
            constexpr std::array<std::pair<std::string_view, ProjectionFP8Role>, 6> roles{{
                {"attn_q_b.weight", ProjectionFP8Role::QueryB}, {"indexer.attn_q_b.weight", ProjectionFP8Role::IndexQueryB},
                {"attn_q_a.weight", ProjectionFP8Role::QueryA}, {"attn_kv.weight", ProjectionFP8Role::RawKV},
                {"attn_output_a.weight", ProjectionFP8Role::OutputA}, {"attn_output_b.weight", ProjectionFP8Role::OutputB}}};
            for (const auto &[suffix, role] : roles)
                if (name == suffix) return ProjectionFP8Identity{layer, role};
            return std::nullopt;
        }
    };

    /** @brief E4M3 codes followed immediately by the biased exponent of each K128×N128 block. */
    class ProjectionFP8Layout final
    {
        unsigned rows_, width_;
    public:
        static constexpr unsigned recordBytes = 16;
        static constexpr unsigned packCells = 4096u * 1024u; ///< Weights that the packer holds as BF16 at a time.

        /** @brief Reject truncated dimensions and record counts before any allocation. */
        explicit constexpr ProjectionFP8Layout(std::size_t rows, std::size_t width) : rows_(static_cast<unsigned>(rows)), width_(static_cast<unsigned>(width))
        {
            constexpr auto block = SharedFP8Geometry::scaleBlock;
            if (!rows || rows != rows_ || rows % block || !width || width != width_ || width > packCells / block || packCells % width ||
                packCells / width % block || rows > std::numeric_limits<std::size_t>::max() / (2 * width) || plane().bytes() % recordBytes ||
                plane().bytes() / recordBytes > std::numeric_limits<int>::max())
                throw std::invalid_argument("DeepSeek-V4 FP8 projection requires complete weight blocks");
        }
        [[nodiscard]] constexpr unsigned rows() const { return rows_; }
        [[nodiscard]] constexpr unsigned width() const { return width_; }
        /** @return Rows that the packer converts at a time: whole blocks, so no exponent depends on the number of passes. */
        [[nodiscard]] constexpr unsigned packRows() const { return packCells / width_; }
        /** @return Whether the counted query wave can read the plane in complete tiles of N256 x K1024. */
        [[nodiscard]] constexpr bool queryPanels() const { return width_ == 1024u && rows_ % 256u == 0u; }
        [[nodiscard]] constexpr auto plane() const -> SharedFP8Geometry::WeightPlane
        {
            return SharedFP8Geometry::weightPlane(rows_, width_);
        }
        [[nodiscard]] constexpr int records() const { return static_cast<int>(plane().bytes() / recordBytes); }
    };
    static_assert(ProjectionFP8Layout(256, 1024).plane().bytes() % ProjectionFP8Layout::recordBytes == 0);
    // Shared and projection packing serialize on the same PMA source transaction.
    static_assert(ProjectionFP8Layout::packCells * sizeof(std::uint16_t) <= SharedFP8Geometry::packSourceAndScratchBytes());

    /** @brief Host-only prepared view. The retaining handle outlives every capture that embeds its address. */
    struct ProjectionFP8PreparedOwner
    {
        ProjectionFP8Identity identity;
        ProjectionFP8Layout layout;
        int ordinal;
        const std::uint8_t *codes;
        std::shared_ptr<const LoadOrchestrator> pool;

        [[nodiscard]] const std::uint8_t *exponents() const { return codes + layout.plane().codes; }
        /** @return Operand of the decode dataflow. */
        [[nodiscard]] decode_flow::ExactMatrix matrix() const { return {codes, exponents()}; }
        void requireBinding(ProjectionFP8Identity expected, int device, std::size_t n, std::size_t k) const
        {
            if (!pool || !codes || reinterpret_cast<std::uintptr_t>(codes) % 128u || ordinal != device ||
                expected != identity || n != layout.rows() || k != layout.width() ||
                (!servesDecodeOnly(identity.role) && !layout.queryPanels()))
                throw std::invalid_argument("DeepSeek-V4 FP8 projection lost its exact immutable weight binding");
        }
    };

    /** @brief The counted query wave orders its main projection before its optional indexer. */
    using QueryFP8Owners = std::array<std::shared_ptr<const ProjectionFP8PreparedOwner>, 2>;
}
