/**
 * @file PagedKVPageRole.h
 * @brief The page role of a paged KV instance: the main model or the MTP shifted pairs.
 *
 * A dense or hybrid model keeps every page in the Main role. A model with
 * multi-token prediction keeps a second instance whose pages hold the
 * shifted (hidden, next-token) pairs the drafter reads; its coordinates
 * follow the model's `MTPShiftedCacheOrigin`, not the main row index. A page
 * of one role is never attached, imported, restored or exported as a page of
 * the other. The value is part of archive section headers and disk extent
 * identities, so the numbers are fixed.
 */
#pragma once
#include <cstdint>
#include <string_view>

namespace llaminar2
{
/** @brief Role of the pages of one paged KV instance. */
enum class PagedKVPageRole : std::uint8_t
{
    Main = 0,    ///< The model's own attention rows.
    Shifted = 1, ///< MTP shifted pairs, one row behind Main.
};

/** @return Stable diagnostic spelling of @p role. */
[[nodiscard]] constexpr std::string_view toString(PagedKVPageRole role) noexcept
{
    switch (role)
    {
    case PagedKVPageRole::Main:
        return "main";
    case PagedKVPageRole::Shifted:
        return "shifted";
    }
    return "unknown";
}
} // namespace llaminar2
