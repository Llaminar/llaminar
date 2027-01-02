/**
 * @file RenderedPrompt.h
 * @brief Prompt text together with the places where it holds control tokens.
 */
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
    /**
     * @brief What a chat format renders.
     * @details A user, a file or a tool may write the spelling of a control token, for example "</think>". A format that knows which
     * ones it wrote itself lists them in @ref control, and every other occurrence is ordinary text. Without the list every
     * spelling counts as the token.
     */
    struct RenderedPrompt
    {
        /** @brief One control token: bytes [begin, begin + size) of the text. */
        struct Control
        {
            std::size_t begin = 0, size = 0;
        };
        std::string text;
        std::optional<std::vector<Control>> control; ///< Ascending, without overlap.

        /** @brief Append ordinary text. */
        void append(std::string_view ordinary) { text += ordinary; }
        /** @brief Append the spelling of one control token. */
        void appendControl(std::string_view token)
        {
            if (!control) control.emplace();
            control->push_back({text.size(), token.size()});
            text += token;
        }
    };
} // namespace llaminar2
