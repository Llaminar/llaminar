/**
 * @file DeepSeekV41ToolCallReader.h
 * @brief Reads the tool calls of DeepSeek-V4.1 while the answer arrives (parse_tool_calls in encoding/encoding.py of the model repository).
 *
 *   [answer text]\n\n<｜DSML｜ calls>
 *   <｜DSML｜ invoke name="f">
 *   <｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter>
 *   </｜DSML｜ invoke>
 *   </｜DSML｜ calls>
 *
 * - The model writes "｜DSML｜" in a tag with one token, and with ordinary tokens when it quotes a tag, for example while it repeats or
 *   writes a file. The server passes the places of the token, and every other spelling is then text. Otherwise a repeated section would
 *   run as a call.
 * - The section opens at "\n\n<｜DSML｜ calls>". Without the blank line, for example in a code fence, the tags are text that the model quotes.
 *   With known tokens nothing is quoted there: a tag outside of a section is then a mistake of the model, and its text an error.
 * - Parameters are read one after the other, so a value may contain every tag but the one that closes it. With known tokens the value may
 *   contain no tag: a token in it shows that the tag that closes the parameter is missing. The invoke and everything that the value
 *   swallowed are then text. The official parser accepts this, because it does not know the tokens.
 * - A missing string attribute, a repeated name, text between parameters, a value that is not JSON where string="false" says so, and a
 *   missing close tag reject the invoke, as the official parser does.
 * - Stricter than the official parser: a function name or a key that holds "\">" rejects the invoke. Its patterns take the shortest name
 *   that fits, so an invoke that is not closed would lend its name to the next one, and a head without its attribute would find one in the
 *   value: another function or a cut value would then run.
 * - Arguments keep the spelling of the model's JSON values. Blank text between tags is free.
 * - The answer ends with "</｜DSML｜ calls>". The official parser refuses an answer with text between the invokes or behind the section, also
 *   when this text is a second section. Here the good calls of the first section run, and the other text is returned as text with an error.
 *   Nothing in it runs.
 * - "space::name" calls the function of a tool that was declared with a namespace.
 */
#pragma once

#include "ToolCallTypes.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
    /** @brief How a tool tag is told from text that only looks like one. */
    enum class ToolTagRecognition
    {
        Spelling, ///< Every spelling is a tag.
        Token     ///< A DeepSeek-V4.1 tag holds the token "｜DSML｜". The model quotes tags with ordinary tokens.
    };
} // namespace llaminar2

namespace llaminar2::deepseek41
{
    /** @brief Splits one answer, without its reasoning, into text and calls. Every byte of a section is looked at a bounded number of times. */
    class ToolCallReader
    {
    public:
        explicit ToolCallReader(ToolTagRecognition recognition);

        /** @return What @p text completes: answer text that cannot open a section, and calls. */
        std::vector<ToolCallStreamEvent> read(std::string_view text);
        /** @brief Like read() for the token "｜DSML｜" of a tag, spelled @p text. */
        std::vector<ToolCallStreamEvent> readTagToken(std::string_view text);
        /** @return The rest at the end of the answer. Text that is no call comes with its error. */
        std::vector<ToolCallStreamEvent> finish();

        /** @return Bytes of a section that were searched or converted so far. Grows with the length of the answer, not with its square. */
        [[nodiscard]] std::uint64_t scannedBytes() const noexcept { return scanned_; }

        /** @return Start of an invoke with its function name, for a quick look at a text. */
        static const std::string &invokePrefix();

    private:
        /** @brief What the next unread byte belongs to. */
        enum class Place
        {
            Answer,         ///< Text before a section.
            BetweenInvokes, ///< In a section, outside of an invoke.
            InvokeHead,
            Parameter,      ///< At the start of a parameter.
            AfterParameter,
            Swallowed,      ///< Behind a parameter that is not closed, up to the next tag that closes one.
            Rejected,       ///< Behind the mistake of an invoke, up to the tag that ends it.
            BehindSection
        };
        struct Tag
        {
            const std::string *tag;
            std::size_t at;
        };
        /** @brief Text of a section that is no call. */
        struct Mistake
        {
            std::size_t begin, end;
            std::string tool, error;
        };
        struct Invoke
        {
            std::size_t begin = 0;
            std::string name, name_space, arguments = "{", error;
            std::vector<std::string> keys;
        };

        void readAnswer(bool last, std::vector<ToolCallStreamEvent> &events);
        bool readSection(std::vector<ToolCallStreamEvent> &events);
        bool readInvokeHead(const Tag &end);
        void readParameter(std::size_t close);
        void rejectInvoke(std::size_t from, std::string why);
        void endInvoke(std::size_t at);
        void enterSection();

        /** @brief Let nextTag() and nextMark() search for a tag that starts at @p at or behind it. */
        void searchFrom(std::size_t at);
        /** @brief Find the first of @p tags. Bytes that hold none are not searched again. */
        std::optional<Tag> nextTag(std::initializer_list<const std::string *> tags);
        /** @return The next place of "｜DSML｜" as a part of a tag. */
        std::optional<std::size_t> nextMark();
        bool holds(const std::string &tag, std::size_t at) const;
        void drop(std::size_t bytes);

        std::string buffer_;                            ///< Held answer text, or the whole section and what follows it.
        std::optional<std::vector<std::size_t>> tokens_; ///< Places of the tag tokens in @ref buffer_, when tags are known by their token.
        Place place_ = Place::Answer;
        bool misplaced_ = false; ///< A tag outside of a section was reported.
        std::size_t at_ = 0;                  ///< First byte that is not read.
        std::size_t bound_ = 0, searched_ = 0; ///< Where the current search began, and how far it has come.
        std::uint64_t scanned_ = 0;
        Invoke invoke_;
        bool called_ = false; ///< Whether the section held a call.
        std::vector<Mistake> mistakes_;
    };
} // namespace llaminar2::deepseek41
