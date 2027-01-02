/**
 * @file DeepSeekV41ToolCallReader.cpp
 * @brief State machine of the DeepSeek-V4.1 tool calls. The header holds the grammar.
 *
 * A section stays in the buffer until the answer ends, because one without any call is returned as it was written. Positions are bytes of
 * the buffer. searched_ runs ahead of at_ while the end of an invoke or a value is awaited, so a long value is not searched again for
 * every piece of a stream.
 */
#include "DeepSeekV41ToolCallReader.h"
#include "DeepSeekV41ChatEncoding.h"
#include "PythonJson.h"
#include "ToolCallParser.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek41
{
    namespace
    {
        const std::string kMark = kDsmlToken, kSectionStart = "\n\n<" + kMark + " calls>", kSectionEnd = "</" + kMark + " calls>", kInvokeStart = "<" + kMark + " invoke",
                          kInvokeEnd = "</" + kMark + " invoke>", kParameterStart = "<" + kMark + " parameter", kParameterEnd = "</" + kMark + " parameter>";
        constexpr std::string_view kNameHead = " name=\"", kHeadEnd = "\">", kStringHead = "\" string=\"";
        const std::string kInvokeNotClosed = "the invoke is not closed (missing '" + kInvokeEnd + "')", kParameterNotClosed = "a parameter is not closed (missing '" + kParameterEnd + "')";

        bool isBlank(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

        /** @return Length of the longest end of @p text that begins @p marker without completing it. */
        std::size_t heldEnd(std::string_view text, std::string_view marker)
        {
            auto length = std::min(text.size(), marker.size() - 1);
            while (length && !marker.starts_with(text.substr(text.size() - length))) --length;
            return length;
        }
    } // namespace

    const std::string &ToolCallReader::invokePrefix()
    {
        static const std::string prefix = kInvokeStart + std::string(kNameHead);
        return prefix;
    }

    ToolCallReader::ToolCallReader(ToolTagRecognition recognition)
    {
        if (recognition == ToolTagRecognition::Token) tokens_.emplace();
    }

    std::vector<ToolCallStreamEvent> ToolCallReader::read(std::string_view text)
    {
        buffer_ += text;
        std::vector<ToolCallStreamEvent> events;
        if (place_ == Place::Answer) readAnswer(/*last=*/false, events);
        if (place_ != Place::Answer)
            while (readSection(events)) {}
        return events;
    }

    std::vector<ToolCallStreamEvent> ToolCallReader::readTagToken(std::string_view text)
    {
        if (!tokens_ || text != kMark) throw std::logic_error("The tag token '" + std::string(text) + "' needs a reader that recognizes it");
        tokens_->push_back(buffer_.size());
        return read(text);
    }

    void ToolCallReader::readAnswer(bool last, std::vector<ToolCallStreamEvent> &events)
    {
        const auto publish = [&](std::size_t bytes) {
            if (bytes) events.push_back(ToolCallStreamEvent::contentEvent(buffer_.substr(0, bytes)));
            drop(bytes);
        };
        if (!tokens_)
        {
            const auto section = buffer_.find(kSectionStart);
            publish(section != std::string::npos ? section : buffer_.size() - (last ? 0 : heldEnd(buffer_, kSectionStart)));
            if (section != std::string::npos) enterSection();
            return;
        }
        while (!tokens_->empty())
        {
            const std::string_view text(buffer_);
            const auto token = tokens_->front(), lead = kSectionStart.find(kMark);
            const auto opener = token >= lead ? text.substr(token - lead, kSectionStart.size()) : std::string_view{};
            if (opener == kSectionStart)
            {
                publish(token - lead);
                return enterSection();
            }
            if (!last && !opener.empty() && std::string_view(kSectionStart).starts_with(opener)) return publish(token - lead);
            const auto before = text.substr(0, token);
            const std::size_t tag = before.ends_with("</") ? 2 : before.ends_with("<") ? 1 : 0;
            publish(token - tag);
            auto written = buffer_.substr(0, tag + kMark.size());
            drop(written.size());
            if (tag && !std::exchange(misplaced_, true))
            {
                MalformedToolCallDiagnostic mistake{written, {}, "a tool tag stands outside of a tool section. The calls come last in an answer, behind '" + std::string(kThinkEnd) +
                    "' and one blank line, as '<" + kMark + " calls>', the invokes and '" + kSectionEnd + "'"};
                events.push_back(ToolCallStreamEvent::malformedToolCallEvent(std::move(written), std::move(mistake)));
            }
            else events.push_back(ToolCallStreamEvent::contentEvent(std::move(written)));
        }
        // The next token may make a tag of a "<" at the end.
        publish(buffer_.size() - (last ? 0 : std::max({heldEnd(buffer_, kSectionStart), heldEnd(buffer_, "<" + kMark), heldEnd(buffer_, "</" + kMark)})));
    }

    void ToolCallReader::enterSection()
    {
        place_ = Place::BetweenInvokes;
        at_ = kSectionStart.size();
        searchFrom(at_);
    }

    bool ToolCallReader::readSection(std::vector<ToolCallStreamEvent> &events)
    {
        switch (place_)
        {
        case Place::BetweenInvokes:
        {
            const auto tag = nextTag({&kInvokeStart, &kSectionEnd});
            if (!tag) return false;
            if (!std::ranges::all_of(std::string_view(buffer_).substr(at_, tag->at - at_), isBlank))
                mistakes_.push_back({at_, tag->at, {}, "there is text between the invokes of the section"});
            at_ = tag->at + tag->tag->size();
            searchFrom(at_);
            place_ = tag->tag == &kSectionEnd ? Place::BehindSection : Place::InvokeHead;
            invoke_ = {.begin = tag->at};
            return true;
        }
        case Place::InvokeHead:
        {
            const auto tag = nextTag({&kParameterStart, &kInvokeEnd, &kSectionEnd});
            if (!tag) return false;
            if (!readInvokeHead(*tag)) return true;
            at_ = tag->at;
            place_ = Place::AfterParameter;
            return true;
        }
        case Place::AfterParameter:
        {
            while (at_ < buffer_.size() && isBlank(buffer_[at_])) ++at_;
            const auto rest = std::string_view(buffer_).substr(at_);
            if (holds(kParameterStart, at_))
            {
                place_ = Place::Parameter;
                searchFrom(at_ + kParameterStart.size());
                return true;
            }
            if (holds(kInvokeEnd, at_))
            {
                ToolCall call;
                call.id = generateToolCallId();
                call.name = std::move(invoke_.name);
                call.name_space = std::move(invoke_.name_space);
                call.arguments = std::move(invoke_.arguments) + "}";
                events.push_back(ToolCallStreamEvent::toolCallEvent(std::move(call)));
                called_ = true;
                endInvoke(at_ + kInvokeEnd.size());
                return true;
            }
            for (const auto *tag : {&kParameterStart, &kInvokeEnd, &kSectionEnd})
                if (std::string_view(*tag).starts_with(rest)) return false;
            rejectInvoke(at_, holds(kSectionEnd, at_) ? kInvokeNotClosed : "there is text between the parameters of the invoke");
            return true;
        }
        case Place::Parameter:
        {
            if (!tokens_)
            {
                const auto close = nextTag({&kParameterEnd});
                if (!close) return false;
                readParameter(close->at);
                return true;
            }
            const auto mark = nextMark();
            if (!mark) return false;
            const auto lead = kParameterEnd.find(kMark);
            const auto tag = std::string_view(buffer_).substr(*mark - lead, kParameterEnd.size());
            if (tag == kParameterEnd)
            {
                readParameter(*mark - lead);
                return true;
            }
            if (std::string_view(kParameterEnd).starts_with(tag)) return false;
            invoke_.error = kParameterNotClosed;
            place_ = Place::Swallowed;
            searchFrom(*mark - lead);
            return true;
        }
        case Place::Swallowed:
        {
            const auto tag = nextTag({&kParameterEnd, &kSectionEnd});
            if (!tag) return false;
            place_ = Place::Rejected;
            searchFrom(tag->tag == &kParameterEnd ? tag->at + kParameterEnd.size() : tag->at);
            return true;
        }
        case Place::Rejected:
        {
            const auto tag = nextTag({&kInvokeEnd, &kSectionEnd});
            if (!tag) return false;
            const auto end = tag->tag == &kInvokeEnd ? tag->at + kInvokeEnd.size() : tag->at;
            mistakes_.push_back({invoke_.begin, end, std::move(invoke_.name), std::move(invoke_.error)});
            endInvoke(end);
            return true;
        }
        case Place::Answer:
        case Place::BehindSection: break;
        }
        return false;
    }

    void ToolCallReader::endInvoke(std::size_t at)
    {
        at_ = at;
        searchFrom(at);
        place_ = Place::BetweenInvokes;
    }

    void ToolCallReader::rejectInvoke(std::size_t from, std::string why)
    {
        invoke_.error = std::move(why);
        searchFrom(from);
        place_ = Place::Rejected;
    }

    bool ToolCallReader::readInvokeHead(const Tag &end)
    {
        auto head = std::string_view(buffer_).substr(at_, end.at - at_);
        scanned_ += head.size();
        while (!head.empty() && isBlank(head.back())) head.remove_suffix(1);
        if (!head.starts_with(kNameHead) || head.size() <= kNameHead.size() + kHeadEnd.size() || !head.ends_with(kHeadEnd))
        {
            rejectInvoke(end.at, "an invoke must start with '" + invokePrefix() + "function\">'");
            return false;
        }
        auto &name = invoke_.name;
        name = head.substr(kNameHead.size(), head.size() - kNameHead.size() - kHeadEnd.size());
        if (const auto swallowed = name.find(kHeadEnd); swallowed != std::string::npos)
        {
            name.erase(swallowed);
            rejectInvoke(end.at, "text or another invoke follows the head of the invoke, which is not closed (missing '" + kInvokeEnd + "')");
            return false;
        }
        if (const auto separator = name.find("::"); separator != std::string::npos)
        {
            invoke_.name_space = name.substr(0, separator);
            name.erase(0, separator + 2);
            if (invoke_.name_space.empty() || name.empty() || name.find("::") != std::string::npos)
            {
                rejectInvoke(end.at, "a function is named 'name' or 'space::name', without empty parts");
                return false;
            }
        }
        return true;
    }

    void ToolCallReader::readParameter(std::size_t close)
    {
        const auto body = std::string_view(buffer_).substr(at_ + kParameterStart.size(), close - at_ - kParameterStart.size());
        scanned_ += body.size();
        at_ = close + kParameterEnd.size();
        auto key_end = body.starts_with(kNameHead) ? body.find(kStringHead, kNameHead.size()) : std::string_view::npos;
        std::size_t value = 0;
        bool is_string = false;
        for (; key_end != std::string_view::npos; key_end = body.find(kStringHead, key_end + 1))
        {
            const auto flag = body.substr(key_end + kStringHead.size());
            is_string = flag.starts_with("true\">");
            if (!is_string && !flag.starts_with("false\">")) continue;
            value = key_end + kStringHead.size() + (is_string ? 6 : 7);
            break;
        }
        if (body.substr(0, key_end).find(kHeadEnd) != std::string_view::npos) key_end = std::string_view::npos;
        if (key_end == std::string_view::npos)
            return rejectInvoke(at_, "a parameter must start with '" + kParameterStart + " name=\"key\" string=\"true\">' or string=\"false\"");
        std::string key(body.substr(kNameHead.size(), key_end - kNameHead.size())), content(body.substr(value));
        if (std::ranges::find(invoke_.keys, key) != invoke_.keys.end()) return rejectInvoke(at_, "parameter '" + key + "' is given twice");
        if (!is_string)
        {
            if (hasOutOfRangeInteger(content)) return rejectInvoke(at_, "parameter value contains an integer outside exact 64-bit JSON range");
            if (!nlohmann::json::accept(content))
                return rejectInvoke(at_, "the value of parameter '" + key + "' is not valid JSON; string=\"false\" requires JSON, and text needs string=\"true\"");
        }
        invoke_.arguments += (invoke_.keys.empty() ? "" : ", ") + pythonJsonDumps(key) + ": " + (is_string ? pythonJsonDumps(content) : content);
        invoke_.keys.push_back(std::move(key));
        place_ = Place::AfterParameter;
    }

    std::vector<ToolCallStreamEvent> ToolCallReader::finish()
    {
        std::vector<ToolCallStreamEvent> events;
        if (place_ == Place::Answer)
        {
            readAnswer(/*last=*/true, events);
            if (place_ == Place::Answer) return events;
            while (readSection(events)) {}
        }
        const auto rest = std::string_view(buffer_).substr(at_);
        switch (place_)
        {
        case Place::BetweenInvokes:
        {
            // An output limit may cut the next tag. That leaves no text of the model.
            auto text = rest;
            while (!text.empty() && isBlank(text.front())) text.remove_prefix(1);
            if (!text.empty() && !std::string_view(kInvokeStart).starts_with(text) && !std::string_view(kSectionEnd).starts_with(text))
                mistakes_.push_back({at_, buffer_.size(), {}, "there is text between the invokes of the section"});
            break;
        }
        case Place::BehindSection:
            if (!std::ranges::all_of(rest, isBlank))
                mistakes_.push_back({at_, buffer_.size(), {}, "the answer goes on behind '" + kSectionEnd + "'; nothing there is read as a call"});
            break;
        case Place::InvokeHead:
        case Place::AfterParameter: mistakes_.push_back({invoke_.begin, buffer_.size(), invoke_.name, kInvokeNotClosed}); break;
        case Place::Parameter: mistakes_.push_back({invoke_.begin, buffer_.size(), invoke_.name, kParameterNotClosed}); break;
        case Place::Swallowed:
        case Place::Rejected: mistakes_.push_back({invoke_.begin, buffer_.size(), invoke_.name, invoke_.error}); break;
        case Place::Answer: break;
        }
        // A section without a call is returned once and as it was written, with its first mistake.
        if (!called_)
        {
            auto mistake = mistakes_.empty() ? Mistake{0, 0, {}, "the tool section holds no invoke"} : mistakes_.front();
            mistake.begin = 0;
            mistake.end = buffer_.size();
            mistakes_ = {std::move(mistake)};
        }
        for (auto &mistake : mistakes_)
        {
            auto text = buffer_.substr(mistake.begin, mistake.end - mistake.begin);
            MalformedToolCallDiagnostic diagnostic{text, std::move(mistake.tool), std::move(mistake.error)};
            events.push_back(ToolCallStreamEvent::malformedToolCallEvent(std::move(text), std::move(diagnostic)));
        }
        const auto scanned = scanned_;
        *this = ToolCallReader(tokens_ ? ToolTagRecognition::Token : ToolTagRecognition::Spelling);
        scanned_ = scanned;
        return events;
    }

    void ToolCallReader::searchFrom(std::size_t at)
    {
        bound_ = searched_ = at;
    }

    bool ToolCallReader::holds(const std::string &tag, std::size_t at) const
    {
        return buffer_.compare(at, tag.size(), tag) == 0 && (!tokens_ || std::ranges::binary_search(*tokens_, at + tag.find(kMark)));
    }

    std::optional<std::size_t> ToolCallReader::nextMark()
    {
        if (tokens_)
        {
            const auto token = std::ranges::lower_bound(*tokens_, searched_);
            return token == tokens_->end() ? std::nullopt : std::optional(*token);
        }
        const auto mark = buffer_.find(kMark, searched_);
        const auto end = mark == std::string::npos ? std::max(searched_, buffer_.size() - std::min(buffer_.size(), kMark.size() - 1)) : mark;
        scanned_ += std::min(buffer_.size(), end + kMark.size()) - searched_;
        if (mark != std::string::npos) return mark;
        searched_ = end;
        return std::nullopt;
    }

    std::optional<ToolCallReader::Tag> ToolCallReader::nextTag(std::initializer_list<const std::string *> tags)
    {
        while (const auto mark = nextMark())
        {
            bool cut = false;
            for (const auto *tag : tags)
            {
                const auto lead = tag->find(kMark);
                if (*mark < bound_ + lead) continue;
                const auto text = std::string_view(buffer_).substr(*mark - lead, tag->size());
                if (text == *tag) return Tag{tag, *mark - lead};
                cut |= std::string_view(*tag).starts_with(text);
            }
            if (cut) return std::nullopt;
            searched_ = *mark + kMark.size();
        }
        return std::nullopt;
    }

    void ToolCallReader::drop(std::size_t bytes)
    {
        buffer_.erase(0, bytes);
        if (!tokens_) return;
        std::erase_if(*tokens_, [&](std::size_t at) { return at < bytes; });
        for (auto &at : *tokens_) at -= bytes;
    }
} // namespace llaminar2::deepseek41
