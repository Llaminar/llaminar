/**
 * @file PrefixSlotIndex.cpp
 * @brief Token comparison and choice of the slot for the next conversation.
 */
#include "execution/prefix_cache/PrefixSlotIndex.h"

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace llaminar2
{
namespace
{
bool begins(std::span<const std::int32_t> prompt, std::span<const std::int32_t> with)
{
    return !with.empty() && with.size() <= prompt.size() && std::ranges::equal(prompt.first(with.size()), with);
}
} // namespace

PrefixSlotIndex::PrefixSlotIndex(int slots, int contextTokens)
{
    if (slots <= 0 || contextTokens <= 0) throw std::invalid_argument("The prefix cache needs a slot and a context");
    slots_.resize(static_cast<std::size_t>(slots));
    for (auto &slot : slots_) slot.tokens.reserve(static_cast<std::size_t>(contextTokens));
}

std::optional<int> PrefixSlotIndex::find(std::span<const std::int32_t> prompt) const
{
    std::optional<int> longest;
    for (int s = 0; s < count(); ++s)
    {
        const auto &slot = slots_[static_cast<std::size_t>(s)];
        if (!begins(prompt, slot.tokens) || (slot.tokens.size() == prompt.size() && !slot.logits)) continue;
        if (!longest || slot.tokens.size() > slots_[static_cast<std::size_t>(*longest)].tokens.size()) longest = s;
    }
    return longest;
}

int PrefixSlotIndex::claim(std::span<const std::int32_t> prompt, PrefixSlotContent content)
{
    const auto cost = [&](const Slot &slot) {
        const bool continued = begins(prompt, slot.tokens) || std::ranges::any_of(slots_, [&](const Slot &other) {
            return other.tokens.size() > slot.tokens.size() && begins(other.tokens, slot.tokens);
        });
        const bool same = begins(prompt, slot.tokens) && slot.tokens.size() == prompt.size();
        const bool beginning = !slot.tokens.empty() && slot.content == PrefixSlotContent::SharedBeginning;
        const int rank = beginning && content == PrefixSlotContent::SharedBeginning ? 0 : same ? 1 : slot.tokens.empty() ? 2 : beginning ? 5 : continued ? 3 : 4;
        return std::tuple(rank, slot.used);
    };
    const auto chosen = std::ranges::min_element(slots_, {}, cost);
    chosen->tokens.clear();
    chosen->logits = false;
    return static_cast<int>(chosen - slots_.begin());
}

void PrefixSlotIndex::publish(int slot, std::span<const std::int32_t> prompt, bool logits, PrefixSlotContent content)
{
    auto &chosen = slots_.at(static_cast<std::size_t>(slot));
    if (!chosen.tokens.empty() || prompt.empty()) throw std::logic_error("A prefix slot takes one conversation after it was claimed");
    chosen.tokens.assign(prompt.begin(), prompt.end());
    chosen.logits = logits;
    chosen.content = content;
    use(slot);
}

void PrefixSlotIndex::use(int slot) { slots_.at(static_cast<std::size_t>(slot)).used = ++uses_; }

void PrefixSlotIndex::clear()
{
    for (auto &slot : slots_)
    {
        slot.tokens.clear();
        slot.logits = false;
        slot.used = 0;
    }
}
} // namespace llaminar2
