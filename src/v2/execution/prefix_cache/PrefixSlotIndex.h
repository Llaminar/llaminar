/**
 * @file PrefixSlotIndex.h
 * @brief Which conversation lies in which whole-sequence slot of a participant (ICacheSequenceSlots).
 *
 * The storage tiers find a prefix by the hashes of its blocks. A model that can be continued only where a prompt ended has no blocks: a slot
 * serves exactly the prompts that begin with all of its tokens. They are compared one by one, so no hash can pass a wrong conversation.
 *
 * The choice of a slot depends on the requests only. Participants that see the same requests therefore choose the same slots.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
/** @brief What the state in a slot stands behind. */
enum class PrefixSlotContent
{
    Conversation,    ///< A whole prompt.
    SharedBeginning, ///< The part of a prompt that other conversations begin with, too, such as a system message with its tools.
};

class PrefixSlotIndex
{
public:
    /** @throws std::invalid_argument without a slot or without a context. */
    PrefixSlotIndex(int slots, int contextTokens);

    /** @return The slot with the longest saved prompt that @p prompt begins with. A prompt that ends there needs the logits behind it, too. */
    std::optional<int> find(std::span<const std::int32_t> prompt) const;
    /**
     * @brief Empty the slot that the state behind @p prompt will take.
     * @details A slot without a conversation is taken first, then a saved prompt that another one or @p prompt continues, then the conversation
     * that was used longest ago. So a conversation replaces its own earlier state when all slots are in use. While there is room the earlier
     * state stays, and a side request that repeats the conversation and asks for something else, such as a title, does not take its place.
     *
     * One slot at most holds a shared beginning. Another shared beginning replaces it and no conversation does: every conversation continues it, so
     * it would otherwise be the first to go, and two of them would take the places of two conversations.
     */
    int claim(std::span<const std::int32_t> prompt, PrefixSlotContent content = PrefixSlotContent::Conversation);
    /** @brief Give a claimed slot its conversation, after the copy was submitted without an error. */
    void publish(int slot, std::span<const std::int32_t> prompt, bool logits, PrefixSlotContent content = PrefixSlotContent::Conversation);
    /** @brief Count a use of the conversation in @p slot. */
    void use(int slot);
    void clear();

    /** @return Tokens of the conversation in @p slot; 0 for none. */
    int tokens(int slot) const { return static_cast<int>(slots_.at(static_cast<std::size_t>(slot)).tokens.size()); }
    bool hasLogits(int slot) const { return slots_.at(static_cast<std::size_t>(slot)).logits; }
    int count() const noexcept { return static_cast<int>(slots_.size()); }

private:
    struct Slot
    {
        std::vector<std::int32_t> tokens; ///< Empty for a slot without a conversation.
        std::uint64_t used = 0;
        bool logits = false;
        PrefixSlotContent content = PrefixSlotContent::Conversation;
    };
    std::vector<Slot> slots_;
    std::uint64_t uses_ = 0;
};
} // namespace llaminar2
