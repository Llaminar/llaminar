/**
 * @file ServingGroupRules.h
 * @brief How the cards of a group prove in every turn of a window that they do the same.
 *
 * Every card has its own seats, pages and captured window, and gets the same commands. The step rules read only that
 * state and the tokens drawn from complete logits, so all cards decide alike. Before a body runs, each card says in a
 * digest what it is about to do and on what that depends. All cards see all digests and so come to the same verdict:
 * run the body, end the window, or stop as failed. Nothing else may end the loop early, because a card that
 * leaves alone lets the others wait in their next exchange. What fails on one card is therefore a word in its next digest.
 */
#pragma once

#include "kernels/common/ServingStepRules.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::serving_group
{
/** Values of a digest. Each is an integer below 2^24, so a float carries it exactly. */
inline constexpr int kDigestFields = 16;
/** @brief Why a card gave up its window. The bits add up. */
struct Failure
{
    static constexpr std::uint32_t kLaunchSize = 1u; ///< A launch could not be sized.
    static constexpr std::uint32_t kBookkeeping = 2u; ///< An operation against the page or the depth rules.
};
enum class Stop : std::uint32_t
{
    None = 0,
    Different, ///< The digests differ.
    Failed,    ///< All agree that a card has failed.
    Aborted,   ///< The host has ended the exchange. What bodies have received since may be incomplete.
};
/** @brief What a card of a group keeps besides its window. */
struct Words
{
    std::uint32_t turn;        ///< Of this window, from one on.
    std::uint32_t failed;      ///< Failure bits of this card.
    std::uint32_t no_work;     ///< next() found nothing to do.
    std::uint32_t opens;       ///< This turn begins a step.
    Stop stop;
    float digest[kDigestFields];
};
/** @brief Device addresses of a card in its group. Without @c words the card is alone. */
struct Binding
{
    Words *words;
    float *seen;                             ///< cards x kDigestFields: the digests of all cards in their order.
    const volatile std::uint32_t *abort;     ///< Not zero once the host has ended the exchange. It never goes back.
    std::uint32_t cards;
};

SERVING_PAGE_RULE std::uint64_t mixed(std::uint64_t v)
{
    v = (v ^ v >> 30) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ v >> 27) * 0x94d049bb133111ebull;
    return v ^ v >> 31;
}
SERVING_PAGE_RULE std::uint64_t hashed(const void *from, std::size_t bytes, std::uint64_t h)
{
    const auto *word = static_cast<const std::uint32_t *>(from);
    for (std::size_t i = 0; i < bytes / 4u; ++i) h = mixed(h + word[i] + 0x9e3779b97f4a7c15ull);
    return h;
}

// Padding has no defined value, so nothing that is compared by its bytes may have any.
static_assert(std::has_unique_object_representations_v<serving_step::Seat> && std::has_unique_object_representations_v<serving_step::Step> &&
              std::has_unique_object_representations_v<serving_step::Decoded> && std::has_unique_object_representations_v<serving_pages::FrameRecord> &&
              std::has_unique_object_representations_v<serving_pages::KeptPage>);

SERVING_PAGE_RULE void open(Words &g)
{
    g.turn = g.failed = g.no_work = g.opens = 0u;
    g.stop = Stop::None;
}
/** @brief Plan this turn and write its digest. The window goes on whatever happens here: only agree() may end it. */
SERVING_PAGE_RULE void propose(serving_step::State &s, serving_step::Window &w, const Binding &b)
{
    Words &g = *b.words;
    ++g.turn;
    const std::uint32_t was_open = w.in_step;
    serving_step::next(s, w);
    g.no_work = w.complete != 0;
    w.complete = 0;
    if (!w.healthy) { g.failed |= Failure::kBookkeeping; w.healthy = 1; }
    g.opens = !was_open && w.in_step;

    std::uint64_t h = hashed(&w, offsetof(serving_step::Window, step) + sizeof(w.step), g.turn);
    h = hashed(&w.decoded, sizeof(w.decoded), h);
    h = hashed(&w.first_output, sizeof(w.first_output), h);
    h = hashed(s.seats, s.seat_count * sizeof(serving_step::Seat), h);
    // The tokens that the body reads. A body that copies rows reads none. When the predictor follows a piece, its rows are still those of one seat.
    const bool piece = !w.drafting && !w.decoding;
    if (!g.no_work && !g.failed && w.in_step && !(piece && w.step.loads))
        for (std::uint32_t i = 0; i < w.rows; ++i)
            h = hashed(&serving_step::tokenAt(s, w.seat[piece ? 0u : i], w.position[piece ? 0u : i] + (piece ? i : 0u)), sizeof(std::int32_t), h);
    const auto put = [&](int field, std::uint64_t value) { g.digest[field] = static_cast<float>(value & 0xffffffu); };
    put(0, g.turn); put(1, w.body); put(2, w.rows); put(3, g.no_work); put(4, g.failed);
    put(5, s.pages.free_count); put(6, s.pages.idle); put(7, s.pages.refused); put(8, s.prefixes.kept); put(9, s.needy);
    put(10, w.steps_left); put(11, w.step.prompt_ends); put(12, w.following);
    put(13, h); put(14, h >> 24); put(15, h >> 48);
    // An exchange that is given up leaves these, and they equal no digest.
    for (std::uint32_t i = 0; i < b.cards * kDigestFields; ++i) b.seen[i] = -1.0f;
}
/** @brief Behind the exchange of the digests: let the body run, or end the window on all cards. @return Whether a body runs. */
SERVING_PAGE_RULE bool agree(const serving_step::State &s, serving_step::Window &w, const Binding &b)
{
    Words &g = *b.words;
    bool equal = true;
    for (int field = 0; field < kDigestFields; ++field)
        for (std::uint32_t card = 0; card < b.cards; ++card)
            equal &= b.seen[field] >= 0.0f && b.seen[card * kDigestFields + field] == b.seen[field];
    if (*b.abort) g.stop = Stop::Aborted;
    else if (!equal) g.stop = Stop::Different;
    else if (g.failed) g.stop = Stop::Failed;
    const bool stops = g.stop != Stop::None;
    if (stops) w.healthy = 0;
    else if (g.no_work) w.complete = 1;
    if (!stops && !g.no_work) return true;
    w.body = serving_step::caseCount(s);
    return false;
}
/**
 * @brief Before after(): whether the results of this turn count.
 *
 * An exchange gives up only when it sees the abort word, and that word stays. So a body with incomplete values always ends here.
 */
SERVING_PAGE_RULE bool counts(serving_step::Window &w, const Binding &b)
{
    if (*b.abort && w.healthy) { w.healthy = 0; b.words->stop = Stop::Aborted; }
    return w.healthy != 0;
}
} // namespace llaminar2::serving_group
