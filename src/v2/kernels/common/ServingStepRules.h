/**
 * @file ServingStepRules.h
 * @brief What one step of the GPU serving session runs, and what its results change.
 *
 * A captured window repeats: plan a step, run its forwards, commit it. These rules run on the device
 * in the first and the last kernel of a step, and on the host in a replay test. They use only device state, so
 * the host never needs to know a length, a page or a token while a window runs.
 *
 * A step decodes one token for every request that may produce one, and then computes one chunk of the
 * oldest prompt that is not complete. The chunk runs as pieces for which a captured body exists. No body
 * has padded rows, so its launches fit the work. Where a prompt is cut depends on where its computation starts
 * and on its length, never on other requests.
 *
 * The pool may hold less than all running requests can grow to. A request takes pages only if afterwards some
 * order exists in which every request that holds pages can finish. So requests never wait for each other in a circle.
 */
#pragma once

#include "kernels/common/ServingPrefixRules.h"

#include <cstdint>

namespace llaminar2::serving_step
{
inline constexpr std::uint32_t kMaxSeats = 64, kMaxStopTokens = 16;
inline constexpr std::uint32_t kClosed = 0xffffffffu; ///< More than any growth.

/** Ready: the prompt is computed and the first output drawn, but the request may not produce it yet. */
enum class Phase : std::uint32_t { Empty = 0, Prompt, Ready, Decode, Finished };
enum class Finish : std::uint32_t { None = 0, Stop, Length, Cancelled };

/** @brief One request in its seat. Everything above @c phase is fixed at admission. */
struct Seat
{
    std::uint64_t id;             ///< Never zero for a request; never reused by the host.
    std::uint32_t order;          ///< Admission order; the smallest is the oldest.
    std::uint32_t prompt_tokens, max_output;
    std::uint32_t stop_count;
    std::int32_t stop[kMaxStopTokens];
    Phase phase;
    Finish finish;
    std::uint32_t tokens;         ///< Known tokens: the prompt and every output so far.
    std::uint32_t permitted;      ///< Outputs that the host allows in total.
    std::uint32_t forced_until;   ///< The token list holds outputs of the host up to here. They replace what is drawn.
    std::int32_t drawn;           ///< Phase::Ready: the first output.
    std::uint32_t counts_outputs; ///< Whether a penalty needs the number of each output token. Fixed at admission.
    std::uint32_t finds_repeats;  ///< Whether DRY looks at the outputs. Fixed at admission.
    std::uint64_t domain;         ///< Requests share a prefix only inside one domain. Fixed at admission.
    std::uint32_t cached_tokens;  ///< Tokens of the prompt that came from the prefix index.
    std::uint32_t kept_entry;     ///< Index entry of the last page of the prompt that is kept, see kept_pages.
    std::uint32_t kept_pages;     ///< Pages of the prompt that are in the index.

    SERVING_PAGE_RULE std::uint32_t outputs() const { return tokens - prompt_tokens; }
    SERVING_PAGE_RULE bool mayProduce() const { return outputs() < permitted || tokens < forced_until; }
    /** @return Whether the request runs and can hold pages. */
    SERVING_PAGE_RULE bool runs() const { return phase == Phase::Prompt || phase == Phase::Ready || phase == Phase::Decode; }
};

/** @brief A forward over rows consecutive tokens of one seat, from @c position on. */
struct Chunk { std::uint32_t seat, position, rows; };

struct Step
{
    std::uint32_t decode_rows;              ///< Requests that decode; names the body. Zero runs none.
    std::uint32_t decode_seat[kMaxSeats];
    std::uint32_t decode_position[kMaxSeats];
    Chunk prompt;                           ///< Runs as pieces, see pieceRows(). No rows: no prompt to compute.
    std::uint32_t prompt_ends;              ///< The chunk holds the last prompt token, so its last row gives an output.
    std::uint32_t copies;                   ///< Page copies that run before any append.
    serving_pages::PageCopy copy[kMaxSeats + 1];
    std::uint32_t held;                     ///< Requests that had work but no free pages.
    std::uint32_t restore, save;            ///< Checkpoint slot + 1 to copy to the prompt's seat before its first piece, and from it after the last.
    SERVING_PAGE_RULE bool works() const { return decode_rows || prompt.rows; }
};

struct State
{
    Seat *seats;
    std::int32_t *tokens;                   ///< seats x tokenStride(): prompt and outputs of each request.
    serving_pages::PagePool pages;
    std::uint32_t seat_count, context, most_chunk_rows;
    std::int32_t *penalty_history;          ///< seats x vocabulary, as sampling_math::TokenPenaltyHistory.
    std::uint32_t vocabulary;
    serving_pages::PrefixIndex prefixes;    ///< Without buckets nothing is reused.
    const std::uint64_t *page_keys;         ///< seats x pages of a request: the chained key of each full page of its prompt.
};

/** @return Places of a request in the token list. The last output of a full context is never fed, but it needs a place. */
SERVING_PAGE_RULE std::uint32_t tokenStride(std::uint32_t context) { return context + 1u; }
SERVING_PAGE_RULE std::int32_t &tokenAt(State &s, std::uint32_t seat, std::uint32_t position)
{
    return s.tokens[static_cast<std::uint64_t>(seat) * tokenStride(s.context) + position];
}
/** @return Rows of the next piece of a chunk with @p left rows to go: the largest power of two that fits. */
SERVING_PAGE_RULE std::uint32_t pieceRows(std::uint32_t left)
{
    std::uint32_t size = left;
    while (size & (size - 1u)) size &= size - 1u;
    return size;
}

/** @return Pages of a request when it feeds its last token but one. The last output is never fed. */
SERVING_PAGE_RULE std::uint32_t mostPages(const State &s, std::uint32_t seat)
{
    const Seat &r = s.seats[seat];
    const std::uint32_t rows = r.prompt_tokens + r.max_output - 1u;
    return serving_pages::pagesFor(s.pages, rows < r.prompt_tokens || rows > s.context ? s.context : rows);
}
/** @return Frames that a request still needs to finish. The next append copies a last page that others use as well. */
SERVING_PAGE_RULE std::uint32_t growthOf(State &s, std::uint32_t seat)
{
    const std::uint32_t rows = s.pages.rows[seat], pages = serving_pages::pagesFor(s.pages, rows), most = mostPages(s, seat);
    std::uint32_t growth = most > pages ? most - pages : 0u;
    if (rows % s.pages.page_rows)
    {
        const auto tail = serving_pages::entryOf(s.pages, seat, pages - 1u);
        const auto &frame = s.pages.frames[tail.index()];
        growth += tail.readable() && (frame.holders > 1u || frame.readers);
    }
    return growth;
}
/** @return Frames that nobody but this request uses. They return to the pool when it ends. */
SERVING_PAGE_RULE std::uint32_t releaseOf(State &s, std::uint32_t seat)
{
    std::uint32_t frames = 0u;
    for (std::uint32_t page = 0; page < serving_pages::pagesFor(s.pages, s.pages.rows[seat]); ++page)
    {
        const auto entry = serving_pages::entryOf(s.pages, seat, page);
        if (!entry.readable()) continue;
        const auto &frame = s.pages.frames[entry.index()];
        frames += frame.holders == 1u + frame.kept && !frame.readers; // A kept page can be freed when only the index holds it.
    }
    return frames;
}
/**
 * @brief Whether all requests with pages can still finish, one after another, if @p seat takes @p frames now.
 *
 * Ending a request never lowers the free frames, so the best order is by growth. Requests without pages wait
 * outside: they hold nothing that another one needs. Counting what a request releases visits all its pages, and
 * only happens when the pool has no room for everybody.
 */
SERVING_PAGE_RULE bool completes(State &s, std::uint32_t seat, std::uint32_t frames)
{
    const std::uint32_t usable = s.pages.free_count + s.pages.idle;
    if (frames > usable) return false;
    std::uint32_t available = usable - frames, all = 0u, open = 0u;
    std::uint32_t growth[kMaxSeats], release[kMaxSeats];
    const auto holds = [&](std::uint32_t i) {
        return s.seats[i].runs() && (i == seat || s.pages.rows[i]);
    };
    for (std::uint32_t i = 0; i < s.seat_count; ++i)
    {
        growth[i] = kClosed;
        if (!holds(i)) continue;
        growth[i] = growthOf(s, i);
        if (i == seat) growth[i] -= frames < growth[i] ? frames : growth[i];
        all += growth[i];
        ++open;
    }
    if (all <= available) return true;
    for (std::uint32_t i = 0; i < s.seat_count; ++i)
        if (growth[i] != kClosed) release[i] = releaseOf(s, i) + (i == seat ? frames : 0u);
    for (; open; --open)
    {
        std::uint32_t least = 0u;
        for (std::uint32_t i = 1; i < s.seat_count; ++i)
            if (growth[i] < growth[least]) least = i;
        if (growth[least] > available) return false;
        available += release[least];
        growth[least] = kClosed;
    }
    return true;
}

/** @brief Put a request whose prompt is in the token list into an empty seat. */
SERVING_PAGE_RULE bool admit(State &s, std::uint32_t seat, const Seat &request)
{
    Seat &to = s.seats[seat];
    if (to.phase != Phase::Empty || !request.id || !request.prompt_tokens || !request.max_output ||
        request.prompt_tokens > s.context || request.stop_count > kMaxStopTokens || s.pages.rows[seat]) return false;
    to = request;
    to.phase = Phase::Prompt;
    to.finish = Finish::None;
    to.tokens = to.forced_until = request.prompt_tokens;
    return true;
}
SERVING_PAGE_RULE void finish(State &s, std::uint32_t seat, Finish why)
{
    s.seats[seat].phase = Phase::Finished;
    s.seats[seat].finish = why;
    serving_pages::truncate(s.pages, seat, 0u);
}
SERVING_PAGE_RULE bool cancel(State &s, std::uint32_t seat, std::uint64_t id)
{
    Seat &to = s.seats[seat];
    if (to.id != id || !to.runs()) return false;
    finish(s, seat, Finish::Cancelled);
    return true;
}
/** @brief Empty a seat after the host has read its result. */
SERVING_PAGE_RULE bool release(State &s, std::uint32_t seat, std::uint64_t id)
{
    if (s.seats[seat].phase != Phase::Finished || s.seats[seat].id != id) return false;
    s.seats[seat] = Seat{};
    return true;
}

/** @brief Visit the seats of one phase from the oldest request to the youngest. */
struct InOrder
{
    std::uint32_t after = 0u;
    bool started = false;
    /** @return The next seat, or seat_count at the end. */
    SERVING_PAGE_RULE std::uint32_t next(const State &s, Phase phase)
    {
        std::uint32_t found = s.seat_count;
        for (std::uint32_t i = 0; i < s.seat_count; ++i)
            if (s.seats[i].phase == phase && (!started || s.seats[i].order > after) &&
                (found == s.seat_count || s.seats[i].order < s.seats[found].order)) found = i;
        if (found != s.seat_count) { after = s.seats[found].order; started = true; }
        return found;
    }
};

/** @brief Take the pages for @p rows more rows of a request, or count it as held. */
SERVING_PAGE_RULE bool takePages(State &s, Step &step, std::uint32_t seat, std::uint32_t rows)
{
    const auto need = serving_pages::appendNeed(s.pages, seat, rows);
    serving_pages::PageCopy copy;
    if ((need.frames && (!completes(s, seat, need.frames) || !serving_pages::reclaim(s.pages, s.prefixes, need.frames))) ||
        !serving_pages::grantAppend(s.pages, seat, rows, copy))
    {
        ++step.held;
        return false;
    }
    step.copy[step.copies++] = copy; // Often without rows; commit() finds it at the place of its append.
    return true;
}

SERVING_PAGE_RULE std::uint64_t pageKeyOf(const State &s, std::uint32_t seat, std::uint32_t page)
{
    return s.page_keys[static_cast<std::uint64_t>(seat) * s.pages.pages_per_request + page];
}
/**
 * @brief Start a prompt with the longest usable prefix in the index. At least one token is left to compute: it gives the first output.
 * @return Slot + 1 of the recurrent state to start with, or zero.
 */
SERVING_PAGE_RULE std::uint32_t attachPrefix(State &s, std::uint32_t seat)
{
    Seat &to = s.seats[seat];
    if (!s.prefixes.buckets) return 0u;
    ++s.prefixes.clock;
    const auto pageAfter = [&](std::uint32_t entry, std::uint32_t page) {
        return serving_pages::findPage(s.pages, s.prefixes, to.domain, entry, pageKeyOf(s, seat, page), &tokenAt(s, seat, page * s.pages.page_rows));
    };
    // First see how far the prefix is usable, then take it.
    std::uint32_t usable = 0u, checkpoint = 0u, entry = serving_pages::kNoEntry;
    for (std::uint32_t page = 0; (page + 1u) * s.pages.page_rows < to.prompt_tokens && (entry = pageAfter(entry, page)); ++page)
    {
        if (s.prefixes.needs_checkpoint && !s.prefixes.page[entry - 1u].checkpoint) continue;
        usable = page + 1u;
        checkpoint = s.prefixes.page[entry - 1u].checkpoint;
    }
    while (to.kept_pages < usable && (entry = pageAfter(to.kept_entry, to.kept_pages)) && serving_pages::attachPage(s.pages, s.prefixes, seat, entry))
    {
        to.kept_entry = entry;
        to.cached_tokens = ++to.kept_pages * s.pages.page_rows;
    }
    if (checkpoint) s.prefixes.page[to.kept_entry - 1u].restored = s.prefixes.clock;
    return checkpoint;
}
/** First boundary inside a long prompt at which recurrent state is saved; the others follow at doubling distance. */
inline constexpr std::uint32_t kFirstFrontier = 4096;
/**
 * @return The first place after @p done rows at which the state of a prompt is saved, or zero.
 *
 * The last full page is where the next turn of a conversation starts. The frontiers serve prompts that share a long
 * beginning and then differ. They are the boundaries of the CPU pool (PooledCheckpointPolicy).
 */
SERVING_PAGE_RULE std::uint32_t nextCheckpoint(const State &s, std::uint32_t seat, std::uint32_t done)
{
    if (!s.prefixes.buckets || !s.prefixes.needs_checkpoint) return 0u;
    const std::uint32_t page = s.pages.page_rows, tail = (s.seats[seat].prompt_tokens - 1u) / page * page;
    for (std::uint32_t frontier = (kFirstFrontier + page - 1u) / page * page; frontier < tail; frontier *= 2u)
        if (frontier > done) return frontier;
    return tail > done ? tail : 0u;
}
/** @brief Undo attachPrefix() for a request that has to wait. The index may have more or less when it is asked again. */
SERVING_PAGE_RULE void detachPrefix(State &s, std::uint32_t seat)
{
    serving_pages::truncate(s.pages, seat, 0u);
    s.seats[seat].cached_tokens = s.seats[seat].kept_entry = s.seats[seat].kept_pages = 0u;
}
/**
 * @brief Put the full pages of a prompt into the index as soon as they are computed.
 *
 * If an equal page is there already, the request goes on with that one and gives its own back. So a request always
 * holds every page before one of its kept pages.
 */
SERVING_PAGE_RULE void keepPrefix(State &s, std::uint32_t seat)
{
    Seat &to = s.seats[seat];
    if (!s.prefixes.buckets) return;
    const std::uint32_t rows = s.pages.rows[seat] < to.prompt_tokens ? s.pages.rows[seat] : to.prompt_tokens;
    for (std::uint32_t page = to.kept_pages; (page + 1u) * s.pages.page_rows <= rows; ++page)
    {
        auto &place = serving_pages::entryOf(s.pages, seat, page);
        const std::uint32_t own = place.index();
        const std::uint32_t entry = serving_pages::keepPage(s.pages, s.prefixes, to.domain, to.kept_entry, pageKeyOf(s, seat, page), &tokenAt(s, seat, page * s.pages.page_rows), own);
        if (!entry) return;
        if (entry != own + 1u)
        {
            serving_pages::addHolder(s.pages, entry - 1u);
            place = serving_pages::PageEntry::make(serving_pages::PagePlace::Resident, entry - 1u);
            serving_pages::dropHolder(s.pages, own);
        }
        to.kept_entry = entry;
        ++to.kept_pages;
    }
}

/** @brief Choose the work of a step and take its pages. */
SERVING_PAGE_RULE void plan(State &s, Step &step)
{
    step.decode_rows = step.copies = step.held = step.prompt_ends = step.restore = step.save = 0u;
    step.prompt = {0u, 0u, 0u};
    InOrder running;
    for (std::uint32_t seat; (seat = running.next(s, Phase::Decode)) != s.seat_count;)
    {
        if (!s.seats[seat].mayProduce() || !takePages(s, step, seat, 1u)) continue;
        step.decode_seat[step.decode_rows] = seat;
        step.decode_position[step.decode_rows++] = s.pages.rows[seat];
    }
    InOrder prompts;
    for (std::uint32_t seat; (seat = prompts.next(s, Phase::Prompt)) != s.seat_count;)
    {
        const bool starts = !s.pages.rows[seat];
        const std::uint32_t restore = starts ? attachPrefix(s, seat) : 0u;
        const std::uint32_t done = s.pages.rows[seat], left = s.seats[seat].prompt_tokens - done;
        // A chunk ends where the state is saved.
        const std::uint32_t save = nextCheckpoint(s, seat, done), room = save ? save - done : left;
        const std::uint32_t rows = room < s.most_chunk_rows ? room : s.most_chunk_rows;
        // Without pages it waits, and nobody passes it: requests start in their order.
        if (!takePages(s, step, seat, rows))
        {
            if (starts) detachPrefix(s, seat);
            return;
        }
        step.prompt = {seat, done, rows};
        step.restore = restore;
        step.prompt_ends = rows == left;
        return;
    }
}

/**
 * @brief Add an output to its request and end the request if it is the last one.
 *
 * Only the first output can come without permission; then the request keeps it and waits.
 */
SERVING_PAGE_RULE void addOutput(State &s, std::uint32_t seat, std::int32_t token)
{
    Seat &to = s.seats[seat];
    if (!to.mayProduce()) { to.phase = Phase::Ready; to.drawn = token; return; }
    to.phase = Phase::Decode;
    if (to.tokens < to.forced_until)
    {
        token = tokenAt(s, seat, to.tokens);
        if (to.permitted != ~0u) ++to.permitted; // The host asked for it, so it does not use up a permission.
    }
    tokenAt(s, seat, to.tokens) = token;
    ++to.tokens;
    if (to.counts_outputs && token >= 0 && static_cast<std::uint32_t>(token) < s.vocabulary)
        ++s.penalty_history[static_cast<std::uint64_t>(seat) * s.vocabulary + token];
    for (std::uint32_t i = 0; i < to.stop_count; ++i)
        if (to.stop[i] == token) { finish(s, seat, Finish::Stop); return; }
    if (to.outputs() >= to.max_output || to.tokens > s.context) finish(s, seat, Finish::Length);
}

/** @brief Give out a first output that waited, if it may come now. */
SERVING_PAGE_RULE void produceDrawn(State &s, std::uint32_t seat)
{
    if (s.seats[seat].phase == Phase::Ready && s.seats[seat].mayProduce()) addOutput(s, seat, s.seats[seat].drawn);
}
/** @brief Allow @p outputs more tokens. @return False for a request that does not run in this seat any more. */
SERVING_PAGE_RULE bool permit(State &s, std::uint32_t seat, std::uint64_t id, std::uint32_t outputs)
{
    Seat &to = s.seats[seat];
    if (to.id != id || !to.runs()) return false;
    to.permitted = to.permitted + outputs < to.permitted ? ~0u : to.permitted + outputs;
    produceDrawn(s, seat);
    return true;
}
/** @brief Take the outputs that the host has written behind the known tokens, up to @p until. */
SERVING_PAGE_RULE bool force(State &s, std::uint32_t seat, std::uint64_t id, std::uint32_t until)
{
    Seat &to = s.seats[seat];
    if (to.id != id || !to.runs() || until <= to.tokens || until > tokenStride(s.context)) return false;
    to.forced_until = until;
    produceDrawn(s, seat);
    return true;
}

/**
 * @brief Make the rows of a step visible and add its outputs.
 * @param decoded One token for each decode row.
 * @param first_output The token after the prompt, if prompt_ends.
 */
SERVING_PAGE_RULE void commit(State &s, Step &step, const std::int32_t *decoded, std::int32_t first_output)
{
    for (std::uint32_t i = 0; i < step.decode_rows; ++i)
        serving_pages::commitAppend(s.pages, step.decode_seat[i], 1u, step.copy[i]);
    if (step.prompt.rows)
    {
        serving_pages::commitAppend(s.pages, step.prompt.seat, step.prompt.rows, step.copy[step.decode_rows]);
        const std::uint32_t seat = step.prompt.seat;
        keepPrefix(s, seat);
        const Seat &to = s.seats[seat];
        const std::uint32_t rows = s.pages.rows[seat];
        if (nextCheckpoint(s, seat, rows - 1u) == rows && to.kept_pages * s.pages.page_rows == rows)
            step.save = serving_pages::takeCheckpoint(s.prefixes, to.kept_entry);
    }
    for (std::uint32_t i = 0; i < step.decode_rows; ++i) addOutput(s, step.decode_seat[i], decoded[i]);
    if (step.prompt_ends) addOutput(s, step.prompt.seat, first_output);
}

/** @brief What the host asks for between two windows. The tokens of an admitted prompt are in the token list already. */
struct Command
{
    enum class Kind : std::uint32_t { Admit = 0, Permit, Force, Cancel, Release };
    Kind kind;
    std::uint32_t seat;
    std::uint64_t id;
    std::uint32_t outputs;  ///< Permit: that many more. Force: end of the outputs that the host has put into the token list.
    std::uint32_t reserved;
    Seat request;           ///< Admit.
};
/** @return Whether the command fitted the state of its seat. A command that comes too late changes nothing. */
SERVING_PAGE_RULE bool apply(State &s, const Command &c)
{
    if (c.seat >= s.seat_count) return false;
    switch (c.kind)
    {
    case Command::Kind::Admit: return admit(s, c.seat, c.request);
    case Command::Kind::Permit: return permit(s, c.seat, c.id, c.outputs);
    case Command::Kind::Force: return force(s, c.seat, c.id, c.outputs);
    case Command::Kind::Cancel: return cancel(s, c.seat, c.id);
    case Command::Kind::Release: return release(s, c.seat, c.id);
    }
    return false;
}

/**
 * @brief A window of steps as one captured loop runs it.
 *
 * Every turn of the loop runs one captured body: next() names it, and after() takes its tokens. A
 * step is one turn for the requests that decode and one for each piece of a prompt chunk. The pages of a
 * step are taken before its first body and its results become visible after its last one.
 */
struct Window
{
    std::int32_t healthy, complete;   ///< The loop ends when a word says so; the graph reads both.
    std::uint32_t body;               ///< Case of the captured body; the number of bodies for none.
    std::uint32_t steps_left;
    std::uint32_t in_step, decoding;  ///< Whether a step is open, and whether this turn decodes.
    std::uint32_t piece_done;         ///< Rows of the prompt chunk that are computed.
    // What the body reads. Row i belongs to seat[i]; a piece has consecutive positions of one seat.
    std::uint32_t rows;
    std::uint32_t seat[kMaxSeats], position[kMaxSeats];
    Step step;
    std::int32_t decoded[kMaxSeats];  ///< Tokens of the decode body, until the step ends.
    std::uint32_t repeats, repeat_seat[kMaxSeats]; ///< Requests that got an output in this turn and look for repetitions.
};
/** @return Bodies of a session: 1 to @p seats rows of different requests, then pieces of 2, 4 and so on rows. */
SERVING_PAGE_RULE std::uint32_t bodyCount(std::uint32_t seats, std::uint32_t most_chunk_rows)
{
    std::uint32_t count = seats;
    for (std::uint32_t rows = 2; rows <= most_chunk_rows; rows *= 2) ++count;
    return count;
}
/** @return The body for one token of @p rows requests. */
SERVING_PAGE_RULE std::uint32_t decodeBody(std::uint32_t rows) { return rows - 1u; }
/** @return The body for a piece of @p rows rows, a power of two. One row is the same work as decoding one request. */
SERVING_PAGE_RULE std::uint32_t pieceBody(std::uint32_t seats, std::uint32_t rows)
{
    std::uint32_t body = seats - 1u;
    for (; rows > 1u; rows /= 2) ++body;
    return rows && body >= seats ? body : 0u;
}

SERVING_PAGE_RULE void openWindow(Window &w, std::uint32_t steps)
{
    w.healthy = 1;
    w.complete = steps == 0u;
    w.steps_left = steps;
    w.in_step = 0u;
}
/** @brief Name the body of this turn; plan a step first if none is open. Without work the window ends. */
SERVING_PAGE_RULE void next(State &s, Window &w)
{
    w.rows = 0u;
    w.body = bodyCount(s.seat_count, s.most_chunk_rows);
    if (!w.in_step)
    {
        plan(s, w.step);
        if (!w.step.works()) { w.complete = 1; return; }
        w.in_step = 1u;
        w.piece_done = 0u;
        w.decoding = w.step.decode_rows != 0u;
    }
    if (w.decoding)
    {
        w.rows = w.step.decode_rows;
        w.body = decodeBody(w.rows);
        for (std::uint32_t i = 0; i < w.rows; ++i)
        {
            w.seat[i] = w.step.decode_seat[i];
            w.position[i] = w.step.decode_position[i];
        }
        return;
    }
    w.rows = pieceRows(w.step.prompt.rows - w.piece_done);
    w.body = pieceBody(s.seat_count, w.rows);
    w.seat[0] = w.step.prompt.seat;
    w.position[0] = w.step.prompt.position + w.piece_done;
}
/** @param sampled The token after the last row of each request in the body. */
SERVING_PAGE_RULE void after(State &s, Window &w, const std::int32_t *sampled)
{
    w.repeats = 0u;
    if (!w.in_step) return;
    if (w.decoding)
    {
        for (std::uint32_t i = 0; i < w.rows; ++i) w.decoded[i] = sampled[i];
        w.decoding = 0u;
    }
    else w.piece_done += w.rows;
    if (w.piece_done < w.step.prompt.rows) return;
    commit(s, w.step, w.decoded, sampled[0]);
    const auto look = [&](std::uint32_t seat) {
        if (s.seats[seat].finds_repeats && s.seats[seat].phase == Phase::Decode) w.repeat_seat[w.repeats++] = seat;
    };
    for (std::uint32_t i = 0; i < w.step.decode_rows; ++i) look(w.step.decode_seat[i]);
    if (w.step.prompt_ends) look(w.step.prompt.seat);
    w.in_step = 0u;
    w.complete = --w.steps_left == 0u;
}
} // namespace llaminar2::serving_step
