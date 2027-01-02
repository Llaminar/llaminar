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
 * With a predictor a request can first draft some tokens. The model then computes the next token and the drafts together,
 * and each row draws the token that it would draw alone. The drafts count as long as they are what is drawn, so they
 * change the number of steps and never the tokens.
 *
 * The pool may hold less than all running requests can grow to. A request takes pages only if afterwards some
 * order exists in which every request that holds pages can finish. So requests never wait for each other in a circle.
 */
#pragma once

#include "kernels/common/SamplingMath.h"
#include "kernels/common/ServingPrefixRules.h"

#include <cstdint>

namespace llaminar2::serving_step
{
inline constexpr std::uint32_t kMaxSeats = 64, kMaxStopTokens = 16, kMaxDrafts = 5;
inline constexpr std::uint32_t kClosed = 0xffffffffu; ///< More than any growth.

/** Ready: the prompt is computed and the first output drawn, but the request may not produce it yet. */
/**
 * Leaving: an older request needs its last pages; it stands still until the host has copied them. Away: they are gone, and
 * with them its recurrent state; it keeps its other pages, its tokens and its settings.
 */
enum class Phase : std::uint32_t { Empty = 0, Prompt, Ready, Decode, Finished, Leaving, Away };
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
    /**
     * Rows of the prompt that a lower tier of the host has, fixed at admission. The seat never computes them: what the
     * pool lacks is staged by the host and copied. All rows of the prompt mean that its last logits are there as well.
     */
    std::uint32_t loadable;
    std::uint32_t asks;           ///< One more than the first row that the host shall stage, or zero.
    Phase resumes;                ///< Leaving and Away: the phase it goes on with.
    std::uint32_t away_rows;      ///< Leaving and Away: its rows when it stopped.
    std::uint32_t stays;          ///< Leaving and Away: whole pages that it keeps.
    std::uint32_t copied;         ///< Leaving and Away: the host has its rows from here on. While that is away_rows, it has no recurrent state either.
    std::uint32_t staged_rows;    ///< Rows in the staging memory, from the first row that the pool lacks.
    /**
     * Tokens that it may draft before a row. The depth policy moves it after each round. None for DRY, which compares the
     * whole text after each output.
     */
    std::uint32_t drafts;
    std::uint32_t rounds, drafted, accepted; ///< Steps with drafts so far, and what became of the drafts.
    std::uint32_t depth_changes;  ///< How often the depth policy has moved @c drafts.
    std::uint32_t reserved;       ///< Always zero. Cards compare the bytes of a seat, so it has no padding.

    SERVING_PAGE_RULE std::uint32_t outputs() const { return tokens - prompt_tokens; }
    SERVING_PAGE_RULE bool mayProduce() const { return outputs() < permitted || tokens < forced_until; }
    /** @return Whether the request runs and can take pages. */
    SERVING_PAGE_RULE bool runs() const { return phase == Phase::Prompt || phase == Phase::Ready || phase == Phase::Decode; }
    SERVING_PAGE_RULE bool suspended() const { return phase == Phase::Leaving || phase == Phase::Away; }
    SERVING_PAGE_RULE bool lives() const { return runs() || suspended(); }
};

/** @brief A forward over rows consecutive tokens of one seat, from @c position on. */
struct Chunk { std::uint32_t seat, position, rows; };

struct Step
{
    std::uint32_t decode_rows;              ///< Requests that decode; names the body. Zero runs none.
    std::uint32_t decode_seat[kMaxSeats];
    std::uint32_t decode_position[kMaxSeats];
    std::uint32_t drafts[kMaxSeats];        ///< Tokens that each of them drafts in this step.
    std::uint32_t reserved_drafts[kMaxSeats]; ///< Drafts granted pages in plan(), so commit() balances pages even if confidence scheduling trims drafts.
    Chunk prompt;                           ///< Runs as pieces, see pieceRows(). No rows: no prompt to compute.
    std::uint32_t prompt_ends;              ///< The chunk holds the last prompt token, so its last row gives an output.
    std::uint32_t held;                     ///< Requests that had work but no free pages.
    std::uint32_t loads;                    ///< The chunk is copied from the staging memory; it is one piece.
    std::uint32_t restore, save;            ///< Checkpoint slot + 1 to copy to the prompt's seat before its first piece, and from it after the last.
    SERVING_PAGE_RULE bool works() const { return decode_rows || prompt.rows; }
};

struct State
{
    Seat *seats;
    std::int32_t *tokens;                   ///< seats x tokenStride(): prompt and outputs of each request.
    serving_pages::PagePool pages;
    std::uint32_t seat_count, context, most_chunk_rows, most_body_rows; ///< The last two as in BodyLimits.
    std::int32_t *penalty_history;          ///< seats x vocabulary, as sampling_math::TokenPenaltyHistory.
    std::uint32_t vocabulary;
    serving_pages::PrefixIndex prefixes;    ///< Without buckets nothing is reused.
    std::uint32_t away_pages;               ///< Pages of suspended requests that the lower tier can always take. Zero: nobody is suspended.
    std::uint32_t needy;                    ///< One more than the oldest seat that found too few pages in a step, or zero.
    std::uint32_t needy_frames;             ///< What it needed.
    std::uint32_t staging_rows;             ///< Rows that the host can stage at once; zero without a lower tier.
    const std::uint64_t *page_keys;         ///< seats x pages of a request: the chained key of each full page of its prompt.
    std::uint32_t most_drafts;              ///< Zero without a predictor.
    std::int32_t *depth_policies;           ///< seats x sampling_math::kDeviceGenerationControlCount: how each request chooses its depth. Null without a predictor.
    std::uint32_t lost_policies;            ///< Policies whose state was wrong. The window ends as failed.
    /** Room for completes() and batch depth scheduling, of each seat. Arrays of a function would be private memory of a GPU kernel. */
    std::uint32_t growth[kMaxSeats], release[kMaxSeats];
    std::uint32_t sched_cap[kMaxSeats], sched_admitted[kMaxSeats], sched_best[kMaxSeats];
    std::uint32_t sched_surv_q20[kMaxSeats * kMaxDrafts];
    std::uint32_t trimmed_draft_rounds[kMaxSeats]; ///< Confidence-scheduled rounds where DSpark ran (reserved_drafts > 0) but scheduler trimmed drafts to 0.
    /** Seats x context, or null without image prompts: what identifies a prompt token, see promptKey(). */
    std::int32_t *prompt_keys;
    std::uint32_t counted_pieces;           ///< As in BodyLimits.
    std::uint32_t block_drafts;             ///< As in BodyLimits.
    std::uint32_t batched_block_drafts;     ///< Non-zero when a block drafter (DSpark) batches up to mostRequests(l, 1) requests in one graph.
    std::uint32_t mixed_block_verify;       ///< As in BodyLimits: heterogeneous verification widths packed into total-row bodies 1..most_body_rows.
    std::uint32_t counted_decode_min;       ///< As in BodyLimits: 0 = exact per-row decode bodies; >=2 = collapse >= counted_decode_min into one device-counted body.
    std::uint32_t confidence_scheduled;     ///< Non-zero when DSpark confidence logits schedule per-request verified depths after drafting (Issue #135).
    std::uint32_t cost_target_base_us;      ///< Runtime-calibrated target-forward fixed overhead (us); 0 uses synthetic replay default.
    std::uint32_t cost_target_row_us;       ///< Runtime-calibrated target-forward marginal cost per live row up to knee (us).
    std::uint32_t cost_draft_start_us;      ///< Runtime-calibrated drafter wave launch overhead (us).
    std::uint32_t cost_draft_per_us;        ///< Runtime-calibrated drafter marginal cost per drafted request (us).
    std::uint32_t cost_target_knee_rows;    ///< Optional 2-segment concave knee row count (0 = pure affine using cost_target_row_us).
    std::uint32_t cost_target_row_hi_us;    ///< Marginal cost per live row above cost_target_knee_rows (us; ignored when knee == 0).
};

/** @return Places of a request in the token list. The last output of a full context is never fed, but it needs a place. */
SERVING_PAGE_RULE std::uint32_t tokenStride(std::uint32_t context) { return context + 1u; }
SERVING_PAGE_RULE std::int32_t &tokenAt(State &s, std::uint32_t seat, std::uint32_t position)
{
    return s.tokens[static_cast<std::uint64_t>(seat) * tokenStride(s.context) + position];
}
/** @return Rows of the next piece of a chunk with @p left rows to go: the largest power of two that fits. */
SERVING_PAGE_RULE std::uint32_t pieceRows(std::uint32_t left, bool counts)
{
    if (counts) return left;
    std::uint32_t size = left;
    while (size & (size - 1u)) size &= size - 1u;
    return size;
}

/**
 * @return The key of a prompt token for the prefix index: the token, or for a row of an image a negative number from its content.
 *
 * The lowest bit of a negative key says that no chunk may end before this row: the rows of an image see each other.
 */
SERVING_PAGE_RULE const std::int32_t *promptKey(State &s, std::uint32_t seat, std::uint32_t position)
{
    return s.prompt_keys ? s.prompt_keys + static_cast<std::uint64_t>(seat) * s.context + position : &tokenAt(s, seat, position);
}
/** @return Whether rows before @p position and from there on can be computed apart. */
SERVING_PAGE_RULE bool divides(const State &s, std::uint32_t seat, std::uint32_t position)
{
    if (!s.prompt_keys || position >= s.seats[seat].prompt_tokens) return true;
    const std::int32_t key = s.prompt_keys[static_cast<std::uint64_t>(seat) * s.context + position];
    return key >= 0 || !(key & 1);
}

/** @return Pages of a request when it feeds its last token but one. The last output is never fed. */
SERVING_PAGE_RULE std::uint32_t mostPages(const State &s, std::uint32_t seat)
{
    const Seat &r = s.seats[seat];
    const std::uint32_t rows = r.prompt_tokens + r.max_output - 1u;
    return serving_pages::pagesFor(s.pages, rows < r.prompt_tokens || rows > s.context ? s.context : rows);
}
/** @return Frames that a request still needs to finish. */
SERVING_PAGE_RULE std::uint32_t growthOf(State &s, std::uint32_t seat)
{
    const std::uint32_t pages = serving_pages::pagesFor(s.pages, s.pages.rows[seat]), most = mostPages(s, seat);
    return most > pages ? most - pages : 0u;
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
        frames += frame.holders == 1u + frame.kept; // A kept page can be freed when only the index holds it.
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
    auto &growth = s.growth, &release = s.release;
    const auto holds = [&](std::uint32_t i) {
        return s.seats[i].lives() && (i == seat || s.pages.rows[i]);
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
    if (to.loadable > request.prompt_tokens || !s.staging_rows) to.loadable = 0u;
    to.asks = to.staged_rows = to.rounds = to.drafted = to.accepted = 0u;
    s.trimmed_draft_rounds[seat] = 0u;
    return true;
}
SERVING_PAGE_RULE void finish(State &s, std::uint32_t seat, Finish why)
{
    s.seats[seat].phase = Phase::Finished;
    s.seats[seat].finish = why;
    s.trimmed_draft_rounds[seat] = 0u;
    serving_pages::truncate(s.pages, seat, 0u);
}
SERVING_PAGE_RULE bool cancel(State &s, std::uint32_t seat, std::uint64_t id)
{
    Seat &to = s.seats[seat];
    if (to.id != id || !to.lives()) return false;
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

/** @return Whether staged rows that end at @p end are the last ones, so that recurrent state comes with them. */
SERVING_PAGE_RULE bool loadEnds(const State &s, std::uint32_t seat, std::uint32_t end)
{
    const Seat &to = s.seats[seat];
    return end == (to.phase == Phase::Away ? to.away_rows : to.loadable);
}
/** @brief Give up the pages of a request after the host has copied its rows. @param from It has all of them from here on. @return False for a request that does not leave. */
SERVING_PAGE_RULE bool leave(State &s, std::uint32_t seat, std::uint64_t id, std::uint32_t from)
{
    Seat &to = s.seats[seat];
    if (to.id != id || to.phase != Phase::Leaving || from > to.stays * s.pages.page_rows) return false;
    // A request holds all pages before those of it that the index has, so the index entries go back with the pages.
    for (; to.kept_pages > to.stays; --to.kept_pages) to.kept_entry = s.prefixes.page[to.kept_entry - 1u].parent;
    if (to.stays * s.pages.page_rows < s.pages.rows[seat]) serving_pages::truncate(s.pages, seat, to.stays * s.pages.page_rows);
    if (from < to.copied) to.copied = from;
    to.phase = Phase::Away;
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

/** @return The oldest or the youngest seat for which @p counts, or seat_count. */
template <class Counts> SERVING_PAGE_RULE std::uint32_t seatByAge(const State &s, bool oldest, Counts counts)
{
    std::uint32_t found = s.seat_count;
    for (std::uint32_t i = 0; i < s.seat_count; ++i)
        if (counts(i) && (found == s.seat_count || (s.seats[i].order < s.seats[found].order) == oldest)) found = i;
    return found;
}
/** @return Whether @p seat is the oldest request that lives. */
SERVING_PAGE_RULE bool isOldest(const State &s, std::uint32_t seat)
{
    return seatByAge(s, true, [&](std::uint32_t i) { return s.seats[i].lives(); }) == seat;
}
/**
 * @brief Whether the oldest request can finish by suspending all others, if @p seat takes @p frames now.
 *
 * Then the next one is the oldest, so all finish. The lower tier has to have room for the pages of all but the oldest.
 */
SERVING_PAGE_RULE bool suspendable(const State &s, std::uint32_t seat, std::uint32_t frames)
{
    std::uint32_t pages = 0u;
    for (std::uint32_t i = 0; i < s.seat_count; ++i)
    {
        if (!s.seats[i].lives() || isOldest(s, i)) continue;
        const std::uint32_t rows = s.seats[i].suspended() && s.seats[i].away_rows > s.pages.rows[i] ? s.seats[i].away_rows : s.pages.rows[i];
        pages += serving_pages::pagesFor(s.pages, rows) + (i == seat && !s.seats[i].suspended() ? frames : 0u);
    }
    return pages <= s.away_pages;
}
/** @brief Let the youngest request that is younger than @p seat give up its last pages, until @p frames more are usable. */
SERVING_PAGE_RULE void suspendForOlder(State &s, std::uint32_t seat, std::uint32_t frames)
{
    for (std::uint32_t i = 0; i < s.seat_count; ++i)
        if (s.seats[i].phase == Phase::Leaving) return; // Its pages are on their way already.
    const std::uint32_t youngest = seatByAge(s, false, [&](std::uint32_t i) {
        return s.seats[i].order > s.seats[seat].order && s.seats[i].lives() && s.pages.rows[i]; });
    if (youngest == s.seat_count) return;
    Seat &to = s.seats[youngest];
    const std::uint32_t rows = s.pages.rows[youngest];
    std::uint32_t page = serving_pages::pagesFor(s.pages, rows);
    for (std::uint32_t freed = 0u; page && freed < frames;)
    {
        const auto &frame = s.pages.frames[serving_pages::entryOf(s.pages, youngest, --page).index()];
        freed += frame.holders == 1u + frame.kept;
    }
    to.asks = to.staged_rows = 0u; // What the host may have staged comes too late.
    if (to.phase != Phase::Away)
    {
        to.resumes = to.phase;
        to.away_rows = to.copied = rows;
    }
    to.stays = page;
    to.phase = Phase::Leaving;
    // One that was about to return may still have a copy of all it gives up.
    if (to.copied <= page * s.pages.page_rows) (void)leave(s, youngest, to.id, to.copied);
}
// Serving-only policy rows. Per-hop confidence collection is disabled by depthPolicy().
SERVING_PAGE_RULE std::int32_t *policyOf(const State &s, std::uint32_t i)
{
    return s.depth_policies + static_cast<std::uint64_t>(i) * sampling_math::kDeviceGenerationControlCount;
}

/** @brief Serving step cost ledger in microseconds (affine when target_knee_rows == 0, else 2-segment concave). */
struct StepCostLedger
{
    std::uint64_t target_base_us;
    std::uint64_t target_row_us;
    std::uint64_t draft_start_us;
    std::uint64_t draft_per_us;
    std::uint64_t target_knee_rows = 0u;
    std::uint64_t target_row_hi_us = 0u;
};

/**
 * @brief Active serving step cost ledger in microseconds.
 *
 * Production serving sessions calibrate these values once at runtime startup on the live
 * GPU(s), model weights, and quantization (setting cost_target_base_us > 0). Using
 * cost_target_base_us != 0 as the single sentinel lets calibrated zero start or zero per-request
 * draft costs stand without falling back to synthetic defaults.
 */
SERVING_PAGE_RULE StepCostLedger activeStepCostLedger(const State &s)
{
    if (s.cost_target_base_us != 0u)
    {
        const std::uint64_t row_lo = s.cost_target_row_us ? s.cost_target_row_us : 1u;
        const std::uint64_t knee = s.cost_target_knee_rows;
        const std::uint64_t row_hi = (knee > 0u && s.cost_target_row_hi_us > 0u) ? s.cost_target_row_hi_us : row_lo;
        return {
            s.cost_target_base_us,
            row_lo,
            s.cost_draft_start_us,
            s.cost_draft_per_us,
            knee,
            row_hi
        };
    }
    return s.block_drafts
        ? StepCostLedger{6000u, 970u, 1200u, 300u, 0u, 0u}
        : StepCostLedger{14000u, 2900u, 1200u, 400u, 0u, 0u};
}

/** @return Marginal row cost in microseconds of one target body with @p r live rows (excluding fixed base). */
SERVING_PAGE_RULE std::uint64_t targetBodyRowCostUs(const StepCostLedger &l, std::uint32_t r)
{
    if (!l.target_knee_rows || r <= l.target_knee_rows)
        return l.target_row_us * r;
    return l.target_row_us * l.target_knee_rows + l.target_row_hi_us * (r - l.target_knee_rows);
}

/** @return Total target cost in microseconds across ceil(total_rows / B) bodies of up to @p B live rows each. */
SERVING_PAGE_RULE std::uint64_t targetWaveCostUs(const StepCostLedger &l, std::uint32_t total_rows, std::uint32_t B)
{
    if (!total_rows || !B) return 0u;
    const std::uint32_t full = total_rows / B;
    const std::uint32_t rem = total_rows % B;
    std::uint64_t us = 0u;
    if (full) us += std::uint64_t(full) * (l.target_base_us + targetBodyRowCostUs(l, B));
    if (rem) us += l.target_base_us + targetBodyRowCostUs(l, rem);
    return us;
}

SERVING_PAGE_RULE std::uint32_t logicalDepth(const State &s, std::uint32_t i, std::uint32_t k)
{
    const Seat &r = s.seats[i];
    if (!r.drafts || r.tokens < r.forced_until || r.outputs() >= r.permitted || r.outputs() >= r.max_output) return 0u;
    const auto rows = s.pages.rows[i];
    if (rows >= s.context || (s.block_drafts && (!rows || s.context - rows < s.block_drafts))) return 0u;
    if (k > s.most_drafts) k = s.most_drafts;
    if (k >= r.permitted - r.outputs()) k = r.permitted - r.outputs() - 1u;
    if (k >= r.max_output - r.outputs()) k = r.max_output - r.outputs() - 1u;
    if (k >= s.context - rows) k = s.context - rows - 1u;
    return k;
}

SERVING_PAGE_RULE bool moving(const State &s, std::uint32_t i)
{
    using namespace sampling_math;
    return policyOf(s, i)[kDeviceGenerationControlDepthPolicyMode] == static_cast<int>(DeviceGenerationPolicyMode::Dynamic)
        && logicalDepth(s, i, 1u);
}

inline constexpr std::uint32_t kUnit = 1u << 20;

// Per-hop Kaplan-Meier risk/pass counters packed into serving-only confidence words (122..129).
// n[0] = Seat::rounds; sum(pass[0..4]) = Seat::accepted; store n[1..4] in z[0..3], pass[0..3] in z[4..7].
static_assert(kMaxDrafts <= 5u, "observeHops/advanceSurvival pack n[1..4] into z[0..3] and pass[0..3] into z[4..7]");

SERVING_PAGE_RULE void observeHops(State &s, std::uint32_t i, std::uint32_t d, std::uint32_t accepted)
{
    auto *z = policyOf(s, i) + sampling_math::kDeviceGenerationControlMtp2DraftConfQ0;
    for (std::uint32_t j = 0u; j < d && j <= accepted; ++j)
    {
        if (j) ++z[j - 1u];
        if (j < 4u && j < accepted) ++z[4u + j];
    }
}

// Empirical-Bayes Kaplan-Meier Q20 survival in completes() scratch (dead throughout commonDepth scoring).
// Pools seat acceptance with a lightweight cold prior (inline 4/5 = 0.80, block 4/6 = 0.67; weight 2) so
// unvisited hops borrow strength without compounding per-hop pseudo-failures, while each observed hop
// converges asymptotically to its exact per-hop Kaplan-Meier hazard pass[j] / n[j].
SERVING_PAGE_RULE std::uint32_t advanceSurvival(State &s, std::uint32_t i, std::uint32_t j)
{
    const auto *z = policyOf(s, i) + sampling_math::kDeviceGenerationControlMtp2DraftConfQ0;
    const Seat &r = s.seats[i];
    // Include confidence-trimmed rounds (drafter ran, scheduler trimmed d=0) in hop-0 risk and pool
    // without mutating Seat::drafted/Seat::rounds or learnDepth, preventing a pre-draft gate blind spot.
    const std::uint32_t trimmed = s.confidence_scheduled ? s.trimmed_draft_rounds[i] : 0u;
    const std::uint64_t eff_drafted = std::uint64_t(r.drafted) + trimmed;
    const std::uint64_t pool_den = s.block_drafts ? (3ull * eff_drafted + 6ull) : (5ull * eff_drafted + 10ull);
    const std::uint64_t pool_num = s.block_drafts ? (3ull * r.accepted + 4ull) : (5ull * r.accepted + 8ull);
    const std::uint64_t p_pool = (pool_num * kUnit + pool_den / 2u) / pool_den;
    const std::uint32_t n = j ? static_cast<std::uint32_t>(z[j - 1u]) : (r.rounds + trimmed);
    const std::uint32_t pass = j < 4u ? static_cast<std::uint32_t>(z[4u + j])
        : r.accepted - static_cast<std::uint32_t>(z[4] + z[5] + z[6] + z[7]);
    const std::uint64_t den = n + 2ull;
    const std::uint64_t p_j = (std::uint64_t(pass) * kUnit + 2ull * p_pool + den / 2u) / den;
    return s.growth[i] = static_cast<std::uint32_t>((std::uint64_t(s.growth[i]) * p_j + kUnit / 2u) / kUnit);
}

SERVING_PAGE_RULE std::uint32_t turns(std::uint32_t n, std::uint32_t w) { return (n + w - 1u) / w; }

/**
 * Wire-mailbox capacity for rows of one serving body (seat[], position[], row_req_first[], row_req_width[]).
 * Never a serving policy cap: each session computes its own most_body_rows dynamically from seats, drafts,
 * kernel hardware row capacity, and graph-memory budget.
 */
inline constexpr std::uint32_t kMaxBodyRows = 64;
static_assert(kMaxBodyRows == kMaxSeats);

/** @brief What decides which bodies a session has. */
struct BodyLimits
{
    std::uint32_t seats;
    std::uint32_t most_rows;       ///< Of a body for several requests: dynamically computed up to kMaxBodyRows. A larger group of requests runs in several turns.
    std::uint32_t most_chunk_rows; ///< Of a piece of a prompt, a power of two.
    /**
     * Zero: a body computes a piece of exactly its size, a power of two, and a piece of one row is a decode body.
     * Else the bodies read their number of rows. This is the size of the smallest one, a power of two, and a chunk is one piece.
     */
    std::uint32_t counted_pieces;
    /** Zero: a body of the predictor gives one draft for each of its requests. Else it gives all drafts of one request together (or all requests when batched_block_drafts != 0). */
    std::uint32_t block_drafts;
    std::uint32_t batched_block_drafts = 0u;
    std::uint32_t mixed_block_verify = 0u;
    /**
     * Zero: every decode row count 1..most_rows has its own exact body.
     * Else (>= 2): decode bodies below counted_decode_min stay exact; all row counts in [counted_decode_min .. max]
     * collapse into one device-counted body reading Window::rows (Issue #163 Stage 2).
     */
    std::uint32_t counted_decode_min = 0u;
    SERVING_PAGE_RULE std::uint32_t leastPiece() const { return counted_pieces ? counted_pieces : 2u; }
};
SERVING_PAGE_RULE BodyLimits bodyLimits(const State &s)
{
    return {s.seat_count, s.most_body_rows, s.most_chunk_rows, s.counted_pieces, s.block_drafts, s.batched_block_drafts, s.mixed_block_verify, s.counted_decode_min};
}
/** @return Requests of the largest body with @p width rows for each. */
SERVING_PAGE_RULE std::uint32_t mostRequests(const BodyLimits &l, std::uint32_t width) { return l.seats < l.most_rows / width ? l.seats : l.most_rows / width; }
/** @return Exact (non-counted) decode body count for uniform @p width rows per request. */
SERVING_PAGE_RULE std::uint32_t exactDecodeRequests(const BodyLimits &l, std::uint32_t width)
{
    const std::uint32_t most = mostRequests(l, width);
    if (!l.counted_decode_min) return most;
    const std::uint32_t exact = (l.counted_decode_min - 1u) / width;
    return most < exact ? most : exact;
}
/** @return Whether uniform @p width decode needs one counted wide body covering rows >= counted_decode_min. */
SERVING_PAGE_RULE bool hasCountedDecodeBody(const BodyLimits &l, std::uint32_t width)
{
    return l.counted_decode_min && mostRequests(l, width) > exactDecodeRequests(l, width);
}
/** @return Plain (width=1) decode bodies placed before prompt pieces. */
SERVING_PAGE_RULE std::uint32_t plainDecodeBodyCount(const BodyLimits &l)
{
    const std::uint32_t exact = exactDecodeRequests(l, 1u);
    // In mixed_block_verify with counted_decode_min, one single counted mixed body handles all total_rows >= counted_decode_min
    // (including width=1 turns with rows >= counted_decode_min), so no duplicate counted plain body is needed.
    if (l.mixed_block_verify && l.counted_decode_min) return exact;
    return exact + (hasCountedDecodeBody(l, 1u) ? 1u : 0u);
}
/** @return Maximum total live rows of a zero-padding mixed-width verification body. */
SERVING_PAGE_RULE std::uint32_t mostMixedRows(const BodyLimits &l, std::uint32_t drafts)
{
    const std::uint32_t cap = l.seats * (drafts + 1u);
    return cap < l.most_rows ? cap : l.most_rows;
}
/** @return Requests of the largest body that drafts. */
SERVING_PAGE_RULE std::uint32_t mostDrafting(const BodyLimits &l)
{
    const std::uint32_t plain = mostRequests(l, 1u);
    if (!l.block_drafts) return plain;
    if (!l.batched_block_drafts) return 1u;
    const std::uint32_t by_block = kMaxBodyRows / l.block_drafts;
    const std::uint32_t cap = by_block ? by_block : 1u;
    return plain < cap ? plain : cap;
}

SERVING_PAGE_RULE bool probeDue(std::uint32_t t)
{
    if (!t || (t & 3u)) return false;
    std::uint32_t x = 0u;
    for (std::uint32_t b = 1u << 15; b; b >>= 1u)
        if ((x + b) * (x + b) <= t / 4u) x += b;
    return x * x == t / 4u;
}

/**
 * @brief Proven-optimal homogeneous batch depth for dynamic seats (ml-research Track 112).
 *
 * Called once in plan() before any page grants across every serving geometry (no silent fallback).
 * Scores k = 0..cap against the exact findTurn() equal-depth body count, per-row target cost, and
 * serial-inline or block drafting cost using per-seat Q20 Empirical-Bayes Kaplan-Meier survival
 * and exact 64-bit cross-product comparison. Uses the oldest active dynamic seat's quadratic probe
 * clock with dominated-probe elimination (p = 1 upper bound) so recovery from low acceptance never
 * starves while dominated high-load depths pay zero probe tax.
 * @return Common depth for movable Dynamic seats, or kClosed when no movable Dynamic seat decodes.
 */
SERVING_PAGE_RULE std::uint32_t commonDepth(State &s, std::uint32_t live, std::uint32_t *equilibrium = nullptr)
{
    using namespace sampling_math;
    if (!live || !s.most_drafts || !s.depth_policies || !s.most_body_rows) return kClosed;
    std::uint32_t dyn = 0u, cap = s.most_drafts, rows = live, max_clock = 0u;
    bool boundary = false;
    if (s.most_body_rows <= cap) cap = s.most_body_rows - 1u;
    for (std::uint32_t i = 0u; i < s.seat_count; ++i)
    {
        const Seat &r = s.seats[i];
        s.release[i] = kClosed - 1u; // inactive
        if (r.phase != Phase::Decode || !r.mayProduce()) continue;
        const auto *p = policyOf(s, i);
        s.growth[i] = kUnit;
        const bool is_dyn = p[kDeviceGenerationControlDepthPolicyMode] == static_cast<int>(DeviceGenerationPolicyMode::Dynamic)
            && r.drafts && r.tokens >= r.forced_until;
        const auto max_cfg = p[kDeviceGenerationControlMaximumDraftDepth] > 0
            ? static_cast<std::uint32_t>(p[kDeviceGenerationControlMaximumDraftDepth]) : r.drafts;
        const auto capped_cfg = max_cfg < s.most_drafts ? max_cfg : s.most_drafts;
        const auto limit = logicalDepth(s, i, capped_cfg);
        if (moving(s, i) && limit == capped_cfg)
        {
            ++dyn;
            if (limit < cap) cap = limit;
            const auto clk = static_cast<std::uint32_t>(p[kDeviceGenerationControlTransactionCount]);
            if (clk > max_clock) max_clock = clk;
            s.release[i] = kClosed;
        }
        else
        {
            if (is_dyn && limit < capped_cfg) boundary = true;
            s.release[i] = is_dyn ? limit : logicalDepth(s, i, r.drafts);
            rows += s.release[i];
        }
    }
    if (!dyn) return kClosed;
    const bool due = probeDue(max_clock + 1u);
    const auto B = s.most_body_rows;
    const auto w = mostDrafting(bodyLimits(s));
    const auto ledger = activeStepCostLedger(s);
    const std::uint64_t start = ledger.draft_start_us;
    const std::uint64_t per = ledger.draft_per_us;
    std::uint64_t cost = 0u;
    std::uint32_t reward = live * kUnit;
    // Price all locked groups once, excluding the movable seats' predictor work.
    if (s.mixed_block_verify)
    {
        std::uint32_t locked_draft_active = 0u;
        for (std::uint32_t j = 1u; j <= s.most_drafts; ++j)
        {
            std::uint32_t active = 0u;
            for (std::uint32_t i = 0u; i < s.seat_count; ++i)
            {
                const auto depth = s.release[i];
                if (depth <= s.most_drafts && depth >= j)
                {
                    ++active;
                    reward += advanceSurvival(s, i, j - 1u);
                }
            }
            if (j == 1u) locked_draft_active = active;
            if (!s.block_drafts || j == 1u) cost += start * turns(active, w) + per * active;
        }
        const std::uint32_t baseReward = reward;
        std::uint32_t best = 0u, bestReward = 0u, probeCap = 0u;
        std::uint64_t bestCost = 1u;
        for (std::uint32_t k = 0u; k <= cap; ++k)
        {
            if (k)
            {
                for (std::uint32_t i = 0u; i < s.seat_count; ++i)
                    if (s.release[i] == kClosed) reward += advanceSurvival(s, i, k - 1u);
                if (!s.block_drafts || k == 1u)
                {
                    std::uint32_t active = locked_draft_active;
                    if (!s.block_drafts)
                    {
                        active = 0u;
                        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
                            if (s.release[i] <= s.most_drafts && s.release[i] >= k) ++active;
                    }
                    cost += start * (turns(active + dyn, w) - turns(active, w)) + per * dyn;
                }
            }
            const std::uint64_t us = cost + targetWaveCostUs(ledger, rows + k * dyn, B);
            if (std::uint64_t(reward) * bestCost > std::uint64_t(bestReward) * us)
            {
                best = k;
                bestCost = us;
                bestReward = reward;
                probeCap = k;
            }
            else if (std::uint64_t(baseReward + k * dyn * kUnit) * bestCost > std::uint64_t(bestReward) * us)
            {
                probeCap = k;
            }
        }
        if (equilibrium && !boundary) *equilibrium = best;
        return due ? probeCap : best;
    }
    const auto uniformGroupTargetUs = [&](std::uint32_t count, std::uint32_t depth) -> std::uint64_t {
        const std::uint32_t width = B / (depth + 1u);
        if (!count || !width) return 0u;
        const std::uint32_t full = count / width, rem = count % width;
        std::uint64_t us = 0u;
        if (full) us += std::uint64_t(full) * (ledger.target_base_us + targetBodyRowCostUs(ledger, width * (depth + 1u)));
        if (rem) us += ledger.target_base_us + targetBodyRowCostUs(ledger, rem * (depth + 1u));
        return us;
    };
    for (std::uint32_t j = 0u; j <= s.most_drafts; ++j)
    {
        std::uint32_t equal = 0u, active = 0u;
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        {
            const auto depth = s.release[i];
            equal += depth == j;
            if (j && depth <= s.most_drafts && depth >= j)
            {
                ++active;
                reward += advanceSurvival(s, i, j - 1u);
            }
        }
        cost += uniformGroupTargetUs(equal, j);
        if (j && (!s.block_drafts || j == 1u)) cost += start * turns(active, w) + per * active;
    }
    const std::uint32_t baseReward = reward;
    std::uint32_t best = 0u, bestReward = 0u, probeCap = 0u;
    std::uint64_t bestCost = 1u;
    for (std::uint32_t k = 0u; k <= cap; ++k)
    {
        const auto width = B / (k + 1u);
        if (!width) break;
        std::uint32_t equal = 0u, active = 0u;
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        {
            const auto depth = s.release[i];
            equal += depth == k;
            active += depth <= s.most_drafts && depth >= k;
            if (k && depth == kClosed) reward += advanceSurvival(s, i, k - 1u);
        }
        if (k && (!s.block_drafts || k == 1u))
            cost += start * (turns(active + dyn, w) - turns(active, w)) + per * dyn;
        const std::uint64_t us = cost + (uniformGroupTargetUs(equal + dyn, k) - uniformGroupTargetUs(equal, k));
        if (std::uint64_t(reward) * bestCost > std::uint64_t(bestReward) * us)
        {
            best = k;
            bestCost = us;
            bestReward = reward;
            probeCap = k;
        }
        else if (std::uint64_t(baseReward + k * dyn * kUnit) * bestCost > std::uint64_t(bestReward) * us)
        {
            probeCap = k;
        }
    }
    if (equilibrium && !boundary) *equilibrium = best;
    return due ? probeCap : best;
}

/**
 * @brief Proven-optimal pre-draft load gate for confidence-scheduled block drafters (Track 112 + Track 106 / Issue #135).
 *
 * Uses per-seat Empirical-Bayes Kaplan-Meier Q20 survival (Track 112) and exact 64-bit integer Dinkelbach iteration
 * across heterogeneous seats and wave boundaries (with zero local/stack arrays) to decide which movable Dynamic seats
 * should pay the block drafter launch cost. Populates @c s.sched_best[seat] with each movable seat's draft cap (full
 * feasible block if drafting improves expected tok/s, or 0 for zero drafter tax). On quadratic probe steps
 * (4, 16, 36, ...), applies dominated-probe elimination (p = 1 upper bound) so paused seats recover on regime shifts
 * without paying probe tax under saturation.
 */
SERVING_PAGE_RULE std::uint32_t planConfidenceDraftGate(State &s, std::uint32_t live)
{
    using namespace sampling_math;
    for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        s.sched_cap[i] = s.sched_admitted[i] = s.sched_best[i] = 0u;
    if (!live || !s.most_drafts || !s.depth_policies || !s.most_body_rows) return kClosed;
    std::uint32_t dyn = 0u, max_cap = 0u, locked_rows = 0u, locked_draft_active = 0u, max_clock = 0u;
    std::uint64_t base_reward = std::uint64_t(live) * kUnit;
    for (std::uint32_t i = 0u; i < s.seat_count; ++i)
    {
        const Seat &r = s.seats[i];
        s.growth[i] = kUnit;
        if (r.phase != Phase::Decode || !r.mayProduce()) continue;
        const auto *p = policyOf(s, i);
        const auto max_cfg = p[kDeviceGenerationControlMaximumDraftDepth] > 0
            ? static_cast<std::uint32_t>(p[kDeviceGenerationControlMaximumDraftDepth]) : r.drafts;
        const auto capped_cfg = max_cfg < s.most_drafts ? max_cfg : s.most_drafts;
        if (moving(s, i))
        {
            const auto limit = logicalDepth(s, i, capped_cfg);
            s.sched_cap[i] = limit;
            if (limit)
            {
                ++dyn;
                if (limit > max_cap) max_cap = limit;
                const auto clk = static_cast<std::uint32_t>(p[kDeviceGenerationControlTransactionCount]);
                if (clk > max_clock) max_clock = clk;
                for (std::uint32_t j = 0u; j < limit; ++j)
                    s.sched_surv_q20[i * kMaxDrafts + j] = advanceSurvival(s, i, j);
            }
            ++locked_rows; // Mandatory anchor row.
        }
        else
        {
            const auto d = logicalDepth(s, i, r.drafts);
            locked_rows += 1u + d;
            if (d)
            {
                ++locked_draft_active;
                for (std::uint32_t j = 0u; j < d; ++j) base_reward += advanceSurvival(s, i, j);
            }
        }
    }
    if (!dyn) return kClosed;
    const auto B = s.most_body_rows;
    const auto w = mostDrafting(bodyLimits(s));
    const auto ledger = activeStepCostLedger(s);
    const std::uint64_t start = ledger.draft_start_us;
    const std::uint64_t per = ledger.draft_per_us;
    const auto step_cost = [&](std::uint32_t total_rows, std::uint32_t drafters) -> std::uint64_t {
        const std::uint64_t target = targetWaveCostUs(ledger, total_rows, B);
        const std::uint64_t draft = drafters ? (start * turns(drafters, w) + per * drafters) : 0ull;
        return target + draft;
    };

    std::uint64_t best_reward = base_reward;
    std::uint64_t best_cost = step_cost(locked_rows, locked_draft_active);
    std::uint32_t best_rows = locked_rows;

    const auto try_candidate = [&]() -> bool {
        std::uint32_t cand_rows = locked_rows, cand_drafters = locked_draft_active;
        std::uint64_t cand_reward = base_reward;
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        {
            const std::uint32_t d = s.sched_admitted[i];
            if (!d) continue;
            cand_rows += d;
            ++cand_drafters;
            for (std::uint32_t j = 0u; j < d; ++j) cand_reward += s.sched_surv_q20[i * kMaxDrafts + j];
        }
        const std::uint64_t cand_cost = step_cost(cand_rows, cand_drafters);
        if (cand_reward * best_cost > best_reward * cand_cost)
        {
            best_reward = cand_reward;
            best_cost = cand_cost;
            best_rows = cand_rows;
            for (std::uint32_t i = 0u; i < s.seat_count; ++i) s.sched_best[i] = s.sched_admitted[i];
            return true;
        }
        return false;
    };

    // 1) Scan all homogeneous depths k = 1..max_cap across movable seats (Track 112 select_spec exact baseline,
    //    covering all wave cliffs including overflow_can_win).
    for (std::uint32_t k = 1u; k <= max_cap; ++k)
    {
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
            s.sched_admitted[i] = s.sched_cap[i] < k ? s.sched_cap[i] : k;
        (void)try_candidate();
    }

    // 2) Exact Dinkelbach fixed-point iteration over heterogeneous seats (Track 112 dinkelbach + Track 106).
    //    At rate lam = best_reward / best_cost, each seat i chooses k in {0..cap_i} maximizing
    //      best_cost * sum_{j<k} S_{i,j} - best_reward * (per + k * eff_row).
    //    Also tests the single-wave-capped projection so wave cliffs never hide a strict within-wave optimum.
    const std::uint32_t wave_floor = turns(locked_rows, B) * B;
    const auto run_dinkelbach_step = [&](std::uint64_t eff_row) -> bool {
        const std::uint64_t lam_num = best_reward, lam_den = best_cost;
        std::uint32_t raw_rows = locked_rows;
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        {
            s.sched_admitted[i] = 0u;
            const std::uint32_t cap = s.sched_cap[i];
            if (!cap) continue;
            std::int64_t best_u = 0;
            std::uint32_t best_k = 0u;
            std::uint64_t acc_s = 0u;
            for (std::uint32_t k = 1u; k <= cap; ++k)
            {
                acc_s += s.sched_surv_q20[i * kMaxDrafts + (k - 1u)];
                const std::int64_t gain = static_cast<std::int64_t>(acc_s * lam_den);
                const std::int64_t charge = static_cast<std::int64_t>(lam_num * (per + eff_row * k));
                const std::int64_t u = gain - charge;
                if (u > best_u) { best_u = u; best_k = k; }
            }
            s.sched_admitted[i] = best_k;
            raw_rows += best_k;
        }
        bool improved = try_candidate();
        // If unconstrained Dinkelbach crossed a wave boundary, also test trimming lowest-survival hops to fit wave_floor.
        if (raw_rows > wave_floor)
        {
            std::uint32_t excess = raw_rows - wave_floor;
            while (excess)
            {
                std::uint32_t worst_seat = kMaxSeats, worst_s = kClosed;
                for (std::uint32_t i = 0u; i < s.seat_count; ++i)
                {
                    const std::uint32_t d = s.sched_admitted[i];
                    if (!d) continue;
                    const std::uint32_t tail_s = s.sched_surv_q20[i * kMaxDrafts + (d - 1u)];
                    if (tail_s < worst_s) { worst_s = tail_s; worst_seat = i; }
                }
                if (worst_seat == kMaxSeats) break;
                --s.sched_admitted[worst_seat];
                --excess;
            }
            improved = try_candidate() || improved;
        }
        return improved;
    };
    for (std::uint32_t iter = 0u; iter < 6u; ++iter)
    {
        const bool above_knee = ledger.target_knee_rows && (best_rows > ledger.target_knee_rows || locked_rows >= ledger.target_knee_rows);
        bool improved = run_dinkelbach_step(above_knee ? ledger.target_row_hi_us : ledger.target_row_us);
        // When locked_rows < K and all homogeneous depths lost to k=0, probe the cheaper post-knee slope so an
        // asymmetric high-confidence subset crossing K can still be discovered (try_candidate validates exact cost).
        if (!above_knee && ledger.target_knee_rows && !improved)
            improved = run_dinkelbach_step(ledger.target_row_hi_us);
        if (!improved) break;
    }

    // 3) Convert admitted seats to full feasible block cap (constant DSpark block cost), and apply
    //    Track 112 quadratic probe clock (4, 16, 36, ...) with dominated-probe elimination (p = 1 upper bound).
    const bool due = probeDue(max_clock + 1u);
    std::uint32_t any_draft = 0u;
    std::uint32_t probe_rows = locked_rows, probe_drafters = locked_draft_active;
    for (std::uint32_t i = 0u; i < s.seat_count; ++i)
    {
        if (s.sched_best[i])
        {
            probe_rows += s.sched_best[i];
            ++probe_drafters;
            if (s.sched_best[i] > any_draft) any_draft = s.sched_best[i];
            s.sched_best[i] = s.sched_cap[i];
        }
    }
    if (due)
    {
        std::uint64_t probe_reward = best_reward;
        std::uint64_t probe_cost = step_cost(probe_rows, probe_drafters);
        for (std::uint32_t i = 0u; i < s.seat_count; ++i)
        {
            if (!s.sched_cap[i] || s.sched_best[i]) continue;
            std::uint32_t best_k = 0u;
            std::uint64_t best_cand_r = probe_reward, best_cand_c = probe_cost;
            for (std::uint32_t k = 1u; k <= s.sched_cap[i]; ++k)
            {
                const std::uint64_t cand_r = probe_reward + std::uint64_t(k) * kUnit;
                const std::uint64_t cand_c = step_cost(probe_rows + k, probe_drafters + 1u);
                if (cand_r * best_cand_c > best_cand_r * cand_c)
                {
                    best_k = k;
                    best_cand_r = cand_r;
                    best_cand_c = cand_c;
                }
            }
            if (best_k)
            {
                s.sched_best[i] = s.sched_cap[i];
                probe_rows += best_k;
                ++probe_drafters;
                probe_reward = best_cand_r;
                probe_cost = best_cand_c;
                if (!any_draft) any_draft = 1u;
            }
        }
    }
    return any_draft;
}

/**
 * @return Tokens that a decoding request drafts in this step.
 *
 * Every row of the step can give an output, so all of them have to be allowed. Outputs of the host are not drawn. A
 * draft is never a reason to wait: a request that finds pages for one row only goes on without drafts.
 */
SERVING_PAGE_RULE std::uint32_t draftsOf(State &s, std::uint32_t seat, std::uint32_t live_decoders = 1u, std::uint32_t common = kClosed)
{
    const Seat &r = s.seats[seat];
    std::uint32_t drafts = r.drafts < s.most_drafts ? r.drafts : s.most_drafts;
    if (!drafts || r.tokens < r.forced_until) return 0u;
    if (s.block_drafts && (!s.pages.rows[seat] || s.context - s.pages.rows[seat] < s.block_drafts)) return 0u;
    if (s.depth_policies && moving(s, seat))
    {
        const auto chosen = common != kClosed ? common : commonDepth(s, live_decoders);
        if (chosen != kClosed) drafts = chosen;
    }
    const auto limit = [&](std::uint32_t outputs) { if (outputs <= drafts) drafts = outputs ? outputs - 1u : 0u; };
    limit(r.permitted - r.outputs());
    limit(r.max_output - r.outputs());
    limit(s.context - s.pages.rows[seat]);
    const std::uint32_t frames = serving_pages::appendNeed(s.pages, seat, drafts + 1u).frames;
    if (frames && (frames > s.pages.free_count + s.pages.idle || !(completes(s, seat, frames) || suspendable(s, seat, frames)))) return 0u;
    return drafts;
}
/** @brief Take the pages for @p rows more rows of a request, or count it as held. */
SERVING_PAGE_RULE bool takePages(State &s, Step &step, std::uint32_t seat, std::uint32_t rows)
{
    const auto need = serving_pages::appendNeed(s.pages, seat, rows);
    const std::uint32_t usable = s.pages.free_count + s.pages.idle;
    const bool safe = !need.frames || completes(s, seat, need.frames) || suspendable(s, seat, need.frames);
    if (need.frames > usable && suspendable(s, seat, need.frames) && (!s.needy || s.seats[seat].order < s.seats[s.needy - 1u].order))
    {
        s.needy = seat + 1u;
        s.needy_frames = need.frames;
    }
    if ((need.frames && (!safe || need.frames > usable || !serving_pages::reclaim(s.pages, s.prefixes, need.frames))) ||
        !serving_pages::grantAppend(s.pages, seat, rows))
    {
        ++step.held;
        return false;
    }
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
        return serving_pages::findPage(s.pages, s.prefixes, to.domain, entry, pageKeyOf(s, seat, page), promptKey(s, seat, page * s.pages.page_rows));
    };
    // First see how far the prefix is usable, then take it.
    std::uint32_t usable = 0u, checkpoint = 0u, entry = serving_pages::kNoEntry;
    for (std::uint32_t page = 0; (page + 1u) * s.pages.page_rows < to.prompt_tokens && (entry = pageAfter(entry, page)); ++page)
    {
        if ((s.prefixes.needs_checkpoint && !s.prefixes.page[entry - 1u].checkpoint) || !divides(s, seat, (page + 1u) * s.pages.page_rows)) continue;
        usable = page + 1u;
        checkpoint = s.prefixes.page[entry - 1u].checkpoint;
    }
    while (to.kept_pages < usable && (entry = pageAfter(to.kept_entry, to.kept_pages)) && serving_pages::attachPage(s.pages, s.prefixes, seat, entry))
    {
        to.kept_entry = entry;
        to.cached_tokens = ++to.kept_pages * s.pages.page_rows;
    }
    if (checkpoint) serving_pages::noteCheckpointReuse(s.prefixes, to.kept_entry);
    return checkpoint;
}
/** First boundary inside a long prompt at which recurrent state is saved; the others follow at doubling distance. */
inline constexpr std::uint32_t kFirstFrontier = 512;
/**
 * @return The first place after @p done rows at which the state of a prompt is saved, or zero.
 *
 * The last full page is where the next turn of a conversation starts. The frontiers serve prompts that share a long
 * beginning and then differ. They are the boundaries of the CPU pool (PooledCheckpointPolicy).
 */
SERVING_PAGE_RULE std::uint32_t nextCheckpoint(const State &s, std::uint32_t seat, std::uint32_t done)
{
    if (!s.prefixes.buckets || !s.prefixes.needs_checkpoint) return 0u;
    const std::uint32_t page = s.pages.page_rows;
    std::uint32_t tail = (s.seats[seat].prompt_tokens - 1u) / page * page;
    while (tail && !divides(s, seat, tail)) tail -= page;
    for (std::uint32_t frontier = (kFirstFrontier + page - 1u) / page * page; frontier < tail; frontier *= 2u)
        if (frontier > done && divides(s, seat, frontier)) return frontier;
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
        const std::uint32_t entry = serving_pages::keepPage(s.pages, s.prefixes, to.domain, to.kept_entry, pageKeyOf(s, seat, page), promptKey(s, seat, page * s.pages.page_rows), own);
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

/**
 * @brief Bring back a suspended request when its rows and one more page for each running request fit, or when it is the oldest.
 * @return Whether the step copies its rows.
 */
SERVING_PAGE_RULE bool planReturn(State &s, Step &step, std::uint32_t seat)
{
    Seat &to = s.seats[seat];
    if (to.staged_rows)
    {
        if (!takePages(s, step, seat, to.staged_rows)) return false;
        step.prompt = {seat, s.pages.rows[seat], to.staged_rows};
        step.loads = 1u;
        return true;
    }
    std::uint32_t running = 0u;
    for (std::uint32_t i = 0; i < s.seat_count; ++i) running += s.seats[i].runs() && s.pages.rows[i];
    const std::uint32_t missing = serving_pages::pagesFor(s.pages, to.away_rows) - serving_pages::pagesFor(s.pages, s.pages.rows[seat]);
    if (missing + running > s.pages.free_count + s.pages.idle && !isOldest(s, seat)) return false;
    // Pages of its prompt may still be in the index, or be there again. Not earlier: a request that cannot return yet must not take any.
    for (std::uint32_t entry; s.prefixes.buckets && to.kept_pages * s.pages.page_rows == s.pages.rows[seat] && (to.kept_pages + 1u) * s.pages.page_rows <= to.prompt_tokens &&
             (to.kept_pages + 1u) * s.pages.page_rows < to.away_rows && // Its state comes with a row at least.
             (entry = serving_pages::findPage(s.pages, s.prefixes, to.domain, to.kept_entry, pageKeyOf(s, seat, to.kept_pages), promptKey(s, seat, to.kept_pages * s.pages.page_rows))) &&
             serving_pages::attachPage(s.pages, s.prefixes, seat, entry);)
    {
        to.kept_entry = entry;
        ++to.kept_pages;
    }
    to.asks = s.pages.rows[seat] + 1u;
    return false;
}

/** @brief Choose the work of a step and take its pages. */
SERVING_PAGE_RULE void plan(State &s, Step &step)
{
    step.decode_rows = step.held = step.prompt_ends = step.loads = step.restore = step.save = 0u;
    step.prompt = {0u, 0u, 0u};
    // Now, because a request that is part of a step cannot leave in it.
    if (s.needy)
    {
        const std::uint32_t usable = s.pages.free_count + s.pages.idle, seat = s.needy - 1u;
        if (s.seats[seat].lives() && s.needy_frames > usable) suspendForOlder(s, seat, s.needy_frames - usable);
        s.needy = 0u;
    }
    std::uint32_t live_decoders = 0u;
    if (s.most_drafts && s.depth_policies)
    {
        for (std::uint32_t i = 0; i < s.seat_count; ++i)
            if (s.seats[i].phase == Phase::Decode && s.seats[i].mayProduce()) ++live_decoders;
    }
    std::uint32_t equilibrium = kClosed;
    const bool use_conf_gate = s.confidence_scheduled && s.block_drafts && s.depth_policies && live_decoders;
    const auto common = use_conf_gate ? planConfidenceDraftGate(s, live_decoders)
                                      : commonDepth(s, live_decoders, &equilibrium);
    InOrder running;
    for (std::uint32_t seat; (seat = running.next(s, Phase::Decode)) != s.seat_count;)
    {
        if (!s.seats[seat].mayProduce()) continue;
        const std::uint32_t seat_common = (use_conf_gate && moving(s, seat)) ? s.sched_best[seat] : common;
        const std::uint32_t drafts = draftsOf(s, seat, live_decoders ? live_decoders : 1u, seat_common);
        if (!takePages(s, step, seat, drafts + 1u)) continue;
        if (!use_conf_gate && equilibrium != kClosed && s.depth_policies && moving(s, seat))
        {
            const auto *p = policyOf(s, seat);
            const std::uint32_t min_d = p[sampling_math::kDeviceGenerationControlMinimumDraftDepth] > 0
                ? static_cast<std::uint32_t>(p[sampling_math::kDeviceGenerationControlMinimumDraftDepth]) : 1u;
            const std::uint32_t reported = equilibrium > min_d ? equilibrium : min_d;
            Seat &to = s.seats[seat];
            if (to.rounds && reported != to.drafts) { to.drafts = reported; ++to.depth_changes; }
        }
        step.decode_seat[step.decode_rows] = seat;
        step.drafts[step.decode_rows] = drafts;
        step.reserved_drafts[step.decode_rows] = drafts;
        step.decode_position[step.decode_rows++] = s.pages.rows[seat];
    }
    // The oldest suspended request returns before a newer one starts.
    const std::uint32_t away = seatByAge(s, true, [&](std::uint32_t i) { return s.seats[i].phase == Phase::Away; });
    if (away != s.seat_count && planReturn(s, step, away)) return;
    InOrder prompts;
    for (std::uint32_t seat; (seat = prompts.next(s, Phase::Prompt)) != s.seat_count;)
    {
        const bool starts = !s.pages.rows[seat];
        if (starts && away != s.seat_count && s.seats[away].order < s.seats[seat].order) return;
        const std::uint32_t restore = starts ? attachPrefix(s, seat) : 0u;
        Seat &to = s.seats[seat];
        const std::uint32_t done = s.pages.rows[seat], left = to.prompt_tokens - done;
        if (done < to.loadable)
        {
            // The pages that it has attached stay with it while it waits.
            if (!to.staged_rows) { to.asks = done + 1u; return; }
            if (!takePages(s, step, seat, to.staged_rows)) return;
            step.prompt = {seat, done, to.staged_rows};
            step.loads = 1u;
            step.prompt_ends = to.staged_rows == left;
            return;
        }
        // A chunk ends where the state is saved.
        const std::uint32_t save = nextCheckpoint(s, seat, done), room = save ? save - done : left;
        std::uint32_t rows = room < s.most_chunk_rows ? room : s.most_chunk_rows;
        // The session refuses an image that is larger than a chunk, so there is always a place to end.
        while (rows > 1u && !divides(s, seat, done + rows)) --rows;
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
    if (to.id != id || !to.lives()) return false;
    to.permitted = to.permitted + outputs < to.permitted ? ~0u : to.permitted + outputs;
    produceDrawn(s, seat);
    return true;
}
/** @brief Take the outputs that the host has written behind the known tokens, up to @p until. */
SERVING_PAGE_RULE bool force(State &s, std::uint32_t seat, std::uint64_t id, std::uint32_t until)
{
    Seat &to = s.seats[seat];
    if (to.id != id || !to.lives() || until <= to.tokens || until > tokenStride(s.context)) return false;
    to.forced_until = until;
    produceDrawn(s, seat);
    return true;
}

/**
 * @brief Take note of rows that the host has put into the staging memory because the seat asked for them.
 *
 * That memory exists once. Rows of another request that were in it are lost, and that request asks again. The host only
 * does this for an older request, so the oldest one always gets its rows.
 * @param rows Zero if the host has lost them. Then the request starts again and computes its prompt.
 */
SERVING_PAGE_RULE bool stage(State &s, std::uint32_t seat, std::uint64_t id, std::uint32_t from, std::uint32_t rows)
{
    Seat &to = s.seats[seat];
    for (std::uint32_t i = 0; i < s.seat_count; ++i) s.seats[i].staged_rows = 0u; // Overwritten, whatever becomes of this command.
    if (to.id != id || !to.asks || to.asks != from + 1u || rows > s.staging_rows) return false;
    if (to.phase == Phase::Away)
    {
        // The only copy of its pages is with the host. If that one is lost, so is the request.
        if (!rows || rows > to.away_rows - from) return false;
        to.asks = 0u;
        to.staged_rows = rows;
        return true;
    }
    if (to.phase != Phase::Prompt || rows > to.loadable - from) return false;
    to.asks = 0u;
    to.staged_rows = rows;
    if (rows) return true;
    to.loadable = 0u;
    detachPrefix(s, seat);
    return true;
}

/** @brief Tokens that the requests of a step have drawn: some drafts that count, and one more. */
struct Decoded
{
    std::uint32_t accepted[kMaxSeats];      ///< Drafts that count. They stand behind the known tokens of the request.
    std::int32_t token[kMaxSeats];          ///< The token after them.
};
SERVING_PAGE_RULE void finishDecodes(State &s, const Step &step, const Decoded &decoded)
{
    for (std::uint32_t i = 0; i < step.decode_rows; ++i)
    {
        const std::uint32_t seat = step.decode_seat[i];
        for (std::uint32_t draft = 0; draft < decoded.accepted[i] && s.seats[seat].phase == Phase::Decode; ++draft)
            addOutput(s, seat, tokenAt(s, seat, s.seats[seat].tokens));
        if (s.seats[seat].phase == Phase::Decode) addOutput(s, seat, decoded.token[i]);
    }
}
/**
 * @brief Let the depth policy of a request see a round.
 *
 * It is the rule of the generation controller for one request. The drafts of a step are planned together, so a policy never
 * stops inside a round. How many drafts a request has does not change its tokens.
 * @param drafts Drafts of the round; fewer than the depth when pages, permissions or the length limited them.
 */
SERVING_PAGE_RULE void learnDepth(State &s, std::uint32_t seat, std::uint32_t drafts, std::uint32_t accepted, std::uint32_t published)
{
    if (!s.depth_policies) return;
    std::int32_t *policy = s.depth_policies + static_cast<std::uint64_t>(seat) * sampling_math::kDeviceGenerationControlCount;
    const auto c = static_cast<std::uint32_t>(policy[sampling_math::kDeviceGenerationControlCurrentDraftDepth]);
    const auto v = accepted < c ? accepted : c;
    const int outputs = static_cast<int>(published);
    MTPPublicationWitness round;
    policy[sampling_math::kDeviceGenerationControlLastTransactionEmittedTokenCount] = outputs;
    if (!MTPPublicationWitness::fromCounts(outputs, 0, outputs, false, &round) ||
        !sampling_math::record_device_generation_depth_observation(static_cast<int>(v), v < c && accepted < drafts,
            drafts < c && accepted == drafts, policy, round))
    {
        ++s.lost_policies;
        return;
    }
    policy[sampling_math::kDeviceGenerationControlLastTransactionEmittedTokenCount] = static_cast<int>(accepted + 1u);
    if (policy[sampling_math::kDeviceGenerationControlDepthPolicyMode] != static_cast<int>(sampling_math::DeviceGenerationPolicyMode::Dynamic))
    {
        Seat &to = s.seats[seat];
        to.drafts = static_cast<std::uint32_t>(policy[sampling_math::kDeviceGenerationControlCurrentDraftDepth]);
        to.depth_changes = static_cast<std::uint32_t>(policy[sampling_math::kDeviceGenerationControlDepthUpdates]);
    }
}
/**
 * @brief Make the rows of a step visible and add its outputs.
 * @param decoded The tokens of the requests that decode.
 * @param first_output The token after the prompt, if prompt_ends.
 */
SERVING_PAGE_RULE void commit(State &s, Step &step, const Decoded &decoded, std::int32_t first_output)
{
    for (std::uint32_t i = 0; i < step.decode_rows; ++i)
    {
        const std::uint32_t seat = step.decode_seat[i], rows = s.pages.rows[seat];
        const auto d = step.drafts[i], a = decoded.accepted[i];
        const auto granted = step.reserved_drafts[i] > d ? step.reserved_drafts[i] : d;
        Seat &to = s.seats[seat];
        std::uint32_t first = a + 1u;
        if (s.depth_policies)
        {
            auto *p = policyOf(s, seat);
            if (moving(s, seat)) ++p[sampling_math::kDeviceGenerationControlTransactionCount];
            if (d)
            {
                observeHops(s, seat, d, a);
                const auto c = static_cast<std::uint32_t>(p[sampling_math::kDeviceGenerationControlCurrentDraftDepth]);
                if (a > c) first = c + 1u;
            }
            else if (s.confidence_scheduled && granted > 0u)
            {
                ++s.trimmed_draft_rounds[seat];
            }
        }
        // Publish the prefix of the verified rows matching the individual controller's
        // current depth before recording its counterfactual observation, then finish
        // appending the full granted count and release unused draft pages once.
        serving_pages::commitAppend(s.pages, seat, first);
        if (d) learnDepth(s, seat, d, a, s.pages.rows[seat] - rows);
        serving_pages::commitAppend(s.pages, seat, granted + 1u - first);
        serving_pages::truncate(s.pages, seat, rows + a + 1u); // Rows of drafts that do not count.
        to.rounds += d != 0u;
        to.drafted += d;
        to.accepted += a;
    }
    if (step.prompt.rows)
    {
        serving_pages::commitAppend(s.pages, step.prompt.seat, step.prompt.rows);
        const std::uint32_t seat = step.prompt.seat;
        keepPrefix(s, seat);
        Seat &to = s.seats[seat];
        const std::uint32_t rows = s.pages.rows[seat];
        if (step.loads)
        {
            to.staged_rows = 0u;
            if (to.phase == Phase::Prompt) to.cached_tokens = rows;
        }
        if (to.phase == Phase::Away)
        {
            if (rows < to.away_rows) return finishDecodes(s, step, decoded);
            to.phase = to.resumes;
            produceDrawn(s, seat);
            return finishDecodes(s, step, decoded);
        }
        // The seat has the state behind copied rows only after the last of them.
        if ((!step.loads || rows == to.loadable) && nextCheckpoint(s, seat, rows - 1u) == rows && to.kept_pages * s.pages.page_rows == rows)
            step.save = serving_pages::takeCheckpoint(s.pages, s.prefixes, to.kept_entry, nextCheckpoint(s, seat, rows) != 0u);
    }
    finishDecodes(s, step, decoded);
    if (step.prompt_ends) addOutput(s, step.prompt.seat, first_output);
}

/** @brief What the host asks for between two windows. The tokens of an admitted prompt are in the token list already. */
struct Command
{
    enum class Kind : std::uint32_t { Admit = 0, Permit, Force, Cancel, Release, Stage, Leave };
    Kind kind;
    std::uint32_t seat;
    std::uint64_t id;
    std::uint32_t outputs;  ///< Permit: that many more. Force: end of the outputs that the host has put into the token list. Stage: rows, or none any more.
    std::uint32_t from;     ///< Stage: the first row. Leave: the first row that the host has.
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
    case Command::Kind::Leave: return leave(s, c.seat, c.id, c.from);
    case Command::Kind::Stage: return stage(s, c.seat, c.id, c.from, c.outputs);
    }
    return false;
}

/**
 * @brief A window of steps as one captured loop runs it.
 *
 * Every turn of the loop runs one captured body: next() names it, and after() takes its tokens. A step has a turn of the
 * predictor for each draft, one turn of the model for all requests with the same number of drafts (more if they are too many), and one for
 * each piece of a prompt chunk. With a predictor, each turn of the model is followed by one that writes the KV of
 * the predictor for the same rows: it needs only their tokens and the hidden row before each of them. The pages of a
 * step are taken before its first body and its results become visible after its last one.
 */
struct Window
{
    std::int32_t healthy, complete;   ///< The loop ends when a word says so; the graph reads both.
    std::uint32_t body;               ///< Case of the captured body; caseCount() for none.
    std::uint32_t steps_left;
    std::uint32_t in_step, decoding;  ///< Whether a step is open, and whether this turn decodes.
    /** First the turns that draft, by the drafts before them, then those that decode, by the number of drafts. */
    std::uint32_t turn, passed;       ///< And the requests of this turn that earlier bodies have had.
    std::uint32_t drafting;           ///< Whether the predictor drafts in this turn.
    std::uint32_t following;          ///< Whether the predictor takes over the rows of the last turn.
    std::uint32_t requests, width;    ///< The body has width rows for each of them. A piece of a prompt is one request.
    std::uint32_t member[kMaxSeats];  ///< Request i of the body is this one of the step.
    std::uint32_t owner[kMaxSeats];   ///< And this is its seat.
    std::uint32_t piece_done;         ///< Rows of the prompt chunk that are computed.
    // What the body reads. Row i belongs to seat[i]; a piece has consecutive positions of one seat.
    std::uint32_t rows;
    std::uint32_t seat[kMaxBodyRows], position[kMaxBodyRows];
    std::uint8_t row_req_first[kMaxBodyRows]; ///< First row of this row's request within a mixed-width body (64 B, 4 B aligned).
    std::uint8_t row_req_width[kMaxBodyRows]; ///< Width (1 + drafts) of this row's request within a mixed-width body (64 B, 4 B aligned).
    Step step;
    const float *logits;              ///< Of the last body, by row. Only passed on.
    Decoded decoded;                  ///< Until the step ends.
    std::int32_t first_output;        ///< The same, for a prompt that is complete.
    // What a request keeps of the body that has just run: its hidden row, and of a body with drafts its recurrent state, are those behind settle_row.
    std::uint32_t settled, settle_width, settle_seat[kMaxSeats], settle_row[kMaxSeats];
    std::uint32_t settle_max_width;           ///< Largest width among settled requests in this body (<= 1 means zero rejected slots).
    std::uint32_t settle_first[kMaxSeats];    ///< First row of settled request i in this body.
    std::uint32_t settle_end[kMaxSeats];      ///< Exclusive end row (first + width) of settled request i in this body.
    std::uint32_t settles_drafts;     ///< The rows are those of the predictor; they only serve the next draft.
    std::uint32_t settles_states;     ///< The body had drafts, so the recurrent state waits.
    std::uint32_t repeats, repeat_seat[kMaxSeats]; ///< Requests that got an output in this turn and look for repetitions.
    float draft_confidence[kMaxSeats * kMaxDrafts]; ///< Raw DSpark confidence logits copied from drafter before cross-request scheduling.
};
/** @return Bodies of a session without a predictor: plain decode bodies, then pieces of leastPiece() rows, twice as many and so on. */
SERVING_PAGE_RULE std::uint32_t plainBodyCount(const BodyLimits &l)
{
    std::uint32_t count = plainDecodeBodyCount(l);
    for (std::uint32_t rows = l.leastPiece(); rows <= l.most_chunk_rows; rows *= 2) ++count;
    return count;
}
/** @return Bodies of the model: the plain ones, and either mixed total-row bodies or uniform width-cloned bodies. */
SERVING_PAGE_RULE std::uint32_t modelBodyCount(const BodyLimits &l, std::uint32_t drafts)
{
    std::uint32_t count = plainBodyCount(l);
    if (l.mixed_block_verify)
    {
        const std::uint32_t plain_decode = plainDecodeBodyCount(l), max_mixed = mostMixedRows(l, drafts);
        if (!l.counted_decode_min)
            return count + (max_mixed > plain_decode ? max_mixed - plain_decode : 0u);
        const std::uint32_t exact_max = max_mixed < l.counted_decode_min - 1u ? max_mixed : l.counted_decode_min - 1u;
        const std::uint32_t extra_exact = exact_max > plain_decode ? exact_max - plain_decode : 0u;
        const std::uint32_t counted = max_mixed >= l.counted_decode_min ? 1u : 0u;
        return count + extra_exact + counted;
    }
    for (std::uint32_t width = 2u; width <= drafts + 1u; ++width)
        count += exactDecodeRequests(l, width) + (hasCountedDecodeBody(l, width) ? 1u : 0u);
    return count;
}
/** @return Bodies of a session: those of the model, then the predictor for 1 to mostDrafting() requests, and its KV for the rows of each body of the model. */
SERVING_PAGE_RULE std::uint32_t bodyCount(const BodyLimits &l, std::uint32_t drafts)
{
    const std::uint32_t model = modelBodyCount(l, drafts);
    return drafts ? 2u * model + mostDrafting(l) : model;
}
/** @return Cases of the captured loop: the bodies, and behind them the copy of staged rows if there is a lower tier. */
SERVING_PAGE_RULE std::uint32_t caseCount(const State &s) { return bodyCount(bodyLimits(s), s.most_drafts) + (s.staging_rows ? 1u : 0u); }
/** @return The body for one token of @p requests requests and @p drafts drafts of each (uniform-width mode). */
SERVING_PAGE_RULE std::uint32_t decodeBody(const State &s, std::uint32_t requests, std::uint32_t drafts)
{
    const auto l = bodyLimits(s);
    const std::uint32_t width = drafts + 1u;
    const std::uint32_t exact = exactDecodeRequests(l, width);
    const std::uint32_t slot = requests <= exact ? (requests - 1u) : exact;
    return slot + (drafts ? modelBodyCount(l, drafts - 1u) : 0u);
}
/** @return The model body for @p total_rows live rows packed across heterogeneous requests (mixed_block_verify mode). */
SERVING_PAGE_RULE std::uint32_t mixedDecodeBody(const State &s, std::uint32_t total_rows)
{
    const auto l = bodyLimits(s);
    const std::uint32_t plain_decode = plainDecodeBodyCount(l);
    if (total_rows <= plain_decode) return total_rows - 1u;
    if (l.counted_decode_min && total_rows >= l.counted_decode_min)
        return plainBodyCount(l) + (l.counted_decode_min - 1u - plain_decode);
    return plainBodyCount(l) + (total_rows - plain_decode - 1u);
}
/** @return The predictor for one draft of @p requests requests, or for all drafts of one. */
SERVING_PAGE_RULE std::uint32_t draftBody(const State &s, std::uint32_t requests)
{
    return requests - 1u + modelBodyCount(bodyLimits(s), s.most_drafts);
}
/** @return The KV of the predictor for the rows of @p body. */
SERVING_PAGE_RULE std::uint32_t followingBody(const State &s, std::uint32_t body)
{
    return body + mostDrafting(bodyLimits(s)) + modelBodyCount(bodyLimits(s), s.most_drafts);
}
/** @return The smallest body for a piece of @p rows rows. Without counted pieces, one row is the same work as decoding one request. */
SERVING_PAGE_RULE std::uint32_t pieceBody(const BodyLimits &l, std::uint32_t rows)
{
    if (rows <= 1u && !l.counted_pieces) return 0u;
    std::uint32_t body = plainDecodeBodyCount(l);
    for (std::uint32_t size = l.leastPiece(); size < rows; size *= 2u) ++body;
    return body;
}

/** @return Whether the body of this turn computes the last token of a prompt. */
SERVING_PAGE_RULE bool endsPrompt(const Window &w) { return w.in_step && !w.drafting && !w.decoding && !w.following && w.step.prompt_ends && w.piece_done + w.rows == w.step.prompt.rows; }
SERVING_PAGE_RULE void openWindow(Window &w, std::uint32_t steps)
{
    w.healthy = 1;
    w.complete = steps == 0u;
    w.steps_left = steps;
    w.in_step = w.following = 0u;
}
/** @return Whether any drafting turn remains behind @c w.passed in this step. */
SERVING_PAGE_RULE bool hasMoreDrafting(const State &s, const Window &w)
{
    if (!w.drafting) return false;
    for (std::uint32_t t = w.turn; t < s.most_drafts; ++t)
    {
        if (s.block_drafts && t) continue;
        const std::uint32_t skip = t == w.turn ? w.passed : 0u;
        std::uint32_t seen = 0u;
        for (std::uint32_t i = 0u; i < w.step.decode_rows; ++i)
            if (w.step.drafts[i] > t && seen++ >= skip) return true;
    }
    return false;
}
/** @brief Go on to the next body for several requests, beginning with those of the present turn that had none yet. @return False when none is left. */
SERVING_PAGE_RULE bool findTurn(const State &s, Window &w)
{
    if (s.mixed_block_verify)
    {
        for (; w.turn <= s.most_drafts; ++w.turn, w.passed = 0u)
        {
            w.drafting = w.turn < s.most_drafts;
            w.requests = 0u;
            if (w.drafting)
            {
                if (s.block_drafts && w.turn) continue;
                const std::uint32_t most = mostDrafting(bodyLimits(s));
                for (std::uint32_t i = 0u, seen = 0u; i < w.step.decode_rows && w.requests < most; ++i)
                    if (w.step.drafts[i] > w.turn && seen++ >= w.passed) w.member[w.requests++] = i;
                if (w.requests) return true;
                continue;
            }
            std::uint32_t total_rows = 0u;
            for (std::uint32_t i = w.passed; i < w.step.decode_rows; ++i)
            {
                const std::uint32_t rw = 1u + w.step.drafts[i];
                if (rw > s.most_body_rows) break;
                if (w.requests && total_rows + rw > s.most_body_rows) break;
                w.member[w.requests++] = i;
                total_rows += rw;
            }
            if (w.requests) return true;
        }
        w.drafting = 0u;
        return false;
    }
    for (; w.turn <= 2u * s.most_drafts; ++w.turn, w.passed = 0u)
    {
        w.drafting = w.turn < s.most_drafts;
        w.requests = 0u;
        if (w.drafting && s.block_drafts && w.turn) continue; // The first turn has given all of them.
        const std::uint32_t most = w.drafting ? mostDrafting(bodyLimits(s)) : mostRequests(bodyLimits(s), w.turn - s.most_drafts + 1u);
        for (std::uint32_t i = 0, seen = 0; i < w.step.decode_rows && w.requests < most; ++i)
            if ((w.drafting ? w.step.drafts[i] > w.turn : w.step.drafts[i] == w.turn - s.most_drafts) && seen++ >= w.passed) w.member[w.requests++] = i;
        if (w.requests) return true;
    }
    w.drafting = 0u;
    return false;
}
/** @brief Name the body of this turn; plan a step first if none is open. Without work the window ends. */
SERVING_PAGE_RULE void next(State &s, Window &w)
{
    if (w.following) { w.body = followingBody(s, w.body); return; } // The same rows.
    w.rows = 0u;
    w.body = caseCount(s);
    if (!w.in_step)
    {
        plan(s, w.step);
        if (s.pages.refused || s.lost_policies) { w.healthy = 0; return; } // The bookkeeping is wrong. Nothing may be written with it.
        if (!w.step.works()) { w.complete = 1; return; }
        w.in_step = 1u;
        w.piece_done = 0u;
        w.turn = w.passed = 0u;
        w.decoding = findTurn(s, w) && !w.drafting;
    }
    if (w.decoding && s.mixed_block_verify)
    {
        std::uint32_t cursor = 0u, max_w = 1u;
        for (std::uint32_t request = 0u; request < w.requests; ++request)
        {
            const std::uint32_t i = w.member[request];
            const std::uint32_t rw = 1u + w.step.drafts[i];
            const std::uint32_t seat = w.step.decode_seat[i];
            const std::uint32_t pos0 = w.step.decode_position[i];
            w.owner[request] = seat;
            if (rw > max_w) max_w = rw;
            for (std::uint32_t off = 0u; off < rw; ++off)
            {
                const std::uint32_t row = cursor + off;
                w.seat[row] = seat;
                w.position[row] = pos0 + off;
                w.row_req_first[row] = static_cast<std::uint8_t>(cursor);
                w.row_req_width[row] = static_cast<std::uint8_t>(rw);
            }
            cursor += rw;
        }
        w.width = max_w;
        w.rows = cursor;
        w.body = mixedDecodeBody(s, cursor);
        return;
    }
    if (w.drafting || w.decoding)
    {
        const std::uint32_t drafts = w.drafting ? 0u : w.turn - s.most_drafts, ahead = w.drafting ? w.turn : 0u;
        w.width = drafts + 1u;
        w.rows = w.requests * w.width;
        w.body = w.drafting ? draftBody(s, w.requests) : decodeBody(s, w.requests, drafts);
        for (std::uint32_t row = 0; row < w.rows; ++row)
        {
            const std::uint32_t i = w.member[row / w.width];
            w.seat[row] = w.step.decode_seat[i];
            w.position[row] = w.step.decode_position[i] + ahead + row % w.width;
            w.row_req_first[row] = static_cast<std::uint8_t>((row / w.width) * w.width);
            w.row_req_width[row] = static_cast<std::uint8_t>(w.width);
        }
        for (std::uint32_t request = 0; request < w.requests; ++request) w.owner[request] = w.seat[request * w.width];
        return;
    }
    w.requests = 1u;
    w.rows = w.step.loads ? w.step.prompt.rows : pieceRows(w.step.prompt.rows - w.piece_done, s.counted_pieces);
    w.body = w.step.loads ? caseCount(s) - 1u : pieceBody(bodyLimits(s), w.rows);
    w.seat[0] = w.owner[0] = w.step.prompt.seat;
    w.position[0] = w.step.prompt.position + w.piece_done;
    w.width = w.rows;
}
/** @brief Keep what the body of this turn has given, until the step ends. */
SERVING_PAGE_RULE void takeResults(State &s, Window &w, const std::int32_t *sampled)
{
    w.settle_width = w.width;
    w.settle_max_width = w.decoding ? w.width : 1u;
    w.settles_drafts = w.drafting;
    w.settles_states = w.decoding && w.width > 1u;
    const auto settle = [&](std::uint32_t seat, std::uint32_t first_row, std::uint32_t end_row, std::uint32_t row) {
        w.settle_seat[w.settled] = seat;
        w.settle_first[w.settled] = first_row;
        w.settle_end[w.settled] = end_row;
        w.settle_row[w.settled++] = row;
    };
    if (w.decoding && s.mixed_block_verify)
    {
        std::uint32_t cursor = 0u, max_w = 1u;
        for (std::uint32_t request = 0u; request < w.requests; ++request)
        {
            const std::uint32_t i = w.member[request];
            const std::uint32_t rw = 1u + w.step.drafts[i];
            const std::uint32_t first = cursor, end = cursor + rw, seat = w.seat[first];
            if (rw > max_w) max_w = rw;
            std::uint32_t accepted = 0u;
            while (accepted + 1u < rw && sampled[first + accepted] == tokenAt(s, seat, w.position[first] + accepted + 1u)) ++accepted;
            w.decoded.accepted[i] = accepted;
            w.decoded.token[i] = sampled[first + accepted];
            settle(seat, first, end, first + accepted);
            cursor = end;
        }
        w.settle_max_width = max_w;
        w.settles_states = max_w > 1u;
        return;
    }
    if (w.drafting || w.decoding)
    {
        for (std::uint32_t request = 0; request < w.requests; ++request)
        {
            const std::uint32_t i = w.member[request], first = request * w.width, seat = w.seat[first];
            if (w.drafting)
            {
                // Behind the known tokens, where the model reads them.
                if (s.block_drafts)
                {
                    for (std::uint32_t draft = 0; draft < w.step.drafts[i]; ++draft) tokenAt(s, seat, w.position[first] + 1u + draft) = sampled[request * s.most_drafts + draft];
                    continue; // No draft follows, so there is no hidden row to keep.
                }
                tokenAt(s, seat, w.position[first] + 1u) = sampled[first];
                settle(seat, first, first + 1u, first);
                continue;
            }
            std::uint32_t accepted = 0u;
            while (accepted + 1u < w.width && sampled[first + accepted] == tokenAt(s, seat, w.position[first] + accepted + 1u)) ++accepted;
            w.decoded.accepted[i] = accepted;
            w.decoded.token[i] = sampled[first + accepted];
            settle(seat, first, first + w.width, first + accepted);
        }
        return;
    }
    w.piece_done += w.rows;
    w.first_output = sampled[0];
    if (!w.step.loads) settle(w.seat[0], 0u, w.rows, w.rows - 1u);
}
/**
 * @brief Advance the step after a body finishes, optionally invoking @p on_drafts_ready once all drafting waves complete.
 * @param sampled The token after each row of the body; after a piece of a prompt only the one after its last row. A following turn draws none.
 */
template <class OnDraftsReady>
SERVING_PAGE_RULE void after(State &s, Window &w, const std::int32_t *sampled, OnDraftsReady &&on_drafts_ready)
{
    w.repeats = w.settled = 0u;
    if (!w.in_step) return;
    if (w.following) w.following = 0u;
    else
    {
        takeResults(s, w, sampled);
        w.following = s.most_drafts && w.settled && !w.settles_drafts; // Drafts and copied rows leave nothing to take over.
        if (w.following) return;
    }
    if (w.drafting || w.decoding)
    {
        const bool was_drafting = w.drafting != 0u;
        w.passed += w.requests;
        if (was_drafting && !hasMoreDrafting(s, w)) on_drafts_ready(s, w);
        w.decoding = findTurn(s, w) && !w.drafting;
        if (w.drafting || w.decoding) return;
    }
    if (w.piece_done < w.step.prompt.rows) return;
    commit(s, w.step, w.decoded, w.first_output);
    const auto look = [&](std::uint32_t seat) {
        if (s.seats[seat].finds_repeats && s.seats[seat].phase == Phase::Decode) w.repeat_seat[w.repeats++] = seat;
    };
    for (std::uint32_t i = 0; i < w.step.decode_rows; ++i) look(w.step.decode_seat[i]);
    if (w.step.prompt_ends) look(w.step.prompt.seat);
    w.in_step = 0u;
    // A complete prompt ends the window: its client waits for the first output, and what is behind the prompt can be stored.
    w.complete = --w.steps_left == 0u || w.step.prompt_ends;
}
/** @param sampled The token after each row of the body; after a piece of a prompt only the one after its last row. A following turn draws none. */
SERVING_PAGE_RULE void after(State &s, Window &w, const std::int32_t *sampled)
{
    after(s, w, sampled, [](State &, Window &) {});
}
} // namespace llaminar2::serving_step
