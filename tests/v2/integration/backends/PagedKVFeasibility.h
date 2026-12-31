/**
 * @file PagedKVFeasibility.h
 * @brief A small page pool whose rules run unchanged on the host and on a GPU.
 *
 * A native proof has to show, before the GPU page layout is final, that a
 * captured step can grant frames and choose its live work itself. These are the
 * rules of that step: commands enter between steps, the step plans, its kernels
 * append and attend over frames in any order, and it commits. The device runs
 * them inside its graph; the test runs them on a copy and compares every byte.
 */
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define PAGED_KV_RULE __host__ __device__ inline
#else
#define PAGED_KV_RULE inline
#endif

namespace llaminar2::test::paged_kv
{
inline constexpr int kRecords = 6, kFrames = 26, kPageRows = 4, kPages = 12, kWidth = 32;
inline constexpr int kContext = kPages * kPageRows, kMaxAppend = 7, kCommands = 24;
inline constexpr int kAppendTasks = kRecords * (kMaxAppend / kPageRows + 2), kRowTasks = kRecords * kMaxAppend;
inline constexpr int kFrameFloats = 2 * kPageRows * kWidth; ///< Keys, then values.

enum class Kind : std::int32_t { Admit, Append, Finish, ReaderBegin, ReaderEnd, AwaitStorage, StorageDone };

/** @brief One host input between steps. It names records and serials, never free frames or positions. */
struct Command
{
    Kind kind;
    std::int32_t record;
    std::int32_t value;       ///< Rows, page or frame.
    std::uint32_t generation; ///< Incarnation of the frame, or serial of the storage operation.
};
struct Ingress
{
    std::int32_t count;
    Command commands[kCommands];
};

struct Record
{
    std::uint32_t request;       ///< Zero while the record is idle; never reused.
    std::uint32_t awaits;        ///< Storage operation it depends on, or zero.
    std::int32_t rows, append;   ///< Committed rows, and rows that wait to be appended.
    std::int32_t pages[kPages];
};
struct AppendTask { std::int32_t record, page, first, rows; };
struct RowTask { std::int32_t record, row, output; };

struct State
{
    std::uint32_t next_request;
    Record records[kRecords];
    std::int32_t free_count, free_frames[kFrames];
    std::int32_t readers[kFrames], retiring[kFrames];
    std::uint32_t generation[kFrames];
    std::int32_t held;                      ///< Records this step had no room for.
    std::int32_t append_count, row_count;   ///< Live work of this step.
    AppendTask append_tasks[kAppendTasks];
    RowTask row_tasks[kRowTasks];
    std::uint32_t refused;                  ///< Stale or malformed commands.
    std::uint32_t submitted_appends, submitted_rows; ///< Blocks that were really launched, over all steps.
    std::uint32_t launch_error;
};

/** @return A value in [-1, 1) that only the request, the logical row and the coordinate decide. */
PAGED_KV_RULE float element(std::uint32_t request, int row, int coordinate)
{
    std::uint32_t x = request * 2654435761u ^ static_cast<std::uint32_t>(row) * 40503u ^ static_cast<std::uint32_t>(coordinate) * 2246822519u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return static_cast<float>(x >> 9) / 4194304.0f - 1.0f;
}

/** @brief Give a frame back, or let its last reader do it. */
PAGED_KV_RULE void releaseFrame(State &s, int frame)
{
    if (s.readers[frame]) { s.retiring[frame] = 1; return; }
    s.retiring[frame] = 0;
    ++s.generation[frame];
    s.free_frames[s.free_count++] = frame;
}

PAGED_KV_RULE void apply(State &s, const Ingress &in)
{
    for (int i = 0; i < in.count; ++i)
    {
        const Command &c = in.commands[i];
        const bool named = c.record >= 0 && c.record < kRecords;
        Record *r = named ? &s.records[c.record] : nullptr;
        bool valid = false;
        switch (c.kind)
        {
        case Kind::Admit:
            if ((valid = r && !r->request)) { r->request = ++s.next_request; r->rows = r->append = 0; r->awaits = 0; }
            break;
        case Kind::Append:
            if ((valid = r && r->request && !r->append && c.value > 0 && c.value <= kMaxAppend && r->rows + c.value <= kContext))
                r->append = c.value;
            break;
        case Kind::Finish:
            if ((valid = r && r->request))
            {
                for (int page = 0; page * kPageRows < r->rows; ++page) releaseFrame(s, r->pages[page]);
                r->request = r->awaits = 0;
                r->rows = r->append = 0;
            }
            break;
        case Kind::ReaderBegin:
            if ((valid = r && r->request && c.value >= 0 && c.value * kPageRows < r->rows)) ++s.readers[r->pages[c.value]];
            break;
        case Kind::ReaderEnd:
            if ((valid = c.value >= 0 && c.value < kFrames && s.readers[c.value] && s.generation[c.value] == c.generation))
                if (!--s.readers[c.value] && s.retiring[c.value]) releaseFrame(s, c.value);
            break;
        case Kind::AwaitStorage:
            if ((valid = r && r->request && !r->awaits && c.generation)) r->awaits = c.generation;
            break;
        case Kind::StorageDone:
            for (int other = 0; other < kRecords; ++other)
                if (c.generation && s.records[other].awaits == c.generation) { s.records[other].awaits = 0; valid = true; }
            break;
        }
        s.refused += !valid;
    }
}

/** @brief Choose the requests of this step, oldest first, and grant all frames of each or none. */
PAGED_KV_RULE void plan(State &s)
{
    s.held = s.append_count = s.row_count = 0;
    for (std::uint32_t after = 0;;)
    {
        int chosen = -1;
        for (int i = 0; i < kRecords; ++i)
            if (s.records[i].request > after && (chosen < 0 || s.records[i].request < s.records[chosen].request)) chosen = i;
        if (chosen < 0) return;
        Record &r = s.records[chosen];
        after = r.request;
        if (!r.append || r.awaits) continue;
        const int have = (r.rows + kPageRows - 1) / kPageRows, want = (r.rows + r.append + kPageRows - 1) / kPageRows;
        if (want - have > s.free_count) { ++s.held; return; } // A younger request never overtakes this one.
        for (int page = have; page < want; ++page) r.pages[page] = s.free_frames[--s.free_count];
        for (int row = r.rows; row < r.rows + r.append;)
        {
            const int end = (row / kPageRows + 1) * kPageRows, last = r.rows + r.append;
            const int stop = end < last ? end : last;
            s.append_tasks[s.append_count++] = {chosen, row / kPageRows, row, stop - row};
            row = stop;
        }
        for (int row = 0; row < r.append; ++row) s.row_tasks[s.row_count++] = {chosen, r.rows + row, chosen * kMaxAppend + row};
    }
}

/** @brief Publish the rows of the requests that were in this step. */
PAGED_KV_RULE void commit(State &s)
{
    for (int task = 0; task < s.append_count; ++task)
    {
        Record &r = s.records[s.append_tasks[task].record];
        r.rows += s.append_tasks[task].rows;
        r.append -= s.append_tasks[task].rows;
    }
}

/** @brief Start with free frames in the given order. */
inline void reset(State &s, const int (&order)[kFrames])
{
    s = {};
    s.free_count = kFrames;
    for (int i = 0; i < kFrames; ++i) s.free_frames[i] = order[i];
}
} // namespace llaminar2::test::paged_kv
