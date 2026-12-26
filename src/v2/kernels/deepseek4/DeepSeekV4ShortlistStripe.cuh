/** @file DeepSeekV4ShortlistStripe.cuh
 * @brief Distribute competitive ratio-4 top-512 rows, never their score slabs or keys.
 * Equal live prefixes are gathered in rank order. The incomplete stripe stays local on every
 * rank: at most 64*P-1 rows, with neither duplicate wire bytes nor any padding on the wire.
 */
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define DSV4_STRIPE_HD __host__ __device__ __forceinline__
#else
#define DSV4_STRIPE_HD constexpr
#endif
namespace llaminar2::deepseek4 {
/** @return First row of the last @p tile rows of a chunk, on a tile boundary, or zero when @p tile is zero and every row is live.
 * The last layer of a prefill needs its attention for the terminal row only. Whole tiles keep the arithmetic of a full chunk. */
DSV4_STRIPE_HD unsigned prefillTailFirst(unsigned rows, unsigned tile) { return tile ? (rows-1u)/tile*tile : 0u; }
struct ShortlistStripe {
    static constexpr unsigned group = 64; // M64 projection tile, eight 8-row score groups
    static constexpr unsigned threshold = (512u+1u)*4u-1u;
    unsigned degree, rank, stride, skipped, sent, local;

    /** @brief The E4M3 index projection is dead until the first competitive row.
     * Local selection keeps its original row coordinates and publishes identity
     * IDs for the skipped prefix. No peer bank or transport epoch is needed. */
    DSV4_STRIPE_HD static ShortlistStripe localQueries(unsigned start, unsigned live) {
        const unsigned identity = start >= threshold ? 0u : threshold-start;
        const unsigned skip = live < identity ? live : identity;
        return {0,0,0,skip,0,live-skip};
    }
    /** The same local queries, but none before row @p first. */
    DSV4_STRIPE_HD static ShortlistStripe localQueries(unsigned start, unsigned live, unsigned first) {
        const auto all = localQueries(start,live);
        const unsigned skip = all.skipped < first ? first : all.skipped;
        return {0,0,0,skip,0,live-skip};
    }
    /** The caller admits capacity >= degree*group and a canonical, contiguous live history. */
    DSV4_STRIPE_HD static ShortlistStripe make(unsigned p, unsigned who, unsigned capacity,
                                            unsigned start, unsigned live) {
        const auto queries = localQueries(start,live);
        const unsigned per = (queries.local/(group*p))*group;
        return {p,who,capacity/p,queries.skipped,per,per + (queries.local-per*p)};
    }
    /** Local packed row -> original chunk row, including the replicated last stripe. */
    DSV4_STRIPE_HD unsigned query(unsigned i) const {
        return skipped + (i < sent ? ((i/group)*degree+rank)*group + i%group : sent*degree+(i-sent));
    }
    /** Original chunk row -> position within its original participant's receive bank. */
    DSV4_STRIPE_HD unsigned gathered(unsigned r) const {
        const unsigned i=r-skipped;
        return ((i/group)%degree)*stride + (i/(group*degree))*group + i%group;
    }
    /** All-fit queries read identity IDs without any memory traffic. */
    DSV4_STRIPE_HD const std::int32_t *ids(unsigned r,const std::int32_t *send,const std::int32_t *receive) const {
        if(r<skipped) return nullptr;
        const unsigned x=r-skipped;
        return x<sent*degree ? receive + std::uint64_t(gathered(r))*512u
                            : send + std::uint64_t(sent+(x-sent*degree))*512u;
    }
};
}
#undef DSV4_STRIPE_HD
