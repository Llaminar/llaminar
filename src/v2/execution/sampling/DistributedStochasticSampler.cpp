/**
 * @file DistributedStochasticSampler.cpp
 * @brief Implementation of Zero-AllGather exact distributed stochastic sampling & MTP rejection (H-5 / Track 14A + 11/14B).
 */
#include "DistributedStochasticSampler.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#include "../../kernels/common/SamplingMath.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace llaminar2
{
    namespace
    {
        __extension__ using UInt128 = unsigned __int128;

        DistributedSampleResult sampleFailure(std::string reason)
        {
            DistributedSampleResult res;
            res.ok = false;
            res.error = std::move(reason);
            return res;
        }

        DistributedRejectionResult rejectFailure(std::int32_t draft_token, std::string reason)
        {
            DistributedRejectionResult res;
            res.ok = false;
            res.draft_token = draft_token;
            res.error = std::move(reason);
            return res;
        }

        bool validateShards(std::span<const DistributedLogitShardView> shards) noexcept
        {
            if (shards.empty())
                return false;
            bool any_nonempty = false;
            for (const auto &s : shards)
            {
                if (s.count < 0)
                    return false;
                if (s.count > 0)
                {
                    if (!s.logits)
                        return false;
                    if (!s.global_token_ids && s.vocab_offset < 0)
                        return false;
                    any_nonempty = true;
                }
            }
            return any_nonempty;
        }

        inline float penalizedLogit(
            const DistributedLogitShardView &shard,
            int local_index,
            const DistributedPenaltySpec &penalties) noexcept
        {
            const float raw = shard.logits[local_index];
            if (!std::isfinite(raw))
                return -std::numeric_limits<float>::infinity();
            const float val = penalties.enabled()
                                  ? applyDistributedTokenPenalty(raw, shard.globalId(local_index), penalties)
                                  : raw;
            return std::isfinite(val) ? val : -std::numeric_limits<float>::infinity();
        }

        /** @brief Exact inclusive shifted-log min_p predicate (avoids FP32 `m + log(alpha)` boundary error). */
        inline bool passesMinP(double scaled_x, double global_max_scaled, float min_p) noexcept
        {
            if (min_p <= 0.0f)
                return true;
            if (min_p >= 1.0f)
                return scaled_x >= global_max_scaled;
            return (scaled_x - global_max_scaled) >= std::log(static_cast<double>(min_p));
        }

        /** @brief Exact integer nucleus threshold `ceil(top_p * total)` clamped to `[1, total]`. */
        UInt128 computeNucleusTargetMass(UInt128 total, float top_p) noexcept
        {
            if (total == 0)
                return 0;
            if (top_p >= 1.0f)
                return total;
            if (top_p <= 0.0f)
                return 1;
            // Exact binary rational representation of finite FP32 top_p in (0, 1):
            // top_p = mantissa * 2^(exp) with 24-bit significand -> exact 128-bit ceiling!
            int exp2 = 0;
            const double frac = std::frexp(static_cast<double>(top_p), &exp2); // frac in [0.5, 1)
            const auto mant = static_cast<std::uint64_t>(std::llround(frac * static_cast<double>(1ULL << 24)));
            const int rshift = 24 - exp2; // > 0 since top_p < 1
            if (rshift <= 0)
                return total;
            if (rshift >= 127)
                return 1;
            const UInt128 numer = total * static_cast<UInt128>(mant);
            const UInt128 denom = UInt128(1) << static_cast<unsigned>(rshift);
            UInt128 target = (numer + denom - 1) / denom;
            if (target == 0)
                target = 1;
            if (target > total)
                target = total;
            return target;
        }

        /** @brief Exact binary-rational `floor(u * total)` clamped to `[0, total - 1]` (matches GPU bit-for-bit). */
        UInt128 computeCdfTargetMass(UInt128 total, float threshold) noexcept
        {
            if (total == 0)
                return 0;
            const float u = sampling_math::clamp_unit_threshold(threshold);
            if (!(u > 0.0f))
                return 0;
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &u, sizeof(bits));
            const int exp_bits = static_cast<int>((bits >> 23) & 0xFFu);
            std::uint32_t mant = bits & 0x7FFFFFu;
            int rshift = 0;
            if (exp_bits == 0)
            {
                if (mant == 0u)
                    return 0;
                rshift = 149;
            }
            else
            {
                mant |= 0x800000u;
                rshift = 150 - exp_bits;
            }
            if (rshift <= 0)
                return total - 1;
            if (rshift >= 127)
                return 0;
            const UInt128 numer = total * static_cast<UInt128>(mant);
            const UInt128 floored = numer >> static_cast<unsigned>(rshift);
            return floored >= total ? (total - 1) : floored;
        }

        struct ShardTokenFilter
        {
            bool active_nucleus = false;
            std::uint32_t cutoff_key = 0u;
            bool interleaved_tie_id_cutoff = false;
            int tie_id_cutoff = -1;
            std::vector<std::size_t> contiguous_shard_tie_quota;
        };

        /** @brief Compute global online-softmax summary & exact nucleus filter over shards. */
        struct DistributedFilterState
        {
            bool ok = false;
            std::string error;
            DistributedSoftmaxShardSummary global_summary{};
            UInt128 total_kept_qweight = 0;
            std::vector<UInt128> shard_kept_qweight;
            ShardTokenFilter filter{};
            std::size_t kept_token_count = 0u;
            int score_probe_rounds = 0;
            int tie_id_probe_rounds = 0;
            std::size_t wire_bytes_per_rank = 0u;
        };

        DistributedFilterState buildDistributedFullSupportFilter(
            std::span<const DistributedLogitShardView> shards,
            const DistributedSamplingConfig &config)
        {
            DistributedFilterState state;
            const double inv_temp = 1.0 / static_cast<double>(config.temperature);
            const std::size_t P = shards.size();

            // Phase 1: Online Softmax Summary Merge (`16 B/rank/row` for (m_i, S_i)).
            DistributedSoftmaxShardSummary global{};
            for (std::size_t s = 0; s < P; ++s)
            {
                const auto &shard = shards[s];
                DistributedSoftmaxShardSummary local{};
                for (int i = 0; i < shard.count; ++i)
                {
                    const float z = penalizedLogit(shard, i, config.penalties);
                    if (!std::isfinite(z))
                        continue;
                    const double x = static_cast<double>(z) * inv_temp;
                    const std::uint32_t k = fp32ToOrderedKey(z);
                    if (local.active_count == 0)
                    {
                        local.max_scaled = x;
                        local.min_key = k;
                        local.max_key = k;
                    }
                    else
                    {
                        if (x > local.max_scaled)
                            local.max_scaled = x;
                        if (k < local.min_key)
                            local.min_key = k;
                        if (k > local.max_key)
                            local.max_key = k;
                    }
                    ++local.active_count;
                }
                if (local.active_count > 0)
                {
                    double sum = 0.0;
                    for (int i = 0; i < shard.count; ++i)
                    {
                        const float z = penalizedLogit(shard, i, config.penalties);
                        if (!std::isfinite(z))
                            continue;
                        sum += std::exp(static_cast<double>(z) * inv_temp - local.max_scaled);
                    }
                    local.exp_sum = sum;
                    global = mergeOnlineSoftmaxSummary(global, local);
                }
            }
            if (global.active_count <= 0 || !(global.exp_sum > 0.0))
            {
                state.error = "No finite active logits across vocabulary shards";
                return state;
            }
            state.global_summary = global;
            state.wire_bytes_per_rank += 16u; // (m_i, S_i) online softmax summary

            const double m = global.max_scaled;
            const bool use_min_p = config.min_p > 0.0f;
            const bool use_top_p = config.top_p < 1.0f;

            // Phase 2: Compute exact commutative lattice mass over min_p-surviving support.
            std::vector<UInt128> shard_surviving(P, 0);
            UInt128 total_surviving = 0;
            std::size_t surviving_count = 0u;
            std::uint32_t lo_key = 0xFFFFFFFFu;
            std::uint32_t hi_key = 0u;

            for (std::size_t s = 0; s < P; ++s)
            {
                const auto &shard = shards[s];
                UInt128 local_mass = 0;
                for (int i = 0; i < shard.count; ++i)
                {
                    const float z = penalizedLogit(shard, i, config.penalties);
                    if (!std::isfinite(z))
                        continue;
                    const double x = static_cast<double>(z) * inv_temp;
                    if (use_min_p && !passesMinP(x, m, config.min_p))
                        continue;
                    const std::uint64_t qw = quantizeNormalizedExpWeight(std::exp(x - m));
                    local_mass += qw;
                    ++surviving_count;
                    const std::uint32_t k = fp32ToOrderedKey(z);
                    if (k < lo_key)
                        lo_key = k;
                    if (k > hi_key)
                        hi_key = k;
                }
                shard_surviving[s] = local_mass;
                total_surviving += local_mass;
            }
            if (surviving_count == 0u || total_surviving == 0)
            {
                state.error = "Filtering eliminated all probability mass";
                return state;
            }
            if (use_min_p || use_top_p)
            {
                state.wire_bytes_per_rank += 8u; // Surviving lattice mass reduction
            }

            // Fast path: no nucleus truncation (`top_p >= 1.0f`)
            if (!use_top_p)
            {
                state.ok = true;
                state.total_kept_qweight = total_surviving;
                state.shard_kept_qweight = std::move(shard_surviving);
                state.kept_token_count = surviving_count;
                return state;
            }

            // Phase 3: Exact nucleus `top_p` search over ordered FP32 keys in `[lo_key, hi_key]`.
            // Finds largest key `t*` such that `sum_{key(z) >= t*, min_p} W(z) >= target_qweight`.
            const UInt128 target_qweight = computeNucleusTargetMass(total_surviving, config.top_p);
            std::uint32_t search_lo = lo_key;
            std::uint32_t search_hi = hi_key;

            if (config.nucleus_radix == NucleusSearchRadix::Binary32)
            {
                while (search_lo < search_hi)
                {
                    const std::uint64_t mid64 =
                        static_cast<std::uint64_t>(search_lo) +
                        ((static_cast<std::uint64_t>(search_hi) - static_cast<std::uint64_t>(search_lo) + 1ULL) >> 1);
                    const auto mid = static_cast<std::uint32_t>(mid64);
                    UInt128 mass_ge = 0;
                    for (std::size_t s = 0; s < P; ++s)
                    {
                        const auto &shard = shards[s];
                        for (int i = 0; i < shard.count; ++i)
                        {
                            const float z = penalizedLogit(shard, i, config.penalties);
                            if (!std::isfinite(z))
                                continue;
                            const std::uint32_t k = fp32ToOrderedKey(z);
                            if (k < mid)
                                continue;
                            const double x = static_cast<double>(z) * inv_temp;
                            if (use_min_p && !passesMinP(x, m, config.min_p))
                                continue;
                            mass_ge += quantizeNormalizedExpWeight(std::exp(x - m));
                        }
                    }
                    ++state.score_probe_rounds;
                    state.wire_bytes_per_rank += 8u;
                    if (mass_ge >= target_qweight)
                        search_lo = mid;
                    else
                        search_hi = mid - 1u;
                }
            }
            else
            {
                // 16-way adaptive narrowing: splits `[search_lo, search_hi]` into up to 16
                // monotonic sub-ranges per round, guaranteed exact convergence in `<= 8` rounds!
                while (search_lo < search_hi)
                {
                    const std::uint64_t span =
                        static_cast<std::uint64_t>(search_hi) - static_cast<std::uint64_t>(search_lo);
                    std::array<std::uint32_t, 16> pivots{};
                    int n_bins = 16;
                    if (span < 15ULL)
                    {
                        n_bins = static_cast<int>(span) + 1;
                        for (int b = 0; b < n_bins; ++b)
                            pivots[static_cast<std::size_t>(b)] = search_lo + static_cast<std::uint32_t>(b);
                    }
                    else
                    {
                        for (int b = 0; b < 16; ++b)
                        {
                            pivots[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(
                                static_cast<std::uint64_t>(search_lo) +
                                (static_cast<std::uint64_t>(b) * (span + 1ULL)) / 16ULL);
                        }
                    }

                    std::array<UInt128, 16> bin_mass{};
                    for (std::size_t s = 0; s < P; ++s)
                    {
                        const auto &shard = shards[s];
                        for (int i = 0; i < shard.count; ++i)
                        {
                            const float z = penalizedLogit(shard, i, config.penalties);
                            if (!std::isfinite(z))
                                continue;
                            const std::uint32_t k = fp32ToOrderedKey(z);
                            if (k < search_lo)
                                continue;
                            const double x = static_cast<double>(z) * inv_temp;
                            if (use_min_p && !passesMinP(x, m, config.min_p))
                                continue;
                            const std::uint64_t qw = quantizeNormalizedExpWeight(std::exp(x - m));
                            int b = n_bins - 1;
                            if (k <= search_hi)
                            {
                                // Locate highest bin `b` with `pivots[b] <= k`.
                                int lo_b = 0;
                                int hi_b = n_bins - 1;
                                while (lo_b < hi_b)
                                {
                                    const int mid_b = lo_b + ((hi_b - lo_b + 1) >> 1);
                                    if (pivots[static_cast<std::size_t>(mid_b)] <= k)
                                        lo_b = mid_b;
                                    else
                                        hi_b = mid_b - 1;
                                }
                                b = lo_b;
                            }
                            bin_mass[static_cast<std::size_t>(b)] += qw;
                        }
                    }

                    // Suffix sum gives exact mass `>= pivots[b]` (including all keys `> search_hi`).
                    UInt128 suffix = 0;
                    int passing_bin = 0;
                    for (int b = n_bins - 1; b >= 0; --b)
                    {
                        suffix += bin_mass[static_cast<std::size_t>(b)];
                        if (suffix >= target_qweight)
                        {
                            passing_bin = b;
                            break;
                        }
                    }
                    ++state.score_probe_rounds;
                    state.wire_bytes_per_rank += static_cast<std::size_t>(n_bins) * 8u;

                    const std::uint32_t next_lo = pivots[static_cast<std::size_t>(passing_bin)];
                    const std::uint32_t next_hi =
                        (passing_bin + 1 < n_bins)
                            ? (pivots[static_cast<std::size_t>(passing_bin + 1)] - 1u)
                            : search_hi;
                    search_lo = next_lo;
                    search_hi = next_hi;
                }
            }

            const std::uint32_t cutoff_key = search_lo;
            const float cutoff_z = orderedKeyToFp32(cutoff_key);
            const std::uint64_t tie_weight =
                quantizeNormalizedExpWeight(std::exp(static_cast<double>(cutoff_z) * inv_temp - m));

            // Phase 4: Exact Boundary Tie Split (`canonical_nucleus_tie_split`).
            std::vector<UInt128> strict_mass(P, 0);
            std::vector<std::size_t> strict_count(P, 0u);
            std::vector<std::size_t> tie_count(P, 0u);
            UInt128 total_strict_mass = 0;
            std::size_t total_strict_count = 0u;
            std::size_t total_tie_count = 0u;
            int min_tie_id = std::numeric_limits<int>::max();
            int max_tie_id = -1;

            for (std::size_t s = 0; s < P; ++s)
            {
                const auto &shard = shards[s];
                for (int i = 0; i < shard.count; ++i)
                {
                    const float z = penalizedLogit(shard, i, config.penalties);
                    if (!std::isfinite(z))
                        continue;
                    const std::uint32_t k = fp32ToOrderedKey(z);
                    if (k < cutoff_key)
                        continue;
                    const double x = static_cast<double>(z) * inv_temp;
                    if (use_min_p && !passesMinP(x, m, config.min_p))
                        continue;
                    if (k > cutoff_key)
                    {
                        strict_mass[s] += quantizeNormalizedExpWeight(std::exp(x - m));
                        ++strict_count[s];
                    }
                    else
                    {
                        ++tie_count[s];
                        const int gid = shard.globalId(i);
                        if (gid < min_tie_id) min_tie_id = gid;
                        if (gid > max_tie_id) max_tie_id = gid;
                    }
                }
                total_strict_mass += strict_mass[s];
                total_strict_count += strict_count[s];
                total_tie_count += tie_count[s];
            }
            state.wire_bytes_per_rank += 16u; // (strict_mass_i, tie_count_i)

            std::size_t tie_quota = 0u;
            if (total_strict_mass < target_qweight && total_tie_count > 0u)
            {
                const UInt128 deficit = target_qweight - total_strict_mass;
                if (tie_weight == 0ULL)
                {
                    tie_quota = total_tie_count;
                }
                else
                {
                    const UInt128 needed = (deficit + tie_weight - 1ULL) / tie_weight;
                    tie_quota = needed > static_cast<UInt128>(total_tie_count)
                                    ? total_tie_count
                                    : static_cast<std::size_t>(needed);
                }
            }
            if (total_strict_count == 0u && tie_quota == 0u && total_tie_count > 0u)
            {
                tie_quota = 1u;
            }

            state.filter.active_nucleus = true;
            state.filter.cutoff_key = cutoff_key;
            state.shard_kept_qweight.assign(P, 0);
            state.total_kept_qweight = 0;

            if (areShardsContiguousIdOrdered(shards))
            {
                // Contiguous ID-ordered shards: prefix tie counts assign exact per-shard tie quotas in 0 extra rounds!
                state.filter.interleaved_tie_id_cutoff = false;
                state.filter.contiguous_shard_tie_quota.assign(P, 0u);
                std::size_t rem = tie_quota;
                for (std::size_t s = 0; s < P; ++s)
                {
                    const std::size_t take = std::min(rem, tie_count[s]);
                    state.filter.contiguous_shard_tie_quota[s] = take;
                    rem -= take;
                    state.shard_kept_qweight[s] = strict_mass[s] + static_cast<UInt128>(take) * tie_weight;
                    state.total_kept_qweight += state.shard_kept_qweight[s];
                }
            }
            else
            {
                // Interleaved global IDs: find exact global cutoff ID `id*` containing the lowest `tie_quota` ties.
                state.filter.interleaved_tie_id_cutoff = true;
                if (tie_quota == 0u)
                {
                    state.filter.tie_id_cutoff = -1;
                }
                else if (tie_quota >= total_tie_count)
                {
                    state.filter.tie_id_cutoff = max_tie_id;
                }
                else
                {
                    int lo_id = min_tie_id;
                    int hi_id = max_tie_id;
                    while (lo_id < hi_id)
                    {
                        const int mid_id = lo_id + ((hi_id - lo_id) >> 1);
                        std::size_t count_le = 0u;
                        for (std::size_t s = 0; s < P; ++s)
                        {
                            const auto &shard = shards[s];
                            for (int i = 0; i < shard.count; ++i)
                            {
                                const float z = penalizedLogit(shard, i, config.penalties);
                                if (!std::isfinite(z) || fp32ToOrderedKey(z) != cutoff_key)
                                    continue;
                                const double x = static_cast<double>(z) * inv_temp;
                                if (use_min_p && !passesMinP(x, m, config.min_p))
                                    continue;
                                if (shard.globalId(i) <= mid_id)
                                    ++count_le;
                            }
                        }
                        ++state.tie_id_probe_rounds;
                        state.wire_bytes_per_rank += 8u;
                        if (count_le >= tie_quota)
                            hi_id = mid_id;
                        else
                            lo_id = mid_id + 1;
                    }
                    state.filter.tie_id_cutoff = lo_id;
                }

                for (std::size_t s = 0; s < P; ++s)
                {
                    const auto &shard = shards[s];
                    std::size_t local_kept_ties = 0u;
                    if (tie_quota > 0u)
                    {
                        for (int i = 0; i < shard.count; ++i)
                        {
                            const float z = penalizedLogit(shard, i, config.penalties);
                            if (!std::isfinite(z) || fp32ToOrderedKey(z) != cutoff_key)
                                continue;
                            const double x = static_cast<double>(z) * inv_temp;
                            if (use_min_p && !passesMinP(x, m, config.min_p))
                                continue;
                            if (shard.globalId(i) <= state.filter.tie_id_cutoff)
                                ++local_kept_ties;
                        }
                    }
                    state.shard_kept_qweight[s] = strict_mass[s] + static_cast<UInt128>(local_kept_ties) * tie_weight;
                    state.total_kept_qweight += state.shard_kept_qweight[s];
                }
            }

            state.kept_token_count = total_strict_count + tie_quota;
            state.ok = state.kept_token_count > 0u && state.total_kept_qweight > 0;
            if (!state.ok)
                state.error = "Nucleus filtering retained zero probability mass";
            return state;
        }

        /** @brief Draw one token from the filtered shard distribution using canonical ID-order CDF. */
        std::int32_t drawFromFilteredShards(
            std::span<const DistributedLogitShardView> shards,
            const DistributedSamplingConfig &config,
            const DistributedFilterState &state,
            float threshold) noexcept
        {
            const std::size_t P = shards.size();
            const double inv_temp = 1.0 / static_cast<double>(config.temperature);
            const double m = state.global_summary.max_scaled;
            const bool use_min_p = config.min_p > 0.0f;
            const UInt128 target = computeCdfTargetMass(state.total_kept_qweight, threshold);

            // Step 1: Select winning shard (`shard_conditional_sampling`).
            std::size_t chosen_shard = P - 1u;
            UInt128 prefix_before_shard = 0;
            for (std::size_t s = 0; s < P; ++s)
            {
                if (state.shard_kept_qweight[s] == 0)
                    continue;
                if (prefix_before_shard + state.shard_kept_qweight[s] > target)
                {
                    chosen_shard = s;
                    break;
                }
                prefix_before_shard += state.shard_kept_qweight[s];
            }

            // Step 2: Select winning token inside `chosen_shard` using exact remaining mass.
            const auto &shard = shards[chosen_shard];
            const UInt128 shard_target = target - prefix_before_shard;
            UInt128 accum = 0;
            std::size_t ties_seen = 0u;
            std::int32_t last_kept_token = -1;

            for (int i = 0; i < shard.count; ++i)
            {
                const float z = penalizedLogit(shard, i, config.penalties);
                if (!std::isfinite(z))
                    continue;
                const double x = static_cast<double>(z) * inv_temp;
                if (use_min_p && !passesMinP(x, m, config.min_p))
                    continue;

                if (state.filter.active_nucleus)
                {
                    const std::uint32_t k = fp32ToOrderedKey(z);
                    if (k < state.filter.cutoff_key)
                        continue;
                    if (k == state.filter.cutoff_key)
                    {
                        if (state.filter.interleaved_tie_id_cutoff)
                        {
                            if (shard.globalId(i) > state.filter.tie_id_cutoff)
                                continue;
                        }
                        else
                        {
                            if (ties_seen >= state.filter.contiguous_shard_tie_quota[chosen_shard])
                                continue;
                            ++ties_seen;
                        }
                    }
                }

                const std::uint64_t qw = quantizeNormalizedExpWeight(std::exp(x - m));
                if (qw == 0ULL)
                    continue;
                last_kept_token = shard.globalId(i);
                accum += qw;
                if (accum > shard_target)
                    return last_kept_token;
            }
            return last_kept_token;
        }

        /** @brief Evaluate normalized probability `p(local_index)` for a filtered shard token. */
        double filteredTokenProbability(
            const DistributedLogitShardView &shard,
            std::size_t shard_idx,
            int local_index,
            std::size_t &ties_seen_in_shard,
            const DistributedSamplingConfig &config,
            const DistributedFilterState &state,
            double inv_total_mass) noexcept
        {
            const float z = penalizedLogit(shard, local_index, config.penalties);
            if (!std::isfinite(z))
                return 0.0;
            const double inv_temp = 1.0 / static_cast<double>(config.temperature);
            const double x = static_cast<double>(z) * inv_temp;
            const double m = state.global_summary.max_scaled;
            if (config.min_p > 0.0f && !passesMinP(x, m, config.min_p))
                return 0.0;
            if (state.filter.active_nucleus)
            {
                const std::uint32_t k = fp32ToOrderedKey(z);
                if (k < state.filter.cutoff_key)
                    return 0.0;
                if (k == state.filter.cutoff_key)
                {
                    if (state.filter.interleaved_tie_id_cutoff)
                    {
                        if (shard.globalId(local_index) > state.filter.tie_id_cutoff)
                            return 0.0;
                    }
                    else
                    {
                        if (ties_seen_in_shard >= state.filter.contiguous_shard_tie_quota[shard_idx])
                            return 0.0;
                        ++ties_seen_in_shard;
                    }
                }
            }
            const std::uint64_t qw = quantizeNormalizedExpWeight(std::exp(x - m));
            return static_cast<double>(qw) * inv_total_mass;
        }

        /** @brief Find token probability for a specific `global_id` inside its owning shard. */
        double lookupTokenProbabilityInFilteredShards(
            std::span<const DistributedLogitShardView> shards,
            const DistributedSamplingConfig &config,
            const DistributedFilterState &state,
            std::int32_t global_id) noexcept
        {
            const double inv_total = 1.0 / static_cast<double>(state.total_kept_qweight);
            for (std::size_t s = 0; s < shards.size(); ++s)
            {
                const auto &shard = shards[s];
                std::size_t ties_seen = 0u;
                for (int i = 0; i < shard.count; ++i)
                {
                    const double p = filteredTokenProbability(
                        shard, s, i, ties_seen, config, state, inv_total);
                    if (shard.globalId(i) == global_id)
                        return p;
                }
            }
            return 0.0;
        }
    } // namespace

    bool areShardsContiguousIdOrdered(
        std::span<const DistributedLogitShardView> shards) noexcept
    {
        if (shards.empty())
            return false;
        int prev_end = -1;
        for (const auto &s : shards)
        {
            if (s.global_token_ids != nullptr)
                return false;
            if (s.count <= 0)
                continue;
            if (s.vocab_offset < 0 || s.vocab_offset < prev_end)
                return false;
            prev_end = s.vocab_offset + s.count;
        }
        return true;
    }

    DistributedSoftmaxShardSummary mergeOnlineSoftmaxSummary(
        const DistributedSoftmaxShardSummary &a,
        const DistributedSoftmaxShardSummary &b) noexcept
    {
        if (a.active_count <= 0)
            return b;
        if (b.active_count <= 0)
            return a;
        DistributedSoftmaxShardSummary out{};
        out.max_scaled = (a.max_scaled >= b.max_scaled) ? a.max_scaled : b.max_scaled;
        out.exp_sum = a.exp_sum * std::exp(a.max_scaled - out.max_scaled) +
                      b.exp_sum * std::exp(b.max_scaled - out.max_scaled);
        out.min_key = std::min(a.min_key, b.min_key);
        out.max_key = std::max(a.max_key, b.max_key);
        out.active_count = a.active_count + b.active_count;
        return out;
    }

    DistributedSampleResult sampleDistributedGreedy(
        std::span<const DistributedLogitShardView> shards,
        const DistributedPenaltySpec &penalties)
    {
        if (!validateShards(shards))
            return sampleFailure("Distributed greedy sampling received empty or invalid shards");

        DistributedGreedyCandidate best{};
        for (const auto &shard : shards)
        {
            DistributedGreedyCandidate local{};
            for (int i = 0; i < shard.count; ++i)
            {
                const float raw = penalizedLogit(shard, i, penalties);
                if (!std::isfinite(raw))
                    continue;
                const float score = (raw == 0.0f) ? 0.0f : raw;
                const std::int32_t gid = shard.globalId(i);
                if (local.global_id < 0 ||
                    score > local.score ||
                    (score == local.score && gid < local.global_id))
                {
                    local.score = score;
                    local.global_id = gid;
                }
            }
            if (local.global_id >= 0 &&
                (best.global_id < 0 ||
                 local.score > best.score ||
                 (local.score == best.score && local.global_id < best.global_id)))
            {
                best = local;
            }
        }
        if (best.global_id < 0)
            return sampleFailure("Distributed greedy sampling found no finite active logits");

        DistributedSampleResult res;
        res.ok = true;
        res.token_id = best.global_id;
        res.kept_token_count = 1u;
        res.wire_bytes_per_rank = (shards.size() > 1u) ? sizeof(DistributedGreedyCandidate) : 0u;
        return res;
    }

    DistributedSampleResult sampleDistributed(
        std::span<const DistributedLogitShardView> shards,
        const DistributedSamplingConfig &config,
        float threshold)
    {
        if (!validateShards(shards))
            return sampleFailure("Distributed sampling received empty or invalid shards");
        if (!std::isfinite(config.temperature))
            return sampleFailure("Distributed sampling requires finite temperature");
        if (!std::isfinite(config.top_p) || config.top_p <= 0.0f || config.top_p > 1.0f)
            return sampleFailure("Distributed sampling requires top_p in (0, 1]");
        if (!std::isfinite(config.min_p) || config.min_p < 0.0f || config.min_p > 1.0f)
            return sampleFailure("Distributed sampling requires min_p in [0, 1]");

        // Greedy specialization (`8 B/rank/row`)
        if (config.temperature <= 0.0f ||
            (config.top_k == 1 && config.top_p >= 1.0f && config.min_p <= 0.0f))
        {
            return sampleDistributedGreedy(shards, config.penalties);
        }

        // Exact bounded Top-k specialization (`8 * min(k, n_i)` B/rank/row; supports arbitrary k >= 1!)
        if (config.top_k > 0)
        {
            struct Candidate
            {
                float score;
                std::int32_t global_id;
            };
            auto better = [](const Candidate &a, const Candidate &b) noexcept
            {
                if (a.score != b.score)
                    return a.score > b.score;
                return a.global_id < b.global_id;
            };

            std::vector<Candidate> merged;
            std::size_t max_shard_wire = 0u;
            for (const auto &shard : shards)
            {
                if (shard.count <= 0)
                    continue;
                const int local_k = std::min(config.top_k, shard.count);
                max_shard_wire = std::max(max_shard_wire, static_cast<std::size_t>(local_k) * 8u);
                std::vector<Candidate> local_cands;
                local_cands.reserve(static_cast<std::size_t>(shard.count));
                for (int i = 0; i < shard.count; ++i)
                {
                    const float z = penalizedLogit(shard, i, config.penalties);
                    if (!std::isfinite(z))
                        continue;
                    local_cands.push_back({(z == 0.0f) ? 0.0f : z, shard.globalId(i)});
                }
                if (static_cast<int>(local_cands.size()) > local_k)
                {
                    std::nth_element(
                        local_cands.begin(),
                        local_cands.begin() + local_k,
                        local_cands.end(),
                        better);
                    local_cands.resize(static_cast<std::size_t>(local_k));
                }
                merged.insert(merged.end(), local_cands.begin(), local_cands.end());
            }
            if (merged.empty())
                return sampleFailure("Distributed top-k sampling found no finite active logits");

            std::sort(merged.begin(), merged.end(), better);
            if (static_cast<int>(merged.size()) > config.top_k)
                merged.resize(static_cast<std::size_t>(config.top_k));

            const double inv_temp = 1.0 / static_cast<double>(config.temperature);
            const double max_scaled = static_cast<double>(merged.front().score) * inv_temp;

            // Apply exact shifted-log min_p before softmax/top_p when min_p > 0.
            if (config.min_p > 0.0f)
            {
                std::vector<Candidate> filtered;
                filtered.reserve(merged.size());
                for (const auto &c : merged)
                {
                    const double x = static_cast<double>(c.score) * inv_temp;
                    if (passesMinP(x, max_scaled, config.min_p))
                        filtered.push_back(c);
                }
                if (!filtered.empty())
                    merged = std::move(filtered);
            }

            // When `min_p == 0` and `top_k <= kMaxTopK`, reuse Llaminar's exact
            // `sampling_math::sample_topk_topp_from_sorted_with_threshold` for 0-ULP parity
            // with `DeviceSampler` and CPU/GPU top-k kernels.
            if (config.min_p <= 0.0f && static_cast<int>(merged.size()) <= sampling_math::kMaxTopK)
            {
                std::vector<float> logits_sorted(merged.size());
                std::vector<int> ids_sorted(merged.size());
                std::vector<float> scratch(merged.size());
                for (std::size_t i = 0; i < merged.size(); ++i)
                {
                    logits_sorted[i] = merged[i].score;
                    ids_sorted[i] = merged[i].global_id;
                }
                const int tok = sampling_math::sample_topk_topp_from_sorted_with_threshold(
                    logits_sorted.data(),
                    ids_sorted.data(),
                    static_cast<int>(merged.size()),
                    config.top_p,
                    config.temperature,
                    threshold,
                    scratch.data());
                if (tok < 0)
                    return sampleFailure("Distributed top-k/top-p sampling failed to select a token");
                DistributedSampleResult res;
                res.ok = true;
                res.token_id = tok;
                res.kept_token_count = merged.size();
                res.wire_bytes_per_rank = max_shard_wire;
                return res;
            }

            // General arbitrary-k + min_p + top_p exact lattice path.
            std::vector<std::uint64_t> qweights(merged.size(), 0ULL);
            UInt128 total_qw = 0;
            for (std::size_t i = 0; i < merged.size(); ++i)
            {
                const double x = static_cast<double>(merged[i].score) * inv_temp;
                qweights[i] = quantizeNormalizedExpWeight(std::exp(x - max_scaled));
                total_qw += qweights[i];
            }
            if (total_qw == 0)
                return sampleFailure("Distributed top-k sampling has zero probability mass");

            std::size_t kept = merged.size();
            UInt128 kept_total = total_qw;
            if (config.top_p < 1.0f)
            {
                const UInt128 nuc_target = computeNucleusTargetMass(total_qw, config.top_p);
                UInt128 cum = 0;
                kept = 0u;
                for (std::size_t i = 0; i < merged.size(); ++i)
                {
                    cum += qweights[i];
                    kept = i + 1u;
                    if (cum >= nuc_target)
                        break;
                }
                kept_total = cum;
            }
            const UInt128 cdf_target = computeCdfTargetMass(kept_total, threshold);
            UInt128 cum = 0;
            std::int32_t selected = merged.front().global_id;
            for (std::size_t i = 0; i < kept; ++i)
            {
                cum += qweights[i];
                if (cum > cdf_target)
                {
                    selected = merged[i].global_id;
                    break;
                }
            }
            DistributedSampleResult res;
            res.ok = true;
            res.token_id = selected;
            res.kept_token_count = kept;
            res.wire_bytes_per_rank = max_shard_wire;
            return res;
        }

        // Exact Full-Support (`top_k <= 0`) Zero-AllGather path (temperature + min_p + top_p).
        const DistributedFilterState filter_state = buildDistributedFullSupportFilter(shards, config);
        if (!filter_state.ok)
            return sampleFailure(filter_state.error);

        const std::int32_t token = drawFromFilteredShards(shards, config, filter_state, threshold);
        if (token < 0)
            return sampleFailure("Distributed full-support CDF draw produced no token");

        DistributedSampleResult res;
        res.ok = true;
        res.token_id = token;
        res.nucleus_cutoff_key = filter_state.filter.active_nucleus ? filter_state.filter.cutoff_key : 0u;
        res.kept_token_count = filter_state.kept_token_count;
        res.score_probe_rounds = filter_state.score_probe_rounds;
        res.tie_id_probe_rounds = filter_state.tie_id_probe_rounds;
        res.wire_bytes_per_rank = filter_state.wire_bytes_per_rank;
        return res;
    }

    DistributedRejectionResult verifyDistributedStochasticMTPRow(
        std::span<const DistributedLogitShardView> target_shards,
        std::span<const DistributedLogitShardView> draft_shards,
        const DistributedSamplingConfig &config,
        std::int32_t draft_token,
        float accept_threshold,
        float residual_threshold,
        const PartitionEnclosure *optional_target_enclosure,
        double optional_draft_unnorm_p,
        double optional_draft_q)
    {
        if (draft_token < 0)
            return rejectFailure(draft_token, "Draft token is negative");
        if (!validateShards(target_shards))
            return rejectFailure(draft_token, "Target shards are empty or invalid");
        if (!std::isfinite(config.temperature) || config.temperature <= 0.0f)
            return rejectFailure(draft_token, "Stochastic rejection requires positive finite temperature");
        if (!std::isfinite(config.top_p) || config.top_p <= 0.0f || config.top_p > 1.0f)
            return rejectFailure(draft_token, "Stochastic rejection requires top_p in (0, 1]");
        if (!std::isfinite(config.min_p) || config.min_p < 0.0f || config.min_p > 1.0f)
            return rejectFailure(draft_token, "Stochastic rejection requires min_p in [0, 1]");

        const bool one_hot_draft = draft_shards.empty();
        if (!one_hot_draft)
        {
            if (draft_shards.size() != target_shards.size() || !validateShards(draft_shards))
                return rejectFailure(draft_token, "Aligned draft shards must match target shard count");
            for (std::size_t s = 0; s < target_shards.size(); ++s)
            {
                if (draft_shards[s].count != target_shards[s].count ||
                    draft_shards[s].vocab_offset != target_shards[s].vocab_offset ||
                    (draft_shards[s].global_token_ids != nullptr) != (target_shards[s].global_token_ids != nullptr))
                {
                    return rejectFailure(draft_token, "Draft and target shard layouts are misaligned");
                }
            }
        }

        const double accept_u = static_cast<double>(sampling_math::clamp_unit_threshold(accept_threshold));

        // Optional Track 11 / 14B partition-bounded early accept certificate.
        if (optional_target_enclosure && optional_target_enclosure->valid &&
            optional_draft_unnorm_p >= 0.0 && optional_draft_q > 0.0)
        {
            const auto decision = classifyPartitionBoundedRejection(
                optional_draft_unnorm_p, optional_draft_q, accept_u, *optional_target_enclosure);
            if (decision == PartitionRejectionDecision::CertifyAccept)
            {
                DistributedRejectionResult res;
                res.ok = true;
                res.draft_token = draft_token;
                res.token_id = draft_token;
                res.accepted = true;
                res.used_residual_pass = false;
                res.certified_by_partition_enclosure = true;
                res.target_prob_draft = optional_draft_unnorm_p / optional_target_enclosure->z_hi;
                res.draft_prob_draft = optional_draft_q;
                res.accept_probability = std::min(1.0, res.target_prob_draft / optional_draft_q);
                res.wire_bytes_per_rank = 0u; // Early-certified via partition enclosure; zero cross-rank wire traffic
                return res;
            }
        }

        // Phase 1: Shard-local target & draft filter state (`12 B/rank/row` when unfiltered).
        const DistributedFilterState target_state = buildDistributedFullSupportFilter(target_shards, config);
        if (!target_state.ok)
            return rejectFailure(draft_token, target_state.error);

        DistributedFilterState draft_state;
        if (!one_hot_draft)
        {
            draft_state = buildDistributedFullSupportFilter(draft_shards, config);
            if (!draft_state.ok)
                return rejectFailure(draft_token, draft_state.error);
        }

        const double p_y = lookupTokenProbabilityInFilteredShards(target_shards, config, target_state, draft_token);
        const double q_y = one_hot_draft
                               ? 1.0
                               : lookupTokenProbabilityInFilteredShards(draft_shards, config, draft_state, draft_token);
        double alpha = 0.0;
        if (p_y > 0.0)
            alpha = (q_y > 0.0) ? std::min(1.0, p_y / q_y) : 1.0;

        const bool pure_unfiltered = (config.min_p <= 0.0f && config.top_p >= 1.0f);
        std::size_t wire_bytes = pure_unfiltered
                                     ? sizeof(DistributedRejectionAcceptRecordFP32) // 12 B/rank/row exact Track 14A record
                                     : target_state.wire_bytes_per_rank;

        if (accept_u < alpha)
        {
            DistributedRejectionResult res;
            res.ok = true;
            res.draft_token = draft_token;
            res.token_id = draft_token;
            res.accepted = true;
            res.used_residual_pass = false;
            res.target_prob_draft = p_y;
            res.draft_prob_draft = q_y;
            res.accept_probability = alpha;
            res.wire_bytes_per_rank = wire_bytes;
            return res;
        }

        // Phase 2: Zero-AllGather Sharded Residual Resampling `(p_v - q_v)_+` (`distributed_rejection_law`).
        const std::size_t P = target_shards.size();
        const double inv_target_total = 1.0 / static_cast<double>(target_state.total_kept_qweight);
        const double inv_draft_total =
            one_hot_draft ? 1.0 : (1.0 / static_cast<double>(draft_state.total_kept_qweight));

        std::vector<double> shard_residual_mass(P, 0.0);
        double total_residual = 0.0;
        for (std::size_t s = 0; s < P; ++s)
        {
            const auto &tshard = target_shards[s];
            std::size_t t_ties = 0u;
            std::size_t d_ties = 0u;
            double local_r = 0.0;
            for (int i = 0; i < tshard.count; ++i)
            {
                const double p_v = filteredTokenProbability(
                    tshard, s, i, t_ties, config, target_state, inv_target_total);
                double q_v = 0.0;
                if (one_hot_draft)
                {
                    q_v = (tshard.globalId(i) == draft_token) ? 1.0 : 0.0;
                }
                else
                {
                    q_v = filteredTokenProbability(
                        draft_shards[s], s, i, d_ties, config, draft_state, inv_draft_total);
                }
                if (p_v > q_v)
                    local_r += (p_v - q_v);
            }
            shard_residual_mass[s] = local_r;
            total_residual += local_r;
        }
        wire_bytes += 8u; // 8 B/rank/row residual mass summary R_i

        std::int32_t selected = -1;
        if (total_residual > 0.0)
        {
            const double u_res = static_cast<double>(sampling_math::clamp_unit_threshold(residual_threshold));
            const double target_r = u_res * total_residual;
            std::size_t chosen_shard = P - 1u;
            double prefix_r = 0.0;
            for (std::size_t s = 0; s < P; ++s)
            {
                if (!(shard_residual_mass[s] > 0.0))
                    continue;
                if (prefix_r + shard_residual_mass[s] > target_r)
                {
                    chosen_shard = s;
                    break;
                }
                prefix_r += shard_residual_mass[s];
            }

            const auto &tshard = target_shards[chosen_shard];
            const double rem_r = std::max(0.0, target_r - prefix_r);
            std::size_t t_ties = 0u;
            std::size_t d_ties = 0u;
            double accum = 0.0;
            for (int i = 0; i < tshard.count; ++i)
            {
                const double p_v = filteredTokenProbability(
                    tshard, chosen_shard, i, t_ties, config, target_state, inv_target_total);
                double q_v = 0.0;
                if (one_hot_draft)
                {
                    q_v = (tshard.globalId(i) == draft_token) ? 1.0 : 0.0;
                }
                else
                {
                    q_v = filteredTokenProbability(
                        draft_shards[chosen_shard], chosen_shard, i, d_ties, config, draft_state, inv_draft_total);
                }
                const double r_v = (p_v > q_v) ? (p_v - q_v) : 0.0;
                if (!(r_v > 0.0))
                    continue;
                selected = tshard.globalId(i);
                accum += r_v;
                if (accum > rem_r)
                    break;
            }
        }
        else
        {
            // Zero residual mass fallback: sample directly from filtered target distribution.
            selected = drawFromFilteredShards(target_shards, config, target_state, residual_threshold);
        }

        if (selected < 0)
            return rejectFailure(draft_token, "Sharded residual resampling produced no token");

        DistributedRejectionResult res;
        res.ok = true;
        res.draft_token = draft_token;
        res.token_id = selected;
        res.accepted = false;
        res.used_residual_pass = true;
        res.target_prob_draft = p_y;
        res.draft_prob_draft = q_y;
        res.accept_probability = alpha;
        res.residual_total = total_residual;
        res.wire_bytes_per_rank = wire_bytes;
        return res;
    }

    PartitionEnclosure computePartitionEnclosure(
        double opened_mass,
        double shift_m,
        double temperature,
        std::span<const UnopenedScoreBlock> unopened_blocks) noexcept
    {
        PartitionEnclosure enc{};
        if (!std::isfinite(opened_mass) || opened_mass < 0.0 ||
            !std::isfinite(shift_m) || !std::isfinite(temperature) || temperature <= 0.0)
        {
            return enc;
        }
        const double inv_t = 1.0 / temperature;
        double z_lo = opened_mass;
        double z_hi = opened_mass;
        for (const auto &blk : unopened_blocks)
        {
            if (blk.count == 0u)
                continue;
            if (!std::isfinite(blk.lower_score) || !std::isfinite(blk.upper_score) ||
                blk.lower_score > blk.upper_score)
            {
                return PartitionEnclosure{};
            }
            const double n = static_cast<double>(blk.count);
            z_lo += n * std::exp((blk.lower_score - shift_m) * inv_t);
            z_hi += n * std::exp((blk.upper_score - shift_m) * inv_t);
        }
        if (!std::isfinite(z_lo) || !std::isfinite(z_hi) || !(z_lo > 0.0) || z_lo > z_hi)
            return PartitionEnclosure{};

        enc.opened_mass = opened_mass;
        enc.z_lo = z_lo;
        enc.z_hi = z_hi;
        enc.valid = true;
        return enc;
    }

    bool canCertifyOpenedGroupExit(
        double u,
        const PartitionEnclosure &enclosure) noexcept
    {
        if (!enclosure.valid || !std::isfinite(u) || u < 0.0 || u >= 1.0)
            return false;
        return (u * enclosure.z_hi) < enclosure.opened_mass;
    }

    bool canCertifyFixedCdfToken(
        double u,
        double prefix_a,
        double prefix_b,
        const PartitionEnclosure &enclosure) noexcept
    {
        if (!enclosure.valid || !std::isfinite(u) || u < 0.0 || u >= 1.0 ||
            !std::isfinite(prefix_a) || !std::isfinite(prefix_b) || prefix_a < 0.0 || prefix_a >= prefix_b)
        {
            return false;
        }
        return (prefix_a <= u * enclosure.z_lo) && (u * enclosure.z_hi < prefix_b);
    }

    PartitionRejectionDecision classifyPartitionBoundedRejection(
        double draft_unnorm_p,
        double draft_q,
        double accept_u,
        const PartitionEnclosure &enclosure) noexcept
    {
        if (!enclosure.valid || !std::isfinite(draft_unnorm_p) || draft_unnorm_p < 0.0 ||
            !std::isfinite(draft_q) || !(draft_q > 0.0) ||
            !std::isfinite(accept_u) || accept_u < 0.0 || accept_u >= 1.0)
        {
            return PartitionRejectionDecision::NeedsRefinement;
        }
        // Lower bound on p(y)/q(y) = draft_unnorm_p / (Z_hi * draft_q).
        // Upper bound on p(y)/q(y) = draft_unnorm_p / (Z_lo * draft_q).
        const double p_lo = draft_unnorm_p / enclosure.z_hi;
        const double p_hi = draft_unnorm_p / enclosure.z_lo;
        const double alpha_lo = std::min(1.0, p_lo / draft_q);
        const double alpha_hi = std::min(1.0, p_hi / draft_q);
        if (accept_u < alpha_lo)
            return PartitionRejectionDecision::CertifyAccept;
        if (accept_u >= alpha_hi)
            return PartitionRejectionDecision::CertifyReject;
        return PartitionRejectionDecision::NeedsRefinement;
    }
} // namespace llaminar2
