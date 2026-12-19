/**
 * @file DeepSeekV4SparseSingleTermOracle.h
 * @brief Device-free scalar oracle for the counted Hopper TP sparse member.
 *
 * Interpret the literal compact operands, not candidate output or GPU-produced
 * probabilities. Preserve FP32 accumulation across 16-wide MMA steps within
 * a 64-wide slice, ascending slice fold, 16-key online softmax, XOR trees,
 * and previous-output rescale before the current PV K16 accumulation. MMA's
 * internal FP32 rounding order and device exp/div/trig are not portable bit
 * oracles; the numerical test is bounded, separately from exact reset replay.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4::sparse_replay
{
    enum class Projection { SingleTerm, UnroundedQueryAndProbability }; ///< Negative control is not a GPU oracle.

    inline float bf16(std::uint32_t x) { return std::bit_cast<float>(x << 16); }

    /** @brief Round ties to even using the two discarded bytes, independently of the GPU encoder. */
    inline float rnBF16(float v)
    {
        const auto bits = std::bit_cast<std::uint32_t>(v);
        const auto high = bits >> 16, low = bits & 65535u;
        return bf16(high + (low > 32768u || (low == 32768u && (high & 1u))));
    }

    /** @brief Independent literal E4M3/UE8M0 reader; 0x7f and 0xff encode signed 480. */
    inline float kvValue(PackedKVEntryFormat format, const std::uint8_t *record, int d)
    {
        const int nope = format.headDim - format.ropeDim;
        if (d >= nope)
        {
            const int i = nope + 2 * (d - nope);
            return bf16(record[i] + (std::uint32_t{record[i+1]} << 8));
        }
        const unsigned code = record[d], e = (code >> 3) & 15, f = code & 7;
        const int scale = int(record[nope + 2 * format.ropeDim + d / 64]) - 127;
        const float u = std::ldexp(float(e == 0 ? f : 8 + f), (e == 0 ? -9 : int(e) - 10) + scale);
        return (code & 128) ? -u : u;
    }

    inline std::array<int, 2> rawRange(const SparseAttentionArgs &a, int row)
    {
        const int p = a.positions[row], first = std::max(0, p - a.window + 1);
        if (!a.tokens || a.imageIds.count <= 0) return {first, p};
        const int open = a.imageIds.base, close = open + a.imageIds.count - 1;
        for (int i = 0; i < a.extent.rows; ++i)
        {
            if (a.tokens[i] != open) continue;
            int j = i + 1;
            while (j < a.extent.rows && a.tokens[j] > open && a.tokens[j] < close) ++j;
            if (j < a.extent.rows && a.tokens[j] == close && row >= i && row <= j)
                return {std::min(first, a.positions[i]), a.positions[j]};
        }
        return {first, p};
    }

    // Materialize the exact ordered keys once per queried row. An invalid
    // selected ID occupies a masked slot; it never compacts the K16 sequence.
    struct Keys
    {
        std::vector<float> bf16Values;
        std::vector<bool> live;
    };

    inline Keys readKeys(const SparseAttentionArgs &a, int row)
    {
        const auto [first,last] = rawRange(a,row);
        const int width = a.format.headDim, raw = last - first + 1;
        int compressed = a.access == CompressedAccess::None ? 0 : (a.positions[row] + 1) / a.ratio;
        if (a.access == CompressedAccess::Selected) compressed = std::min(compressed, a.topK);
        const int keys = raw + compressed, padded = (keys + 15) / 16 * 16;
        Keys out{std::vector<float>(std::size_t(padded) * width), std::vector<bool>(padded)};
        for (int k = 0; k < keys; ++k)
        {
            const std::uint8_t *record = nullptr;
            const float *chunk = nullptr;
            if (k < raw)
            {
                const int p = first + k;
                if (p < a.positions[0]) record = a.rawRing + std::size_t(p % a.window) * a.format.entryBytes();
                else chunk = a.chunkKV + std::size_t(p - a.positions[0]) * width;
            }
            else
            {
                const int j = k - raw;
                const int id = a.access == CompressedAccess::All ? j : a.selected[std::size_t(row) * a.topK + j];
                if (id < 0) continue;
                if (id >= (a.positions[row] + 1) / a.ratio) throw std::invalid_argument("sparse oracle: noncausal ID");
                record = a.pool + std::size_t(id) * a.format.entryBytes();
            }
            out.live[k] = true;
            for (int d = 0; d < width; ++d)
            {
                // KV uses the literal packed FP32 high word, including for
                // synthetic scales outside the admitted representable lattice.
                // Only Q and probabilities have an RN-BF16 conversion here.
                const float v = chunk ? chunk[d] : kvValue(a.format,record,d);
                out.bf16Values[std::size_t(k) * width + d] = bf16(std::bit_cast<std::uint32_t>(v) >> 16);
            }
        }
        return out;
    }

    struct Output
    {
        std::vector<float> words;
        std::vector<float> allowance;
    };

    /** @brief One head. Explicit fma and copy-before-XOR keep host evaluation order reviewable. */
    inline Output evaluate(const SparseAttentionArgs &a, int row, int h, const Keys &k,
        Projection projection = Projection::SingleTerm)
    {
        const int width = a.format.headDim, nope = width - a.format.ropeDim;
        const bool single = projection == Projection::SingleTerm;
        const float *q = a.query + (std::size_t(row) * a.heads + h) * width;
        std::vector<float> query(q,q+width), acc(width,0.f);
        if (single) for (auto &x : query) x = rnBF16(x);
        float m = a.sinks[h], l = 1.f;
        for (std::size_t tile = 0; tile < k.live.size(); tile += 16)
        {
            std::array<float,16> probability{}, score, maximum;
            for (int j = 0; j < 16; ++j)
            {
                float total = 0.f;
                if (k.live[tile+j])
                {
                    const float *values = k.bf16Values.data() + (tile + j) * width;
                    for (int slice = 0; slice < width; slice += 64)
                    {
                        float partial = 0.f;
                        for (int step = slice; step < std::min(slice + 64, width); step += 16)
                            for (int d = step; d < std::min(step + 16, width); ++d)
                                partial = std::fma(query[d], values[d], partial);
                        total += partial;
                    }
                }
                score[j] = maximum[j] = k.live[tile+j] ? total * a.scale : -std::numeric_limits<float>::max();
            }
            for (int hop : {8,4,2,1})
            {
                const auto before = maximum;
                for (int j = 0; j < 16; ++j) maximum[j] = std::fmax(before[j], before[j ^ hop]);
            }
            const float newMax = std::fmax(m,maximum[0]), correction = std::exp(m-newMax);
            for (int j = 0; j < 16; ++j)
                if (k.live[tile+j]) probability[j] = std::exp(score[j] - newMax);
            auto sum = probability;
            for (int hop : {8,4,2,1})
            {
                const auto before = sum;
                for (int j = 0; j < 16; ++j) sum[j] = before[j] + before[j ^ hop];
            }
            l = std::fma(l,correction,sum[0]);
            m = newMax;
            if (single) for (auto &p : probability) p = rnBF16(p);
            for (int d = 0; d < width; ++d)
            {
                float o = acc[d] * correction;
                for (int j = 0; j < 16; ++j) o = std::fma(probability[j], k.bf16Values[(tile+j)*width+d], o);
                acc[d] = o;
            }
        }
        Output result{std::move(acc),std::vector<float>(width, 8e-6f)};
        for (auto &x : result.words) x /= l;
        // Bound phase error at large positions separately from the NOPE
        // tolerance. Pow/trig are fast device math; inverse angle matters
        // only for these trailing pairs and is not part of the BF16 claim.
        for (int d = nope; d < width; d += 2)
        {
            const float pair = float((d-nope)/2);
            float frequency = std::pow(a.rope.base, -2.f * pair / float(a.rope.ropeDim));
            if (a.rope.yarn)
            {
                const float f = std::clamp((pair-a.rope.rampLow)/(a.rope.rampHigh-a.rope.rampLow), 0.f, 1.f);
                frequency = frequency * ((1.f-f) + f/a.rope.factor);
            }
            const float angle = float(a.positions[row]) * frequency;
            const float x = result.words[d], y = result.words[d+1];
            const float c = std::cos(angle), s = -std::sin(angle);
            result.words[d] = std::fma(x,c,-y*s);
            result.words[d+1] = std::fma(x,s,y*c);
            result.allowance[d+1] = result.allowance[d] += 6e-7f * std::abs(angle) * (std::abs(x)+std::abs(y));
        }
        return result;
    }

    /** @brief Enforce the fixed per-channel budget; no fitted scale or candidate-as-reference. */
    inline bool agrees(float actual, const Output &oracle, int d)
    {
        return std::isfinite(actual) && std::abs(actual - oracle.words[d]) <= oracle.allowance[d];
    }
}
