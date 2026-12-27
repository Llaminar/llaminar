/** @file FullVocabularyOracle.h
 * @brief Host calculation of the sampling law without top-k: sorts the candidates and keeps the shortest prefix that reaches top_p.
 * Same integer weights as the device sampler (CUDAFullVocabularySampler.cuh), another way to the nucleus and to the token.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace llaminar2::test
{
struct FullVocabularyVerdict { int token; bool accepted; double probability; };
/** @param proposal Token to verify, or -1 for a plain draw. */
inline FullVocabularyVerdict fullVocabularyOracle(const float *z, int n, float temperature, float topP, int proposal, float accept, float sample)
{
    using Wide = unsigned __int128;
    const auto share = [](Wide total, float f, bool up) {
        int e;
        const Wide k = static_cast<Wide>(std::ldexp(std::frexp(f, &e), 24));
        const int shift = 24 - e;
        if (shift >= 127) return static_cast<Wide>(up);
        const Wide v = total * k;
        return (up ? v + ((Wide(1) << shift) - 1) : v) >> shift;
    };
    std::vector<int> order;
    for (int i = 0; i < n; ++i)
        if (std::isfinite(z[i])) order.push_back(i);
    if (order.empty()) return {-1, false, 0.};
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[a] > z[b]; });
    std::vector<std::uint64_t> kept(n, 0);
    const double inverse = 1. / static_cast<double>(temperature), peak = static_cast<double>(z[order[0]]) * inverse;
    Wide total = 0;
    for (const int i : order)
        total += kept[i] = static_cast<std::uint64_t>(std::rint(std::min(1., std::exp(static_cast<double>(z[i]) * inverse - peak)) * static_cast<double>(1ull << 44)));
    if (topP < 1.f)
    {
        const Wide target = std::max<Wide>(1, share(total, topP, true));
        Wide sum = 0;
        for (const int i : order)
            if (sum >= target) kept[i] = 0;
            else sum += kept[i];
        total = sum;
    }
    const std::uint64_t own = proposal >= 0 ? kept[proposal] : 0;
    const double probability = static_cast<double>(own) / static_cast<double>(static_cast<std::uint64_t>(total));
    if (own && std::min(share(total, accept, false), total - 1) < own) return {proposal, true, probability};
    if (own) kept[proposal] = 0;
    total -= own;
    Wide rest = std::min(share(total, sample, false), total - 1);
    for (int i = 0; i < n; ++i)
    {
        if (rest < kept[i]) return {i, false, probability};
        rest -= kept[i];
    }
    return {-1, false, probability};
}
}
