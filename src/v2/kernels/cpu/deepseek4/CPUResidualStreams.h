/**
 * @file CPUResidualStreams.h
 * @brief Weighted sums over the residual streams of one row, several elements at a time.
 *
 * A row carries a few streams of @c hidden values each. A read mixes them into one vector; a write updates every stream
 * from all of them and one block output. Elements do not depend on each other, so each vector lane runs the scalar
 * chain of its own element: ascending streams, every product rounded before it is added. The rounding is explicit. A
 * compiler could otherwise fuse a product with its addition, which changes the last bits of the residual.
 */
#pragma once

#include "kernels/cpu/gemm/CPUSerialColumnDot.h"

#include <cstddef>

namespace llaminar2::deepseek4::cpu_streams
{
/** @brief Most residual streams of one row. */
inline constexpr int kMaxStreams = 16;

namespace detail
{
namespace columns = cpu_serial_columns;

/** @brief One element at a time, with the interface of the vector lanes. */
struct Scalar
{
    using F = float;
    static constexpr int lanes = 1;
    static F zero() noexcept { return 0.0f; }
    static F load(const float *x) noexcept { return *x; }
    static F broadcast(const float *x) noexcept { return *x; }
    static void store(float *out, F x) noexcept { *out = x; }
    static F product(F x, F y) noexcept { return columns::detail::product(x, y); }
    template <columns::Step S>
    static F advance(F x, F y, F sum) noexcept { return columns::detail::advance<S>(x, y, sum); }
};

/** @brief Mix whole vectors from element @p d on. @return First element that is left. */
template <class L>
inline int mix(int d, const float *streams, int count, int hidden, const float *weights, float *output) noexcept
{
    typename L::F weight[kMaxStreams];
    for (int j = 0; j < count; ++j) weight[j] = L::broadcast(weights + j);
    for (; d + L::lanes <= hidden; d += L::lanes)
    {
        auto sum = L::zero();
        for (int j = 0; j < count; ++j)
            sum = L::template advance<columns::Step::Separate>(weight[j], L::load(streams + static_cast<std::size_t>(j) * hidden + d), sum);
        L::store(output + d, sum);
    }
    return d;
}

/** @brief Write whole vectors from element @p d on. All streams of a vector are read before the first is written. */
template <class L>
inline int write(int d, const float *streams, int count, int hidden, const float *block, const float *post,
    const float *comb, float *output) noexcept
{
    for (; d + L::lanes <= hidden; d += L::lanes)
    {
        typename L::F in[kMaxStreams];
        for (int j = 0; j < count; ++j) in[j] = L::load(streams + static_cast<std::size_t>(j) * hidden + d);
        const auto added = L::load(block + d);
        for (int k = 0; k < count; ++k)
        {
            auto sum = L::product(L::broadcast(post + k), added);
            for (int j = 0; j < count; ++j)
                sum = L::template advance<columns::Step::Separate>(L::broadcast(comb + j * count + k), in[j], sum);
            L::store(output + static_cast<std::size_t>(k) * hidden + d, sum);
        }
    }
    return d;
}

/** @brief Run @p body with the widest admitted lanes and finish the remaining elements one by one. */
template <class Body>
inline void forLanes(ISALevel isa, Body body) noexcept
{
    int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512) d = body(columns::detail::AVX512{}, d);
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2) d = body(columns::detail::AVX2{}, d);
#endif
    (void)isa;
    (void)body(Scalar{}, d);
}
} // namespace detail

/**
 * @brief `output[d] = sum over j of weights[j] * streams[j][d]`, from zero in ascending j.
 * @param isa Widest instruction set to use. The result does not depend on it.
 * @param streams [count, hidden] values of one row.
 * @param count Streams, at most kMaxStreams.
 * @param hidden Values per stream.
 * @param weights [count] weights.
 * @param output [hidden] result, apart from @p streams.
 */
inline void mix(ISALevel isa, const float *streams, int count, int hidden, const float *weights, float *output) noexcept
{
    detail::forLanes(isa, [&]<class L>(L, int d) { return detail::mix<L>(d, streams, count, hidden, weights, output); });
}

/**
 * @brief `output[k][d] = post[k] * block[d] + sum over j of comb[j][k] * streams[j][d]`, in ascending j.
 * @param isa Widest instruction set to use. The result does not depend on it.
 * @param streams [count, hidden] values of one row.
 * @param count Streams, at most kMaxStreams.
 * @param hidden Values per stream.
 * @param block [hidden] block output.
 * @param post [count] gates of the block output.
 * @param comb [count, count] stream weights, the source stream first.
 * @param output [count, hidden] result. It may be @p streams itself, but not overlap it otherwise.
 */
inline void write(ISALevel isa, const float *streams, int count, int hidden, const float *block, const float *post,
    const float *comb, float *output) noexcept
{
    detail::forLanes(isa, [&]<class L>(L, int d) { return detail::write<L>(d, streams, count, hidden, block, post, comb, output); });
}
} // namespace llaminar2::deepseek4::cpu_streams
