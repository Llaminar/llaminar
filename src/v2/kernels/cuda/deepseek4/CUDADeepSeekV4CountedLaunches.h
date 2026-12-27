/**
 * @file CUDADeepSeekV4CountedLaunches.h
 * @brief A serial chain of launches whose grids follow from device counts, sized by one control launch.
 *
 * The committed context of a drafter is a chain of short kernels over the accepted rows. Each used to bring a control launch of its own, which often takes as long
 * as the work behind it. All these grids depend on counts that are final before the first of them, so one control launch in front can size them all.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace llaminar2::deepseek4
{
/** @brief Grid of one launch: ceil(min(*count, kept) * tasks / tasksPerBlock) * tiles blocks, or `fixed` when any row lives. No rows disable the launch. */
struct CUDACountedGrid
{
    const std::int32_t *count = nullptr;
    int capacity = 0;            ///< A larger or negative count is fatal.
    int kept = 0;                ///< Rows that take part at most.
    unsigned tasks = 1, tasksPerBlock = 1, tiles = 1, fixed = 0;
};

class CUDACountedLaunches final
{
public:
    static constexpr std::size_t kMost = 8, kArgumentBytes = 512;

    /**
     * @brief Append one launch behind the earlier ones. Nothing is recorded yet.
     * @param kernel Host handle of the kernel. @p arguments are copied.
     * @throws std::invalid_argument For an incomplete grid or a full chain.
     */
    template <class... Args>
    void add(const void *kernel, const CUDACountedGrid &grid, unsigned threads, std::size_t sharedBytes, const Args &...arguments)
    {
        static_assert((std::is_trivially_copyable_v<Args> && ...) && sizeof...(Args) <= kArguments);
        Launch &to = open(kernel, grid, threads, sharedBytes);
        (put(to, &arguments, sizeof(Args), alignof(Args)), ...);
    }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /**
     * @brief Record the control launch and the chain at the current end of @p exactStream, then start empty.
     * @pre The counts are final there, and no launch of the chain changes them.
     * @throws std::runtime_error Outside an owned capture or when the chain is refused.
     */
    void record(void *exactStream);

private:
    static constexpr std::size_t kArguments = 8;
    struct Launch
    {
        const void *kernel;
        unsigned threads;
        std::size_t sharedBytes, arguments, used;
        std::array<std::size_t, kArguments> offsets;
        alignas(16) std::array<std::byte, kArgumentBytes> bytes;
    };
    Launch &open(const void *kernel, const CUDACountedGrid &grid, unsigned threads, std::size_t sharedBytes);
    static void put(Launch &to, const void *value, std::size_t bytes, std::size_t alignment);

    std::array<Launch, kMost> launches_{};
    std::array<CUDACountedGrid, kMost> grids_{};
    std::size_t size_ = 0;
};
} // namespace llaminar2::deepseek4
