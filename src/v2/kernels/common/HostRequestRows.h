/**
 * @file HostRequestRows.h
 * @brief Where the rows of each request stand in the flat row list of a CPU stage.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
    /**
     * @brief Rows of several requests in one list.
     *
     * With a stride every request owns the same number of physical rows, and those after its live ones are padding.
     * Without one the live rows follow each other. A serving verifier uses that: its requests have different numbers of
     * drafts, and a padding row would cost as much as a real one.
     */
    class HostRequestRows
    {
    public:
        /**
         * @brief Describe the rows of a call.
         * @param total Physical rows of the list.
         * @param stride Physical rows of each request, or 0 if the live rows follow each other.
         * @param live Live rows of each request.
         * @return False if the numbers contradict each other.
         */
        [[nodiscard]] bool assign(int total, int stride, std::span<const int> live)
        {
            first_.clear();
            live_.assign(live.begin(), live.end());
            stride_ = stride;
            width_ = 0;
            std::int64_t next = 0;
            for (const int rows : live_)
            {
                if (rows < 0 || stride < 0 || (stride > 0 && rows > stride)) return false;
                first_.push_back(static_cast<int>(next));
                next += stride > 0 ? stride : rows;
                width_ = std::max(width_, stride > 0 ? stride : rows);
                if (next > total) return false;
            }
            return !live_.empty() && width_ > 0 && next == total;
        }

        [[nodiscard]] int requests() const noexcept { return static_cast<int>(live_.size()); }
        [[nodiscard]] int first(int request) const { return first_[static_cast<std::size_t>(request)]; }
        [[nodiscard]] int live(int request) const { return live_[static_cast<std::size_t>(request)]; }
        /** @return Physical rows of the request, with its padding. */
        [[nodiscard]] int extent(int request) const { return stride_ > 0 ? stride_ : live(request); }
        /** @return The largest number of physical rows of a request. */
        [[nodiscard]] int width() const noexcept { return width_; }
        [[nodiscard]] bool strided() const noexcept { return stride_ > 0; }
        /** @return The request that owns a physical row. */
        [[nodiscard]] int requestOf(int row) const
        {
            if (stride_ > 0) return row / stride_;
            // A request without rows starts where the next one starts, so the last of them owns the row.
            return static_cast<int>(std::upper_bound(first_.begin(), first_.end(), row) - first_.begin()) - 1;
        }

    private:
        std::vector<int> first_, live_;
        int stride_ = 0, width_ = 0;
    };
} // namespace llaminar2
