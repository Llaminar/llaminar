/**
 * @file CPUPagedRows.h
 * @brief The rows of one page section of a request, addressed by number.
 *
 * Models that keep attention state of their own beside K and V, or instead of
 * them, store it in the serving pages too. Their kernels read rows in any order
 * and write the rows of the running step themselves. The object borrows the
 * frames of a prepared step; several threads may use one object.
 */
#pragma once

#include <cstddef>
#include <stdexcept>

namespace llaminar2
{
class CPUPagedRows final
{
public:
    CPUPagedRows() = default;
    /**
     * @param frames Address of the frame of every page, in token order.
     * @param offset Where the first row of the section starts in a frame.
     * @param row_bytes Size of one row.
     * @param rows_per_page Rows of a full page.
     * @param rows Rows that exist once the step is complete.
     * @param fresh The first of them that the step writes.
     */
    CPUPagedRows(std::byte *const *frames, std::size_t offset, std::size_t row_bytes, int rows_per_page,
        int rows, int fresh) noexcept
        : frames_(frames), offset_(offset), row_bytes_(row_bytes),
          rows_per_page_(static_cast<unsigned>(rows_per_page)), rows_(rows), fresh_(fresh) {}

    /** @return The same rows, seen as a part of each: @p bytes bytes from @p offset on. */
    CPUPagedRows part(std::size_t offset, std::size_t bytes) const
    {
        if (offset + bytes > row_bytes_) throw std::out_of_range("A row part lies inside its row");
        auto rows = *this;
        rows.offset_ += offset;
        return rows;
    }
    /** @return All rows, those of the running step included. */
    int rows() const noexcept { return rows_; }
    /** @return The first row that the running step writes. */
    int firstFresh() const noexcept { return fresh_; }
    std::size_t rowBytes() const noexcept { return row_bytes_; }
    /** @return Address of a row below rows(). */
    const std::byte *operator()(int row) const noexcept { return at(row); }
    /** @return Rows from @p row on that follow each other in memory, @p row included. */
    int run(int row) const noexcept
    {
        const auto left = rows_per_page_ - static_cast<unsigned>(row) % rows_per_page_;
        return static_cast<int>(left) < rows_ - row ? static_cast<int>(left) : rows_ - row;
    }
    /** @return Memory of a row that the running step writes. */
    std::byte *fresh(int row) const
    {
        if (row < fresh_ || row >= rows_)
            throw std::out_of_range("A step writes only its own rows");
        return at(row);
    }

private:
    std::byte *at(int row) const noexcept
    {
        const auto number = static_cast<unsigned>(row);
        return frames_[number / rows_per_page_] + offset_ + (number % rows_per_page_) * row_bytes_;
    }
    std::byte *const *frames_ = nullptr;
    std::size_t offset_ = 0, row_bytes_ = 0;
    unsigned rows_per_page_ = 1;
    int rows_ = 0, fresh_ = 0;
};
} // namespace llaminar2
