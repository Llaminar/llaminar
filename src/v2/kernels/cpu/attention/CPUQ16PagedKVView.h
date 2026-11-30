/**
 * @file CPUQ16PagedKVView.h
 * @brief Codebook-native Q16_1 operands backed by one live CPU page-table snapshot.
 *
 * Arithmetic consumes the same block as a ring address would provide. Paging
 * changes only logical-row translation; it does not allocate a pointer table,
 * decode the stored values to FP32, or change reduction boundaries.
 */
#pragma once

#include "CPUFP32PagedKVView.h"
#include "tensors/BlockStructures.h"

namespace llaminar2
{
/** @brief Checked codec binding to an original CPU view retained by the caller. */
class CPUQ16PagedKVView final
{
public:
    /** @brief Require Q16_1 and native head/block geometry before decoding any row. */
    explicit CPUQ16PagedKVView(const CPUNativePagedKVView &pages)
        : pages_(pages), head_(Q16KVBlockLayout::forHead(pages.dimension())),
          bank_row_bytes_(head_.headBytes() * static_cast<std::size_t>(pages.heads())),
          block_bytes_(q16_block_size_bytes(head_.blockSize()))
    {
        if (pages.format() != KVStorageFormat::Q16_1 || !head_.wholeHeadBlocks() ||
            pages.stride_ != 2 * bank_row_bytes_)
            throw std::invalid_argument("Packed Q16 attention requires its own admitted Q16_1 view");
    }

    /** @return Native head/block encoding used by the shared Q16 attention program. */
    const Q16KVBlockLayout &headLayout() const noexcept { return head_; }

    /** @return Original logical page view, retained by the caller through this operation. */
    const CPUNativePagedKVView &pages() const noexcept { return pages_; }

    /**
     * @brief Address a native K or V block after invocation admission.
     * @param row Logical token (oldest first), within the live view.
     * @param head Admitted local KV head index.
     * @param index Block index within one head.
     * @param value Select the value bank, otherwise key.
     * @return Byte address of the codec block inside the original frame.
     */
    const std::uint8_t *block(int row, int head, std::size_t index, bool value) const
    {
        const auto page = static_cast<std::size_t>(row / pages_.pageTokens());
        const auto local_row = static_cast<std::size_t>(row % pages_.pageTokens());
        const auto bank = pages_.pageBank(page);
        const auto offset = (2 * local_row + static_cast<std::size_t>(value)) * bank_row_bytes_ +
            static_cast<std::size_t>(head) * head_.headBytes() + index * block_bytes_;
        return reinterpret_cast<const std::uint8_t *>(bank.data() + offset);
    }

private:
    const CPUNativePagedKVView &pages_;
    Q16KVBlockLayout head_;
    std::size_t bank_row_bytes_;
    std::size_t block_bytes_;
};
} // namespace llaminar2
