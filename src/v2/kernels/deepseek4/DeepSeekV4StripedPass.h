#pragma once
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"
namespace llaminar2::deepseek4 {
    /** @brief Keep complete eight-query score tiles between passes, including
     * the two four-query subtiles in a joined CTA pair. Only the last tile
     * may be partial. A late chunk with 1..7 rows still needs one pass.
     * @pre At least eight score rows are admitted when striping is enabled.
     */
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr unsigned stripedBatch(const ShortlistStripe &stripe, unsigned passRows) {
        const unsigned tileRows = passRows < 8u ? 8u : passRows & ~7u;
        return stripe.local < tileRows ? stripe.local : tileRows;
    }
}
