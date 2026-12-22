/**
 * @file CPUNativeOrderedPartitionPlan.cpp
 * @brief Cold, fatal reporters for rejected superblock walks and ordered plans.
 *
 * Kept out of line so the kernel headers that admit walks and plans carry no
 * logging or stream dependency. LLAMINAR_UNREACHABLE is always active; it
 * throws, and these functions are noexcept, so a rejection terminates the
 * process in Release as well as Integration. An inadmissible range is a
 * broken invariant, never a recoverable request: entering the walk could
 * stop advancing or overflow the kernels' int partition arithmetic.
 */
#include "CPUNativeOrderedPartitionPlan.h"

#include <cstdio>
#include <cstdlib>

namespace llaminar2::cpu::native_quantised {
void failSuperblockWalk(int first, int last, std::size_t blocks, std::size_t phase) noexcept {
    std::fprintf(stderr,
                 "ASSERTION FAILED: Invalid CPU superblock walk range: first=%d last=%d blocks=%zu phase=%zu "
                 "(requires 0 <= first <= last <= blocks <= INT_MAX and phase < 8) at %s:%d\n",
                 first, last, blocks, phase, __FILE__, __LINE__);
    std::fflush(stderr);
    std::abort();
}

void failOrderedPartitionPlan(int begin, int end, int partitions, std::int64_t width) noexcept {
    // Report the exact widest intermediate the kernels would form, in int64.
    const std::int64_t extent = partitions > 0 && width >= 0 ? std::int64_t(partitions) * width : -1;
    const std::int64_t end_plus = extent < 0 ? extent : std::int64_t(begin) + extent;
    std::fprintf(stderr,
                 "ASSERTION FAILED: Invalid CPU ordered partition plan: ordered partition geometry exceeds int "
                 "partition arithmetic or does not cover its range: begin=%d end=%d partitions=%d width=%lld "
                 "partitions*width=%lld begin+partitions*width=%lld "
                 "(requires partitions >= 1, width >= 0, partitions*width >= end-begin and "
                 "begin+partitions*width <= INT_MAX) at %s:%d\n",
                 begin, end, partitions, static_cast<long long>(width), static_cast<long long>(extent),
                 static_cast<long long>(end_plus), __FILE__, __LINE__);
    std::fflush(stderr);
    std::abort();
}
}
