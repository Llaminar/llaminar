/**
 * @file CoherenceAuditLog.h
 * @brief Per-tensor ring buffer recording coherence state transitions.
 *
 * When LLAMINAR_ASSERTIONS_ACTIVE and LLAMINAR_COHERENCE_AUDIT=1,
 * every call to applyCoherenceOp_() records an entry. The log is
 * dumped automatically when TensorVerification detects a failure.
 *
 * Zero overhead when disabled (no string formatting, no allocation).
 * Out-of-line record/dump implementation lives in CoherenceAuditLog.cpp so
 * callers (including TensorClasses.h) do not transitively parse <chrono>,
 * <thread>, or <iostream>.
 */

#pragma once

#include "CoherenceState.h"
#include "utils/Assertions.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>

namespace llaminar2
{

    struct CoherenceAuditEntry
    {
        TensorCoherenceState from_state = TensorCoherenceState::INVALID;
        TensorCoherenceState to_state = TensorCoherenceState::INVALID;
        CoherenceOp op{};
        const char *caller = nullptr; ///< __builtin_FUNCTION() of the callsite
        uint64_t timestamp_ns = 0;
        uint32_t thread_id = 0;
        bool valid_transition = true;
    };

    class CoherenceAuditLog
    {
    public:
        static constexpr size_t RING_SIZE = 32;

        void record(TensorCoherenceState from, TensorCoherenceState to,
                    CoherenceOp op, const char *caller, bool valid);

        /**
         * @brief Dump the ring buffer to an output stream.
         */
        void dump(std::ostream &os, const char *tensor_name, const void *tensor_ptr) const;

        /**
         * @brief Dump the ring buffer to stderr without requiring callers to include <iostream>.
         */
        void dumpToStderr(const char *tensor_name, const void *tensor_ptr) const;

        size_t count() const { return count_; }

        bool hasTransition(TensorCoherenceState from, TensorCoherenceState to) const
        {
            for (size_t i = 0; i < count_; ++i)
            {
                size_t idx = (head_ - count_ + i) % RING_SIZE;
                if (ring_[idx].from_state == from && ring_[idx].to_state == to)
                    return true;
            }
            return false;
        }

    private:
        std::array<CoherenceAuditEntry, RING_SIZE> ring_{};
        size_t head_ = 0;
        size_t count_ = 0;
    };

} // namespace llaminar2
