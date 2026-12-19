/**
 * @file CoherenceAuditLog.cpp
 * @brief Out-of-line timestamping and formatting for llaminar2::CoherenceAuditLog.
 */

#include "tensors/CoherenceAuditLog.h"

#include <chrono>
#include <functional>
#include <iostream>
#include <ostream>
#include <thread>

namespace llaminar2
{

    void CoherenceAuditLog::record(TensorCoherenceState from, TensorCoherenceState to,
                                   CoherenceOp op, const char *caller, bool valid)
    {
        auto &e = ring_[head_ % RING_SIZE];
        e.from_state = from;
        e.to_state = to;
        e.op = op;
        e.caller = caller;
        e.timestamp_ns = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        e.thread_id = static_cast<uint32_t>(
            std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xFFFFFFFF);
        e.valid_transition = valid;
        ++head_;
        if (count_ < RING_SIZE)
            ++count_;
    }

    void CoherenceAuditLog::dump(std::ostream &os, const char *tensor_name, const void *tensor_ptr) const
    {
        os << "\n[COHERENCE_AUDIT] Tensor '" << (tensor_name ? tensor_name : "<unnamed>")
           << "' (" << tensor_ptr << ") — last " << count_ << " transitions:\n";

        uint64_t base_ts = 0;
        if (count_ > 0)
        {
            size_t oldest = (head_ >= count_) ? (head_ - count_) : 0;
            base_ts = ring_[oldest % RING_SIZE].timestamp_ns;
        }

        for (size_t i = 0; i < count_; ++i)
        {
            size_t idx = (head_ - count_ + i) % RING_SIZE;
            const auto &e = ring_[idx];
            double rel_ms = static_cast<double>(e.timestamp_ns - base_ts) / 1e6;
            os << "  #" << i
               << "  " << to_string(e.from_state) << " -> " << to_string(e.to_state)
               << "  op=" << to_string(e.op)
               << "  caller=" << (e.caller ? e.caller : "?")
               << "  t=+" << rel_ms << "ms"
               << "  tid=0x" << std::hex << e.thread_id << std::dec;
            if (!e.valid_transition)
                os << "  *** INVALID ***";
            os << "\n";
        }
    }

    void CoherenceAuditLog::dumpToStderr(const char *tensor_name, const void *tensor_ptr) const
    {
        dump(std::cerr, tensor_name, tensor_ptr);
    }

} // namespace llaminar2
