/**
 * @file PrefillMInvariantScope.h
 * @brief Typed operator scope for M-invariant fixed-order FP32 prefill GEMM.
 *
 * cuBLAS is allowed to choose its kernel, tiling and split-K reduction for
 * each shape. A single logical row of a padded prefill bucket therefore can
 * be accumulated in a different order when the physical bucket width (M)
 * changes, which turns chunk-size (bucket width) into FP32 output bytes for a
 * matrix whose per-row mathematics are identical. Stage operators that need
 * chunk-size-invariant arithmetic must opt in through a typed operator policy
 * (GEMMStage::Params::PrefillProjectionArithmetic), never through stage names
 * or shape heuristics, and this scope is the recorder-local authority that
 * tells the prepared floating kernel to use its existing fixed-order batched
 * FP32 projection body (the same stride-256 tree used by serial decode),
 * which is identical per row for every M.
 *
 * The scope is thread-local recording metadata: it never switches the global
 * cuBLAS math mode, never touches decode/MTP/other GEMMs, and never creates a
 * new kernel launch. Destruction restores the enclosing policy.
 */
#pragma once

#include <cstddef>

namespace llaminar2
{
    /** @brief RAII token that selects the M-invariant fixed-order FP32 prefill body. */
    class PrefillMInvariantScope final
    {
    public:
        PrefillMInvariantScope() : previous_(current_)
        {
            current_ = this;
        }

        ~PrefillMInvariantScope()
        {
            if (current_ != this)
                std::terminate();
            current_ = previous_;
        }

        PrefillMInvariantScope(const PrefillMInvariantScope &) = delete;
        PrefillMInvariantScope &operator=(const PrefillMInvariantScope &) = delete;

        /** @return Whether an enclosing typed operator policy is active on this thread. */
        [[nodiscard]] static bool active() noexcept { return current_ != nullptr; }

    private:
        PrefillMInvariantScope *previous_;
        inline static thread_local PrefillMInvariantScope *current_ = nullptr;
    };
} // namespace llaminar2
