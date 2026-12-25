/**
 * @file CPURetainedTeamBarrier.h
 * @brief Low-latency padded dissemination barrier for retained CPU OpenMP teams.
 *
 * GCC libgomp's centralized `#pragma omp barrier` serializes all workers through
 * one shared atomic counter cache line (~1.81 us on 28 pinned Cascade Lake cores).
 * Inside a retained `OMP_LAYER_PARALLEL` decode team where thread IDs `0..nt-1`
 * are fixed across all participant-local megakernel stages, a cache-line-isolated
 * dissemination barrier (Hensgen, Finkel, Manber 1988) establishes the exact
 * transitive C++20 release/acquire happens-before relation across all `nt`
 * workers in `ceil(log2(nt))` parallel point-to-point hops (~0.78 us on 28 cores,
 * ~0.58 us on 14 cores) with zero `lock` instructions and zero false sharing.
 *
 * Keyed per `(ctx_key, nt)` so concurrent executors or thread-count changes never
 * share or desynchronize per-thread epoch counters. Outside an active
 * @ref RetainedTeamBarrierScope (or when `nt <= 1` or `nt > kMaxThreads`),
 * @ref retainedTeamBarrier() transparently falls back to `#pragma omp barrier`.
 */

#pragma once

#include "../../utils/OpenMPUtils.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <omp.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace llaminar2::cpu
{

    /**
     * @brief Cache-line-isolated dissemination barrier for one fixed `(ctx, nt)` team.
     */
    class CPURetainedTeamBarrier final
    {
    public:
        static constexpr int kMaxThreads = 128;
        static constexpr int kMaxRounds = 7; // 2^7 == 128

        CPURetainedTeamBarrier() noexcept = default;
        CPURetainedTeamBarrier(const CPURetainedTeamBarrier &) = delete;
        CPURetainedTeamBarrier &operator=(const CPURetainedTeamBarrier &) = delete;

        /**
         * @brief Full all-to-all barrier across threads `0..nt-1`.
         *
         * Every thread `tid` increments its own private `thread_epochs_[tid]` and
         * executes `ceil(log2(nt))` release-store / acquire-load hops, guaranteeing
         * full transitive happens-before ordering across all `nt` threads on x86 and ARM64.
         */
        inline void wait(int tid, int nt) noexcept
        {
            if (nt <= 1 || tid < 0 || tid >= nt)
                return;
            const uint32_t target = ++thread_epochs_[tid].epoch;
            // Two parity banks (Hensgen-Finkel-Manber 1988): a fast worker entering
            // barrier `epoch + 1` writes to bank `(epoch + 1) & 1`, never clobbering
            // a slower worker still reading bank `epoch & 1`; no worker can reach
            // `epoch + 2` until every thread has entered `epoch + 1`. Wrap-safe signed
            // difference provides an additional monotonic guarantee across 2^32 epochs.
            PaddedFlag *const bank = flags_[target & 1u];
            for (int r = 0, dist = 1; dist < nt; ++r, dist <<= 1)
            {
                int dst = tid + dist;
                if (dst >= nt)
                    dst -= nt;
                bank[dst * kMaxRounds + r].v.store(target, std::memory_order_release);
                auto &my_flag = bank[tid * kMaxRounds + r].v;
                uint32_t spins = 0u;
                while (static_cast<int32_t>(my_flag.load(std::memory_order_acquire) - target) < 0)
                {
#if defined(__x86_64__) || defined(__i386__)
                    _mm_pause();
#elif defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                    if (__builtin_expect((++spins & 0x3ffffu) == 0u, 0))
                    {
#if defined(__linux__)
                        sched_yield();
#endif
                    }
                }
            }
        }

    private:
        struct alignas(64) PaddedFlag
        {
            std::atomic<uint32_t> v{0u};
        };
        struct alignas(64) ThreadEpoch
        {
            uint32_t epoch{0u};
        };

        alignas(64) PaddedFlag flags_[2][kMaxThreads * kMaxRounds]{};
        alignas(64) ThreadEpoch thread_epochs_[kMaxThreads]{};
    };

    namespace detail
    {
        struct RetainedBarrierRegistry
        {
            static constexpr int kMaxSlots = 128;
            struct Slot
            {
                std::atomic<const void *> ctx{nullptr};
                std::atomic<int> nt{0};
                std::atomic<CPURetainedTeamBarrier *> bar{nullptr};
            };

            Slot slots[kMaxSlots]{};
            std::mutex mu;
            std::unique_ptr<CPURetainedTeamBarrier> owned[kMaxSlots]{};

            CPURetainedTeamBarrier *findOrCreate(const void *ctx_key, int nt) noexcept
            {
                // Fast lock-free scan (slot 0 hits on the first relaxed load in steady state).
                for (int i = 0; i < kMaxSlots; ++i)
                {
                    CPURetainedTeamBarrier *b = slots[i].bar.load(std::memory_order_acquire);
                    if (!b)
                        break;
                    if (slots[i].ctx.load(std::memory_order_relaxed) == ctx_key &&
                        slots[i].nt.load(std::memory_order_relaxed) == nt)
                    {
                        return b;
                    }
                }
                std::lock_guard<std::mutex> lk(mu);
                for (int i = 0; i < kMaxSlots; ++i)
                {
                    CPURetainedTeamBarrier *b = slots[i].bar.load(std::memory_order_relaxed);
                    if (!b)
                    {
                        auto created = std::make_unique<CPURetainedTeamBarrier>();
                        CPURetainedTeamBarrier *raw = created.get();
                        owned[i] = std::move(created);
                        slots[i].ctx.store(ctx_key, std::memory_order_relaxed);
                        slots[i].nt.store(nt, std::memory_order_relaxed);
                        slots[i].bar.store(raw, std::memory_order_release);
                        return raw;
                    }
                    if (slots[i].ctx.load(std::memory_order_relaxed) == ctx_key &&
                        slots[i].nt.load(std::memory_order_relaxed) == nt)
                    {
                        return b;
                    }
                }
                return nullptr;
            }
        };

        inline RetainedBarrierRegistry &retainedBarrierRegistry() noexcept
        {
            static RetainedBarrierRegistry registry;
            return registry;
        }

        inline thread_local CPURetainedTeamBarrier *tl_active_retained_barrier = nullptr;
        inline thread_local const void *tl_active_retained_ctx = nullptr;
        inline thread_local int tl_active_retained_nt = 0;
    } // namespace detail

    /**
     * @brief Bind the calling thread to the low-latency dissemination barrier for `(ctx_key, nt)`
     *        within a top-level retained OpenMP team. Restores prior binding on scope exit.
     */
    class RetainedTeamBarrierScope final
    {
    public:
        explicit RetainedTeamBarrierScope(const void *ctx_key) noexcept
            : prev_bar_(detail::tl_active_retained_barrier),
              prev_ctx_(detail::tl_active_retained_ctx),
              prev_nt_(detail::tl_active_retained_nt)
        {
            if (ctx_key != nullptr &&
                ::llaminar::v2::inLexicalWorkshare() &&
                omp_get_level() == 1)
            {
                const int nt = omp_get_num_threads();
                if (nt > 1 && nt <= CPURetainedTeamBarrier::kMaxThreads)
                {
                    // Reuse any enclosing team's active barrier (e.g. DeviceGraphExecutor's
                    // retained-team scope enclosing RetainedCPU*Stage scopes).
                    if (prev_bar_ != nullptr && prev_nt_ == nt)
                        return;
                    detail::tl_active_retained_barrier =
                        detail::retainedBarrierRegistry().findOrCreate(ctx_key, nt);
                    detail::tl_active_retained_ctx = ctx_key;
                    detail::tl_active_retained_nt = nt;
                    return;
                }
            }
            detail::tl_active_retained_barrier = nullptr;
            detail::tl_active_retained_ctx = nullptr;
            detail::tl_active_retained_nt = 0;
        }

        ~RetainedTeamBarrierScope() noexcept
        {
            detail::tl_active_retained_barrier = prev_bar_;
            detail::tl_active_retained_ctx = prev_ctx_;
            detail::tl_active_retained_nt = prev_nt_;
        }

        RetainedTeamBarrierScope(const RetainedTeamBarrierScope &) = delete;
        RetainedTeamBarrierScope &operator=(const RetainedTeamBarrierScope &) = delete;

    private:
        CPURetainedTeamBarrier *prev_bar_;
        const void *prev_ctx_;
        int prev_nt_;
    };

    /**
     * @brief Full team barrier: uses the active padded dissemination barrier inside
     *        a @ref RetainedTeamBarrierScope, else `#pragma omp barrier`.
     */
    inline void retainedTeamBarrier() noexcept
    {
        if (auto *bar = detail::tl_active_retained_barrier)
        {
            bar->wait(omp_get_thread_num(), detail::tl_active_retained_nt);
            return;
        }
#pragma omp barrier
    }

} // namespace llaminar2::cpu
