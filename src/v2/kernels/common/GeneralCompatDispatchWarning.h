#pragma once

/**
 * @file GeneralCompatDispatchWarning.h
 * @brief Canonical, unmistakable `LOG_WARN` emission for every CUDA and ROCm
 *        `GeneralCompat` / `ShardGen` / slow-compatibility-layer kernel dispatch.
 *
 * Every GPU megakernel launcher that falls through from compile-time specialized
 * codebook shards to an all-codebook compatibility kernel (`GeneralCompat`,
 * `ShardGen`, or dynamic slow compatibility-layer entry) MUST call
 * `llaminar2::kernels::warnGeneralCompatDispatch(...)` at prepare/admission time.
 *
 * Why a shared keyed registry instead of `static std::atomic<bool> warned{false}`:
 * - A process-global single boolean silently suppressed later devices (`CUDA:1`,
 *   `ROCm:1..3`), later layers with different codebook combinations, and distinct
 *   demotion reasons (e.g. `codebook_or_shape` vs `low_occupancy_demotion`).
 * - Deduplicating on `(kernel_family, device, codebook_signature, reason)` emits
 *   exactly one loud `[PERFORMANCE WARNING][GeneralCompat][<family>]` line per
 *   distinct failure mode while avoiding 48x identical-layer spam.
 * - Host-only (called during graph prepare/admission, never inside captured
 *   execution or device code), thread-safe across parallel multi-GPU setup.
 */

#include "utils/Logger.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>

namespace llaminar2::kernels
{
    /** @brief Deduplication key for a `GeneralCompat` / `ShardGen` dispatch warning. */
    struct GeneralCompatWarningKey
    {
        std::string kernel_family;
        std::string device;
        std::string codebook_signature;
        std::string reason;

        bool operator==(const GeneralCompatWarningKey &other) const noexcept
        {
            return kernel_family == other.kernel_family &&
                   device == other.device &&
                   codebook_signature == other.codebook_signature &&
                   reason == other.reason;
        }
    };

    /** @brief Hash functor for `GeneralCompatWarningKey`. */
    struct GeneralCompatWarningKeyHash
    {
        std::size_t operator()(const GeneralCompatWarningKey &key) const noexcept
        {
            const std::hash<std::string> h;
            std::size_t seed = h(key.kernel_family);
            auto combine = [&](const std::string &field) noexcept {
                seed ^= h(field) + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
            };
            combine(key.device);
            combine(key.codebook_signature);
            combine(key.reason);
            return seed;
        }
    };

    namespace detail
    {
        struct GeneralCompatWarningRegistry
        {
            std::mutex mutex;
            std::unordered_set<GeneralCompatWarningKey, GeneralCompatWarningKeyHash> emitted;
        };

        /** @brief Process-wide registry shared across all TUs in the binary/DSO. */
        inline GeneralCompatWarningRegistry &generalCompatWarningRegistry() noexcept
        {
            static GeneralCompatWarningRegistry *registry = new GeneralCompatWarningRegistry();
            return *registry;
        }
    } // namespace detail

    /** @brief Format a backend + ordinal device label (e.g. `"ROCm:0"`, `"CUDA:1"`). */
    inline std::string formatCompatDeviceLabel(std::string_view backend, int ordinal)
    {
        std::string out(backend);
        out.push_back(':');
        out += std::to_string(ordinal);
        return out;
    }

    /** @brief Format a 64-bit codebook bitmask as lowercase `"0x..."`. */
    inline std::string formatCompatHexMask(std::uint64_t mask)
    {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(mask));
        return std::string(buf);
    }

    /**
     * @brief Emit an unmistakable `[PERFORMANCE WARNING][GeneralCompat]` `LOG_WARN`
     *        once per unique `(kernel_family, device, codebook_signature, reason)`.
     *
     * @param kernel_family      Canonical kernel family name (e.g. `"ROCmGroupedVerifierGDN"`).
     * @param device             Device label (e.g. `"CUDA:0"`, `"ROCm:2"`).
     * @param codebook_signature Compact codebook/mask signature identifying the weight mix.
     * @param reason             Why the specialized path was not taken (e.g. `"codebook_or_shape"`,
     *                           `"low_occupancy_demotion"`).
     * @param details            Optional extra diagnostic fields (shape/policy/grid info).
     * @return `true` if the warning was emitted (first occurrence for this 4-tuple),
     *         `false` if this exact 4-tuple was already warned.
     */
    inline bool warnGeneralCompatDispatch(
        std::string_view kernel_family,
        std::string_view device,
        std::string_view codebook_signature,
        std::string_view reason = "codebook_or_shape",
        std::string_view details = {})
    {
        GeneralCompatWarningKey key{
            std::string(kernel_family),
            std::string(device),
            std::string(codebook_signature),
            std::string(reason)};
        bool inserted = false;
        {
            auto &registry = detail::generalCompatWarningRegistry();
            std::lock_guard<std::mutex> lock(registry.mutex);
            inserted = registry.emitted.emplace(key).second;
        }
        if (inserted)
        {
            LOG_WARN("[PERFORMANCE WARNING][GeneralCompat][" << key.kernel_family
                     << "] Dispatching slow compatibility-layer kernel on " << key.device
                     << " (reason=" << key.reason
                     << ", codebooks=" << key.codebook_signature
                     << (details.empty() ? "" : (", " + std::string(details)))
                     << "). Add a compile-time specialized kernel/shard for production performance.");
        }
        return inserted;
    }

    /** @brief Clear the deduplication registry (unit tests only). */
    inline void resetGeneralCompatDispatchWarningsForTest() noexcept
    {
        auto &registry = detail::generalCompatWarningRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.emitted.clear();
    }

    /** @brief Return the number of distinct warned 4-tuples recorded so far (unit tests only). */
    inline std::size_t generalCompatDispatchWarningCountForTest() noexcept
    {
        auto &registry = detail::generalCompatWarningRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        return registry.emitted.size();
    }
} // namespace llaminar2::kernels
