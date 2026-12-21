/**
 * @file CapturedGraphMemoryEstimator.h
 * @brief Canonical admission contract for opaque CUDA/HIP graph storage.
 *
 * Native graph drivers retain internal node and executable metadata outside
 * Llaminar's tensor/workspace arenas. The bytes are not allocator-addressable,
 * but they are physically resident and scale with model layers and retained
 * identities. This estimator makes that otherwise invisible storage an
 * explicit capacity term before expert placement fills the device. Capture
 * compilation fragments are deliberately absent: a retained parent imports
 * those fragments but is one physical executable and therefore pays one
 * resident charge.
 */

#pragma once

#include "backends/GPUGraphMemoryContract.h"
#include "planning/CapturedCUDAArrivalOwnerInventory.h"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    /**
     * @brief Physical native-executable inventory retained by one GPU runner.
     *
     * A heterogeneous forward may be recorded as many child compilation
     * fragments, but @c retained_parent composition exposes one executable to
     * inference. Only executable owners belong here. Semantic MTP branch
     * descriptors, graph-recording children, and host ticket programs are not
     * resident executables and cannot be smuggled into either population.
     */
    struct CapturedGraphExecutableInventory
    {
        /** Complete forward identities retained in each topology variant. */
        std::size_t model_graph_identity_count = 0u;
        /** Simultaneously resident snapshot/launch-topology variants. */
        std::size_t model_graph_topology_variant_count = 0u;
        /** Retained helper/control executables outside complete forwards. */
        std::size_t auxiliary_executable_count = 0u;
        /** Separately certified flat helpers; excluded from the general count. */
        std::size_t bounded_helper_executable_count = 0u;
        /** Tiny 1-to-6-node flat helpers subset of bounded_helper_executable_count (shared 2 MiB CUDA slabs). */
        std::size_t bounded_micro_helper_executable_count = 0u;
        /** Capture-enforced <=448-node persistent megakernel subset of general slots. */
        std::size_t bounded_megakernel_executable_count = 0u;
        /** Additional pool geometry, included only on a CUDA owner of this family. */
        CapturedCUDAArrivalOwnerInventory cuda_arrival_owners;

        /**
         * @brief Return whether the declaration has one unambiguous shape.
         *
         * Complete graph identities and topology variants must either both be
         * zero or both be positive. Auxiliary-only inventories remain valid
         * for controller-only runners.
         */
        [[nodiscard]] bool valid() const noexcept
        {
            return (model_graph_identity_count == 0u) ==
                   (model_graph_topology_variant_count == 0u);
        }

        /** @brief Construct the conventional one-executable-per-graph layout. */
        [[nodiscard]] static CapturedGraphExecutableInventory monolithic(
            std::size_t model_graph_identities,
            std::size_t auxiliary_native_executables = 0u) noexcept
        {
            return {
                .model_graph_identity_count = model_graph_identities,
                .model_graph_topology_variant_count =
                    model_graph_identities == 0u ? 0u : 1u,
                .auxiliary_executable_count =
                    auxiliary_native_executables,
            };
        }

        /**
         * @brief Return the checked number of physical executable owners.
         * @throws std::overflow_error when the declared inventory cannot be
         *         represented by @c size_t.
         */
        [[nodiscard]] std::size_t residentExecutableCount() const
        {
            if (!valid())
            {
                throw std::invalid_argument(
                    "Captured graph executable inventory has mismatched graph identities and topology variants");
            }
            if (model_graph_identity_count != 0u &&
                model_graph_topology_variant_count >
                    std::numeric_limits<std::size_t>::max() /
                        model_graph_identity_count)
            {
                throw std::overflow_error(
                    "Captured graph model topology variant count overflows size_t");
            }
            const std::size_t model_executables =
                model_graph_identity_count *
                model_graph_topology_variant_count;
            if (auxiliary_executable_count >
                std::numeric_limits<std::size_t>::max() -
                    model_executables)
            {
                throw std::overflow_error(
                    "Captured graph total resident executable count overflows size_t");
            }
            const auto general = model_executables + auxiliary_executable_count;
            if (bounded_helper_executable_count >
                std::numeric_limits<std::size_t>::max() - general)
                throw std::overflow_error(
                    "Captured graph bounded-helper owner count overflows size_t");
            return general + bounded_helper_executable_count;
        }
    };

    /**
     * @brief Diagnostic-only capture compilation topology.
     *
     * This type intentionally has no byte-estimation API. It lets setup and
     * tests describe why a heterogeneous graph takes longer to record without
     * allowing compilation fragments to become a second VRAM authority.
     */
    struct CapturedGraphCompilationInventory
    {
        /** Logical complete graph identities compiled per topology variant. */
        std::size_t model_graph_identity_count = 0u;
        /** Simultaneously retained topology variants. */
        std::size_t model_graph_topology_variant_count = 0u;
        /** Capturable child units recorded before composing each parent. */
        std::size_t compilation_units_per_model_graph = 0u;

        /** @return Whether every zero/non-zero relationship is unambiguous. */
        [[nodiscard]] bool valid() const noexcept
        {
            const bool empty = model_graph_identity_count == 0u;
            return empty
                       ? model_graph_topology_variant_count == 0u &&
                             compilation_units_per_model_graph == 0u
                       : model_graph_topology_variant_count != 0u &&
                             compilation_units_per_model_graph != 0u;
        }
    };

    namespace captured_graph_memory_detail
    {
        /** @brief Checked product used by the opaque-driver memory BOM. */
        [[nodiscard]] inline std::size_t checkedMultiply(
            std::size_t lhs,
            std::size_t rhs,
            const char *description)
        {
            if (lhs != 0u &&
                rhs > std::numeric_limits<std::size_t>::max() / lhs)
            {
                throw std::overflow_error(description);
            }
            return lhs * rhs;
        }

    } // namespace captured_graph_memory_detail

    /**
     * @brief Reserve driver bytes for an exact physical executable inventory.
     * @param device Exact CUDA or ROCm device owning the executables.
     * @param inventory Complete resident executable family.
     * @return Checked backend-certified byte reservation.
     * @throws std::invalid_argument for a non-GPU device or invalid inventory.
     * @throws std::overflow_error when the result exceeds size_t.
     *
     * The driver owns opaque pooled storage, so Llaminar cannot allocate or
     * attribute exact bytes to one graph object. The backend-certified slot
     * unit and the exact resident slot inventory therefore produce one family
     * reservation. Runtime capture records each positive pool-growth event for
     * evidence, and certification compares their aggregate with this result.
     */
    [[nodiscard]] inline std::size_t
    estimateCapturedGraphExecutableBytes(
        DeviceId device,
        const CapturedGraphExecutableInventory &inventory)
    {
        if (!inventory.valid())
        {
            throw std::invalid_argument(
                "Captured graph executable inventory has mismatched graph identities and topology variants");
        }
        const auto total_count = inventory.residentExecutableCount();
        const auto general_pool_count = total_count - inventory.bounded_helper_executable_count;
        if (inventory.bounded_megakernel_executable_count > general_pool_count)
            throw std::invalid_argument("Bounded megakernel executable census exceeds its general executable slots");
        if (inventory.bounded_micro_helper_executable_count > inventory.bounded_helper_executable_count)
            throw std::invalid_argument("Bounded micro-helper executable census exceeds its helper executable slots");
        if (device.is_cuda() && inventory.cuda_arrival_owners.ownerCount() > general_pool_count)
            throw std::invalid_argument("CUDA arrival executable census exceeds its base executable slots");
        const auto general_count = general_pool_count - inventory.bounded_megakernel_executable_count;
        const auto general_bytes = captured_graph_memory_detail::checkedMultiply(
            general_count,
            GPUGraphMemoryContract::reservationBytesPerExecutable(device),
            "Captured graph resident memory reservation overflows size_t");
        const auto megakernel_bytes = captured_graph_memory_detail::checkedMultiply(
            inventory.bounded_megakernel_executable_count,
            GPUGraphMemoryContract::reservationBytesPerExecutable(
                device, GPUGraphExecutableClass::BoundedMegakernel),
            "Captured graph megakernel memory reservation overflows size_t");
        const auto full_helper_count =
            inventory.bounded_helper_executable_count - inventory.bounded_micro_helper_executable_count;
        const auto full_helper_bytes = captured_graph_memory_detail::checkedMultiply(
            full_helper_count,
            GPUGraphMemoryContract::reservationBytesPerExecutable(
                device, GPUGraphExecutableClass::BoundedFlatHelper),
            "Captured graph helper memory reservation overflows size_t");
        // Tiny 1-to-6-node flat helpers share the backend's 2 MiB flat-helper pool slabs
        // (measured 1.0 MiB aggregate across all flat helpers on sm_86 and 0 B device-pool
        // growth on HIP where graphs live in host RAM); 256 KiB/slot preserves >20x aggregate
        // headroom over observed driver pool growth on both CUDA and ROCm.
        constexpr std::size_t kBoundedMicroHelperReservationBytes = 256ULL * 1024ULL;
        const auto micro_helper_bytes = captured_graph_memory_detail::checkedMultiply(
            inventory.bounded_micro_helper_executable_count,
            (device.is_cuda() || device.is_rocm())
                ? kBoundedMicroHelperReservationBytes
                : GPUGraphMemoryContract::reservationBytesPerExecutable(
                      device, GPUGraphExecutableClass::BoundedFlatHelper),
            "Captured graph micro-helper memory reservation overflows size_t");
        if (micro_helper_bytes > std::numeric_limits<std::size_t>::max() - full_helper_bytes)
            throw std::overflow_error(
                "Captured graph helper family memory reservation overflows size_t");
        const auto helper_bytes = full_helper_bytes + micro_helper_bytes;
        if (megakernel_bytes > std::numeric_limits<std::size_t>::max() - general_bytes)
            throw std::overflow_error(
                "Captured graph family memory reservation overflows size_t");
        const auto general_and_mega_bytes = general_bytes + megakernel_bytes;
        if (helper_bytes > std::numeric_limits<std::size_t>::max() - general_and_mega_bytes)
            throw std::overflow_error(
                "Captured graph family memory reservation overflows size_t");
        const auto base_bytes = general_and_mega_bytes + helper_bytes;
        const auto arrival_bytes = device.is_cuda() ? inventory.cuda_arrival_owners.reservationBytes() : 0u;
        if (arrival_bytes > std::numeric_limits<std::size_t>::max() - base_bytes)
            throw std::overflow_error("Captured graph family with CUDA arrivals overflows size_t");
        return base_bytes + arrival_bytes;
    }

    /**
     * @brief Estimate persistent native-driver bytes for retained executables.
     * @param device Exact CUDA or ROCm device owning the executables.
     * @param executable_count Simultaneously retained graph identities.
     * @return Checked conservative byte envelope.
     * @throws std::invalid_argument for non-positive model geometry.
     * @throws std::overflow_error when the result exceeds size_t.
     */
    [[nodiscard]] inline std::size_t
    estimateCapturedGraphExecutableBytes(
        DeviceId device,
        std::size_t executable_count)
    {
        return estimateCapturedGraphExecutableBytes(
            device,
            CapturedGraphExecutableInventory::monolithic(executable_count));
    }
} // namespace llaminar2
