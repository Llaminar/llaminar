/**
 * @file GPUGraphMemoryContract.h
 * @brief Shared admission and runtime-attestation policy for native GPU graphs.
 *
 * CUDA and HIP retain native graph storage in backend-owned pools. A memory
 * sample around one instantiation observes growth of that shared pool, not
 * bytes attributable to the executable being instantiated: one graph can grow
 * the pool for several later graphs, which then report zero. Planning must
 * therefore reserve the complete retained family, and runtime certification
 * must never compare one pool-growth event with one executable slot.
 */

#pragma once

#include "DeviceId.h"
#include "PhysicalMemoryBacking.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    /**
     * @brief What a setup-time free-memory delta around instantiation measures.
     *
     * On a discrete GPU the delta is this device's pool growth. On an
     * integrated GPU (shared system memory, e.g. GB10) the device free-memory
     * query is system-wide: any concurrent host or process allocation lands in
     * the same delta, so it cannot be attributed to the graph. Callers derive
     * the scope from the physical-memory authority's backing of the device.
     */
    enum class GPUGraphMemoryObservationScope : std::uint8_t
    {
        DevicePool,
        SystemWide,
    };

    /** @brief Accumulated setup-only pool growth of one graph family, with its scope. */
    struct GPUGraphMemoryGrowth
    {
        std::size_t bytes = 0;
        GPUGraphMemoryObservationScope scope = GPUGraphMemoryObservationScope::DevicePool;

        /**
         * @brief Add one executable's observation; any system-wide member makes
         *        the whole family system-wide.
         * @throws std::overflow_error When the byte sum overflows.
         */
        void add(std::size_t observed, GPUGraphMemoryObservationScope observed_scope)
        {
            if (observed > std::numeric_limits<std::size_t>::max() - bytes)
                throw std::overflow_error("Native graph family growth overflow");
            bytes += observed;
            if (observed_scope == GPUGraphMemoryObservationScope::SystemWide)
                scope = observed_scope;
        }
    };

    /** @brief Certified physical shape, independent of a graph's semantic role. */
    enum class GPUGraphExecutableClass
    {
        General, ///< Complete forwards, nested parents, and unbounded auxiliaries.
        BoundedFlatHelper, ///< At most 64 flat kernel/copy/memset nodes; no control or child nodes.
        BoundedMegakernel, ///< At most 512 native nodes (persistent megakernel forwards & 1L sidecars).
    };

    /**
     * @brief Canonical opaque-driver pool contract for native graph families.
     *
     * The values are backend certification units, not anonymous safety margins.
     * CUDA graph-pool growth has been observed in 2 MiB slabs. The canonical
     * 3,050-node production-checkpoint certificate consumes eleven slabs on a
     * cold CUDA process; HIP graphs from one through 3,050 nodes consume one
     * two-MiB slab. A separate 128-owner/64-kernel flat-helper certificate fits
     * two MiB per owner on both backends (including cold and warm lifetimes).
     * The declaration must pass a native node-kind/count check before receiving
     * this smaller class; sidecars and control graphs are not small by name.
     * @ref PhysicalMemoryAuthority reserves the class-specific complete family
     * before model placement. Runtime capture records
     * individual pool-growth deltas as evidence; a complete-family certificate
     * compares their aggregate with the family reservation. A future driver or
     * larger family must extend that certificate instead of drawing from model
     * capacity owned by another BOM line.
     */
    class GPUGraphMemoryContract final
    {
    public:
        /** Native-node ceiling certified by the complete small-helper family. */
        static constexpr std::size_t kBoundedFlatHelperMaxNodes = 64u;
        /** Both backends certify 128 retained 64-node helpers within this unit. */
        static constexpr std::size_t kBoundedFlatHelperReservationBytes =
            2ULL * 1024ULL * 1024ULL;
        /** Native-node ceiling certified by the persistent megakernel family. */
        static constexpr std::size_t kBoundedMegakernelMaxNodes = 448u;
        /** Cold sm_86 CUDA measured exactly 4.00 MiB/graph (2 slabs) across all 32 QFN megakernel graphs (328-411 nodes). */
        static constexpr std::size_t kCUDABoundedMegakernelReservationBytes =
            4ULL * 1024ULL * 1024ULL;

        /**
         * @brief Validate a typed class and return its bounded-shape obligation.
         * @throws std::invalid_argument for an unknown enum value.
         */
        [[nodiscard]] static bool requiresBoundedFlatShape(
            GPUGraphExecutableClass executable_class)
        {
            switch (executable_class)
            {
            case GPUGraphExecutableClass::General:
            case GPUGraphExecutableClass::BoundedMegakernel:
                return false;
            case GPUGraphExecutableClass::BoundedFlatHelper:
                return true;
            }
            throw std::invalid_argument("Unknown GPU graph executable memory class");
        }

        /** @brief Return the capture-enforced native node ceiling, or 0 if unbounded. */
        [[nodiscard]] static std::size_t maxNodeCountForClass(
            GPUGraphExecutableClass executable_class)
        {
            switch (executable_class)
            {
            case GPUGraphExecutableClass::General:
                return 0u;
            case GPUGraphExecutableClass::BoundedFlatHelper:
                return kBoundedFlatHelperMaxNodes;
            case GPUGraphExecutableClass::BoundedMegakernel:
                return kBoundedMegakernelMaxNodes;
            }
            throw std::invalid_argument("Unknown GPU graph executable memory class");
        }

        /**
         * Inclusive conservative host backing per declared General slot.
         * RetainedParticipantGraphExecutable::generalBOM and its original
         * factory consume this through the same PMA as the existing device
         * unit, with ProcessRuntime retention. It is substantial headroom,
         * not exact SDK attribution or source-hash eligibility. Other graph
         * owners are unchanged until they explicitly declare this host policy.
         */
        static constexpr std::size_t kGeneralHostReservationBytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;

        /** @brief Host allowance for a supported original General slot, independent of source hashes or observed allocator deltas. */
        [[nodiscard]] static std::size_t generalHostReservationBytesPerExecutable(DeviceId device)
        {
            (void)reservationBytesPerExecutable(device, GPUGraphExecutableClass::General);
            return kGeneralHostReservationBytes;
        }

        /** CUDA driver-pool reservation unit for one retained graph slot. */
        static constexpr std::size_t kCUDAExecutableReservationBytes =
            22ULL * 1024ULL * 1024ULL;

        /** HIP driver-pool reservation unit for one retained graph slot. */
        static constexpr std::size_t kROCmExecutableReservationBytes =
            2ULL * 1024ULL * 1024ULL;

        /**
         * @brief Return the reservation owned by one native executable.
         * @param device Exact GPU backend/device identity.
         * @param executable_class Declared and capture-enforced physical shape.
         * @throws std::invalid_argument when @p device is not CUDA or ROCm.
         */
        [[nodiscard]] static std::size_t
        reservationBytesPerExecutable(
            DeviceId device,
            GPUGraphExecutableClass executable_class =
                GPUGraphExecutableClass::General)
        {
            const bool bounded = requiresBoundedFlatShape(executable_class);
            if (!device.is_cuda() && !device.is_rocm())
                throw std::invalid_argument(
                    "Native graph memory contracts require a CUDA or ROCm device");
            if (bounded)
                return kBoundedFlatHelperReservationBytes;
            if (executable_class == GPUGraphExecutableClass::BoundedMegakernel)
                return device.is_cuda()
                    ? kCUDABoundedMegakernelReservationBytes
                    : kROCmExecutableReservationBytes;
            if (device.is_cuda())
                return kCUDAExecutableReservationBytes;
            if (device.is_rocm())
                return kROCmExecutableReservationBytes;
            throw std::invalid_argument(
                "Native graph memory contracts require a CUDA or ROCm device");
        }

        /**
         * @brief Verify aggregate pool growth against one family admission.
         * @param device Exact GPU backend/device identity.
         * @param observed_pool_growth_bytes Sum of positive setup-only
         *        free-memory deltas across the complete materialized family.
         * @param admitted_family_bytes Bytes reserved for that exact family by
         *        the physical-memory authority.
         * @return True when the complete runtime observation fits admission.
         *
         * A caller must not pass a single executable's slot reservation as
         * @p admitted_family_bytes. CUDA may charge a large shared-pool growth
         * event to the first executable and zero to several siblings.
         *
         * A system-wide observation (integrated GPU) is not evidence about the
         * family: it neither certifies nor refutes the admission, which the
         * physical-memory authority has already committed. Only device-pool
         * observations are compared.
         */
        /**
         * @param backing The device's physical-memory authority backing.
         * @return SystemWide when device memory is the rank's host pool
         *         (integrated GPU), so free-memory deltas are not attributable.
         */
        [[nodiscard]] static constexpr GPUGraphMemoryObservationScope observationScope(
            PhysicalMemoryBacking backing) noexcept
        {
            return backing == PhysicalMemoryBacking::RankHostPool
                ? GPUGraphMemoryObservationScope::SystemWide
                : GPUGraphMemoryObservationScope::DevicePool;
        }

        [[nodiscard]] static bool acceptsFamilyObservation(
            DeviceId device,
            const GPUGraphMemoryGrowth &observed_pool_growth,
            std::size_t admitted_family_bytes)
        {
            (void)reservationBytesPerExecutable(device);
            if (observed_pool_growth.scope == GPUGraphMemoryObservationScope::SystemWide)
                return true;
            return observed_pool_growth.bytes <= admitted_family_bytes;
        }
    };
} // namespace llaminar2
