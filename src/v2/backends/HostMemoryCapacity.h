/**
 * @file HostMemoryCapacity.h
 * @brief Canonical Linux host/NUMA memory accounting for admission decisions.
 *
 * CPU execution, ExpertOverlay capacity planning, and model-load preflight all
 * need the same answer to "how many bytes could be allocated now?" Raw
 * `MemFree` is too pessimistic because ordinary filesystem cache is
 * reclaimable. Linux accounts tmpfs/shmem folios on the anonymous LRU, so
 * `Inactive(file)` already excludes those non-discardable ramdisk bytes. This
 * interface exposes one conservative observation used by every production
 * caller without charging `Shmem` a second time.
 */

#pragma once

#include <filesystem>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
    /**
     * @brief One immutable host-memory observation from a single kernel view.
     *
     * `admission_available_bytes` starts from `MemFree` plus `Inactive(file)`
     * and adds a part of clean `Active(file)` (`Active(file) - Dirty - Writeback`,
     * saturating at 0), because repeated reads promote clean filesystem cache
     * onto the active file LRU. For a node whose low watermark is known this is
     * everything but the mapped pages and the watermark, and never less than half;
     * otherwise it is half. When kernel `MemAvailable` is present, active-file credit never
     * exceeds `max(MemFree + Inactive(file), MemAvailable)`, and the result is
     * always capped by physical memory. `Shmem` is retained as diagnostic
     * evidence but is not subtracted: Linux classifies swap-backed tmpfs folios
     * on the anonymous LRU, outside both `Active(file)` and `Inactive(file)`.
     * Concrete subsystem allocations are charged after this observation through
     * their typed BOMs; no unnamed reserve is mixed into the kernel observation.
     */
    struct HostMemoryCapacityObservation
    {
        std::size_t total_bytes = 0;               ///< Physical bytes in scope.
        std::size_t free_bytes = 0;                ///< Kernel `MemFree` bytes.
        std::size_t inactive_file_bytes = 0;       ///< Cold file-cache pages.
        std::size_t active_file_bytes = 0;         ///< Active regular-file page-cache pages.
        std::size_t shared_memory_bytes = 0;       ///< tmpfs/ramdisk pages.
        std::size_t kernel_available_bytes = 0;    ///< Optional `MemAvailable` evidence.
        std::size_t admission_available_bytes = 0; ///< Canonical allocatable authority.

        /** @return Whether the observation contains a usable physical total. */
        [[nodiscard]] bool valid() const noexcept
        {
            return total_bytes > 0;
        }
    };

    /**
     * @brief Parse Linux `/proc` or per-node sysfs memory information.
     *
     * Both files use the same `Field: value kB` grammar; NUMA files merely
     * prefix fields with `Node N`.  Exposing the pure parser lets fast,
     * device-free unit tests lock down tmpfs exclusion and overflow behavior.
     * Unknown fields and malformed lines are ignored.
     *
     * @param text Complete contents of a Linux memory-information file.
     * @param reserve_bytes Free memory that the kernel keeps in the same scope
     *        from an ordinary allocation, from parseNodeReserveBytes(). Without it, or
     *        without a `Mapped` field, half of the clean active file cache counts.
     * @return Parsed observation, or an invalid zero observation when no
     *         physical total was present.
     */
    [[nodiscard]] HostMemoryCapacityObservation parseLinuxHostMemoryInfo(
        std::string_view text, std::optional<std::size_t> reserve_bytes = std::nullopt);

    /**
     * @brief Sum what the zones of one node keep from an ordinary allocation.
     * @details That is the low watermark of each zone, which reclaiming restores, and the free pages of a lower zone up to its `protection`.
     * @param zoneinfo Text of `/proc/zoneinfo`.
     * @param numa_node Node whose zones count.
     * @param page_bytes Size of a base page, the unit of the file.
     * @return Bytes, or nothing when the text has no watermark of this node.
     */
    [[nodiscard]] std::optional<std::size_t> parseNodeReserveBytes(
        std::string_view zoneinfo, int numa_node, std::size_t page_bytes);

    /**
     * @brief Observe one NUMA node through its sysfs memory-information file.
     *
     * `/proc/zoneinfo` supplies the low watermark. A binding allocation makes the
     * kernel reclaim clean active file cache of its node down to that mark,
     * measured on Linux 4.18 with MPOL_BIND.
     *
     * If sysfs is unavailable, libnuma supplies total and raw-free bytes.  The
     * fallback deliberately cannot invent reclaimable-cache evidence.
     *
     * @param numa_node Zero-based configured NUMA node.
     * @return Node-local observation, or an invalid zero observation.
     */
    [[nodiscard]] HostMemoryCapacityObservation observeNUMAMemoryCapacity(
        int numa_node);

    /**
     * @brief Observe machine-wide memory through `/proc/meminfo`.
     * @return System observation, or an invalid zero observation.
     */
    [[nodiscard]] HostMemoryCapacityObservation observeSystemMemoryCapacity();

    /**
     * @brief Host memory that one rank holds beyond its plan: code, slack of the allocator and the runtimes of the GPU driver, NCCL and MPI.
     * @details At most 1.3 GiB were measured. A test holds the ranks of DeepSeek-V4.1 to this bound, and their admission keeps it free.
     */
    inline constexpr std::size_t kUnplannedHostBytesPerRank = std::size_t{3} << 29;

    /** @brief What the memory control group of a process still allows. */
    struct MemoryGroupAvailability
    {
        enum class Limit : std::uint8_t
        {
            Unreadable, ///< No counters, or counters in an unknown form.
            None,       ///< The group has no limit, so the memory of the nodes decides.
            Bytes       ///< @ref bytes are left.
        };
        Limit limit = Limit::Unreadable;
        std::size_t bytes = 0;

        /**
         * @brief Check a plan against the group.
         * @param planned Bytes that all ranks of the host still allocate.
         * @param ranks Ranks of the host; each one needs kUnplannedHostBytesPerRank on top.
         * @return Why the plan does not fit, or an empty text.
         */
        [[nodiscard]] std::string refusal(std::size_t planned, std::size_t ranks) const;
        friend bool operator==(const MemoryGroupAvailability &, const MemoryGroupAvailability &) = default;
    };

    /**
     * @brief Read the counters of one memory control group.
     * @param limit Text of `memory.max` (v2) or `memory.limit_in_bytes` (v1).
     * @param usage Text of `memory.current` or `memory.usage_in_bytes`.
     * @param stat Text of `memory.stat`. Its file cache, also that of child groups, is reclaimed before the limit is reached.
     * @return Limit minus the use that cannot be reclaimed.
     */
    [[nodiscard]] MemoryGroupAvailability parseMemoryGroupAvailability(
        std::string_view limit, std::string_view usage, std::string_view stat);

    /**
     * @brief Read the counters of the group of a process and of every group above it.
     * @details A limit holds for all groups below it. Without a namespace of its own (bare metal, Slurm) a process sits somewhere below the
     * mount root, with one in the root itself. A container may also see the path that its group has on the host, which its mount does not
     * contain; then the mount root is its group.
     * @param mount Directory where the control-group files are mounted.
     * @param groups Text of `/proc/PID/cgroup`. The line of the version 1 memory controller decides if there is one, else the line of version 2.
     * @return The smallest availability of these groups; None when none of them has a limit, Unreadable when no counter can be read.
     */
    [[nodiscard]] MemoryGroupAvailability observeMemoryGroupAvailability(
        const std::filesystem::path &mount, std::string_view groups);

    /** @return The same for this process. */
    [[nodiscard]] MemoryGroupAvailability observeMemoryGroupAvailability();

    /**
     * @brief Allocatable bytes of an integrated accelerator's shared host pool.
     *
     * An integrated GPU (DGX Spark/GB10, APUs) allocates from host DRAM. Its
     * driver free figure (`cudaMemGetInfo`/`hipMemGetInfo`) tracks `MemFree`
     * and excludes reclaimable page cache, which on a host that just read a
     * model file is routinely tens of GiB (NVIDIA DGX Spark porting guide,
     * "Memory reporting on UMA systems"). The pool's CPU member is already
     * admitted from the canonical host observation, so the accelerator member
     * must read that same observation: both describe one physical pool and
     * must never disagree about its free bytes.
     *
     * @param pool Canonical host observation of the accelerator's memory node
     *        (its NUMA node, or the system view when the node is unknown).
     * @param device_total_bytes Driver-reported accelerator total; an
     *        accelerator can never allocate beyond its own addressable total.
     * @return `min(pool.admission_available_bytes, device_total_bytes)`.
     * @throws std::runtime_error When the pool observation is invalid: an
     *         unobservable pool cannot be replaced by an invented figure.
     */
    [[nodiscard]] std::size_t integratedAcceleratorPoolAvailableBytes(
        const HostMemoryCapacityObservation &pool, std::size_t device_total_bytes);

    /**
     * @brief Observe the host pool that backs an integrated accelerator.
     * @param numa_node Accelerator memory node, or a negative value when unknown.
     * @return The node observation when the node is known and observable,
     *         otherwise the machine-wide `/proc/meminfo` observation.
     */
    [[nodiscard]] HostMemoryCapacityObservation observeIntegratedAcceleratorPool(int numa_node);
    /**
     * @brief Outcome of one allowed-memory-node observation.
     *
     * The three outcomes are deliberately distinct and must never be merged:
     * a parsed non-empty set, a parsed EMPTY set (field present, no node), and
     * unknown (file missing/unreadable, field absent, malformed text). An empty
     * set is not unknown: every NUMA-bound endpoint is then disallowed.
     */
    enum class AllowedMemoryNodesOutcome : std::uint8_t
    {
        Parsed,  ///< `nodes` holds the ascending unique allowed node ids.
        Empty,   ///< The field was present but contained no node id.
        Unknown, ///< File missing/unreadable, field absent, or malformed text.
    };

    /**
     * @brief One observation of the memory nodes this process may allocate on.
     *
     * Linux exposes the effective task restriction (for example a cpuset) as
     * `Mems_allowed_list` in `/proc/self/status`. The observation is
     * process-owned: a launcher's set never speaks for a rank on another host.
     */
    struct AllowedMemoryNodesObservation
    {
        AllowedMemoryNodesOutcome outcome = AllowedMemoryNodesOutcome::Unknown;
        std::vector<int> nodes; ///< Ascending unique ids; valid when Parsed.
    };

    /**
     * @brief Parse Linux `Mems_allowed_list` grammar from process status text.
     *
     * Compatible with the kernel nodemask list grammar (`0`, `0-1`, sparse
     * `0,2-3`), surrounding whitespace tolerated. Exposed so device-free tests
     * lock down the three outcomes; never a merged outcome.
     *
     * @param status_text Complete contents of a Linux process status file.
     */
    [[nodiscard]] AllowedMemoryNodesObservation parseProcessAllowedMemoryNodes(
        std::string_view status_text);

    /**
     * @brief Observe the allowed memory nodes of this process.
     *
     * One self-status read; missing/unreadable file gives Unknown and no
     * restriction (see isProcessMemoryNodeAllowed).
     *
     * @param status_path Process status file; override for tests only.
     */
    [[nodiscard]] AllowedMemoryNodesObservation observeProcessAllowedMemoryNodes(
        std::string_view status_path = "/proc/self/status");

    /**
     * @brief Whether one memory node may be bound by this process.
     *
     * Unknown keeps today's behaviour (no restriction applied); a parsed EMPTY
     * set disallows every NUMA-bound endpoint. Only the node asked about is
     * tested: a disallowed node merely visible never rejects an allowed topology.
     */
    [[nodiscard]] bool isProcessMemoryNodeAllowed(
        const AllowedMemoryNodesObservation &allowed,
        int memory_node) noexcept;

    /**
     * @brief Compact `0,2-3` description of the observed allowed set.
     * @return Ranges for Parsed, `none` for Empty, `unknown` for Unknown.
     */
    [[nodiscard]] std::string describeAllowedMemoryNodes(
        const AllowedMemoryNodesObservation &allowed);

    /**
     * @brief Restriction reason for a requested memory node; empty when allowed.
     *
     * Names the requested node, the allowed set and the cause (memory-node
     * restriction of this process, e.g. a cpuset). Never mentions Docker or
     * seccomp, and never suggests substituting another endpoint.
     */
    [[nodiscard]] std::string memoryNodeRestrictionReason(
        const AllowedMemoryNodesObservation &allowed,
        int requested_node);
} // namespace llaminar2
