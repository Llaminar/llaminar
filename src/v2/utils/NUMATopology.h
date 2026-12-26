/**
 * @file NUMATopology.h
 * @brief NUMA topology detection and GPU affinity utilities
 *
 * Provides socket/NUMA node detection for MPI rank-to-device binding.
 * Ensures each MPI rank only uses devices affine to its socket for
 * optimal memory bandwidth and avoiding cross-socket penalties.
 *
 * @author David Sanftenberg
 * @date 2025-10-31
 *
 * Cached CPU placement keeps OS NUMA/PU identities separate from MPI logical
 * core indices. Discovery publishes exact per-node facts once; launch and
 * admission reject missing or contradictory observations without rediscovery.
 */

#pragma once
#include <cctype>

#include <string>
#include <vector>
#include <optional>
#include <filesystem>
#include <span>
#include <map>

namespace llaminar2
{
    /** @brief Independent observations of whether the kernel has NUMA at all. */
    struct NonNUMAKernelEvidence
    {
        bool sysfs_node_directory_absent = false; ///< /sys/devices/system/node missing.
        bool memory_policy_syscalls_absent = false; ///< get_mempolicy() fails with ENOSYS.
        int hwloc_numa_nodes = -1; ///< hwloc NUMANODE objects; -1 when unobserved.
    };

    /**
     * @brief Classify a kernel without NUMA support.
     *
     * Only when every observation agrees — no sysfs node directory, no memory
     * policy syscalls and at most one hwloc NUMA node — is the machine one
     * implicit node 0. A container that merely hides sysfs on a NUMA kernel
     * still has the syscalls and keeps strict binding.
     */
    constexpr bool classifyNonNUMAKernel(const NonNUMAKernelEvidence &evidence) noexcept
    {
        return evidence.sysfs_node_directory_absent && evidence.memory_policy_syscalls_absent &&
               evidence.hwloc_numa_nodes >= 0 && evidence.hwloc_numa_nodes <= 1;
    }

    /** @brief The process's one cached observation (taken on first use). */
    const NonNUMAKernelEvidence &observedNonNUMAKernelEvidence();

    /** @brief The evidence placement decisions use: a test override, else the observation. */
    NonNUMAKernelEvidence effectiveNonNUMAKernelEvidence();

    /**
     * @brief Test seam: placement uses @p evidence while this scope lives.
     *
     * Lets binding tests state the kernel they exercise (NUMA or not)
     * independently of the executing host. Not for concurrent placement.
     */
    class ScopedNonNUMAKernelEvidenceForTest
    {
    public:
        explicit ScopedNonNUMAKernelEvidenceForTest(NonNUMAKernelEvidence evidence);
        ~ScopedNonNUMAKernelEvidenceForTest();
        ScopedNonNUMAKernelEvidenceForTest(const ScopedNonNUMAKernelEvidenceForTest &) = delete;
        ScopedNonNUMAKernelEvidenceForTest &operator=(const ScopedNonNUMAKernelEvidenceForTest &) = delete;

        /** @brief Evidence of a NUMA kernel: strict binding everywhere. */
        static constexpr NonNUMAKernelEvidence numaKernel() noexcept { return {false, false, 2}; }
        /** @brief Evidence of a kernel without NUMA: node 0 is the machine. */
        static constexpr NonNUMAKernelEvidence nonNUMAKernel() noexcept { return {true, true, 1}; }

    private:
        std::optional<NonNUMAKernelEvidence> previous_;
    };

    /**
     * @brief True on a kernel built without NUMA support, for node 0 only:
     *        the single implicit node is the whole machine, so node-0
     *        placement needs no memory-policy binding.
     */
    bool nonNUMAKernelSingleNode(int numa_node) noexcept;


    /** @brief One actual hwloc core with independent OS and MPI logical identities. */
    struct MPICorePlacement
    {
        int os_numa_node = -1; ///< Actual physical NUMA identity, never a logical rank.
        int logical_core_index = -1; ///< hwloc CORE logical_index consumed by OpenMPI --cpu-set.
        std::vector<int> os_cpu_ids; ///< Original kernel PU IDs; never emitted as MPI logical indices.
    };

    /**
     * @brief NUMA topology information for current process
     */
    struct NUMAInfo
    {
        int local_numa_node = -1;         ///< Exact caller NUMA node, or -1 when unproven
        int total_numa_nodes = 1;         ///< Total NUMA nodes in system
        bool detection_succeeded = false; ///< Whether detection was successful
        std::string detection_method = "unknown"; ///< How node was detected ("hwloc", "procfs", "unknown")
    };

    /**
     * @brief GPU NUMA affinity information
     */
    struct GPUNUMAInfo
    {
        int gpu_id;                     ///< GPU device ID (CUDA/ROCm)
        int numa_node;                  ///< NUMA node GPU is affine to (-1 if unknown)
        std::string pci_bus_id;         ///< PCIe bus ID (e.g., "0000:3b:00.0")
        bool affinity_detected = false; ///< Whether affinity was successfully detected
        std::string detection_method;   ///< How affinity was detected ("sysfs", "fallback")
    };

    /**
     * @brief NUMA topology detection utilities
     *
     * Provides methods to detect:
     * 1. Which exact NUMA node contains the caller thread binding
     * 2. Which NUMA node each GPU is affine to
     * 3. Total number of NUMA nodes in the system
     *
     * Detection methods (in priority order):
     * 1. hwloc library (most reliable, optional dependency)
     * 2. /proc/self/status (Linux-specific)
     * 3. /sys/bus/pci/devices/PCIBUSID/numa_node (Linux sysfs)
     * CPU ownership remains unknown when no one-node binding is proven.
     */
    class NUMATopology
    {
    public:
        /**
         * @brief Detect exact NUMA ownership of the calling thread
         *
         * Tries multiple methods in order:
         * 1. hwloc_get_cpubind() if available
         * 2. Resolve /proc/thread-self/status Cpus_allowed_list
         * 3. Explicit unknown (-1) if ownership cannot be proven
         *
         * @return NUMA info with detection status
         */
        static NUMAInfo detectLocalNUMANode();

        /**
         * @brief Observe CPU-only hwloc placement once at canonical hardware discovery.
         * @return Actual NUMA/core/PU joins, preserving hwloc logical indices.
         * @throws std::runtime_error For failed/foreign/ambiguous physical topology.
         * No affinity or environment changes, GPU plugins, or runtime probes are permitted.
         */
        static std::vector<MPICorePlacement> observeMPICorePlacement();
        /**
         * @brief Select logical MPI cores from already observed physical NUMA membership.
         * @param observed Canonical cached core facts, or authored device-free observations.
         * @param selected_nodes Exact OS NUMA labels participating in this launch.
         * @return Original logical core indices grouped by selected OS node identity.
         * @throws std::invalid_argument For contradictory/unknown/empty geometry.
         */
        static std::map<int,std::vector<int>> logicalMPICoresForNUMANodes(
            std::span<const MPICorePlacement> observed, std::span<const int> selected_nodes);


        /**
         * @brief Resolve a procfs caller binding through exact sysfs CPU owners.
         *
         * Every CPU in Cpus_allowed_list must have one identical physical NUMA
         * owner. This is a setup observation, not inferred rank or memory-page
         * placement. Explicit paths let the same production resolver consume
         * authored filesystem fixtures without querying hardware in Unit tests.
         * @param status_path Process/thread status containing the allowed CPUs.
         * @param cpu_sysfs_root Sysfs CPU directory containing cpuN/nodeM links.
         * @return Exact OS NUMA ID, or -1 for absent/ambiguous/multi-node facts.
         */
        static int detectLocalNUMANodeFromStatus(
            const std::filesystem::path &status_path,
            const std::filesystem::path &cpu_sysfs_root);

        /**
         * @brief Get total number of NUMA nodes in system
         *
         * @return Number of NUMA nodes (sockets), minimum 1
         */
        static int getNumNUMANodes();

        /**
         * @brief Parse a Linux CPU list ("0-7,16-23,32") exactly.
         * @param list Kernel cpulist text; surrounding whitespace is ignored.
         * @return Ascending CPU ids.
         * @throws std::invalid_argument For any malformed token or reversed range.
         */
        static std::vector<int> parseCPUListExact(const std::string &list);

        /**
         * @brief Resolve the NUMA node whose cpulist contains @p cpu.
         * @param cpu CPU id to locate.
         * @param node_cpulists Every node's (id, cpulist) pair; nodes need not
         *        be dense or bounded (64-node and sparse topologies are valid).
         * @return The owning node, or -1 when no node lists the CPU.
         * @throws std::invalid_argument When a cpulist is malformed or two
         *         nodes claim the same CPU.
         *
         * Membership uses parsed ranges, never substring matches: "10-19"
         * does not contain CPU 1, and "8-9" does contain CPU 9.
         */
        static int nodeOwningCPU(int cpu,
            const std::vector<std::pair<int, std::string>> &node_cpulists);

        /**
         * @brief Detect NUMA node for CUDA GPU
         *
         * Uses CUDA PCI IDs plus Linux sysfs to query GPU NUMA affinity.
         * Falls back to node 0 if detection fails.
         *
         * @param cuda_device_id CUDA device ID (0-indexed)
         * @return GPU NUMA info with detection status
         */
        static GPUNUMAInfo getCUDAGPUNUMANode(int cuda_device_id);

#ifdef HAVE_ROCM
        /**
         * @brief Detect NUMA node for ROCm GPU
         *
         * Uses ROCm SMI (rocm_smi_lib) to query GPU's PCIe NUMA affinity.
         * Falls back to node 0 if SMI unavailable or detection fails.
         *
         * @param rocm_device_id ROCm/HIP device ID (0-indexed)
         * @return GPU NUMA info with detection status
         */
        static GPUNUMAInfo getROCmGPUNUMANode(int rocm_device_id);
#endif

        /**
         * @brief Validate GPU is on same NUMA node as process
         *
         * Helper to check if GPU should be used by this MPI rank.
         *
         * @param gpu_numa_node GPU's NUMA node
         * @param process_numa_node Process's NUMA node
         * @return true if GPU is local to process, false if cross-socket
         */
        static bool isGPULocalToProcess(int gpu_numa_node, int process_numa_node)
        {
            // If either is unknown (-1), assume compatible (fallback behavior)
            if (gpu_numa_node < 0 || process_numa_node < 0)
                return true;

            return gpu_numa_node == process_numa_node;
        }

        /**
         * @brief Get CPUs on specific NUMA node
         *
         * @param numa_node NUMA node index
         * @return Vector of CPU IDs on this node (empty if detection fails)
         */
        static std::vector<int> getCPUsOnNode(int numa_node);

        /**
         * @brief Public observed NUMA node count (sysfs), 1 when detection fails.
         *
         * Integrated GPUs (e.g. GB10/APU) have no PCIe NUMA locality; callers
         * use this to adopt the sole node on single-node hosts.
         */
        static inline int observedNodeCount()
        {
            const int count = getNumNodesViaSysfs();
            return count > 0 ? count : 1;
        }

    private:
        // Private implementation methods

        /**
         * @brief Detect NUMA node via hwloc library
         *
         * Observes the caller thread, excluding unrelated helper-thread masks.
         *
         * @return NUMA node or -1 if detection failed
         */
        static int detectViaHwloc();

        /**
         * @brief Detect caller NUMA ownership via /proc/thread-self/status
         *
         * Resolves the complete allowed CPU mask to one exact sysfs NUMA node.
         * Works on Linux systems.
         *
         * @return NUMA node or -1 if detection failed
         */
        static int detectViaProcfs();

        /**
         * @brief Get total NUMA nodes via /sys/devices/system/node/
         *
         * Counts node directories in sysfs.
         *
         * @return Number of NUMA nodes or 1 if detection failed
         */
        static inline int getNumNodesViaSysfs()
        {
            const std::string node_path = "/sys/devices/system/node";
            if (!std::filesystem::exists(node_path))
                return -1;
            int count = 0;
            try
            {
                for (const auto &entry : std::filesystem::directory_iterator(node_path))
                {
                    const std::string name = entry.path().filename().string();
                    if (name.find("node") == 0 && name.size() > 4 && std::isdigit(name[4]))
                        ++count;
                }
            }
            catch (...)
            {
                return -1;
            }
            return count;
        }


        /**
         * @brief Deprecated NVML detection shim; returns -1.
         *
         * @param cuda_device_id CUDA device ID
         * @return NUMA node or -1 if detection failed
         */
        static int detectGPUViaNVML(int cuda_device_id);

        /**
         * @brief Detect GPU NUMA node via sysfs
         *
         * Reads /sys/bus/pci/devices/<bus_id>/numa_node
         *
         * @param pci_bus_id PCIe bus ID (e.g., "0000:3b:00.0")
         * @return NUMA node or -1 if detection failed
         */
        static int detectGPUViaSysfs(const std::string &pci_bus_id);

        /**
         * @brief Get PCIe bus ID for CUDA device
         *
         * @param cuda_device_id CUDA device ID
         * @return PCIe bus ID or empty string if failed
         */
        static std::string getCUDAPCIBusID(int cuda_device_id);

#ifdef HAVE_ROCM
        /**
         * @brief Detect GPU NUMA node via ROCm SMI
         *
         * @param rocm_device_id ROCm device ID
         * @return NUMA node or -1 if detection failed
         */
        static int detectGPUViaROCmSMI(int rocm_device_id);
#endif

    public:
        // =========================================================================
        // CPU Memory Bandwidth Estimation (for phase-aware placement)
        // =========================================================================

        /**
         * @brief Estimated CPU memory bandwidth in GB/s
         *
         * Contains estimated memory bandwidth for decode phase placement.
         * Modern Xeons with 6-8 memory channels should NOT be idle during decode!
         */
        struct CPUBandwidthInfo
        {
            float bandwidth_gbps = 0.0f;       ///< Estimated total bandwidth in GB/s
            int memory_channels = 0;           ///< Number of memory channels per socket
            int num_sockets = 1;               ///< Number of CPU sockets
            std::string detection_method;      ///< How bandwidth was estimated
            bool is_estimate = true;           ///< true if estimated, false if measured
        };

        /**
         * @brief Estimate CPU memory bandwidth for this system
         *
         * Detection methods (in order):
         * 1. Parse DMI/SMBIOS for memory speed and channel count
         * 2. Read /proc/cpuinfo for processor model and estimate
         * 3. Fallback to conservative estimate based on socket count
         *
         * Common estimates:
         * - Xeon Scalable (8 channels DDR5-4800): ~307 GB/s per socket
         * - Xeon Scalable (6 channels DDR4-3200): ~205 GB/s per socket
         * - Consumer DDR5-5600 (2 channels): ~90 GB/s
         * - Consumer DDR4-3200 (2 channels): ~51 GB/s
         *
         * @return CPU bandwidth info with detection status
         */
        static CPUBandwidthInfo estimateCPUBandwidth();

        /**
         * @brief Get DDR bandwidth for common memory types
         * @param ddr_type DDR type string (e.g., "DDR4-3200", "DDR5-4800")
         * @param channels Number of memory channels
         * @return Estimated bandwidth in GB/s
         */
        static float getDDRBandwidth(const std::string& ddr_type, int channels);
    };

} // namespace llaminar2
