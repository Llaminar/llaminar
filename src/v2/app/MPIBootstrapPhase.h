/**
 * @file MPIBootstrapPhase.h
 * @brief Pre-MPI topology planning, NUMA resolution, and MPI self-launch
 *
 * Native OpenMP places are admitted before MPI and model state exists. Their
 * order belongs to the runtime, so replacement workers retain the same physical
 * ownership after team resizing. Bootstrap preserves each rank's own partition
 * and original argv rather than projecting launcher-local CPU ids onto peers.
 */

#pragma once

#include "config/OrchestrationConfig.h"
#include "utils/MPIBootstrap.h"
#include "utils/NativeCPUPlacement.h"
#include <set>
#include <span>
#include <string>
#include <vector>
#include <utility>

namespace llaminar2
{

    class DeviceManager;

    /** Discovery requirements derived from parsed device declarations, not names. */
    enum class BootstrapDeviceIntent
    {
        Automatic,   ///< No complete device declaration; inventory is required.
        CpuOnly,     ///< Every declared execution endpoint is a CPU.
        Accelerator, ///< At least one declaration requires accelerator discovery.
    };

    /**
     * @brief Result of the MPI bootstrap phase
     */
    struct BootstrapResult
    {
        enum class Action
        {
            CONTINUE, ///< Proceed to RuntimeInitPhase
            EXIT      ///< Exit with exit_code
        };
        Action action;
        int exit_code = 0;
    };

    /**
     * @brief Pre-MPI topology planning and self-launch
     *
     * Handles everything that happens before MPI_Init_thread:
     * - CPU topology detection
     * - MPI environment detection
     * - NUMA node resolution for inference
     * - MPI launch configuration
     * - Self-launch via mpirun (replaces process)
     */
    class MPIBootstrapPhase
    {
    public:
        /**
         * @brief Execute the bootstrap phase
         *
         * If not running under MPI, this will self-launch via mpirun
         * (replacing the current process — does not return).
         *
         * @param config Orchestration config (parsed from CLI)
         * @param argc Argument count (for MPI self-launch)
         * @param argv Argument vector (for MPI self-launch)
         * @param arguments Default frontend filtering or exact opaque-wrapper argv retention.
         * @return CONTINUE to proceed, or EXIT with an exit code
         */
        BootstrapResult execute(const OrchestrationConfig &config, int argc, char *argv[],
                                MPIBootstrapArgumentPolicy arguments = MPIBootstrapArgumentPolicy::FilterLaunchArguments);

        /**
         * @brief Classify every typed topology surface before opening drivers.
         * @param config Parsed rank devices, TP/PP tree, and dense/routed domains.
         * @return CPU-only only for a nonempty, exclusively CPU declaration.
         *
         * A CPU continuation with GPU experts still requires GPU discovery.
         * MPI degree and collective backend are not compute-device types.
         */
        static BootstrapDeviceIntent classifyDeviceIntent(
            const OrchestrationConfig &config);

        /**
         * @brief Install CLI CPU-only intent in the canonical startup authority.
         * @param config Parsed declarations, including named CPU domains.
         * @return The same typed intent used to choose the MPI launch profile.
         * @throws std::runtime_error if the child-process policy cannot be exported.
         *
         * Runs before discovery and before the already-in-MPI/direct-launch
         * early return. Explicit operational backend exclusions are preserved.
         */
        static BootstrapDeviceIntent installDeviceStartupIntent(
            const OrchestrationConfig &config);

        /** @return Sorted unique CPUs described by a Linux list/range string. */
        static std::vector<int> parseCpuList(const std::string &cpulist);
        /** @return Sysfs NUMA owner of a CPU, or -1 when unavailable. */
        static int detectCpuNumaNode(int cpu);
        /** @return First sibling representing the physical core containing a CPU. */
        static int physicalRepresentativeForCpu(int cpu);
        /** @return Kernel CPU capacity, maximum frequency, or zero when both are unknown. */
        static long cpuCapacity(int cpu, const std::string &sysfs_root = "/sys/devices/system/cpu");
        /** @return Native rank CPUs in capacity order. */
        static std::vector<int> capacityOrderedCpus(
            std::vector<int> cpus, const std::string &sysfs_root = "/sys/devices/system/cpu");
        /**
         * @brief Plan OpenMP worker places: one physical core each, fastest first.
         * @param allowed_cpus The rank's admitted CPU mask; never widened.
         * @param sysfs_root Linux CPU sysfs root (a device-free fixture seam).
         * @return One place per physical core with an allowed CPU, holding that
         *         core's allowed siblings. Places follow capacityOrderedCpus()
         *         over the cores' first allowed siblings.
         * @details This is the OMP_PLACES=cores place list in capacity order.
         * Without published capacities it is libgomp's own CPU-id core order.
         */
        static std::vector<std::vector<int>> capacityOrderedCorePlaces(
            const std::vector<int> &allowed_cpus, const std::string &sysfs_root = "/sys/devices/system/cpu");

        /** @return Whether current thread affinity meets the requested socket/core policy. */
        static bool verifyStartupThreadAffinity(int required_numa,
                                                bool require_physical_only,
                                                std::string &details);
        /** @return NUMA participants resolved from declared devices and actual inventory. */
        static std::set<int> resolveInferenceNUMANodes(
            const OrchestrationConfig &config,
            const DeviceManager &dm,
            const CPUTopology &cpu_topology);

        /**
         * @brief Resolve NUMA participants from declared devices or automatic backend constraints.
         * @param config Parsed orchestration request (explicit placement or automatic search).
         * @param devices Observed compute devices (GPUs and optional per-NUMA CPU records).
         * @param cpu_topology Local CPU/NUMA topology when CPU compute is eligible.
         * @return Ordered set of observed NUMA nodes requiring one local MPI rank each.
         *
         * Explicit placement resolves only the NUMA nodes owning the named devices.
         * Automatic requests (without explicit placement) resolve every observed NUMA
         * node owning an eligible requested backend so multi-NUMA heterogeneous hosts
         * (e.g., CUDA on NUMA 0 + ROCm on NUMA 1) discover all local accelerators
         * without requiring manual `--mpi-procs`, while single-NUMA filters stay
         * scoped to their exact NUMA node.
         */
        static std::set<int> resolveInferenceNUMANodes(
            const OrchestrationConfig &config,
            std::span<const ComputeDevice> devices,
            const CPUTopology &cpu_topology);

        /**
         * @brief Launch discovery without narrowing it to selected inference endpoints.
         * @param config Hostfile, saved membership, or local automatic rank-count intent.
         * @return Slot-driven MPI launch; workers resolve affinity on each host.
         * @throws std::invalid_argument without a complete discovery launch intent.
         */
        static MPILaunchConfig discoveryLaunchConfig(const OrchestrationConfig &config);

        /**
         * @brief Size a hostfile-launched rank's worker team from actual affinity.
         * @param config User thread override, otherwise discovered physical cores.
         * @param places Native place admission for this exact process/thread.
         * @throws std::runtime_error when physical rank affinity or native admission is invalid.
         */
        static void configureClusterRankThreads(const OrchestrationConfig &config,
                                               const NativeOpenMPCorePlaces &places);

        /**
         * @brief Apply an explicit thread request before canonical inventory publication.
         * @param config Parsed plan/serve request; an absent override retains bootstrap's team.
         * @throws std::runtime_error if the requested environment cannot be published.
         *
         * This does not rediscover cores or change affinity. Both frontends use
         * the same fixed OpenMP budget; inventory observes it separately from
         * physical capacity and workspace admission consumes that observation.
         */
        static void configureRequestedCPUThreads(const OrchestrationConfig &config);

        /**
         * @brief Set the compute threads and the reserved cores of every rank in a pre-MPI launch config.
         * @param launch_config Launch configuration consumed by startup summary and `selfLaunchMPI`.
         * @param config Parsed CLI/YAML configuration (`n_threads > 0` overrides auto defaults).
         *        Without a requested number a rank has at most one compute thread for each reserved core.
         * @param topology CPU of the machine.
         * @param allowed_cores_per_socket Result of allowedCoresPerSocket().
         */
        static void applyRequestedOpenMPThreads(MPILaunchConfig &launch_config, const OrchestrationConfig &config,
                                                const CPUTopology &topology, std::span<const int> allowed_cores_per_socket);

        /**
         * @brief Count the physical cores that MPI may give to ranks, for every socket that has one.
         *
         * The affinity mask of this process is not the limit: a program that uses OpenMP is bound to one core, and
         * the servers that it starts inherit that mask.
         * @param cores Observed cores of this machine or container.
         */
        static std::vector<int> allowedCoresPerSocket(std::span<const MPICorePlacement> cores);

        /** @brief Print the already initialized device inventory for diagnostics. */
        static void listDevices();

    private:
        /**
         * @brief Restore the admission caller to the first already-native core place.
         * @param places This caller's sealed native runtime geometry.
         * @throws std::runtime_error for foreign/stale admission or failed affinity publication.
         * @details No worker pool is manually rebound: native OpenMP owns its complete lifecycle.
         */
        static void bindNativeCoreMaster(const NativeOpenMPCorePlaces &places);
    };

} // namespace llaminar2
