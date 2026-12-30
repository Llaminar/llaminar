/**
 * @file MPIBootstrap.cpp
 * @brief MPI self-bootstrap with explicit local versus cluster placement.
 *
 * The MPI launcher owns hostfile grammar and slot allocation. Local topology
 * may supply placement only for a local launch; remote ranks size their teams
 * from their own binding before inventory discovery. Never copy this host's
 * CPU set or socket width into a cluster-wide command.
 * Portable diagnostic environment is explicitly exported by name: remote SSH
 * ranks do not inherit the launcher's ordinary environment. Rank/device-local
 * placement and cloud credentials must never cross that boundary implicitly.
 * The shared CPU-only session helper retains launch ownership through exact
 * process retirement. Remote daemons get host-local owners before MPI creates
 * their runtime files. This child can exec exact mpirun while its retained
 * ancestor still owns cleanup after every rank and daemon actually retires.
 *
 * @author David Sanftenberg
 *
 * Cached CPU placement keeps OS NUMA/PU identities separate from MPI logical
 * core indices. Discovery publishes exact per-node facts once; launch and
 * admission reject missing or contradictory observations without rediscovery.
 */

#include "MPIBootstrap.h"
#include <iostream>
#include "MPISessionOwner.h"
#include "ScopedOpenMPPartitionAffinity.h"
#include "Logger.h"
#include "DebugEnv.h"
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <map>
#include <set>
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <limits>
#include <numeric>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Export explicitly supplied diagnostic policy to every MPI child.
         * @param command Launcher argv, before the application executable.
         *
         * OpenMPI's name-only -x form preserves values containing spaces and
         * avoids embedding paths or values in the printed launcher command.
         * This is a propagation allowlist, not a second configuration parser:
         * each rank's ordinary diagnostic authority interprets the same values.
         * Never export the whole environment, backend visibility, CPU affinity,
         * allocator policy or orchestration-provider credentials here.
         */
        void appendDiagnosticEnvironment(std::vector<std::string> &command)
        {
            constexpr const char *names[] = {
                "LLAMINAR_LOG_LEVEL",
                "LLAMINAR_PERF_STATS",
                "LLAMINAR_PERF_STATS_JSON",
                "LLAMINAR_PERF_STATS_CSV",
                "LLAMINAR_PERF_STATS_FILTER",
                "LLAMINAR_PERF_STATS_SUMMARY",
                "LLAMINAR_PERF_STATS_TABLE",
                "LLAMINAR_PERF_STATS_TABLE_LIMIT",
                "LLAMINAR_PERF_STATS_CPU_STAGE_TIMING",
                "LLAMINAR_PERF_STATS_GPU_STAGE_TIMING",
                "LLAMINAR_GPU_STAGE_TIMING",
                "LLAMINAR_GPU_STAGE_TIMING_DETAIL",
                "LLAMINAR_PROFILING",
                "LLAMINAR_QFN_CUDA_MAPPED_RETAINED_M1_HC_FFN_CANDIDATE",
                "LLAMINAR_QFN_RETAINED_M1_HC_FFN_CANDIDATE",
                "LLAMINAR_CPU_AMX",
            };
            for (const char *name : names)
            {
                // Empty/false values are explicit policy too. Export only
                // variables present in the launcher, never invent defaults.
                if (DebugEnv::envValue(name) != nullptr)
                {
                    command.emplace_back("-x");
                    command.emplace_back(name);
                }
            }
        }

        /** @return One shell word for OpenMPI's explicitly shell-parsed remote launch agent. */
        std::string remoteShellWord(const std::string &word)
        {
            std::string result = "'";
            for (char character : word) result += character == '\'' ? "'\\''" : std::string(1, character);
            return result + "'";
        }

        /** @brief Configure launcher-only hwloc discovery before execing MPI. */
        void configureLauncherEnvironment()
        {
            if (debugEnv().mpi_bootstrap.get("HWLOC_COMPONENTS").has_value())
            {
                return;
            }

            // OpenMPI initializes hwloc in the launcher before ranks start. The
            // hwloc GL discovery plugin can block on stale or inaccessible X
            // sockets, so disable only that component by default.
            if (setenv("HWLOC_COMPONENTS", "-gl", 0) != 0)
            {
                LOG_WARN("[MPIBootstrap] Failed to set HWLOC_COMPONENTS=-gl: " << strerror(errno));
            }
            else
            {
                LOG_DEBUG("[MPIBootstrap] Set HWLOC_COMPONENTS=-gl for mpirun launcher");
            }
        }
    }

    // ========================================================================
    // Environment Variable Helpers
    // ========================================================================

    std::optional<std::string> MPIBootstrap::getEnv(const char *var)
    {
        return debugEnv().mpi_bootstrap.get(var);
    }

    // ========================================================================
    // MPI Environment Detection
    // ========================================================================

    MPIEnvironmentInfo MPIBootstrap::detectMPIEnvironment()
    {
        MPIEnvironmentInfo info;

        // Check OpenMPI environment variables
        auto ompi_size = getEnv("OMPI_COMM_WORLD_SIZE");
        auto ompi_rank = getEnv("OMPI_COMM_WORLD_RANK");
        if (ompi_size && ompi_rank)
        {
            info.is_mpi_process = true;
            info.detected_world_size = std::stoi(*ompi_size);
            info.detected_rank = std::stoi(*ompi_rank);
            info.mpi_implementation = "openmpi";
            info.detection_method = "OMPI_COMM_WORLD_*";
            return info;
        }

        // Check MPICH/Intel MPI environment variables
        auto pmi_size = getEnv("PMI_SIZE");
        auto pmi_rank = getEnv("PMI_RANK");
        if (pmi_size && pmi_rank)
        {
            info.is_mpi_process = true;
            info.detected_world_size = std::stoi(*pmi_size);
            info.detected_rank = std::stoi(*pmi_rank);
            info.mpi_implementation = "mpich";
            info.detection_method = "PMI_*";
            return info;
        }

        // Check SLURM environment
        auto slurm_ntasks = getEnv("SLURM_NTASKS");
        auto slurm_procid = getEnv("SLURM_PROCID");
        if (slurm_ntasks && slurm_procid)
        {
            info.is_mpi_process = true;
            info.detected_world_size = std::stoi(*slurm_ntasks);
            info.detected_rank = std::stoi(*slurm_procid);
            info.mpi_implementation = "slurm";
            info.detection_method = "SLURM_*";
            return info;
        }

        // Check generic MPI local rank (some implementations set this)
        auto mpi_localrank = getEnv("MPI_LOCALRANKID");
        if (mpi_localrank)
        {
            info.is_mpi_process = true;
            info.detected_rank = std::stoi(*mpi_localrank);
            info.mpi_implementation = "unknown";
            info.detection_method = "MPI_LOCALRANKID";
            // World size not available from this variable alone
            return info;
        }

        // Also check OMPI_COMM_WORLD_LOCAL_RANK (OpenMPI per-node rank)
        auto ompi_local = getEnv("OMPI_COMM_WORLD_LOCAL_RANK");
        if (ompi_local)
        {
            info.is_mpi_process = true;
            info.detected_rank = std::stoi(*ompi_local);
            info.mpi_implementation = "openmpi";
            info.detection_method = "OMPI_COMM_WORLD_LOCAL_RANK";
            return info;
        }

        // Not running under MPI
        info.is_mpi_process = false;
        info.detection_method = "none";
        return info;
    }

    // ========================================================================
    // CPU Topology Detection
    // ========================================================================

    int MPIBootstrap::getNumaNoneCount()
    {
        // Count NUMA nodes from sysfs
        const std::string numa_path = "/sys/devices/system/node";
        int count = 0;

        try
        {
            if (std::filesystem::exists(numa_path))
            {
                for (const auto &entry : std::filesystem::directory_iterator(numa_path))
                {
                    std::string name = entry.path().filename().string();
                    if (name.substr(0, 4) == "node" && name.size() > 4)
                    {
                        // Check if remaining part is numeric
                        bool is_node = true;
                        for (size_t i = 4; i < name.size(); ++i)
                        {
                            if (!std::isdigit(name[i]))
                            {
                                is_node = false;
                                break;
                            }
                        }
                        if (is_node)
                        {
                            ++count;
                        }
                    }
                }
            }
        }
        catch (const std::exception &)
        {
            // Fallback
        }

        return (count > 0) ? count : 1;
    }

    CPUTopology MPIBootstrap::parseProcCpuinfo()
    {
        CPUTopology topo;
        topo.detection_method = "procfs";

        std::ifstream cpuinfo("/proc/cpuinfo");
        if (!cpuinfo.is_open())
        {
            topo.detection_method = "fallback";
            return topo;
        }

        // Track unique (physical_id, core_id) pairs to count physical cores
        std::set<std::pair<int, int>> socket_core_pairs;
        std::set<int> physical_ids;
        int processor_count = 0;
        int current_physical_id = -1;
        int current_core_id = -1;

        std::string line;
        while (std::getline(cpuinfo, line))
        {
            if (line.find("processor") == 0)
            {
                ++processor_count;
                current_physical_id = -1;
                current_core_id = -1;
            }
            else if (line.find("physical id") == 0)
            {
                size_t colon = line.find(':');
                if (colon != std::string::npos)
                {
                    current_physical_id = std::stoi(line.substr(colon + 1));
                    physical_ids.insert(current_physical_id);
                }
            }
            else if (line.find("core id") == 0)
            {
                size_t colon = line.find(':');
                if (colon != std::string::npos)
                {
                    current_core_id = std::stoi(line.substr(colon + 1));
                    if (current_physical_id >= 0)
                    {
                        socket_core_pairs.insert({current_physical_id, current_core_id});
                    }
                }
            }
        }

        // Calculate topology
        topo.logical_cores = processor_count;
        topo.num_sockets = static_cast<int>(physical_ids.size());
        if (topo.num_sockets == 0)
        {
            topo.num_sockets = 1;
        }

        topo.physical_cores = static_cast<int>(socket_core_pairs.size());
        if (topo.physical_cores == 0)
        {
            topo.physical_cores = processor_count;
        }

        topo.cores_per_socket = topo.physical_cores / topo.num_sockets;
        if (topo.cores_per_socket == 0)
        {
            topo.cores_per_socket = 1;
        }

        topo.threads_per_core = topo.logical_cores / topo.physical_cores;
        if (topo.threads_per_core == 0)
        {
            topo.threads_per_core = 1;
        }

        topo.hyperthreading = (topo.threads_per_core > 1);
        topo.numa_nodes = getNumaNoneCount();

        return topo;
    }

    CPUTopology MPIBootstrap::detectCPUTopology()
    {
        return parseProcCpuinfo();
    }

    std::string MPIBootstrap::getCpuSetForNumaNode(int numa_node)
    {
        if (numa_node < 0)
        {
            return "";
        }

        std::ifstream cpulist_file("/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist");
        if (!cpulist_file.is_open())
        {
            return "";
        }

        std::string cpulist;
        std::getline(cpulist_file, cpulist);
        return cpulist;
    }

    namespace
    {
        std::vector<int> parseCpuList(const std::string &cpulist)
        {
            std::vector<int> cpus;
            std::stringstream ss(cpulist);
            std::string token;
            while (std::getline(ss, token, ','))
            {
                if (token.empty())
                {
                    continue;
                }
                auto dash = token.find('-');
                if (dash == std::string::npos)
                {
                    cpus.push_back(std::stoi(token));
                    continue;
                }
                int start = std::stoi(token.substr(0, dash));
                int end = std::stoi(token.substr(dash + 1));
                if (end < start)
                {
                    std::swap(start, end);
                }
                for (int cpu = start; cpu <= end; ++cpu)
                {
                    cpus.push_back(cpu);
                }
            }
            std::sort(cpus.begin(), cpus.end());
            cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
            return cpus;
        }

        std::string formatCpuList(const std::vector<int> &cpus)
        {
            if (cpus.empty())
            {
                return "";
            }

            std::ostringstream out;
            int range_start = cpus.front();
            int prev = cpus.front();

            auto emit_range = [&](int start, int end)
            {
                if (out.tellp() > 0)
                {
                    out << ",";
                }
                if (start == end)
                {
                    out << start;
                }
                else
                {
                    out << start << "-" << end;
                }
            };

            for (size_t i = 1; i < cpus.size(); ++i)
            {
                int current = cpus[i];
                if (current == prev + 1)
                {
                    prev = current;
                    continue;
                }
                emit_range(range_start, prev);
                range_start = prev = current;
            }
            emit_range(range_start, prev);
            return out.str();
        }

        std::vector<int> readThreadSiblings(int cpu)
        {
            std::ifstream siblings_file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            if (!siblings_file.is_open())
            {
                return {cpu};
            }

            std::string siblings_list;
            std::getline(siblings_file, siblings_list);
            auto siblings = parseCpuList(siblings_list);
            if (siblings.empty())
            {
                siblings.push_back(cpu);
            }
            return siblings;
        }
    }

    std::string MPIBootstrap::getPhysicalCpuSetForNumaNode(int numa_node)
    {
        const std::string full_cpulist = getCpuSetForNumaNode(numa_node);
        if (full_cpulist.empty())
        {
            return "";
        }

        const auto node_cpus = parseCpuList(full_cpulist);
        std::set<int> node_cpu_set(node_cpus.begin(), node_cpus.end());
        std::vector<int> physical_cpus;
        std::set<int> chosen_representatives;

        for (int cpu : node_cpus)
        {
            auto siblings = readThreadSiblings(cpu);

            int representative = INT_MAX;
            for (int sibling : siblings)
            {
                if (node_cpu_set.count(sibling))
                {
                    representative = std::min(representative, sibling);
                }
            }

            if (representative == INT_MAX)
            {
                representative = cpu;
            }

            if (!chosen_representatives.count(representative))
            {
                chosen_representatives.insert(representative);
                physical_cpus.push_back(representative);
            }
        }

        std::sort(physical_cpus.begin(), physical_cpus.end());
        if (physical_cpus.empty())
        {
            return full_cpulist;
        }

        return formatCpuList(physical_cpus);
    }

    // ========================================================================
    // OpenMP Environment Configuration
    // ========================================================================

    MPINUMAMapping MPINUMAMapping::fromObservedPlacement(std::span<const MPICorePlacement> placement,
        std::span<const int> selected_nodes)
    {
        const auto observed = NUMATopology::logicalMPICoresForNUMANodes(placement, selected_nodes);
        if (observed.empty() || observed.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("MPI NUMA mapping requires observed nonempty node membership");
        MPINUMAMapping result;
        std::set<int> unique;
        for (const auto &[node, cpus] : observed)
        {
            if (node < 0 || cpus.empty())
                throw std::invalid_argument("MPI NUMA mapping requires known nodes with logical cores");
            // OpenMPI4.1's original rank-file parser owns a fixed64-byte
            // slot_list and does not reject truncation. Reject unrepresentable
            // native syntax here rather than launch with a partial core set.
            constexpr size_t kOpenMPI41SlotListBytes = 64;
            const auto logical_cores = formatCpuList(cpus);
            if (logical_cores.size() >= kOpenMPI41SlotListBytes)
                throw std::invalid_argument("Observed NUMA logical-core list exceeds OpenMPI4.1 native rankfile slot capacity");
            // Native rankfile syntax consumes global hwloc logical core IDs.
            // This mapping is local-only. OpenMPI4.1 inspects the rankfile
            // before applying --host, so a relative +n0 cannot establish its
            // allocation. Name localhost directly, never an OS NUMA label.
            result.rank_file_contents_ += "rank " + std::to_string(result.nodes_.size()) +
                "=localhost slot=" + logical_cores + "\n";
            result.nodes_.push_back(node);
            for (const int cpu : cpus)
                if (cpu < 0 || !unique.insert(cpu).second)
                    throw std::invalid_argument("MPI NUMA mapping requires distinct original logical core sets");
        }
        result.cpu_set_ = formatCpuList(std::vector<int>(unique.begin(), unique.end()));
        return result;
    }

    void MPIBootstrap::configureOpenMPPlacement(const MPILaunchConfig &config)
    {
        if (config.omp_places.empty() || config.omp_proc_bind.empty())
            throw std::invalid_argument("MPI OpenMP placement and binding policy must be explicit");
        if (setenv("OMP_PLACES", config.omp_places.c_str(), 1) != 0 ||
            setenv("OMP_PROC_BIND", config.omp_proc_bind.c_str(), 1) != 0)
            throw std::runtime_error("Cannot publish MPI OpenMP placement before exec");
    }

    void MPIBootstrap::configureOpenMPEnvironment(const CPUTopology &topology,
                                                  const MPILaunchConfig &config)
    {
        // Determine thread count
        int omp_threads = config.omp_threads_per_rank;
        if (omp_threads <= 0)
        {
            // Auto: use physical cores per socket
            omp_threads = topology.cores_per_socket;
        }

        // Set OpenMP environment variables
        setenv("OMP_NUM_THREADS", std::to_string(omp_threads).c_str(), 1);
        configureOpenMPPlacement(config);
        setenv("OMP_NESTED", "false", 1);
        setenv("OMP_DYNAMIC", "false", 1);

        configureOpenMPWaitPolicy();

        // Intel KMP settings
        setenv("KMP_AFFINITY", "granularity=fine,compact,1,0", 1);
        setenv("KMP_BLOCKTIME", "0", 1);

        // MKL thread settings
        setenv("MKL_NUM_THREADS", std::to_string(omp_threads).c_str(), 1);
        setenv("MKL_DYNAMIC", "false", 1);

        // Llaminar-specific threading policy flags
        if (config.use_physical_cores)
        {
            setenv("LLAMINAR_OMP_USE_PHYSICAL", "1", 1);
        }

        // Log configuration
        LOG_DEBUG("[MPIBootstrap] OpenMP configured: " << omp_threads << " threads, "
                                                       << "places=" << config.omp_places << ", bind=" << config.omp_proc_bind);
    }

    void MPIBootstrap::configureOpenMPWaitPolicy()
    {
        // Preserve an explicit measurement value; otherwise install the
        // measured bounded budget (see kOpenMPIdleSpinCount).
        if (DebugEnv::envValue("GOMP_SPINCOUNT") == nullptr &&
            setenv("GOMP_SPINCOUNT", kOpenMPIdleSpinCount, 0) != 0)
            throw std::runtime_error(std::string("Cannot install the OpenMP idle-spin policy: ") + strerror(errno));
        LOG_DEBUG("[MPIBootstrap] GOMP_SPINCOUNT=" << DebugEnv::envValue("GOMP_SPINCOUNT"));
    }

    // ========================================================================
    // MPI Launch Configuration
    // ========================================================================

    MPILaunchConfig MPIBootstrap::getDefaultConfig(const CPUTopology &topology)
    {
        MPILaunchConfig config;

        // CONSERVATIVE DEFAULT: Single process to avoid heterogeneous device trap
        // Mixed CUDA+ROCm systems fall back to slow MPI host-staged collectives.
        // Users wanting multi-GPU should use explicit --mpi-procs N or --tp-devices.
        // Future: Add --auto-tp for model-aware automatic scaling.
        config.num_procs = 1;

        // Use physical cores per socket for OpenMP threads (full socket for single rank)
        config.omp_threads_per_rank = topology.cores_per_socket * topology.num_sockets;

        // Default binding
        config.bind_to_socket = true;
        config.map_by_socket = true;
        config.use_physical_cores = true;

        return config;
    }

    std::optional<RankCoreReservation> MPIBootstrap::reserveRankCores(const MPILaunchConfig &config,
        const CPUTopology &topology, std::span<const int> allowed_cores_per_socket, int wanted_cores)
    {
        if (!config.hostfile.empty() || config.numa_mapping || !config.bind_to_socket || !config.map_by_socket)
            return std::nullopt;
        std::vector<int> allowed;
        for (const int cores : allowed_cores_per_socket)
            if (cores > 0) allowed.push_back(cores);
        if (allowed.empty() || wanted_cores <= 0)
            return std::nullopt;
        const int ranks = config.num_procs > 0 ? config.num_procs : std::max(1, topology.num_sockets);
        const int sockets = static_cast<int>(allowed.size());
        const int largest = *std::max_element(allowed.begin(), allowed.end());
        if (ranks == 1)
        {
            // One rank may span sockets, but only if it wants more than one socket of the machine has.
            const int available = wanted_cores > topology.cores_per_socket
                ? std::accumulate(allowed.begin(), allowed.end(), 0) : largest;
            const int cores = std::min(wanted_cores, available);
            return RankCoreReservation{.cores = cores, .one_socket = cores <= largest};
        }
        // MPI deals the ranks to the sockets in turn, so the fullest socket holds the rounded-up number.
        const int ranks_per_socket = (ranks + sockets - 1) / sockets;
        const int share = std::max(1, *std::min_element(allowed.begin(), allowed.end()) / ranks_per_socket);
        return RankCoreReservation{.cores = std::min(wanted_cores, share), .one_socket = true};
    }

    // ========================================================================
    // MPI Run Command Building
    // ========================================================================

    std::vector<std::string> MPIBootstrap::buildMPIRunCommand(
        int argc, char *argv[],
        const MPILaunchConfig &config,
        const CPUTopology &topology,
        MPIBootstrapArgumentPolicy arguments, const std::string &observed_numa_rankfile)
    {
        if (arguments != MPIBootstrapArgumentPolicy::FilterLaunchArguments &&
            arguments != MPIBootstrapArgumentPolicy::PreserveOriginalArguments)
            throw std::invalid_argument("Unknown MPI bootstrap argument policy");
        std::vector<std::string> cmd;

        cmd.push_back("mpirun");

        // Number of processes
        int num_procs = config.num_procs;
        if (config.numa_mapping)
        {
            if (!config.hostfile.empty() || !config.cpu_set.empty() || config.bind_to_socket || config.map_by_socket ||
                (num_procs > 0 && static_cast<size_t>(num_procs) != config.numa_mapping->nodes().size()))
                throw std::invalid_argument("Observed NUMA mapping requires one local rank per node and no competing placement");
            num_procs = static_cast<int>(config.numa_mapping->nodes().size());
            if (observed_numa_rankfile.empty() || observed_numa_rankfile.find_first_of("\n\r") != std::string::npos)
                throw std::invalid_argument("Observed NUMA mapping requires its original guardian-owned rankfile");
        }
        else if (!observed_numa_rankfile.empty())
            throw std::invalid_argument("A NUMA rankfile cannot replace an undeclared launcher placement");
        if (num_procs <= 0 && config.hostfile.empty())
        {
            num_procs = topology.num_sockets;
        }

        // Omitting -np delegates cluster slot admission to MPI itself. Parsing
        // a subset of hostfile grammar here would create a second authority
        // and could silently launch only this machine after a parse failure.
        if (num_procs > 0)
        {
            cmd.push_back("-np");
            cmd.push_back(std::to_string(num_procs));
        }

        // Hostfile for multi-machine
        if (!config.hostfile.empty())
        {
            cmd.push_back("--hostfile");
            cmd.push_back(config.hostfile);
            // Daemons initialize PMIx before an app rank exists. Each remote
            // host must create and retire its own roots, never inherit a path
            // that exists only in the launcher's filesystem namespace.
            cmd.push_back("--launch-agent");
            cmd.push_back(remoteShellWord(MPISessionOwner::launcherExecutable().string()) +
                          " --mpi-daemon --session-base /tmp -- orted");
        }

        const int pe_threads = config.omp_threads_per_rank > 0
                                   ? config.omp_threads_per_rank
                                   : std::max(1, topology.cores_per_socket);
        // OpenMPI PE reservation counts physical cores, not SMT threads. When
        // multiple ranks share the host and the user requests an SMT thread
        // count above physical cores/rank, cap PE to the rank's physical share
        // while keeping OMP_NUM_THREADS at the exact requested thread budget.
        const int max_pe_per_rank =
            (num_procs > 1 && topology.physical_cores > 0)
                ? std::max(1, topology.physical_cores / num_procs)
                : pe_threads;
        const int mapped_pe_threads = config.reservation ? config.reservation->cores
                                                         : std::min(pe_threads, max_pe_per_rank);
        const bool use_pe_mapping =
            config.hostfile.empty() &&
            config.bind_to_socket &&
            config.map_by_socket &&
            mapped_pe_threads > 1;
        const bool pe_fits_socket = config.reservation
            ? config.reservation->one_socket
            : mapped_pe_threads <= std::max(1, topology.cores_per_socket);

        // Process binding. OpenMPI requires bind-to core when a mapping
        // requests multiple processing elements per rank; bind-to socket with
        // PE=N is rejected and plain bind-to socket may bind only one core plus
        // its SMT sibling on some systems.
        if (config.numa_mapping)
        {
            // OpenMPI4.1 aliases cpu-set to its rank-file mapper, which
            // conflicts with explicit ppr mapping and replaces NUMA binding.
            // Use its native per-rank map directly, with the cached complete
            // logical core set for each observed NUMA partition.
            // The rankfile names the local host directly; no scheduler/hostfile
            // allocation or competing --host selector is needed.
            cmd.insert(cmd.end(), {"--rankfile", observed_numa_rankfile,
                "--mca", "rmaps_rank_file_physical", "0",
                "--mca", "hwloc_base_use_hwthreads_as_cpus", "0"});
        }
        if (config.bind_to_socket)
        {
            cmd.push_back("--bind-to");
            cmd.push_back(use_pe_mapping ? "core" : "socket");
        }

        // Process mapping
        if (config.map_by_socket)
        {
            cmd.push_back("--map-by");
            if (use_pe_mapping)
            {
                std::ostringstream mapping;
                mapping << (pe_fits_socket ? "socket" : "slot")
                        << ":PE=" << mapped_pe_threads;
                cmd.push_back(mapping.str());
            }
            else
            {
                cmd.push_back("socket");
            }
        }

        // Optional explicit CPU affinity set
        if (!config.cpu_set.empty())
        {
            if (!config.hostfile.empty())
                throw std::invalid_argument(
                    "A launcher-local CPU set cannot be applied to a hostfile cluster");
            cmd.push_back("--cpu-set");
            cmd.push_back(config.cpu_set);
        }

        // Report bindings
        if (config.report_bindings)
        {
            cmd.push_back("--report-bindings");
        }

        // Oversubscribe (allow more ranks than slots)
        if (config.oversubscribe)
        {
            cmd.push_back("--oversubscribe");
        }

        // MCA parameters for optimization
        cmd.push_back("--mca");
        cmd.push_back("mpi_leave_pinned");
        cmd.push_back("1");

        // Native MPI owns local-copy capability selection (CMA on supported
        // Linux hosts). A CLI override would disable that path and also defeat
        // an operator's inherited MCA setting. Preserve both sources of intent.

        // Portable names only: remote ranks resolve their own worker geometry.
        // This native launcher does not create a managed receipt or run its helper.
        for (const char *name : {"OMP_PLACES", "OMP_PROC_BIND"})
        {
            cmd.emplace_back("-x");
            cmd.emplace_back(name);
        }
        appendDiagnosticEnvironment(cmd);
        // Runtime scheduling policy, not diagnostics: remote ranks load libgomp
        // before main(), so the launcher-installed idle-spin budget must reach
        // them by name. Local ranks inherit it; exporting it is identical.
        if (DebugEnv::envValue("GOMP_SPINCOUNT") != nullptr)
        {
            cmd.emplace_back("-x");
            cmd.emplace_back("GOMP_SPINCOUNT");
        }

        // MPI owns this explicit option/application delimiter. The shared
        // session owner validates only that prefix, never opaque app flags.
        cmd.push_back("--");
        // argv[0] and every application argument retain their original meaning.
        cmd.push_back(argv[0]);

        // Copy original arguments according to the application parser ownership.
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];

            // An opaque diagnostic wrapper validates its complete original CLI
            // again in the child. Preserve even flags after its -- separator;
            // rank membership was already resolved in the MPI command prefix.
            if (arguments == MPIBootstrapArgumentPolicy::PreserveOriginalArguments)
            {
                cmd.push_back(argv[i]);
                continue;
            }

            // Retain --mpi-procs: it is also original application configuration
            // and must survive the child parser/runtime evidence boundary. An
            // existing MPI environment prevents recursive self-launch.
            // Consume only launcher actions already performed by this process.
            if (arg == "--mpi-bootstrap" ||
                arg == "--mpi-dry-run")
            {
                continue;
            }

            cmd.push_back(argv[i]);
        }

        return cmd;
    }

    // ========================================================================
    // Self-Launch via mpirun
    // ========================================================================

    int MPIBootstrap::selfLaunchMPI(int argc, char *argv[],
                                    const MPILaunchConfig &config,
                                    const CPUTopology &topology,
                                    MPIBootstrapArgumentPolicy arguments)
    {
        if (config.hostfile.empty())
            configureOpenMPEnvironment(topology, config);
        else
        {
            configureOpenMPPlacement(config); // Never export the launcher's numeric geometry.
            configureOpenMPWaitPolicy(); // Remote ranks receive it through -x.
        }
        configureLauncherEnvironment();

        MPISessionOwner::requireProcessOwner();
        std::optional<MPISessionOwner::SharedFile> numa_rankfile;
        if (config.numa_mapping)
        {
            const auto directory = MPISessionOwner::sharedDirectory();
            if (!directory)
                throw std::logic_error("Observed NUMA launch requires its original guardian-owned directory");
            // Independent frontend children may share one process guardian.
            // A successful exec retains its file until that ancestor retires;
            // never collide with or replace a sibling launch's original file.
            numa_rankfile.emplace(directory->createUnique("observed-numa.rankfile-"));
            const auto &contents = config.numa_mapping->rankFileContents();
            size_t written = 0;
            while (written < contents.size())
            {
                const auto count = ::write(numa_rankfile->descriptor(), contents.data() + written,
                    contents.size() - written);
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0)
                    throw std::runtime_error("Cannot write original observed-NUMA rankfile");
                written += static_cast<size_t>(count);
            }
            numa_rankfile->requireExtent(contents.size());
        }
        // On exec failure SharedFile authenticates and removes its exact inode.
        // Successful exec retains the name beneath the original ancestor until
        // all native MPI descendants retire and that owner removes its roots.
        auto cmd = buildMPIRunCommand(argc, argv, config, topology, arguments,
            numa_rankfile ? numa_rankfile->path() : std::string{});

        // The main-entry ancestor already owns this complete process subtree.
        // Replacing this child with mpirun keeps one owner for all its ranks.
        std::vector<char *> c_argv;
        for (auto &s : cmd) c_argv.push_back(s.data());
        c_argv.push_back(nullptr);

        // Log what we're executing
        std::ostringstream cmd_str;
        for (size_t i = 0; i < cmd.size(); ++i)
        {
            if (i > 0)
                cmd_str << " ";
            // Quote arguments with spaces
            if (cmd[i].find(' ') != std::string::npos)
            {
                cmd_str << "\"" << cmd[i] << "\"";
            }
            else
            {
                cmd_str << cmd[i];
            }
        }
        LOG_DEBUG("[MPIBootstrap] Launching: " << cmd_str.str());

        // The helper stays alive until mpirun, local peers and daemon children
        // have actually retired, then removes only its original private roots.
        // A replacement process inherits this thread's native mask. Retain
        // the current admitted OpenMP partition across exec, before retiring
        // startup loans; on exec failure the caller's original place restores.
        const ScopedOpenMPPartitionAffinity launcher_partition;
        MPISessionOwner::retireStartupLoansForMPILaunch();
        execvp("mpirun", c_argv.data());

        // If we get here, exec failed
        LOG_ERROR("[MPIBootstrap] Failed to exec owned mpirun: " << strerror(errno));
        return -1;
    }

    // ========================================================================
    // Configuration Summary
    // ========================================================================

    void MPIBootstrap::printConfigurationSummary(const CPUTopology &topology,
                                                 const MPILaunchConfig &config,
                                                 const MPIEnvironmentInfo &env)
    {
        std::cout << "=== Llaminar MPI Configuration ===" << std::endl;

        // System topology
        std::cout << "System: " << topology.num_sockets << " socket(s), "
                  << topology.cores_per_socket << " cores/socket, "
                  << topology.numa_nodes << " NUMA node(s)" << std::endl;
        std::cout << "Topology: " << topology.physical_cores << " physical cores, "
                  << topology.logical_cores << " logical cores" << std::endl;
        std::cout << "Hyperthreading: " << (topology.hyperthreading ? "Yes" : "No")
                  << " (" << topology.threads_per_core << " threads/core)" << std::endl;

        // MPI configuration
        int num_procs = config.numa_mapping ? static_cast<int>(config.numa_mapping->nodes().size()) :
            (config.num_procs > 0 ? config.num_procs : topology.num_sockets);
        int omp_threads = config.omp_threads_per_rank > 0
                              ? config.omp_threads_per_rank
                              : topology.cores_per_socket;

        std::cout << "MPI: ";
        if (!config.hostfile.empty() && config.num_procs <= 0)
            std::cout << "hostfile-defined slots";
        else
            std::cout << num_procs << " process(es)";
        if (!config.hostfile.empty())
        {
            std::cout << " (hostfile: " << config.hostfile << ")";
        }
        std::cout << std::endl;

        std::cout << "OpenMP: "
                  << (config.hostfile.empty() ? std::to_string(omp_threads)
                                               : "rank-local physical-core count")
                  << " threads/rank, "
                  << "places=" << config.omp_places << ", "
                  << "bind=" << config.omp_proc_bind << std::endl;

        if (!config.cpu_set.empty())
        {
            std::cout << "CPU Set: " << config.cpu_set << std::endl;
        }

        if (config.numa_mapping)
            std::cout << "Placement: native rankfile, one rank per observed NUMA partition, logical cores: "
                      << config.numa_mapping->cpuSet() << std::endl;

        // MPI environment status
        if (env.is_mpi_process)
        {
            std::cout << "Status: Running under MPI (" << env.mpi_implementation
                      << ", detected via " << env.detection_method << ")" << std::endl;
            if (env.detected_rank >= 0)
            {
                std::cout << "Rank: " << env.detected_rank;
                if (env.detected_world_size > 0)
                {
                    std::cout << "/" << env.detected_world_size;
                }
                std::cout << std::endl;
            }
        }
        else
        {
            std::cout << "Status: Not running under MPI (will self-launch)" << std::endl;
        }

        std::cout << std::endl;
    }

} // namespace llaminar2
