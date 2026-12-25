/**
 * @file MPIBootstrapPhase.cpp
 * @brief Pre-MPI topology planning, NUMA resolution, and MPI self-launch
 *
 * Parsed device declarations first constrain the canonical startup authority.
 * This precedes every inventory query in both the launcher and its MPI children:
 * naming a CPU domain must not create foreign CUDA/HIP contexts merely to choose
 * a NUMA placement. The same intent then selects the CPU MPI tuning profile.
 * An explicit CPU node requires a real physical-core set before self-launch;
 * unresolved locality never disables the default full-team MPI binding.
 * Native OpenMP owns the capacity-ordered place list before MPI admission;
 * process-local startup publication survives worker retirement and recreation
 * without per-region scheduler calls or a manually mirrored worker pool.
 */

#include "app/MPIBootstrapPhase.h"
#include "backends/ComputeBackend.h"
#include "backends/HardwareInventory.h"
#include "config/ConfigValidator.h"
#include <array>
#include "utils/Logger.h"
#include "utils/DebugEnv.h"
#include "utils/NUMATopology.h"
#include "utils/ScopedOpenMPPartitionAffinity.h"
#include <omp.h>
#include <sched.h>
#include <iostream>
#include <algorithm>
#include <sstream>
#include <fstream>
#include <unordered_map>
#include <map>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <charconv>
#include <optional>
#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <sys/syscall.h>
#include <mpi.h>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Whether this rank was self-launched with one worker per physical core.
         * @return True when original entry admitted the launcher's native core policy.
         * @details Socket-wide ranks retain their authored policy without a core token.
         */
        bool selfBootstrappedCorePlaces()
        {
            const char *self = DebugEnv::envValue("LLAMINAR_SELF_BOOTSTRAPPED");
            return self && std::string_view(self)=="1" && NativeCPUPlacement::hasCoreAdmission();
        }
    } // namespace

    BootstrapDeviceIntent MPIBootstrapPhase::classifyDeviceIntent(
        const OrchestrationConfig &config)
    {
        if ((!config.topology_string.empty() ||
             !config.topology_file_path.empty()) && !config.topology_tree)
        {
            // An unparsed tree is not evidence of a CPU-only deployment.
            return BootstrapDeviceIntent::Automatic;
        }
        BootstrapDeviceIntent intent = config.cpu_global_tp_all_local
                                          ? BootstrapDeviceIntent::CpuOnly
                                          : BootstrapDeviceIntent::Automatic;
        const auto include = [&](const GlobalDeviceAddress &address)
        {
            if (!address.isCPU())
                intent = BootstrapDeviceIntent::Accelerator;
            else if (intent == BootstrapDeviceIntent::Automatic)
                intent = BootstrapDeviceIntent::CpuOnly;
        };
        if (config.device_for_this_rank)
            include(*config.device_for_this_rank);
        for (const auto &[rank, address] : config.device_map)
            include(address);
        for (const auto &address : config.tp_devices)
            include(address);
        for (const auto &domain : config.domain_definitions)
            for (const auto &address : domain.devices)
                include(address);
        if (config.topology_tree)
            for (const auto *leaf : config.topology_tree->root.leafDevices())
                include(leaf->device);
        if (const auto &overlay = config.moe_routed_expert_plan;
            overlay && overlay->usesExpertOverlayAuthority())
        {
            // Include both ownership axes. Looking only at the continuation
            // device would accidentally suppress GPU experts in a CPU/GPU tier.
            for (const auto &domain : overlay->domains)
                for (const auto &address : domain.participants)
                    include(address);
            for (const auto &domain : overlay->dense_domains)
                for (const auto &address : domain.participants)
                    include(address);
        }
        if (intent == BootstrapDeviceIntent::Automatic)
        {
            // A CPU-only hard filter is compute intent even before a device
            // has been selected. Honor it before backend discovery so remote
            // CPU admission does not initialize excluded GPU runtimes.
            const AutomaticOrchestrationRequest automatic(config.automatic_planning);
            if (!automatic.allows(DeviceType::CUDA) && !automatic.allows(DeviceType::ROCm))
                return BootstrapDeviceIntent::CpuOnly;
        }
        return intent;
    }

    BootstrapDeviceIntent MPIBootstrapPhase::installDeviceStartupIntent(
        const OrchestrationConfig &config)
    {
        const auto intent = classifyDeviceIntent(config);
        if (intent == BootstrapDeviceIntent::CpuOnly)
        {
            // Export before self-launch and refresh before in-process discovery.
            // Never erase a caller's operational exclusions for another mode.
            if (setenv("LLAMINAR_FORCE_CPU_ONLY_STARTUP", "1", 1) != 0)
                throw std::runtime_error("Could not export CPU-only startup intent");
            mutableDebugEnv().backend_startup.reload();
        }
        return intent;
    }

    // =========================================================================
    // Static helpers (extracted from anonymous namespace in Main.cpp)
    // =========================================================================

    std::vector<int> MPIBootstrapPhase::parseCpuList(const std::string &cpulist)
    { return NativeCPUPlacement::parseCpuList(cpulist); }

    int MPIBootstrapPhase::detectCpuNumaNode(int cpu)
    {
        const std::string cpu_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
        for (int node = 0; node < 256; ++node)
        {
            if (std::filesystem::exists(cpu_path + "node" + std::to_string(node)))
            {
                return node;
            }
        }
        return -1;
    }

    std::set<int> MPIBootstrapPhase::resolveInferenceNUMANodes(
        const OrchestrationConfig &config,
        const DeviceManager &dm,
        const CPUTopology &cpu_topology)
    {
        if (const auto *hardware = dm.hardware();
            hardware && !hardware->cpu_numa_devices.empty())
        {
            std::vector<ComputeDevice> observed(dm.devices().begin(), dm.devices().end());
            observed.reserve(observed.size() + hardware->cpu_numa_devices.size());
            for (const auto &[node, cpu_device] : hardware->cpu_numa_devices)
            {
                (void)node;
                observed.push_back(cpu_device);
            }
            return resolveInferenceNUMANodes(config, observed, cpu_topology);
        }
        return resolveInferenceNUMANodes(config, dm.devices(), cpu_topology);
    }

    std::set<int> MPIBootstrapPhase::resolveInferenceNUMANodes(
        const OrchestrationConfig &config,
        std::span<const ComputeDevice> devices,
        const CPUTopology &cpu_topology)
    {
        std::set<int> numa_nodes;

        auto device_numa = [&](const GlobalDeviceAddress &addr) -> int
        {
            if (addr.isCPU())
                return addr.numa_node;

            ComputeBackendType bt = addr.isCUDA() ? ComputeBackendType::GPU_CUDA
                                                  : ComputeBackendType::GPU_ROCM;
            for (const auto &dev : devices)
            {
                if (dev.type == bt && dev.device_id == addr.device_ordinal)
                    return dev.numa_node;
            }
            return -1;
        };

        // CPU modes
        if (config.cpu_global_tp_all_local)
        {
            for (int n = 0; n < cpu_topology.numa_nodes; ++n)
                numa_nodes.insert(n);
            return numa_nodes;
        }

        if (config.device_for_this_rank.has_value() &&
            config.device_for_this_rank->isCPU() &&
            config.device_for_this_rank_numa_explicit)
        {
            if (!config.device_for_this_rank->hasValidNuma())
                throw std::invalid_argument(
                    "Explicit CPU NUMA placement requires a non-negative node");
            numa_nodes.insert(config.device_for_this_rank->numa_node);
            return numa_nodes;
        }

        // Explicit GPU modes
        if (config.device_for_this_rank.has_value() && config.device_for_this_rank->isGPU())
        {
            int n = device_numa(*config.device_for_this_rank);
            if (n >= 0)
                numa_nodes.insert(n);
        }

        for (const auto &[rank_id, addr] : config.device_map)
        {
            int n = device_numa(addr);
            if (n >= 0)
                numa_nodes.insert(n);
        }

        for (const auto &addr : config.tp_devices)
        {
            int n = device_numa(addr);
            if (n >= 0)
                numa_nodes.insert(n);
        }

        for (const auto &dom : config.domain_definitions)
        {
            for (const auto &addr : dom.devices)
            {
                int n = device_numa(addr);
                if (n >= 0)
                    numa_nodes.insert(n);
            }
        }

        if (!numa_nodes.empty())
            return numa_nodes;

        // Simple TP (auto-pick GPUs)
        if (config.tp_degree > 1)
        {
            std::vector<const ComputeDevice *> gpus;
            for (const auto &dev : devices)
            {
                if (dev.type == ComputeBackendType::GPU_CUDA ||
                    dev.type == ComputeBackendType::GPU_ROCM)
                    gpus.push_back(&dev);
            }

            int count = std::min(static_cast<int>(gpus.size()), config.tp_degree);
            for (int i = 0; i < count; ++i)
            {
                if (gpus[i]->numa_node >= 0)
                    numa_nodes.insert(gpus[i]->numa_node);
            }

            if (!numa_nodes.empty())
                return numa_nodes;
        }

        // Automatic planning/serving discovery: launch one MPI rank per observed
        // NUMA node owning an eligible requested compute backend (Rule 5: each rank
        // owns GPUs/CPUs only on its local NUMA node). Single-backend filters stay
        // confined to the NUMA node(s) carrying that backend; heterogeneous filters
        // (e.g., cuda,rocm or cuda,cpu) discover every eligible NUMA partition
        // without requiring manual --mpi-procs.
        const bool has_explicit_placement =
            detectDeviceSelectionMode(config) != DeviceSelectionMode::UNSPECIFIED ||
            config.cpu_global_tp_all_local || config.pp_degree > 1 ||
            config.cpu_layers > 0 || config.tp_local_degree > 1 ||
            config.tp_global_degree > 1 || config.heterogeneous_mode ||
            (config.moe_routed_expert_plan && config.moe_routed_expert_plan->enabled);
        const bool is_automatic_request =
            config.planning_mode == OrchestrationPlanningMode::Automatic ||
            (config.planning_mode == OrchestrationPlanningMode::InferFromPlacement &&
             !has_explicit_placement && config.config_file_path.empty());
        if (is_automatic_request)
        {
            const AutomaticOrchestrationRequest automatic(config.automatic_planning);
            bool saw_observed_cpu_numa = false;
            for (const auto &dev : devices)
            {
                if (dev.numa_node < 0)
                    continue;
                if (dev.type == ComputeBackendType::GPU_CUDA &&
                    automatic.allows(DeviceType::CUDA))
                {
                    numa_nodes.insert(dev.numa_node);
                }
                else if (dev.type == ComputeBackendType::GPU_ROCM &&
                         automatic.allows(DeviceType::ROCm))
                {
                    numa_nodes.insert(dev.numa_node);
                }
                else if (dev.type == ComputeBackendType::CPU &&
                         automatic.allows(DeviceType::CPU))
                {
                    numa_nodes.insert(dev.numa_node);
                    saw_observed_cpu_numa = true;
                }
            }
            if (automatic.allows(DeviceType::CPU) && !saw_observed_cpu_numa)
            {
                for (int n = 0; n < cpu_topology.numa_nodes; ++n)
                    numa_nodes.insert(n);
            }
            if (!numa_nodes.empty())
                return numa_nodes;
        }

        // Default: NUMA 0
        numa_nodes.insert(0);
        return numa_nodes;
    }

    int MPIBootstrapPhase::physicalRepresentativeForCpu(int cpu)
    { return NativeCPUPlacement::physicalRepresentativeForCpu(cpu); }

    long MPIBootstrapPhase::cpuCapacity(int cpu,const std::string &root)
    { return NativeCPUPlacement::cpuCapacity(cpu,root); }

    std::vector<int> MPIBootstrapPhase::capacityOrderedCpus(std::vector<int> cpus,const std::string &root)
    { return NativeCPUPlacement::capacityOrderedCpus(std::move(cpus),root); }

    std::vector<std::vector<int>> MPIBootstrapPhase::capacityOrderedCorePlaces(
        const std::vector<int> &cpus,const std::string &root)
    { return NativeCPUPlacement::capacityOrderedCorePlaces(cpus,root); }

    void MPIBootstrapPhase::bindNativeCoreMaster(const NativeOpenMPCorePlaces &places)
    {
        int initialized=0;
        if(&NativeCPUPlacement::admission()!=&places || MPI_Initialized(&initialized)!=MPI_SUCCESS || initialized)
            throw std::runtime_error("Foreign, stale or late native OpenMP core place admission");
        cpu_set_t master;
        CPU_ZERO(&master);
        for(const int cpu:places.places_.front())CPU_SET(cpu,&master);
        if(::sched_setaffinity(0,sizeof(master),&master)!=0)
            throw std::runtime_error("Cannot bind rank master to its native OpenMP core place");
    }

    bool MPIBootstrapPhase::verifyStartupThreadAffinity(int required_numa,
                                                        bool require_physical_only,
                                                        std::string &details)
    {
        const int max_threads = std::max(1, omp_get_max_threads());
        std::vector<int> observed_cpu(max_threads, -1);
        struct ThreadObservation {
            int omp_thread_num = -1;
            int place_num = -1;
            int place_proc_count = -1;
            std::vector<int> place_proc_ids;
            int mask_count = -1;
            std::vector<int> mask_cpus;
            int current_cpu = -1;
            long os_tid = -1;
            int error = 0;
        };
        std::vector<ThreadObservation> observations(
            static_cast<std::size_t>(max_threads));
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            if (tid >= 0 && tid < static_cast<int>(observed_cpu.size()))
            {
                observed_cpu[tid] = sched_getcpu();
                auto &o = observations[static_cast<std::size_t>(tid)];
                o.omp_thread_num = tid;
                o.os_tid = static_cast<long>(syscall(SYS_gettid));
                o.place_num = omp_get_place_num();
                o.current_cpu = sched_getcpu();
                if (o.place_num >= 0)
                {
                    o.place_proc_count = omp_get_place_num_procs(o.place_num);
                    o.place_proc_ids.resize(static_cast<std::size_t>(o.place_proc_count));
                    omp_get_place_proc_ids(o.place_num, o.place_proc_ids.data());
                }
                cpu_set_t thread_mask;
                CPU_ZERO(&thread_mask);
                if (sched_getaffinity(0, sizeof(thread_mask), &thread_mask) != 0)
                    o.error = errno;
                else
                {
                    o.mask_count = CPU_COUNT(&thread_mask);
                    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
                        if (CPU_ISSET(cpu, &thread_mask))
                            o.mask_cpus.push_back(cpu);
                }
            }
        }
        for (const auto &o : observations)
        {
            std::string place_ids, mask_listed;
            for (const int id : o.place_proc_ids) place_ids += " " + std::to_string(id);
            for (const int cpu : o.mask_cpus) mask_listed += " " + std::to_string(cpu);
            std::fprintf(stderr,
                "[verify-diag] worker os_tid=%ld omp_thread_num=%d place=%d "
                "place_procs=%d[%s] mask_count=%d mask=[%s] getcpu=%d error=%d\n",
                o.os_tid, o.omp_thread_num, o.place_num,
                o.place_proc_count, place_ids.c_str(),
                o.mask_count, mask_listed.c_str(), o.current_cpu, o.error);
        }

        std::set<int> numa_nodes;
        std::unordered_map<int, int> physical_core_usage;

        for (int cpu : observed_cpu)
        {
            if (cpu < 0)
            {
                details = "failed to sample CPU for one or more OpenMP threads";
                return false;
            }

            const int numa = detectCpuNumaNode(cpu);
            if (numa >= 0)
            {
                numa_nodes.insert(numa);
            }

            if (require_physical_only)
            {
                const int rep = physicalRepresentativeForCpu(cpu);
                physical_core_usage[rep] += 1;
            }
        }

        if (!numa_nodes.empty())
        {
            if (numa_nodes.size() > 1)
            {
                std::ostringstream oss;
                oss << "threads are spread across NUMA nodes";
                bool first = true;
                oss << " [";
                for (int n : numa_nodes)
                {
                    if (!first)
                    {
                        oss << ",";
                    }
                    first = false;
                    oss << n;
                }
                oss << "]";
                details = oss.str();
                return false;
            }

            if (required_numa >= 0 && *numa_nodes.begin() != required_numa)
            {
                std::ostringstream oss;
                oss << "threads are pinned to NUMA " << *numa_nodes.begin()
                    << " but required NUMA is " << required_numa;
                details = oss.str();
                return false;
            }
        }

        if (require_physical_only)
        {
            for (const auto &[rep, count] : physical_core_usage)
            {
                if (count > 1)
                {
                    std::ostringstream oss;
                    oss << "multiple OpenMP threads share physical core representative CPU " << rep;
                    details = oss.str();
                    return false;
                }
            }
        }

        details = "ok";
        return true;
    }

    void MPIBootstrapPhase::listDevices()
    {
        auto &dm = DeviceManager::instance();
        dm.initialize(-1, false); // No tables — printed post-MPI via InventoryPrinter

        const auto &devices = dm.devices();

        LOG_DEBUG("\n=== Available Devices ===\n\n");
        for (size_t i = 0; i < devices.size(); ++i)
        {
            const auto &dev = devices[i];
            LOG_DEBUG("Device " << i << ": ");

            switch (dev.type)
            {
            case ComputeBackendType::CPU:
                LOG_DEBUG("CPU");
                break;
            case ComputeBackendType::GPU_CUDA:
                LOG_DEBUG("GPU (CUDA) - " << dev.name);
                break;
            case ComputeBackendType::GPU_ROCM:
                LOG_DEBUG("GPU (ROCm) - " << dev.name);
                break;
            case ComputeBackendType::GPU_VULKAN:
                LOG_DEBUG("GPU (Vulkan) - " << dev.name);
                break;
            case ComputeBackendType::GPU_METAL:
                LOG_DEBUG("GPU (Metal) - " << dev.name);
                break;
            }

            if (dev.total_memory_bytes > 0)
            {
                double total_gb = dev.total_memory_bytes / (1024.0 * 1024.0 * 1024.0);
                double free_gb = dev.free_memory_bytes / (1024.0 * 1024.0 * 1024.0);
                LOG_DEBUG(" (" << total_gb << " GB total, " << free_gb << " GB free)");
            }

            LOG_DEBUG("\n");
        }

        LOG_DEBUG("\n");
    }

    // =========================================================================
    // Main execute method
    // =========================================================================

    MPILaunchConfig MPIBootstrapPhase::discoveryLaunchConfig(const OrchestrationConfig &config)
    {
        const bool local_auto_world = config.hostfile.empty() &&
            !config.execution_rank_selection && config.mpi_procs > 0 &&
            std::holds_alternative<AutomaticOrchestrationRequest>(
                resolveOrchestrationIntent(config));
        if (config.hostfile.empty() && !config.execution_rank_selection &&
            !local_auto_world)
            throw std::invalid_argument(
                "Discovery launch requires a hostfile, saved execution selection, or an automatic MPI world size");
        if (config.execution_rank_selection)
        {
            if (config.hostfile.empty() && config.mpi_procs <= 0)
                throw std::invalid_argument("Saved local execution selection requires its discovery MPI process count");
            if (config.mpi_procs > 0 && std::any_of(
                    config.execution_rank_selection->discoveryRanks().begin(),
                    config.execution_rank_selection->discoveryRanks().end(),
                    [&](int rank) { return rank >= config.mpi_procs; }))
                throw std::invalid_argument("Saved execution selection exceeds the requested discovery MPI process count");
        }
        MPILaunchConfig launch;
        launch.hostfile = config.hostfile;
        launch.num_procs = config.mpi_procs;
        launch.report_bindings = config.mpi_verbose || config.verbose_level > 0;
        launch.verbose = config.mpi_verbose;
        launch.oversubscribe = config.mpi_oversubscribe;
        // Authored budget intent travels to the per-rank helper: Explicit
        // when the operator authored a positive worker count, AutoLocal
        // otherwise (each rank's helper resolves from its OWN admitted
        // places — heterogeneous hosts never receive a launcher-local
        // automatic number).
        launch.omp_threads_per_rank = config.n_threads > 0 ? config.n_threads : 0;
        // MPI maps/binds sockets using each host's hwloc discovery. Thread
        // counts and CPU indices are deliberately absent from this command.
        return launch;
    }

    void MPIBootstrapPhase::configureRequestedCPUThreads(const OrchestrationConfig &config)
    {
        if (config.n_threads > 0)
        {
            if (setenv("OMP_NUM_THREADS", std::to_string(config.n_threads).c_str(), 1) != 0)
                throw std::runtime_error("Cannot publish requested CPU thread count");
            omp_set_num_threads(config.n_threads);
        }
        // Scratch and service observations require the admitted team, not an
        // OpenMP runtime that silently shrinks it under external load.
        omp_set_dynamic(0);
    }

    void MPIBootstrapPhase::applyRequestedOpenMPThreads(MPILaunchConfig &launch_config,
                                                        const OrchestrationConfig &config) noexcept
    {
        if (config.n_threads > 0)
        {
            launch_config.omp_threads_per_rank = config.n_threads;
        }
    }

    void MPIBootstrapPhase::configureClusterRankThreads(const OrchestrationConfig &config,
                                                       const NativeOpenMPCorePlaces &places)
    {
        int initialized=0;
        if(&NativeCPUPlacement::admission()!=&places || MPI_Initialized(&initialized)!=MPI_SUCCESS || initialized)
            throw std::runtime_error("Rank worker configuration requires original native CPU startup admission");
        // Observe the whole admitted partition, not the pre-main first place.
        // Retire this temporary mask before installing permanent team placement:
        // restoring an old master place afterward would overlap another worker.
        cpu_set_t affinity;
        CPU_ZERO(&affinity);
        {
            const ScopedOpenMPPartitionAffinity admitted_partition;
            if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0)
                throw std::runtime_error("Cannot read MPI rank affinity for cluster worker admission");
        }
        std::map<int, int> physical_cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &affinity))
                physical_cores.try_emplace(physicalRepresentativeForCpu(cpu), cpu);
        if (physical_cores.empty() || physical_cores.contains(-1))
            throw std::runtime_error("MPI cluster rank has no valid physical-core binding");
        MPILaunchConfig workers;
        workers.omp_threads_per_rank = config.n_threads > 0
            ? config.n_threads : static_cast<int>(physical_cores.size());
        workers.omp_places = places.encoding_;
        switch(places.binding_)
        {
        case omp_proc_bind_close:workers.omp_proc_bind="close";break;
        case omp_proc_bind_spread:workers.omp_proc_bind="spread";break;
        case omp_proc_bind_true:workers.omp_proc_bind="true";break;
        case omp_proc_bind_master:workers.omp_proc_bind="master";break;
        default:throw std::runtime_error("Unsupported native physical-core binding policy");
        }
        MPIBootstrap::configureOpenMPEnvironment(MPIBootstrap::detectCPUTopology(), workers);
        // libgomp may already have parsed its environment before main(). The
        // explicit runtime operation makes the observed team size authoritative.
        omp_set_dynamic(0);
        omp_set_num_threads(workers.omp_threads_per_rank);

        // Worker creation and replacement consume the same native place table.
        // Only the caller needs restoration after temporary partition observation.
        bindNativeCoreMaster(places);
    }

    BootstrapResult MPIBootstrapPhase::execute(const OrchestrationConfig &config,
                                               int argc, char *argv[],
                                               MPIBootstrapArgumentPolicy arguments)
    {
        // Native rank placement comes only from original process entry. An
        // inherited helper marker or receipt must never select another binder
        // or escape across this launch boundary as a fresh rank decision.
        NativeCPUPlacement::rejectLegacyPlacementEnvironment();

        const auto device_intent = installDeviceStartupIntent(config);
        const bool automatic_multi_rank_discovery =
            device_intent == BootstrapDeviceIntent::Automatic &&
            config.mpi_procs > 1;
        // Detect CPU topology (needed for both bootstrap and runtime config)
        CPUTopology cpu_topology = MPIBootstrap::detectCPUTopology();

        // Detect if we're already running under MPI
        MPIEnvironmentInfo mpi_env = MPIBootstrap::detectMPIEnvironment();

        // If already in MPI context or bootstrap disabled, continue to runtime init
        if (mpi_env.is_mpi_process || config.mpi_no_bootstrap)
        {
            // An explicit --mpi-procs rank sizes its team from the admitted
            // rank partition only when original entry admitted native core
            // places; worker places are never minted after entry. Without that
            // admission the rank keeps its native OpenMP environment unchanged.
            const bool explicit_rank_count =
                config.mpi_procs > 0 && NativeCPUPlacement::hasCoreAdmission();
            if (mpi_env.is_mpi_process &&
                (!config.hostfile.empty() || config.execution_rank_selection ||
                 automatic_multi_rank_discovery || explicit_rank_count))
            {
                const auto &places=NativeCPUPlacement::admission();
                configureClusterRankThreads(config,places);
            }
            else if (mpi_env.is_mpi_process && selfBootstrappedCorePlaces())
            {
                const auto &places=NativeCPUPlacement::admission();
                bindNativeCoreMaster(places);
            }
            return {BootstrapResult::Action::CONTINUE, 0};
        }

        if (!config.hostfile.empty() || config.execution_rank_selection ||
            automatic_multi_rank_discovery)
        {
            const auto launch = discoveryLaunchConfig(config);
            if (config.mpi_dry_run)
            {
                for (const auto &argument : MPIBootstrap::buildMPIRunCommand(
                         argc, argv, launch, cpu_topology, arguments))
                    std::cout << argument << ' ';
                std::cout << '\n';
                return {BootstrapResult::Action::EXIT, 0};
            }
            // No unresolved auto plan can narrow the discovery namespace to
            // the launcher's NUMA-0 default. MPI starts the requested ranks;
            // their actual CPU/GPU inventory is gathered after initialization.
            const int result = MPIBootstrap::selfLaunchMPI(argc, argv, launch, cpu_topology, arguments);
            return {BootstrapResult::Action::EXIT, result < 0 ? 1 : result};
        }

        // =================================================================
        // Phase 1: Full device enumeration (no NUMA filtering)
        // =================================================================
        auto &dm = DeviceManager::instance();
        dm.initialize(-1, false); // No tables — printed post-MPI via InventoryPrinter

        // =================================================================
        // Phase 2: Determine inference NUMA nodes
        // =================================================================
        const std::set<int> inference_numas =
            resolveInferenceNUMANodes(config, dm, cpu_topology);

        {
            std::string nlist;
            for (auto it = inference_numas.begin(); it != inference_numas.end(); ++it)
            {
                if (it != inference_numas.begin())
                    nlist += ",";
                nlist += std::to_string(*it);
            }
            LOG_DEBUG("[Main] Inference NUMA nodes: {" << nlist << "} ("
                                                       << inference_numas.size() << " of "
                                                       << cpu_topology.numa_nodes << " total)");
        }

        // =================================================================
        // Phase 3: Build MPI launch configuration
        // =================================================================
        MPILaunchConfig launch_config = MPIBootstrap::getDefaultConfig(cpu_topology);

        const bool cpu_intent_bootstrap =
            device_intent == BootstrapDeviceIntent::CpuOnly;

        setenv("LLAMINAR_SELF_BOOTSTRAPPED", "1", 1);

        const bool use_tuned_mpi_profile =
            (config.mpi_profile == MPIProfile::TUNED) ||
            (config.mpi_profile == MPIProfile::AUTO && cpu_intent_bootstrap);

        if (use_tuned_mpi_profile)
        {
            if (config.mpi_procs <= 0)
            {
                launch_config.num_procs = std::max(1, cpu_topology.numa_nodes);
            }
            launch_config.omp_threads_per_rank = std::max(1, cpu_topology.cores_per_socket);
            launch_config.omp_places = "cores";
            launch_config.omp_proc_bind = "close";
            launch_config.bind_to_socket = true;
            launch_config.map_by_socket = true;
            launch_config.use_physical_cores = true;

            LOG_DEBUG("[Main] MPI bootstrap profile: tuned"
                      << (config.mpi_profile == MPIProfile::AUTO ? " (auto-selected for CPU intent)" : ""));
        }

        // Override with user-specified values
        if (config.mpi_procs > 0)
        {
            launch_config.num_procs = config.mpi_procs;
        }
        if (!config.hostfile.empty())
        {
            launch_config.hostfile = config.hostfile;
        }
        launch_config.report_bindings = config.mpi_verbose || (config.verbose_level > 0);
        launch_config.verbose = config.mpi_verbose;
        launch_config.oversubscribe = config.mpi_oversubscribe;

        // CPU shorthand semantics
        if (config.cpu_global_tp_all_local)
        {
            if (config.mpi_procs <= 0)
            {
                launch_config.num_procs = std::max(1, cpu_topology.numa_nodes);
            }
            launch_config.omp_threads_per_rank = std::max(1, cpu_topology.cores_per_socket);
            launch_config.omp_places = "cores";
            launch_config.omp_proc_bind = "close";
            LOG_DEBUG("[Main] CPU shorthand detected: launching " << launch_config.num_procs
                                                                  << " rank(s) for CPU GLOBAL TP across local NUMA nodes");
        }
        else if (config.device_for_this_rank.has_value() &&
                 config.device_for_this_rank->isCPU() &&
                 config.device_for_this_rank_numa_explicit)
        {
            if (config.mpi_procs <= 0)
            {
                launch_config.num_procs = 1;
            }

            const int target_numa = config.device_for_this_rank->numa_node;
            const auto *hardware = dm.hardware();
            if (!hardware)
                throw std::logic_error("Explicit NUMA launch requires original cached CPU placement");
            const std::array selected{target_numa};
            const auto logical = NUMATopology::logicalMPICoresForNUMANodes(hardware->mpi_core_placement, selected);
            const auto mapping = MPINUMAMapping::fromObservedPlacement(hardware->mpi_core_placement, selected);
            if (launch_config.num_procs == 1) launch_config.numa_mapping = mapping;
            else launch_config.cpu_set = mapping.cpuSet(); // Preserve explicit multi-rank-on-one-node geometry.
            launch_config.omp_threads_per_rank = static_cast<int>(logical.at(target_numa).size());
            launch_config.omp_places = "cores";
            launch_config.omp_proc_bind = "close";
            launch_config.bind_to_socket = false;
            launch_config.map_by_socket = false;
            LOG_INFO("[Main] Explicit CPU NUMA target " << target_numa
                     << " uses original hwloc logical core set='" << mapping.cpuSet() << "'");
        }

        // GPU NUMA affinity
        if (launch_config.cpu_set.empty() && !cpu_intent_bootstrap)
        {
            if (config.mpi_procs <= 0)
            {
                launch_config.num_procs = static_cast<int>(inference_numas.size());
            }

            if (inference_numas.size() == 1)
            {
                const int target_numa = *inference_numas.begin();
                const auto *hardware = dm.hardware();
                if (!hardware)
                    throw std::logic_error("GPU NUMA launch requires original cached CPU placement");
                const std::array selected{target_numa};
                const auto logical = NUMATopology::logicalMPICoresForNUMANodes(hardware->mpi_core_placement, selected);
                const auto mapping = MPINUMAMapping::fromObservedPlacement(hardware->mpi_core_placement, selected);
                if (launch_config.num_procs == 1) launch_config.numa_mapping = mapping;
                else launch_config.cpu_set = mapping.cpuSet();
                launch_config.bind_to_socket = false;
                launch_config.map_by_socket = false;
                launch_config.omp_threads_per_rank = static_cast<int>(logical.at(target_numa).size());
                launch_config.omp_places = "cores";
                launch_config.omp_proc_bind = "close";
                LOG_DEBUG("[Main] All target devices on NUMA node " << target_numa
                    << "; using hwloc logical core set='" << mapping.cpuSet() << "'");
            }
            else if (inference_numas.size() > 1)
            {
                // Exact local one-rank-per-node requests use MPI's native
                // NUMA mapper, restricted to original hwloc logical core IDs.
                // Socket indices cannot identify arbitrary NUMA labels or
                // multiple nodes per package. Other explicit launch geometries
                // retain their original mapping policy and admission checks.
                if (config.hostfile.empty() &&
                    launch_config.num_procs == static_cast<int>(inference_numas.size()))
                {
                    const auto *hardware = dm.hardware();
                    if (!hardware)
                        throw std::logic_error("MPI NUMA mapping requires its original cached CPU placement");
                    const std::vector<int> selected(inference_numas.begin(), inference_numas.end());
                    launch_config.numa_mapping = MPINUMAMapping::fromObservedPlacement(hardware->mpi_core_placement, selected);
                    launch_config.bind_to_socket = false;
                    launch_config.map_by_socket = false;
                }
                else
                {
                    launch_config.bind_to_socket = true;
                    launch_config.map_by_socket = true;
                }
                launch_config.omp_threads_per_rank = std::max(1, cpu_topology.cores_per_socket);
                launch_config.omp_places = "cores";
                launch_config.omp_proc_bind = "close";

                std::string nodes_str;
                for (auto it = inference_numas.begin(); it != inference_numas.end(); ++it)
                {
                    if (it != inference_numas.begin())
                        nodes_str += ",";
                    nodes_str += std::to_string(*it);
                }
                LOG_INFO("[Main] Inference spans NUMA nodes {" << nodes_str
                                                               << "}; launching " << launch_config.num_procs
                                                               << " process(es) with " << (launch_config.numa_mapping ? "observed NUMA" : "socket") << " binding");
            }
        }

        // Apply explicit --threads override so both the startup banner and
        // child OMP_NUM_THREADS reflect the requested thread budget accurately.
        applyRequestedOpenMPThreads(launch_config, config);

        // Handle dry-run
        if (config.mpi_dry_run)
        {
            MPIBootstrap::printConfigurationSummary(cpu_topology, launch_config, mpi_env);
            std::cout << "Dry run requested - exiting without launching MPI.\n";
            return {BootstrapResult::Action::EXIT, 0};
        }

        // Print config summary before launch
        MPIBootstrap::printConfigurationSummary(cpu_topology, launch_config, mpi_env);

        // Self-launch via mpirun (replaces current process)
        int result = MPIBootstrap::selfLaunchMPI(argc, argv, launch_config, cpu_topology, arguments);

        // If we get here, exec failed
        LOG_ERROR("Failed to self-launch via mpirun");
        return {BootstrapResult::Action::EXIT, result};
    }

} // namespace llaminar2
