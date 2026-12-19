/**
 * @file Test__FrontendStartupFailure.cpp
 * @brief Real frontend asymmetric preparation and failed dry-run retirement.
 *
 * This process deliberately invokes RuntimeInitPhase before MPI initialization,
 * exactly as a command does. A malformed rank-local argument must be published
 * through phase consensus; a failed dry-run must preserve requested intent and
 * return an explicit failure. A saved configuration must preserve explicit
 * startup policy through that same lifecycle. All paths retire MPI on return.
 * Saved subsets and reversed namespaces additionally exercise the public
 * --config parser: excluded peers finalize while selected ranks reach real
 * runner metadata admission. Asymmetric or absent selections fail before split.
 * The QFN borrow mode additionally rejects an unowned session before MPI_Init,
 * then retains the original process owner across inactive/active failure and
 * terminal discovery consensus. No real model or accelerator is used, and the
 * ordinary MPI timeout applies.
 * Native MPI copy policy remains library/operator owned across initialization.
 *
 * The custom entry owns one lexical native GPU lifetime without probing a
 * device. Native workers/caches retire before process exit and MPI finalization.
 */
#include "backends/GPUDeviceProcessLifetime.h"
#include "utils/MPISessionOwner.h"
#include "app/RuntimeInitPhase.h"
#include "tools/ModelKLDQFNContract.h"
#include "config/OrchestrationConfigDocument.h"
#include "utils/MPIBootstrap.h"
#include "utils/DebugEnv.h"
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <vector>
#include <unistd.h>
#include <filesystem>

namespace
{
    /** @brief Mutually exclusive frontend entry contracts, not independent flags. */
    enum class Scenario
    {
        RankParseFailure, DryRunFailure, SavedConfiguration,
        SelectedFollower, ReversedSelection, AsymmetricSelection, AbsentSelection, QFNDiscoveryOwner
    };

    /** @return Original native MPI transport intent; absence remains a distinct policy. */
    std::optional<std::string> nativeTransportIntent()
    {
        if(const char *value=std::getenv("OMPI_MCA_btl_vader_single_copy_mechanism"))
            return std::string(value);
        return std::nullopt;
    }

    /** @brief Own the exact per-rank input document until the frontend retires. */
    class SavedConfig final
    {
    public:
        /** @brief Persist a document with no real model, before entering MPI. */
        explicit SavedConfig(const llaminar2::OrchestrationConfig &config)
        {
            char pattern[] = "/tmp/llaminar-frontend-config-XXXXXX";
            const int fd = mkstemp(pattern);
            if (fd < 0) throw std::runtime_error("Cannot create saved frontend config");
            close(fd);
            path = pattern;
            std::ofstream output(path);
            output << llaminar2::serializeOrchestrationConfig(config);
            if (!output) throw std::runtime_error("Cannot write saved frontend config");
        }
        /** @brief Remove only this rank's private, uniquely created fixture. */
        ~SavedConfig() { std::remove(path.c_str()); }
        SavedConfig(const SavedConfig &) = delete;
        SavedConfig &operator=(const SavedConfig &) = delete;
        std::string path;
    };
}

/** @brief Run one complete process-owned frontend failure lifecycle. */
int main(int argc, char **argv)
{
    // Ownership starts before this frontend creates MPI or runtime state.
    if (auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    llaminar2::GPUDeviceProcessLifetime gpu_process_lifetime;

    Scenario scenario = Scenario::RankParseFailure;
    if (argc == 2 && std::string(argv[1]) == "--dry-run-proof") scenario = Scenario::DryRunFailure;
    else if (argc == 2 && std::string(argv[1]) == "--saved-config-proof") scenario = Scenario::SavedConfiguration;
    else if (argc == 2 && std::string(argv[1]) == "--selected-follower-proof") scenario = Scenario::SelectedFollower;
    else if (argc == 2 && std::string(argv[1]) == "--reversed-selection-proof") scenario = Scenario::ReversedSelection;
    else if (argc == 2 && std::string(argv[1]) == "--asymmetric-selection-proof") scenario = Scenario::AsymmetricSelection;
    else if (argc == 2 && std::string(argv[1]) == "--absent-selection-proof") scenario = Scenario::AbsentSelection;
    else if (argc == 2 && std::string(argv[1]) == "--qfn-discovery-owner-proof") scenario = Scenario::QFNDiscoveryOwner;
    else if (argc != 1) return 1;
    const auto launch = llaminar2::MPIBootstrap::detectMPIEnvironment();
    if (!launch.is_mpi_process || launch.detected_world_size != 2) return 1;
    std::vector<std::string> args{
        argv[0], "-m", "/__llaminar_frontend_failure_proof__/missing.gguf", "-d", "cpu", "--threads",
        (scenario == Scenario::RankParseFailure && launch.detected_rank == 1) ? "invalid-thread-count" : "1"};
    if (scenario == Scenario::DryRunFailure) args.push_back("--dry-run");
    std::optional<SavedConfig> saved;
    const bool saved_scenario = scenario != Scenario::RankParseFailure && scenario != Scenario::DryRunFailure;
    if (saved_scenario)
    {
        llaminar2::OrchestrationConfig input;
        input.model_path = args[2];
        input.device_for_this_rank = llaminar2::GlobalDeviceAddress::cpu(0);
        input.cpu_global_tp_all_local = true;
        input.n_threads = 1;
        input.dry_run = true;
        input.prefill_max_bucket_size = 1024;
        input.deterministic = true;
        input.temperature = 0.0f;
        if (scenario == Scenario::SelectedFollower || scenario == Scenario::QFNDiscoveryOwner)
            input.execution_rank_selection = llaminar2::ExecutionRankSelection({1});
        else if (scenario == Scenario::ReversedSelection)
            input.execution_rank_selection = llaminar2::ExecutionRankSelection({1, 0});
        else if (scenario == Scenario::AsymmetricSelection)
            input.execution_rank_selection = llaminar2::ExecutionRankSelection(
                launch.detected_rank == 0 ? std::vector<int>{1} : std::vector<int>{0, 1});
        else if (scenario == Scenario::AbsentSelection)
            input.execution_rank_selection = llaminar2::ExecutionRankSelection({2});
        saved.emplace(input);
        args = {argv[0], "--config", saved->path};
    }
    std::vector<char *> pointers;
    for (auto &argument : args) pointers.push_back(argument.data());
    pointers.push_back(nullptr);
    int count = static_cast<int>(args.size());
    char **arguments = pointers.data();
    llaminar2::OrchestrationConfig config;
    // The ordinary frontend must not insert a disabling override before MPI_Init.
    const auto original_transport_intent=nativeTransportIntent();
    // The QFN mode starts before MPI_Init, unlike the MPI GTest fixture.
    // Its sole canonical process owner outlives both discovery and startup.
    std::optional<llaminar2::MPIProcessSession> original_process;
    std::shared_ptr<llaminar2::MPIContext> original_discovery;
    std::filesystem::path artifact_root;
    if (scenario == Scenario::QFNDiscoveryOwner)
    {
        int initialized=-1;MPI_Initialized(&initialized);
        if(initialized) return 1;
        const llaminar2::MPIProcessSession unowned;
        bool rejected=false;
        try {(void)llaminar2::RuntimeInitPhase{}.executeInSession(config,count,arguments,unowned);}
        catch(const std::invalid_argument&){rejected=true;}
        MPI_Initialized(&initialized);
        if(!rejected || initialized) return 1;
        original_process.emplace(llaminar2::MPIProcessSession::initialize(count,arguments));
        original_discovery=llaminar2::MPIContextFactory::global();
        int owner_pid=original_discovery->is_root()?int(::getpid()):0;
        if(MPI_Bcast(&owner_pid,1,MPI_INT,0,original_discovery->communicator())!=MPI_SUCCESS)return 1;
        artifact_root=std::filesystem::path("/tmp")/("qfn-fresh-frontend-"+std::to_string(owner_pid));
        const auto ready=llaminar2::RankInitializationLifecycle::execute({0,"qfn_original_observer_artifacts"},[&]{
            return llaminar2::accuracy::qfnCreateDiscoveryArtifactRoot(artifact_root,original_discovery->rank());
        },[&](auto identity,auto outcome){return llaminar2::MPIRankInitializationConsensus::reach(
            original_discovery->communicator(),identity,outcome);});
        if(!ready.succeeded())return 1;
    }
    const auto result = original_process
        ? llaminar2::RuntimeInitPhase{}.executeInSession(config,count,arguments,*original_process)
        : llaminar2::RuntimeInitPhase{}.execute(config, count, arguments);
    if(nativeTransportIntent()!=original_transport_intent)
    {
        std::fputs("FAIL: frontend replaced original native MPI transport intent\n",stderr);
        return 1;
    }
    const auto *terminal = std::get_if<llaminar2::RuntimeInitExit>(&result);
    int finalized = 0;
    MPI_Finalized(&finalized);
    if(scenario==Scenario::QFNDiscoveryOwner)
    {
        const bool excluded=launch.detected_rank==0;
        const auto expected=excluded?llaminar2::RuntimeInitExit::Completed:llaminar2::RuntimeInitExit::Failed;
        const bool correct=terminal && *terminal==expected && !finalized && original_process->ownsMPI();
        const auto consensus=[&](auto identity,auto outcome){return llaminar2::MPIRankInitializationConsensus::reach(
            original_discovery->communicator(),identity,outcome);};
        // Active rank1 genuinely failed model admission; inactive rank0 still
        // participates after its successful no-model exit. Both see failure.
        const bool admitted=llaminar2::accuracy::qfnCompleteDiscoveryObservation(excluded,consensus);
        const bool checked=llaminar2::accuracy::qfnCompleteDiscoveryObservation(correct&&!admitted,consensus);
        if(original_discovery->is_root())std::filesystem::remove_all(artifact_root);
        original_discovery.reset();original_process.reset();
        MPI_Finalized(&finalized);
        if(!checked || !finalized)return 1;
        std::puts("PASS: fresh QFN frontend initialized once, retained original discovery across selected failure, and finalized last");
        return 0;
    }
    const bool excluded = scenario == Scenario::SelectedFollower && launch.detected_rank == 0;
    const auto expected = excluded ? llaminar2::RuntimeInitExit::Completed : llaminar2::RuntimeInitExit::Failed;
    if (!terminal || *terminal != expected || !finalized ||
        (scenario != Scenario::RankParseFailure && !config.dry_run)) return 1;
    if (saved_scenario &&
        (config.prefill_max_bucket_size != 1024 || !config.deterministic ||
         !llaminar2::debugEnv().gemm.deterministic ||
         llaminar2::debugEnv().execution.prefill_graph_bucket_sizes != llaminar2::prefillGraphBucketSizes(1024)))
        return 1;
    if (scenario == Scenario::SelectedFollower && !excluded &&
        (config.device_map.size() != 1 || config.device_map.front().first != 0)) return 1;
    if (scenario == Scenario::ReversedSelection &&
        (config.device_map.size() != 1 || config.device_map.front().first != 1 - launch.detected_rank)) return 1;
    std::puts("PASS: frontend failure preserved intent and retired its MPI session");
    return 0;
}
