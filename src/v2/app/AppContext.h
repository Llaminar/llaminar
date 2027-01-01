/**
 * @file AppContext.h
 * @brief Shared application state passed to execution modes
 *
 * The process session is declared first and destroyed last. Mode-local
 * handlers unwind before their caller releases this context; runner and
 * communicator owners therefore retire while MPI is still live on every exit.
 */

#pragma once

#include "config/OrchestrationConfig.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/Tokenizer.h"
#include "multimodal/PromptImageEncoder.h"
#include "utils/MPIContext.h"
#include "app/MPIProcessSession.h"
#include "utils/Assertions.h"
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace llaminar2
{

    /**
     * @brief Process role in the coordinated request-command lifecycle.
     *
     * The authority owns tokenization, request admission, terminal output, and
     * command publication. Every follower remains in the runner's command loop
     * and enters the same graph/collective sequence when admitted by that
     * authority. The role is independent of MPI world-rank numbering.
     */
    enum class CoordinatedRequestRole : std::uint8_t
    {
        Authority, ///< Inventory-selected continuation and command owner.
        Follower,  ///< Participant driven by the authority's command stream.
    };

    /**
     * @brief Shared state produced by RuntimeInitPhase, consumed by execution modes
     */
    struct AppContext
    {
        MPIProcessSession mpi_session; ///< Outlives every MPI-dependent member below.
        /// Configuration the runner resolved for this topology; describes what ran.
        OrchestrationConfig config;
        /// Input the runner was created from; starting from it repeats the run.
        OrchestrationConfig launch_config;
        std::shared_ptr<IMPIContext> mpi_ctx;
        std::unique_ptr<IOrchestrationRunner> runner;
        std::shared_ptr<ITokenizer> tokenizer;
        /// Request image pipeline selected by --mmproj; null for text-only serving.
        std::shared_ptr<const multimodal::IPromptImageEncoder> image_encoder;

        /**
         * @brief Retire mode-owned image resources before the runner's exclusive device reset.
         * @pre Every request worker and frontend holding an encoder lease has retired.
         * @throws std::logic_error If a live request frontend can still hold device allocations.
         * @details The runner object remains available for terminal metrics. The process
         * session and communicators remain live until normal context destruction.
         */
        void shutdownInference()
        {
            if (image_encoder && image_encoder.use_count() != 1)
                throw std::logic_error("Inference retirement requires all image encoder leases to retire first");
            // The vision tower's prepared weights and workspace are tracked
            // by the same device lifetime as the language model.
            image_encoder.reset();
            if (runner) runner->shutdown();
        }

        /**
         * @brief Resolve this process's immutable request-command role.
         *
         * The orchestration runner is the sole authority for choosing the
         * coordinated root because it owns the resolved execution topology. In
         * particular, a heterogeneous ExpertOverlay continuation domain may
         * live on any MPI rank; application modes must never infer ownership
         * from world rank zero.
         *
         * @return Authority for the selected continuation root, otherwise
         *         Follower.
         */
        [[nodiscard]] CoordinatedRequestRole coordinatedRequestRole() const
        {
            if (!mpi_ctx || !runner)
            {
                LLAMINAR_UNREACHABLE(
                    "Coordinated request role requires initialized MPI and runner authorities");
            }
            const int authority_rank = runner->coordinatedRootRank();
            if (authority_rank < 0 ||
                authority_rank >= mpi_ctx->world_size())
            {
                LLAMINAR_UNREACHABLE(
                    "Coordinated request authority rank " << authority_rank
                    << " is outside MPI world size " << mpi_ctx->world_size());
            }
            return mpi_ctx->rank() == authority_rank
                       ? CoordinatedRequestRole::Authority
                       : CoordinatedRequestRole::Follower;
        }

    };

} // namespace llaminar2
