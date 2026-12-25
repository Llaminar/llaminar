/**
 * @file ROCmResidentTeam.h
 * @brief Device-owned state of one resident work-group team, and its cold reset.
 *
 * A cooperative HIP grid barrier waits for every work group of the launch. On
 * a GPU that also drives a display, foreign waves can fragment the register
 * files so that the last groups of an admitted grid are never placed. The
 * groups that did start then wait for them forever, holding the very space
 * the missing groups need. A team removes that wait: see ROCmResidentTeam.cuh.
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm
{
    /**
     * @brief Counters shared by the groups of one launch.
     * @details All-zero between launches: the last group to leave restores it,
     * so a captured node can replay without a separate clear. Launches that
     * share a state must be ordered by one stream.
     */
    struct alignas(64) ResidentTeamState
    {
        std::uint32_t arrived; ///< Groups that registered; the top bit seals the team.
        std::uint32_t size;    ///< Members of the sealed team, zero while it is open.
        std::uint32_t joined;  ///< Members that reached the current barrier.
        std::uint32_t epoch;   ///< Completed barriers of this launch.
        std::uint32_t left;    ///< Groups of the whole grid that are finished.
    };
    static_assert(sizeof(ResidentTeamState) == 64u);

    /** @brief Workspace role of the team state. Every ordered program of a participant shares it. */
    inline constexpr const char *kResidentTeamWorkspace = "rocm_resident_team";

    /** @brief Zero a newly bound state on the exact stream that will order its launches. */
    void resetResidentTeam(ResidentTeamState *state, void *stream);
} // namespace llaminar2::rocm
