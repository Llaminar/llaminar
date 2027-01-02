/**
 * @file IServingHostSteps.h
 * @brief What the host does for the bodies of a serving window that need experts on CPUs.
 */
#pragma once

#include <cstdint>
#include <string>

namespace llaminar2
{
/**
 * @brief The ranks with CPU experts, as the window of a session sees them.
 *
 * A window calls open(), then begin() and end() around every body, then close(). Without a body it calls nothing, so an idle
 * server sends nothing to the other ranks. All calls come from the thread that drives the session. After a failure of any call, or
 * of a body between them, the window calls abort() and the session ends.
 */
class IServingHostSteps
{
public:
    virtual ~IServingHostSteps() = default;
    /**
     * @brief Before the first body of a window: let the other ranks follow.
     * @param after_idle The session had nothing to run before this window, so the time since the last body belongs to no step.
     */
    virtual bool open(bool after_idle, std::string &error) = 0;
    /** @brief Before a body: fix the expert placement for it. */
    virtual bool begin(std::string &error) = 0;
    /**
     * @brief Behind a body, once every card has launched it and every CPU expert has returned: release that placement.
     * @param decode_rows Rows of a decode step, one for each of its requests; zero for a piece of a prompt.
     */
    virtual bool end(std::uint32_t decode_rows, std::string &error) = 0;
    /** @brief Behind the last body. */
    virtual bool close(std::string &error) = 0;
    /** @brief End an open window as failed on all ranks, so that none waits for another body. Does nothing without one. */
    virtual void abort() noexcept = 0;
};
} // namespace llaminar2
