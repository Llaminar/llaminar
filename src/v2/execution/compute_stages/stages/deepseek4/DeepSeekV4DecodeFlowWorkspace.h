/** @file DeepSeekV4DecodeFlowWorkspace.h
 * @brief The persistent banks of the decode dataflow kernels, declared once for the stages and for memory planning.
 *
 * A bank carries the launch number, the event counters and the packets of its kernel from launch to launch (DeepSeekV4DecodeFlow.h). All
 * layers of a participant name the same bank, because their launches follow each other on one stream. Its contents stay authoritative between
 * graphs, so no other workspace may overlay it.
 */
#pragma once
#include "backends/BackendManager.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include <array>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    inline constexpr char kPreAttentionFlowBank[] = "dsv4.decode.pre_attention_flow";
    inline constexpr char kPostAttentionFlowBank[] = "dsv4.decode.post_attention_flow";

    /** @return Declaration of one bank. @tparam Bank PreAttentionBank or PostAttentionBank. */
    template <class Bank>
    [[nodiscard]] inline WorkspaceDescriptor decodeFlowDescriptor(const char *name)
    {
        static_assert(alignof(Bank) <= 256);
        return {name, sizeof(Bank), 256, true, WorkspaceExecutionRegime::CompactDecodeOnly, WorkspaceContentLifetime::SerialGraphFamily};
    }

    /** @return Whether a CUDA participant reserves the banks. Which layers use them is decided later, from shard, SM count and codebooks. */
    [[nodiscard]] constexpr bool reservesDecodeFlowBanks(int major, int minor) noexcept { return major == 9 && minor == 0; }

    /**
     * @return Every bank of the decode dataflow kernels. Memory planning charges this list, and the declaration graph publishes it before the
     *         workspace addresses are sealed. Both must name the same banks: a serial graph cannot add one afterwards.
     */
    [[nodiscard]] inline std::array<WorkspaceDescriptor, 2> decodeFlowBanks()
    {
        return {decodeFlowDescriptor<decode_flow::PreAttentionBank>(kPreAttentionFlowBank),
                decodeFlowDescriptor<decode_flow::PostAttentionBank>(kPostAttentionFlowBank)};
    }

    /**
     * @brief Borrow a materialized bank and clear it on the stream that will launch its kernel.
     *
     * Every stage does this in its cold preparation. Clearing again is safe between launches: the launch number, all counters and all packets
     * return to zero together, so no packet of an earlier launch can carry the number of a later one. Clearing only a part would not be safe.
     * @throws std::runtime_error When the bank is missing or the clear cannot be enqueued.
     */
    template <class Bank>
    [[nodiscard]] inline Bank *armDecodeFlowBank(DeviceWorkspaceManager &workspace, const char *name, DeviceId device, void *stream)
    {
        auto *const bank = static_cast<Bank *>(workspace.getBuffer(name));
        auto *const backend = getBackendFor(device);
        if (!bank || workspace.getBufferSize(name) < sizeof(Bank) || reinterpret_cast<std::uintptr_t>(bank) % alignof(Bank) || !backend || !stream ||
            !backend->memset(bank, 0, sizeof(Bank), device.ordinal, stream))
            throw std::runtime_error(std::string("DeepSeek-V4 decode dataflow lost its persistent bank ") + name);
        return bank;
    }
}
