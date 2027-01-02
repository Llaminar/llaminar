/**
 * @file NemoChonkBufferId.h
 * @brief Model-private BufferId ordinals and diagnostic names for NemoChonk.
 */
#pragma once

#include "../../memory/BufferId.h"

#include <array>
#include <cstdint>

namespace llaminar2::nemochonk
{
    inline constexpr BufferId NEMOCHONK_EMBEDDING_ROWS = makeModelBufferId(0);
    inline constexpr BufferId NEMOCHONK_STREAMS = makeModelBufferId(1);
    inline constexpr BufferId NEMOCHONK_SHORTCUT = makeModelBufferId(2);
    inline constexpr BufferId NEMOCHONK_MIXER_OUT = makeModelBufferId(3);
    inline constexpr BufferId NEMOCHONK_MTP_STREAMS = makeModelBufferId(4);
    inline constexpr BufferId NEMOCHONK_GDP_CONV_STATE = makeModelBufferId(5);
    inline constexpr BufferId NEMOCHONK_GDP_RECURRENCE_STATE = makeModelBufferId(6);
    inline constexpr BufferId NEMOCHONK_GDP_CONV_SNAPSHOT = makeModelBufferId(7);
    inline constexpr BufferId NEMOCHONK_GDP_STATE_SNAPSHOT = makeModelBufferId(8);
    inline constexpr BufferId NEMOCHONK_MQA_K_CACHE = makeModelBufferId(9);
    inline constexpr BufferId NEMOCHONK_MQA_V_CACHE = makeModelBufferId(10);
    inline constexpr BufferId NEMOCHONK_IDX_K_CACHE = makeModelBufferId(11);
    inline constexpr BufferId NEMOCHONK_IDX_Q = makeModelBufferId(12);
    inline constexpr BufferId NEMOCHONK_IDX_W = makeModelBufferId(13);
    inline constexpr BufferId NEMOCHONK_IDX_SCORES = makeModelBufferId(14);
    inline constexpr BufferId NEMOCHONK_IDX_TOPK = makeModelBufferId(15);
    inline constexpr BufferId NEMOCHONK_MOE_LATENT = makeModelBufferId(16);
    inline constexpr BufferId NEMOCHONK_MOE_FUSED_AR = makeModelBufferId(17);
    inline constexpr BufferId NEMOCHONK_MEGAKERNEL_SCRATCH = makeModelBufferId(18);

    inline constexpr uint32_t kModelBufferCount = 19;

    inline constexpr std::array<const char *, kModelBufferCount> kModelBufferNames = {
        "NEMOCHONK_EMBEDDING_ROWS",
        "NEMOCHONK_STREAMS",
        "NEMOCHONK_SHORTCUT",
        "NEMOCHONK_MIXER_OUT",
        "NEMOCHONK_MTP_STREAMS",
        "NEMOCHONK_GDP_CONV_STATE",
        "NEMOCHONK_GDP_RECURRENCE_STATE",
        "NEMOCHONK_GDP_CONV_SNAPSHOT",
        "NEMOCHONK_GDP_STATE_SNAPSHOT",
        "NEMOCHONK_MQA_K_CACHE",
        "NEMOCHONK_MQA_V_CACHE",
        "NEMOCHONK_IDX_K_CACHE",
        "NEMOCHONK_IDX_Q",
        "NEMOCHONK_IDX_W",
        "NEMOCHONK_IDX_SCORES",
        "NEMOCHONK_IDX_TOPK",
        "NEMOCHONK_MOE_LATENT",
        "NEMOCHONK_MOE_FUSED_AR",
        "NEMOCHONK_MEGAKERNEL_SCRATCH",
    };
    static_assert(kModelBufferCount <= kMaxModelPrivateBuffers,
                  "NemoChonk model-private BufferId count exceeds kMaxModelPrivateBuffers");
    static_assert(kModelBufferNames.size() == kModelBufferCount,
                  "NemoChonk kModelBufferNames must match kModelBufferCount");

    [[nodiscard]] inline const char *bufferIdName(BufferId id) noexcept
    {
        return llaminar2::bufferIdName(id, kModelBufferNames);
    }
} // namespace llaminar2::nemochonk
