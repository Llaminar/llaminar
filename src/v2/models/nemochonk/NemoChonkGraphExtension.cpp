/**
 * @file NemoChonkGraphExtension.cpp
 * @brief Out-of-line NemoChonk GraphConfig extension queries.
 */
#include "NemoChonkGraphExtension.h"
#include "NemoChonkConfig.h"
#include "NemoChonkMemoryGeometry.h"

#include <stdexcept>

namespace llaminar2::nemochonk
{
    int NemoChonkGraphExtension::residualWidth(int d_model) const
    {
        if (!config)
            return d_model;
        if (d_model != static_cast<int>(config->activations().compute))
            throw std::invalid_argument("NemoChonk graph compute width disagrees with its immutable metadata");
        // NemoChonk keeps its 3-stream wide residual in nemochonk::NEMOCHONK_STREAMS;
        // BufferId::HIDDEN_STATE and PREFIX_TERMINAL_HIDDEN hold the collapsed [M, d_model]
        // hc_head_read(streams) hidden state consumed by blk.40 MTP hnorm.
        return d_model;
    }

    int NemoChonkGraphExtension::terminalHeadWidth(int d_model) const
    {
        if (!config)
            return d_model;
        (void)residualWidth(d_model);
        return static_cast<int>(config->activations().terminal_head);
    }

    std::optional<ModelServingState> NemoChonkGraphExtension::servingState() const
    {
        if (!config)
            return std::nullopt;
        return NemoChonkMemoryGeometry::fromConfig(*config).servingState();
    }
} // namespace llaminar2::nemochonk
