/** @file DeepSeekV4GridVisitBinding.h
 * @brief Bind both work regions of a layer to one original controller row.
 *
 * The generation timeline owns clearing, admission and terminal observation.
 * Like the native lookup observations, this borrow changes neither physical
 * allocation nor terminal transfer extent. Only the local layer ordinal and
 * phase differ between the captured operands of a participant.
 */
#pragma once
#include "execution/mtp/DeviceGenerationControlBinding.h"
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include "models/GraphTypes.h"
#include "models/deepseek4/DeepSeekV4GraphExtension.h"
#include "utils/DebugEnv.h"
#include <optional>

namespace llaminar2::deepseek4
{
    /** @brief One immutable owner decision for reset, capture and terminal interpretation. */
    inline bool observesDenseGrids(const GraphConfig &cfg)
    {
        const auto &ext = graphExtensionOrDefault(cfg);
        return ext.config && !ext.verifier && cfg.default_device.is_cuda() &&
            cfg.tp_config && cfg.tp_config->worldSize() > 1 && debugEnv().runtime_debug.gpu_graph_kernel_inventory;
    }

    /** @brief Sealed device borrow. Copies retain the same participant, storage and request. */
    class GridVisitBinding final
    {
    public:
        /** @brief Admit only the original single-request dense trunk, never a workspace quote. */
        static std::optional<GridVisitBinding> admit(const GraphConfig &cfg, BufferArena &arena,
            DeviceId device, int layer, GridPhase phase)
        {
            if (!observesDenseGrids(cfg)) return std::nullopt;
            if (cfg.max_request_count != 1 || cfg.default_device != device || cfg.pp_layer_offset < 0 ||
                layer < cfg.pp_layer_offset || layer - cfg.pp_layer_offset >= cfg.n_layers)
                throw std::invalid_argument("DeepSeek-V4 grid observation requires the original request and local layer");
            return GridVisitBinding(DeviceGenerationControlBinding::admit(arena, device, 0), phase,
                layer - cfg.pp_layer_offset, cfg.n_layers);
        }

        /** @brief Revalidate the canonical storage and phase before capture or reuse. */
        GridVisit native(DeviceId device, GridPhase phase) const
        {
            control_.requireRequest(device, 0);
            if (phase != phase_) throw std::logic_error("DeepSeek-V4 grid observation belongs to another phase");
            return {control_.row() + GridVisit::offset(phase), layer_, layers_, terminalRow_};
        }

        /** @brief Declare that the post grid of the last prefill layer runs on the one row that the head reads. */
        void keepTerminalRow()
        {
            if (phase_ != GridPhase::Prefill || layer_ + 1 != layers_)
                throw std::logic_error("DeepSeek-V4 only the last prefill layer keeps one row");
            terminalRow_ = true;
        }

        /** @return The existing controller root for event-aware read/modify/write publication. */
        TensorBase *owner() const noexcept { return control_.owner(); }

        /** @return Capture identity excludes live counters; it includes the exact word interval. */
        std::uint64_t captureIdentity() const noexcept
        {
            auto h = control_.captureIdentity();
            for (int v : {GridVisit::offset(phase_), layer_, layers_, int(terminalRow_)}) h = (h ^ v) * 1099511628211ull;
            return h;
        }

    private:
        GridVisitBinding(DeviceGenerationControlBinding control, GridPhase phase, int layer, int layers)
            : control_(control), phase_(phase), layer_(layer), layers_(layers) {}
        DeviceGenerationControlBinding control_;
        GridPhase phase_;
        int layer_, layers_;
        bool terminalRow_ = false;
    };
}
