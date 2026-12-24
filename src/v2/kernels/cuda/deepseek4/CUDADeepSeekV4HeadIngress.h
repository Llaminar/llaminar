/**
 * @file CUDADeepSeekV4HeadIngress.h
 * @brief Dense-TP head ingress consumes the last FFN exactly as an interior ingress does.
 *
 * The last reduction has no following attention layer. Publish the residual
 * trunk, project the head coefficients and normalize in one resident grid.
 * A compact request addresses the selected row in that trunk directly.
 */
#pragma once

#include "CUDADeepSeekV4CountedHC.h"
#include "CUDADeepSeekV4DecodeIngress.h"
#include "kernels/common/DeviceRowRange.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief The physical trunk extent is distinct from the number of head rows. */
    struct HeadIngressBinding
    {
        DeviceRowRange rows;
        IngressFFN prior;
        DecodeProjectionOutput mixer;
        HCReadArgs read;
        const std::int32_t *selectedLength = nullptr; ///< Original request length, only for the compact terminal head.
        std::span<std::int8_t> codes;
        std::span<float> scales;
        std::optional<DSparkHCTape> tape; ///< DSpark mean of the trunk completed here.
    };

    /** @brief One exact producer of the original LM head input, with no row-copy launch. */
    class HeadIngressProgram final
    {
    public:
        /** @brief Bind original prepared weights, arena views and the cooperative residency limit once. */
        [[nodiscard]] static HeadIngressProgram prepare(DeviceId device, const HeadIngressBinding &binding,
            std::uint64_t generation, NativeCoResidencyReservation reserve);
        /** @brief Submit the grid of the fixed decode or verifier rows, or counted prefill selector and its one work node. */
        void record(void *stream, std::uint64_t generation) const;
        /** @return Whether a fixed decode row runs on 32 workers instead of the tiles of the general program. Same results. */
        [[nodiscard]] bool spreadsOneRow() const noexcept;
    private:
        struct Impl;
        explicit HeadIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
