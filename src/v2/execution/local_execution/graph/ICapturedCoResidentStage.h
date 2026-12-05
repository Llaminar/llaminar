/**
 * @file ICapturedCoResidentStage.h
 * @brief Immutable auxiliary processor budget for participant-local cooperative stages.
 *
 * The retained parent supplies the actual auxiliary branch reservation before
 * preparing a loaded kernel. A stage cannot later rebind it to resize a
 * recorded grid or change its native graph identity.
 */
#pragma once

#include "kernels/common/NativeCooperativeKernel.h"
#include <optional>
#include <stdexcept>

namespace llaminar2
{
    /** @brief Mixin for a stage whose cooperative admission consumes a parent processor budget. */
    class ICapturedCoResidentStage
    {
    public:
        virtual ~ICapturedCoResidentStage() = default;

        /** @brief Bind an initial or exactly identical reservation. @param reservation Auxiliary branch's physical budget. */
        void bindCoResidentProcessors(NativeCoResidencyReservation reservation)
        {
            if (reservation_ && *reservation_ != reservation)
                throw std::logic_error("Cooperative stage auxiliary processor reservation changed after binding");
            reservation_ = reservation;
        }

    protected:
        /** @brief Freeze the budget when preparing a native program (unreserved for a standalone graph). */
        NativeCoResidencyReservation sealCoResidentProcessors()
        {
            if (!reservation_) reservation_ = NativeCoResidencyReservation::none();
            return *reservation_;
        }

    private:
        std::optional<NativeCoResidencyReservation> reservation_;
    };
}
