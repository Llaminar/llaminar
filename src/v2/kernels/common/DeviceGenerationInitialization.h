/**
 * @file DeviceGenerationInitialization.h
 * @brief Typed immutable request identity for resident response-window admission.
 *
 * Backends pass this descriptor unchanged to the controller initializer. Its
 * device ticket pointer authenticates continuation without exposing mutable
 * depth state to the host or allocating a second copy of that state. A graph
 * with native pre-admission failure producers may additionally retain the same
 * canonical first-error word until the existing ordered request-reset boundary.
 */
#pragma once
#include <cstdint>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_GENERATION_ADMISSION_HD __host__ __device__
#else
#define LLAMINAR_GENERATION_ADMISSION_HD
#endif
namespace llaminar2::sampling_math
{
    struct DeviceGenerationDispatchTicket;
    /** @brief Distinguish a new request from another publication of its response. */
    enum class DeviceGenerationAdmissionKind : int
    {
        NewRequest,
        ContinueResponse,
    };

    /** @brief Whether response admission may discard an earlier forward failure.
     * A model with pre-admission native failure producers selects preservation;
     * only the existing request-reset transaction may then clear that status.
     */
    enum class DeviceGenerationForwardFailurePolicy : int
    {
        ResetAtResponseAdmission,
        PreserveUntilRequestReset,
    };

    /**
     * @brief Immutable identity for initializing resident response-window data.
     *
     * A continuation authenticates the prior ticket on device before retaining
     * learner state. The ticket and controller already have persistent arena
     * storage; no host depth shadow or additional execution-state allocation is
     * introduced. At the backend boundary prior_tickets names all request rows;
     * each kernel lane selects its own ticket before calling the scalar helper.
     */
    struct DeviceGenerationInitialization
    {
        DeviceGenerationAdmissionKind kind = DeviceGenerationAdmissionKind::NewRequest;
        uint64_t session_epoch = 0; ///< Immutable request identity, never a live counter.
        uint64_t workspace_generation = 0; ///< Arena identity owning the retained row.
        const DeviceGenerationDispatchTicket *prior_tickets = nullptr; ///< Existing device ticket storage.
        DeviceGenerationForwardFailurePolicy forward_failure_policy =
            DeviceGenerationForwardFailurePolicy::ResetAtResponseAdmission; ///< Immutable graph-owned failure lifetime.
        /**
         * Immutable remaining KV capacity (`max_seq_len - initial_kv_tokens`)
         * at this admission boundary. `-1` leaves KV headroom unconstrained
         * (device-free tests); `>= 0` bounds speculative draft/verifier width
         * so `prefix + live_rows <= kv_token_capacity` holds on every step.
         */
        int initial_kv_headroom = -1;

        /** @return Whether the immutable descriptor can authenticate its boundary. */
        LLAMINAR_GENERATION_ADMISSION_HD bool valid() const
        {
            const bool valid_forward_policy =
                forward_failure_policy == DeviceGenerationForwardFailurePolicy::ResetAtResponseAdmission ||
                forward_failure_policy == DeviceGenerationForwardFailurePolicy::PreserveUntilRequestReset;
            return valid_forward_policy && initial_kv_headroom >= -1 &&
                (kind == DeviceGenerationAdmissionKind::NewRequest ||
                (kind == DeviceGenerationAdmissionKind::ContinueResponse &&
                 session_epoch != 0 && workspace_generation != 0 && prior_tickets));
        }

    };


}
#undef LLAMINAR_GENERATION_ADMISSION_HD
