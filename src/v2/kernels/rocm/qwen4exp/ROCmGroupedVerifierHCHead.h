/**
 * @file ROCmGroupedVerifierHCHead.h
 * @brief Persistent cooperative ROCm Grouped MTP Verifier Terminal HC Head megakernel ABI.
 *
 * Collapses the terminal HyperConnection read path (optional preceding `ResidualWrite`,
 * `BranchRMSNorm`, `hc_head_read_down`, optional `ResidualDown`, `hc_head_read_up`
 * in either `TwoTermQ8` or `SingleQ8` mode, and `ResidualRead` -> `final_norm` /
 * `mtp0_final_norm`) into ONE resident 60x1024 cooperative launch across M = 1..16
 * live rows, with complete 19-codebook support and 0-ULP serial-row equivalence.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"

#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_hc_head
{
    using grouped_verifier::VerifierHCPrefixArgs;
    using grouped_verifier::VerifierMatrixOperand;
    using grouped_verifier::WeightEncoding;

    /** @brief Complete immutable terminal HC Head invocation. */
    struct GroupedVerifierHCHeadInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        bool two_term_up = true; ///< true = TwoTermQ8 (main hc_head), false = SingleQ8 (mtp0_hc_head)
        VerifierHCPrefixArgs hc{};
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    struct GroupedVerifierHCHeadAdmission
    {
        GroupedVerifierHCHeadInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_dim = 0;
        unsigned block_dim = 0;
    };

    std::size_t groupedVerifierHCHeadScratchBytes(int row_capacity, int hidden, int low_rank) noexcept;

    hipError_t prepareROCmGroupedVerifierHCHead(
        const GroupedVerifierHCHeadInvocation &invocation,
        int device_ordinal,
        GroupedVerifierHCHeadAdmission &admission) noexcept;

    hipError_t launchROCmGroupedVerifierHCHead(
        const GroupedVerifierHCHeadAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::grouped_verifier_hc_head
