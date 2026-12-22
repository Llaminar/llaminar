/**
 * @file Test__Qwen36_MTPForwardVerifierOperationEquivalence.cpp
 * @brief Focused Qwen3.6 MTP verifier-forward operation equivalence tests.
 *
 * The full PyTorch parity harness is intentionally broad: it proves end-to-end
 * model behavior, but a failing token or final logit does not immediately say
 * which verifier operation drifted.  This focused suite uses serial Llaminar
 * decode as the oracle for the target verifier pass itself.  For each backend
 * and model family, it runs grouped verifier rows for M=1,2,3,4, captures every
 * stage snapshot exposed by the graph, and compares each verifier row against
 * the corresponding serial decode prefix.
 *
 * The contract being protected here is stricter than ordinary "same sampled
 * token" parity.  The grouped verifier path must produce the same per-operation
 * tensors, the same row logits, the same greedy samples, and, for GPU MoE, the
 * expected grouped verifier kernel counters.  That makes this suite a regression
 * net for the CUDA, ROCm, and CPU verifier-forward paths without forcing every
 * iteration through the heavier PyTorch snapshot matrix.
 * The canonical-generation boundary case also carries the first real stochastic
 * CPU drift back into this row-level oracle, independently of sampler draws.
 */

#include "backends/GPUDeviceProcessLifetime.h"
#include "utils/MPISessionOwner.h"
#include "Qwen36MoEParityTestBase.h"
#include "../ModelParityGenerationWorkload.h"

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/BackendRouter.h"
#include "execution/mtp/MTPVerifierPolicy.h"

#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <unistd.h>
#include <iostream>
#include <fstream>
#include <iomanip>

using namespace llaminar2;
using namespace llaminar2::test::parity::qwen36;

namespace
{
    /**
     * @brief Backends covered by the focused operation-equivalence matrix.
     *
     * The enum keeps the call sites explicit: CPU proves the pure serial/device
     * graph behavior, while CUDA and ROCm also validate that the optimized GPU
     * MoE verifier kernels are actually exercised by the grouped pass.
     */
    enum class VerifierBackend
    {
        CPU,
        CUDA,
        ROCm,
    };

    /**
     * @brief Assert that multi-row verifier logits used the grouped LM-head path.
     *
     * The logits byte-equality check proves correctness after the fact.  This
     * perfstats guard proves the graph reached the intended production owner:
     * the decode-equivalent grouped LM-head projection, not an ordinary M>1
     * GEMM whose reduction order can drift by a few ULPs.
     */
    void expectLMHeadGroupedDecodeEquivalentVerifierPrefillPath(
        int expected_seq_len)
    {
        if (expected_seq_len <= 1)
            return;

        const auto records = PerfStatsCollector::snapshot({"mtp"});
        const auto grouped_lm_head = std::find_if(
            records.begin(),
            records.end(),
            [&](const PerfStatRecord &record)
            {
                const auto route_it = record.tags.find("route");
                return record.domain == "mtp" &&
                       record.name ==
                           "lm_head_grouped_decode_equivalent_verifier_prefill_rows" &&
                       route_it != record.tags.end() &&
                       route_it->second == "grouped" &&
                       record.value >= static_cast<double>(expected_seq_len);
            });
        ASSERT_NE(grouped_lm_head, records.end())
            << "M=" << expected_seq_len
            << " verifier logits must exercise the grouped decode-equivalent "
               "LM-head path.\n"
            << PerfStatsCollector::summaryString({"mtp"});
    }

    /**
     * @brief Print generated CUDA grouped-GEMV decisions for a failed depth.
     *
     * A full model run records thousands of kernel counters. Dumping all of
     * them obscures the first divergent projection, so this diagnostic keeps
     * only NativeQuantised dispatches for serial M=1 and the failing runtime M.
     * Printing both is important because eager and graph-captured policy
     * surfaces may select different reduction parenthesizations. Geometry,
     * codebook, execution mode, route, K partitioning, and grouped row reuse
     * remain visible together, which is enough to distinguish a grouped-kernel
     * arithmetic defect from a mismatched execution-mode contract.
     */
    void printCudaGroupedGemvFailureDiagnostics(int verifier_rows)
    {
        const std::string expected_m = std::to_string(verifier_rows);
        const auto records = PerfStatsCollector::snapshot({"kernel"});
        std::cerr << "CUDA grouped verifier dispatches for M="
                  << verifier_rows << ":\n";
        for (const auto &record : records)
        {
            if (record.name != "cuda_native_quantised_gemv_dispatch")
                continue;

            const auto m = record.tags.find("m");
            if (m == record.tags.end() ||
                (m->second != expected_m && m->second != "1"))
            {
                continue;
            }

            auto tag = [&](const char *name) -> std::string
            {
                const auto it = record.tags.find(name);
                return it == record.tags.end() ? "<missing>" : it->second;
            };
            std::cerr << "  codebook=" << tag("codebook")
                      << " m=" << tag("m")
                      << " n=" << tag("n")
                      << " k=" << tag("k")
                      << " mode=" << tag("execution_mode")
                      << " policy_mode=" << tag("policy_execution_mode")
                      << " contract=" << tag("semantic_contract")
                      << " candidate=" << tag("effective_candidate_id")
                      << " route=" << tag("route")
                      << " tile_n=" << tag("tile_n")
                      << " cpt=" << tag("cpt")
                      << " effective_kb=" << tag("effective_kb")
                      << '\n';
        }
    }

    /**
     * @brief Build a dense SingleDevice parity case for the requested backend.
     *
     * The shared dense helper owns model loading, prefix setup, row-plan
     * construction, grouped verifier execution, serial replay, and operation
     * snapshot comparison.  This case function only selects the device and the
     * minimum device-count guard needed for a loud skip on machines without that
     * backend.
     */
    DensePrefixRestoreParityCase denseSingleDeviceCase(VerifierBackend backend)
    {
        auto test_case = qwen36DensePrefixParityCase(
            "Qwen3.6 dense verifier-forward operation equivalence",
            DensePrefixParityTopology::SingleDevice);

        switch (backend)
        {
        case VerifierBackend::CPU:
            test_case.name += " CPU";
            test_case.devices = {GlobalDeviceAddress::cpu()};
            test_case.required_cuda_devices = 0;
            test_case.required_rocm_devices = 0;
            break;
        case VerifierBackend::CUDA:
            test_case.name += " CUDA";
            test_case.devices = {GlobalDeviceAddress::cuda(0)};
            test_case.required_cuda_devices = 1;
            test_case.required_rocm_devices = 0;
            break;
        case VerifierBackend::ROCm:
            test_case.name += " ROCm";
            test_case.devices = {GlobalDeviceAddress::rocm(0)};
            test_case.required_cuda_devices = 0;
            test_case.required_rocm_devices = 1;
            break;
        }

        return test_case;
    }

    /**
     * @brief Build a MoE benchmark-prompt case for verifier-forward coverage.
     *
     * MoE verifier bugs tend to depend on top-k routing and shared-expert work,
     * so this suite intentionally uses the same benchmark-prompt metadata as
     * the existing MoE MTP diagnostic cells.  The longer prompt gives routed
     * experts and recurrent state enough context to expose row-order, gather, and
     * publication mistakes while still avoiding a full long-context parity run.
     */
    MoEPrefixRestoreParityCase moeBenchmarkPromptCase(VerifierBackend backend)
    {
        auto test_case = qwen36MoEPrefixParityCase(
            "Qwen3.6 MoE verifier-forward operation equivalence",
            MoEPrefixParityTopology::SingleDevice);

        test_case.prompt = qwen36MoEBenchmarkPrompt();
        test_case.decode_steps = 4;
        test_case.max_seq_len = 768;

        switch (backend)
        {
        case VerifierBackend::CPU:
            test_case.name += " CPU";
            test_case.devices = {GlobalDeviceAddress::cpu()};
            test_case.required_cuda_devices = 0;
            test_case.required_rocm_devices = 0;
            test_case.metadata_envs = {
                "LLAMINAR_QWEN36_MOE_MTP_DIAGNOSTIC_METADATA"};
            test_case.default_metadata_path =
                "pytorch_qwen36_moe_mtp_diagnostic_snapshots/metadata.txt";
            break;
        case VerifierBackend::CUDA:
            test_case.name += " CUDA";
            test_case.devices = {GlobalDeviceAddress::cuda(0)};
            test_case.required_cuda_devices = 1;
            test_case.required_rocm_devices = 0;
            test_case.metadata_envs = {
                "LLAMINAR_QWEN36_MOE_MTP_DIAGNOSTIC_METADATA"};
            test_case.default_metadata_path =
                "pytorch_qwen36_moe_mtp_diagnostic_snapshots/metadata.txt";
            break;
        case VerifierBackend::ROCm:
            test_case.name += " ROCm";
            test_case.devices = {GlobalDeviceAddress::rocm(0)};
            test_case.required_cuda_devices = 0;
            test_case.required_rocm_devices = 1;
            test_case.metadata_envs = {
                "LLAMINAR_QWEN36_MOE_MTP_DIAGNOSTIC_METADATA"};
            test_case.default_metadata_path =
                "pytorch_qwen36_moe_mtp_diagnostic_snapshots/metadata.txt";
            break;
        }

        return test_case;
    }

    /**
     * @brief Assert that the ROCm MoE grouped verifier used the target kernels.
     *
     * Output equality alone can hide a rowwise or partially serialized fallback.
     * The ROCm target contract for this path is active-expert grouped prefill for
     * the routed branch plus the standalone grouped table-prefill owner for the
     * shared expert.  This check mirrors the CUDA guard in the shared parity base
     * and deliberately rejects the older combined routed+shared owner.
     */
    void expectRocmMoEVerifierGroupedPrefillPath(int expected_seq_len)
    {
        const auto records = PerfStatsCollector::snapshot({"kernel", "mtp"});
        auto tag_equals = [](const PerfStatRecord &record,
                             const char *key,
                             const char *value) -> bool
        {
            const auto it = record.tags.find(key);
            return it != record.tags.end() && it->second == value;
        };
        auto tag_int_in_range = [](const PerfStatRecord &record,
                                   const char *key,
                                   int lower_bound,
                                   int upper_bound) -> bool
        {
            const auto it = record.tags.find(key);
            if (it == record.tags.end())
            {
                return false;
            }
            char *end = nullptr;
            const long value = std::strtol(it->second.c_str(), &end, 10);
            return end != it->second.c_str() && end != nullptr && *end == '\0' &&
                   value >= lower_bound && value <= upper_bound;
        };

        const int expected_routed_top_k = 8;
        const int expected_routed_experts = 256;
        const int expected_physical_seq_len =
            mtpVerifierPhysicalRowBucket(
                expected_seq_len,
                sampling_math::kSpeculativeBatchMaxOutputTokens);
        ASSERT_GE(expected_physical_seq_len, expected_seq_len)
            << "ROCm verifier test requested an invalid logical row count";
        const int expected_total_slots =
            expected_physical_seq_len * expected_routed_top_k;
        const std::string seq_len_tag =
            std::to_string(expected_physical_seq_len);
        const std::string total_slots_tag =
            std::to_string(expected_total_slots);

        if (expected_seq_len == 1)
        {
            const auto decode_equivalent = std::find_if(
                records.begin(),
                records.end(),
                [](const PerfStatRecord &record)
                {
                    return record.domain == "mtp" &&
                           record.name == "moe_decode_equivalent_verifier_prefill_runs";
                });
            ASSERT_EQ(decode_equivalent, records.end())
                << "ROCm MoE M=1 verifier must use ordinary production decode, "
                   "not a decode-equivalent oracle path.\n"
                << PerfStatsCollector::summaryString({"kernel", "mtp"});

            const auto combined = std::find_if(
                records.begin(),
                records.end(),
                [](const PerfStatRecord &record)
                {
                    return record.domain == "mtp" &&
                           record.name ==
                               "moe_combined_decode_equivalent_verifier_prefill_rows";
                });
            ASSERT_EQ(combined, records.end())
                << "ROCm MoE verifier unexpectedly used the retired "
                   "combined routed+shared owner for M=1.\n"
                << PerfStatsCollector::summaryString({"kernel", "mtp"});
            return;
        }

        const auto routed_grouped = std::find_if(
            records.begin(),
            records.end(),
            [&](const PerfStatRecord &record)
            {
                return record.name ==
                           "rocm_moe_grouped_prefill_batch_invariant_calls" &&
                       tag_equals(record, "seq_len", seq_len_tag.c_str()) &&
                       tag_equals(record, "top_k", "8") &&
                       tag_equals(record,
                                  "total_slots",
                                  total_slots_tag.c_str()) &&
                       tag_int_in_range(record,
                                        "active_expert_slots",
                                        1,
                                        expected_total_slots) &&
                       tag_equals(record, "num_experts", "256") &&
                       tag_equals(record,
                                  "gateup_route",
                                  "route_owned_router_q8") &&
                       tag_equals(record,
                                  "down_route",
                                  "direct_ordered_publish") &&
                       tag_equals(record, "row_tile", "1");
            });
        ASSERT_NE(routed_grouped, records.end())
            << "ROCm MoE grouped verifier did not exercise the batch-invariant "
               "direct verifier path for logical M="
            << expected_seq_len
            << " in canonical physical bucket M="
            << expected_physical_seq_len << ".\n"
            << PerfStatsCollector::summaryString({"kernel", "mtp"});

        const auto router_q8_reuse = std::find_if(
            records.begin(),
            records.end(),
            [&](const PerfStatRecord &record)
            {
                return record.name ==
                           "rocm_moe_grouped_prefill_router_q8_reuse_calls" &&
                       tag_equals(record, "seq_len", seq_len_tag.c_str()) &&
                       tag_equals(record, "top_k", "8") &&
                       tag_equals(record,
                                  "descriptor_source",
                                  "runtime_table");
            });
        ASSERT_NE(router_q8_reuse, records.end())
            << "ROCm MoE grouped verifier did not reuse the router-owned Q8 "
               "hidden rows for logical M="
            << expected_seq_len
            << " in canonical physical bucket M="
            << expected_physical_seq_len << ".\n"
            << PerfStatsCollector::summaryString({"kernel", "mtp"});

        const auto shared_grouped_table_prefill = std::find_if(
            records.begin(),
            records.end(),
            [&](const PerfStatRecord &record)
            {
                return record.domain == "mtp" &&
                       record.name ==
                           "moe_shared_grouped_decode_equivalent_verifier_prefill_rows" &&
                       tag_equals(record, "route", "grouped_table_prefill") &&
                       tag_equals(record, "stage", "shared_expert");
            });
        ASSERT_NE(shared_grouped_table_prefill, records.end())
            << "ROCm MoE grouped verifier did not exercise the standalone "
               "shared-expert grouped table-prefill verifier path for M="
            << expected_seq_len << ".\n"
            << PerfStatsCollector::summaryString({"kernel", "mtp"});

        const auto combined = std::find_if(
            records.begin(),
            records.end(),
            [](const PerfStatRecord &record)
            {
                return record.domain == "mtp" &&
                       record.name ==
                           "moe_combined_decode_equivalent_verifier_prefill_rows";
            });
        ASSERT_EQ(combined, records.end())
            << "ROCm MoE grouped verifier unexpectedly used the retired "
               "combined routed+shared owner for M="
            << expected_seq_len << ".\n"
            << PerfStatsCollector::summaryString({"kernel", "mtp"});
    }

    /**
     * @brief Run dense grouped verifier rows M=1..4 against serial decode.
     *
     * The diagnostic environment flag is scoped here so the test itself always
     * compares captured operation snapshots.  Developers running this binary by
     * hand do not need to remember a separate environment incantation.
     */
    void runDenseVerifierOperationCase(VerifierBackend backend, int verifier_rows)
    {
        ScopedEnvironmentValues operation_diagnostics({
            {"LLAMINAR_DENSE_VERIFIER_SNAPSHOT_DIAGNOSTIC", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
            {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
        });
        const auto test_case = denseSingleDeviceCase(backend);
        SCOPED_TRACE("dense verifier_rows=" + std::to_string(verifier_rows));
        PerfStatsCollector::reset();
        runDenseMainVerifierGroupedRowsMatchSerialDecode(
            test_case,
            verifier_rows);
        if (::testing::Test::HasFailure())
        {
            if (backend == VerifierBackend::CUDA)
                printCudaGroupedGemvFailureDiagnostics(verifier_rows);
            PerfStatsCollector::reset();
            return;
        }
        expectLMHeadGroupedDecodeEquivalentVerifierPrefillPath(verifier_rows);
        PerfStatsCollector::reset();
    }

    /**
     * @brief Run one MoE grouped verifier bucket against serial decode.
     *
     * In addition to enabling operation snapshots, this helper enables
     * perfstats for the GPU cells and checks that the grouped verifier really
     * used the target CUDA/ROCm MoE paths.  CPU has no GPU kernel path to prove,
     * but still gets the same row-logit and per-operation snapshot comparisons.
     */
    void runMoEVerifierOperationCase(VerifierBackend backend, int verifier_rows)
    {
        ScopedEnvironmentValues operation_diagnostics({
            {"LLAMINAR_MOE_GROUPED_VERIFIER_SNAPSHOT_DIAGNOSTIC", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
            {"LLAMINAR_DEBUG_KV_APPEND_SOURCE_SNAPSHOT", "1"},
            {"LLAMINAR_DEBUG_KV_APPEND_SOURCE_SNAPSHOT_LAYER", "0"},
            {"LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT", "1"},
            {"LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT_LAYER", "0"},
            {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
        });
        const auto test_case = moeBenchmarkPromptCase(backend);
        SCOPED_TRACE("MoE verifier_rows=" + std::to_string(verifier_rows));
        PerfStatsCollector::reset();
        runMoEMainVerifierGroupedRowsMatchSerialDecode(
            test_case,
            verifier_rows);
        if (::testing::Test::HasFailure())
        {
            if (backend == VerifierBackend::CUDA)
                printCudaGroupedGemvFailureDiagnostics(verifier_rows);
            PerfStatsCollector::reset();
            return;
        }
        expectLMHeadGroupedDecodeEquivalentVerifierPrefillPath(verifier_rows);

        if (backend == VerifierBackend::CUDA)
        {
            expectCudaMoEMTPVerifierFusedPrefillPath(verifier_rows);
        }
        else if (backend == VerifierBackend::ROCm)
        {
            expectRocmMoEVerifierGroupedPrefillPath(verifier_rows);
        }
        PerfStatsCollector::reset();
    }

    /**
     * @brief Reproduce the first production MTP transaction after the benchmark prompt.
     *
     * The generic M=1..4 operation matrix advances two reference tokens before
     * constructing its verifier row. The production depth-one lane reaches its
     * first accepted two-row transaction after only the first benchmark token:
     * at that state the serial row is `{248046, 198}` for the checked-in Qwen3.6
     * MoE fixture. Keeping this distinct state in the focused suite prevents a
     * benign later continuation from hiding input-dependent grouped arithmetic or
     * state-publication bugs.
     */
    void runMoEFirstProductionTransactionCase(VerifierBackend backend)
    {
        ScopedEnvironmentValues operation_diagnostics({
            {"LLAMINAR_MOE_GROUPED_VERIFIER_SNAPSHOT_DIAGNOSTIC", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
            {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
        });
        const auto test_case = moeBenchmarkPromptCase(backend);
        PerfStatsCollector::reset();
        runMoEMainVerifierGroupedRowsMatchSerialDecode(
            test_case,
            /*verifier_row_count=*/2,
            /*serial_setup_token_count=*/0,
            /*exercise_shifted_row_maintenance=*/true,
            /*configured_draft_tokens=*/1,
            /*mirror_shifted_maintenance_in_serial_oracle=*/false);
        if (::testing::Test::HasFailure())
        {
            if (backend == VerifierBackend::CUDA)
                printCudaGroupedGemvFailureDiagnostics(/*verifier_rows=*/2);
            PerfStatsCollector::reset();
            return;
        }
        expectLMHeadGroupedDecodeEquivalentVerifierPrefillPath(
            /*expected_seq_len=*/2);
        if (backend == VerifierBackend::CUDA)
        {
            expectCudaMoEMTPVerifierFusedPrefillPath(
                /*expected_seq_len=*/2);
        }
        else if (backend == VerifierBackend::ROCm)
        {
            expectRocmMoEVerifierGroupedPrefillPath(
                /*expected_seq_len=*/2);
        }
        PerfStatsCollector::reset();
    }

    /**
     * @brief Prove the first GPU production transaction publishes serial state.
     *
     * This starts directly at the prefill boundary, commits the pending
     * condition token to the shifted sidecar, executes the real two-row grouped
     * verifier, and forces a first-draft rejection.  Publication must therefore
     * select verifier row zero exactly as the production depth-one lane does.
     * An eight-token continuation then proves that the selected KV,
     * GDN/short-conv, and terminal-hidden state is bytewise decode-equivalent,
     * rather than merely producing the same immediate token.
     */
    void runMoEFirstProductionPublicationCase(VerifierBackend backend)
    {
        ScopedEnvironmentValues publication_diagnostics({
            {"LLAMINAR_PREFIX_PROBE_HASH_KV_PAYLOADS", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
            {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
        });
        PerfStatsCollector::reset();
        runMoEMainVerifierAllPositionRowsMatchSerialDecode(
            moeBenchmarkPromptCase(backend),
            /*use_row_indexed_logits=*/true,
            /*use_skip_gather=*/true,
            /*verify_compact_device_outcome=*/true,
            /*use_deferred_verifier_sync=*/true,
            /*verify_published_state_continuation=*/true,
            /*verifier_row_count=*/2,
            /*verify_device_resident_publication=*/true,
            /*expect_grouped_moe_verifier_prefill=*/true,
            /*force_first_speculative_rejection=*/true,
            /*serial_setup_token_count=*/0);
        PerfStatsCollector::reset();
    }

    /**
     * @brief Prove resident-mailbox and direct-device sidecar inputs are exact.
     *
     * The token path reproduces an accepted-prefix transaction followed by a
     * stochastic rejection.  The shared parity helper first proves the grouped
     * target rows and accepted-state publication against an independent serial
     * runner.  It then compares every materialized operation in the real
     * resident sidecar with a direct device-target sidecar restored from the
     * exact same device checkpoint.  This removes PyTorch quantization near ties
     * from the oracle while retaining the production graph, kernels, and
     * resident event handoff.
     */
    void runMoEResidentSidecarInputEquivalenceCase(VerifierBackend backend)
    {
        ScopedEnvironmentValues sidecar_diagnostics({
            {"LLAMINAR_MOE_GROUPED_VERIFIER_SNAPSHOT_DIAGNOSTIC", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_KV_PAYLOADS", "1"},
            {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
            {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
        });
        const std::vector<int32_t> serial_token_path{
            1719,  6797, 15537, 13569, 888,   279,   11012, 32946,
            18255, 279,  12515, 303,   34904, 314,   18016, 321,
            17676, 11,   321,   279,   5820,  310,   7534,  836,
            21030, 43776, 279,   3594,  557,   40473, 321,   7478,
        };
        /*
         * The exact-GDN correction converged CUDA and ROCm on the same serial
         * stochastic outcome for this authenticated trajectory.  Keep the
         * value explicit so either backend changing its serial math still
         * fails independently before the resident/direct sidecar comparison.
         */
        constexpr int32_t serial_rejection_token = 248046;

        PerfStatsCollector::reset();
        runMoEMainVerifierGroupedRowsMatchSerialDecode(
            moeBenchmarkPromptCase(backend),
            /*verifier_row_count=*/6,
            /*serial_setup_token_count=*/12,
            /*exercise_shifted_row_maintenance=*/true,
            /*configured_draft_tokens=*/15,
            /*mirror_shifted_maintenance_in_serial_oracle=*/true,
            serial_token_path,
            /*exercise_device_rebalance_maintenance=*/false,
            /*accepted_grouped_rows_before_verifier=*/2,
            /*grouped_publication_tokens=*/{
                34904,
                314,
                17676,
                321,
                18016,
                11,
            },
            /*stochastic_summary_params=*/
                qwen36MoEProductionStochasticSamplingParams(),
            /*expected_stochastic_rejection_token=*/serial_rejection_token,
            /*stochastic_first_token_is_pending=*/true,
            /*expected_stochastic_accepted_prefix=*/2,
            /*verify_resident_sidecar_input_equivalence=*/true);
        PerfStatsCollector::reset();
    }
} // namespace

#define LLAMINAR_QWEN36_VERIFIER_OPERATION_TESTS(BACKEND_LABEL, BACKEND_ENUM) \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, Dense##BACKEND_LABEL##_M1) \
    { \
        runDenseVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 1); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, Dense##BACKEND_LABEL##_M2) \
    { \
        runDenseVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 2); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, Dense##BACKEND_LABEL##_M3) \
    { \
        runDenseVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 3); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, Dense##BACKEND_LABEL##_M4) \
    { \
        runDenseVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 4); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, MoE##BACKEND_LABEL##_M1) \
    { \
        runMoEVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 1); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, MoE##BACKEND_LABEL##_M2) \
    { \
        runMoEVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 2); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, MoE##BACKEND_LABEL##_M3) \
    { \
        runMoEVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 3); \
    } \
    TEST(Qwen36MTPForwardVerifierOperationEquivalence, MoE##BACKEND_LABEL##_M4) \
    { \
        runMoEVerifierOperationCase(VerifierBackend::BACKEND_ENUM, 4); \
    }

LLAMINAR_QWEN36_VERIFIER_OPERATION_TESTS(CPU, CPU)
LLAMINAR_QWEN36_VERIFIER_OPERATION_TESTS(CUDA, CUDA)
LLAMINAR_QWEN36_VERIFIER_OPERATION_TESTS(ROCm, ROCm)

#undef LLAMINAR_QWEN36_VERIFIER_OPERATION_TESTS

/**
 * @brief Locate CPU canonical-generation drift through production transactions.
 *
 * Independent serial and MTP orchestration runners own physical admission and
 * complete request setup. At each speculative boundary row zero depends only
 * on the already-agreed condition token, so it can be compared with the serial
 * checkpoint even when the speculative proposal is rejected. This short
 * reduction does not replace the campaign's 384-token request certificate.
 */
TEST(Qwen36MTPForwardVerifierOperationEquivalence, MoECPU_M2_CanonicalGenerationBoundary)
{
    using llaminar2::test::parity::ModelParityGenerationWorkload;
    ScopedEnvironmentValues operation_diagnostics({
        {"LLAMINAR_MOE_GROUPED_VERIFIER_SNAPSHOT_DIAGNOSTIC", "1"},
        {"LLAMINAR_PREFIX_PROBE_HASH_GDN_DEVICE_STATE", "1"},
        {"LLAMINAR_PERF_STATS_SUMMARY", "1"},
    });
    auto test_case = moeBenchmarkPromptCase(VerifierBackend::CPU);
    test_case.reference_input_source = MoEReferenceInputSource::ModelTokenizer;
    test_case.chat_messages = {
        {"system", std::string(ModelParityGenerationWorkload::systemPrompt())},
        {"user", std::string(ModelParityGenerationWorkload::userPrompt())},
    };
    test_case.exact_prompt_tokens = 214;
    test_case.max_seq_len = 4096;
    test_case.kv_cache_precision = "fp16";
    std::string model_path;
    std::vector<int32_t> prompt, unused_reference_tokens;
    loadMoEReferenceInputs(test_case, &model_path, &prompt, &unused_reference_tokens);
    if (moeReferenceInputsStoppedCurrentTest())
        return;

    constexpr int kDiagnosticOutputs = 64;
    SamplingParams sampling;
    sampling.seed = 4242;
    sampling.temperature = 0.7f;
    sampling.top_k = 40;
    sampling.top_p = 0.9f;
    auto factory = createOrchestrationRunnerFactory();
    auto config = makeMoEPrefixRestoreConfig(
        test_case, model_path, true, static_cast<int>(prompt.size()), false);
    config.mtp.graph_capacity_draft_tokens = 15;
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
    const auto snapshot_keys = qwen36MoEGroupedVerifierDiagnosticSnapshotKeys();
    auto serial = factory->createFromOrchestrationConfig(config);
    ASSERT_NE(serial, nullptr);
    ASSERT_TRUE(serial->initialize()) << serial->lastError();
    // Match HTTP's per-field merge: explicit stochastic knobs do not disable
    // model-recommended repetition penalties. Omitting these would diagnose a
    // different request and miss double application outside the model graph.
    const auto defaults = serial->getRecommendedSamplingParams();
    sampling.presence_penalty = defaults.presence_penalty;
    sampling.frequency_penalty = defaults.frequency_penalty;
    sampling.dry_multiplier = defaults.dry_multiplier;
    sampling.dry_base = defaults.dry_base;
    sampling.dry_allowed_length = defaults.dry_allowed_length;
    sampling.dry_penalty_last_n = defaults.dry_penalty_last_n;
    sampling.dry_sequence_breakers = defaults.dry_sequence_breakers;
    serial->setSamplingParams(sampling);
    serial->setSnapshotCaptureFilter(snapshot_keys);
    serial->enableSnapshotCapture();
    ASSERT_TRUE(serial->prefill(prompt)) << serial->lastError();
    std::vector<int32_t> serial_tokens;
    std::vector<std::map<std::string, std::vector<float>>> serial_snapshots;
    for (int output = 0; output < kDiagnosticOutputs; ++output)
    {
        serial->clearSnapshots();
        serial->setDecodeStepTokenBudget(1);
        const auto step = serial->decodeStep();
        ASSERT_TRUE(step.error.empty()) << step.error;
        ASSERT_EQ(step.tokens.size(), 1u);
        serial_tokens.push_back(step.tokens.front());
        serial_snapshots.push_back(captureMoERunnerSnapshots(*serial));
    }
    serial->disableSnapshotCapture();
    serial->shutdown();
    serial.reset();

    config.mtp.enabled = true;
    config.mtp.draft_tokens = 1;
    auto mtp = factory->createFromOrchestrationConfig(config);
    ASSERT_NE(mtp, nullptr);
    ASSERT_TRUE(mtp->initialize()) << mtp->lastError();
    mtp->setSamplingParams(sampling);
    mtp->setSnapshotCaptureFilter(snapshot_keys);
    mtp->enableSnapshotCapture();
    ASSERT_TRUE(mtp->prefill(prompt)) << mtp->lastError();
    const auto results = moeDiagnosticResultsDir();
    std::ofstream csv(results / "canonical_generation_transactions_vs_serial.csv");
    ASSERT_TRUE(csv.is_open());
    writeMoESnapshotCsvHeader(csv);
    std::size_t emitted = 0;
    while (emitted + 2 < serial_tokens.size())
    {
        // A rejected correction is already response-visible but remains a
        // pending condition. The model-owned position, not response length,
        // identifies row zero of the next verifier transaction.
        const auto before = mtp->prefixStateProbe(PrefixProbeCapturePolicy{});
        const int serial_output = before.mtp_next_condition_position -
                                  static_cast<int>(prompt.size()) + 1;
        ASSERT_GT(serial_output, 0);
        ASSERT_LT(serial_output, static_cast<int>(serial_snapshots.size()));
        mtp->clearSnapshots();
        mtp->setDecodeStepTokenBudget(kDiagnosticOutputs - static_cast<int>(emitted));
        const auto step = mtp->decodeStep();
        ASSERT_TRUE(step.error.empty()) << step.error;
        ASSERT_FALSE(step.tokens.empty());
        ASSERT_EQ(step.tokens.front(), serial_tokens[emitted]);
        const auto grouped = captureMoERunnerSnapshots(*mtp);
        ASSERT_FALSE(grouped.empty());
        std::vector<MoESnapshotCompareRow> rows;
        const int output_count = serial_output + 1;
        appendMoEAllPositionVerifierRows(
            grouped, serial_snapshots[serial_output], 0, output_count, csv, &rows);
        csv.flush();
        const auto *bad = firstMoEDiagnosticByteDivergence(
            rows, "all_position_row0_vs_serial_prefix" + std::to_string(output_count), false);
        if (bad)
        {
            // Preserve the entire first bad layer, including its inputs and
            // routing outputs, so a model-free kernel regression can use it.
            const auto separator = bad->key.find('_');
            const auto prefix = bad->key.starts_with("layer") && separator != std::string::npos
                ? bad->key.substr(0, separator + 1) : bad->key;
            std::ofstream raw(results / "canonical_generation_first_drift.csv");
            ASSERT_TRUE(raw.is_open());
            raw << "runner,key,index,value,hex_bits\n";
            const auto write_values = [&](const char *label, const auto &snapshots)
            {
                for (const auto &[key, values] : snapshots)
                {
                    if (!key.starts_with(prefix))
                        continue;
                    for (std::size_t i = 0; i < values.size(); ++i)
                    {
                        uint32_t bits;
                        std::memcpy(&bits, &values[i], sizeof(bits));
                        raw << label << ',' << key << ',' << i << ','
                            << std::setprecision(9) << values[i] << ','
                            << std::hex << bits << std::dec << '\n';
                    }
                }
            };
            write_values("serial", serial_snapshots[serial_output]);
            write_values("grouped", grouped);
            ADD_FAILURE() << "first verifier drift at completion index " << serial_output
                          << ": " << describeMoEDiagnosticRow(*bad);
            break;
        }
        ASSERT_LE(emitted + step.tokens.size(), serial_tokens.size());
        for (std::size_t i = 0; i < step.tokens.size(); ++i)
            ASSERT_EQ(step.tokens[i], serial_tokens[emitted + i])
                << "sample drift at completion index " << emitted + i;
        emitted += step.tokens.size();
    }
    mtp->disableSnapshotCapture();
    mtp->shutdown();
    PerfStatsCollector::reset();
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoECUDA_M2_FirstProductionTransactionAfterBenchmarkPrompt)
{
    runMoEFirstProductionTransactionCase(VerifierBackend::CUDA);
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoECUDA_M2_FirstProductionPublicationAfterBenchmarkPrompt)
{
    runMoEFirstProductionPublicationCase(VerifierBackend::CUDA);
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoEROCm_M2_FirstProductionTransactionAfterBenchmarkPrompt)
{
    runMoEFirstProductionTransactionCase(VerifierBackend::ROCm);
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoEROCm_M2_FirstProductionPublicationAfterBenchmarkPrompt)
{
    runMoEFirstProductionPublicationCase(VerifierBackend::ROCm);
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoECUDA_M6_ResidentSidecarMatchesDirectDeviceTarget)
{
    runMoEResidentSidecarInputEquivalenceCase(VerifierBackend::CUDA);
}

TEST(
    Qwen36MTPForwardVerifierOperationEquivalence,
    MoEROCm_M6_ResidentSidecarMatchesDirectDeviceTarget)
{
    runMoEResidentSidecarInputEquivalenceCase(VerifierBackend::ROCm);
}

/** @brief Install standalone-test runtime services before constructing runners. */
int main(int argc, char **argv)
{
    if (auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv))
        return *terminal;
    llaminar2::GPUDeviceProcessLifetime gpu_process_lifetime;

    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    // The application normally installs this allocation backend during runtime
    // initialization. Direct orchestration tests must establish the same domain
    // before a CPU graph asks its physical authority to materialize workspaces.
    initCPUBackend(-1);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();

    GlobalBackendRouter::shutdown();
    llaminar2::GPUDeviceProcessLifetime::retireActive();

    MPI_Finalize();
    std::cout.flush();
    std::cerr.flush();
    _exit(result);
}
