/**
 * @file Test__CUDAWorkspaceMemoryEstimator.cpp
 * @brief Device-backed regressions for CUDA graph-family memory admission.
 *
 * CUDA NativeQuantised prefill scratch is selected from the concrete device launch
 * policy, so its final admission contract cannot be certified by a device-free
 * Unit test.  These focused tests use only synthetic tensor metadata: they do
 * not load a model or allocate model weights, but they query the same CUDA
 * workspace authority used immediately before production weight admission.
 * Native quantized controls and the model-scoped floating-control default are
 * separate admitted cases; neither may multiply scratch across serial layers.
 */

#include "backends/BackendManager.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmWorkspaceContract.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorType.h"
#include "../../utils/ScopedGDNProjectionArithmetic.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{

/**
 * @brief Build the fixed non-tensor geometry around a two-layer Qwen MoE graph.
 * @return Profile whose only varying bytes come from the installed matrices.
 */
ModelMemoryProfile profile()
{
    ModelMemoryProfile value;
    value.architecture = llaminar2::test::syntheticMoEArch();
    value.n_layers = 2;
    value.d_model = 2048;
    value.d_ff = 512;
    value.n_heads = 16;
    value.n_kv_heads = 2;
    value.head_dim = 128;
    value.vocab_size = 248320;
    value.max_seq_len = 4096;
    return value;
}

/**
 * @brief Build the exact local CUDA policy query used during admission.
 * @return Complete participant geometry for CUDA ordinal zero.
 */
WorkspaceMemoryGeometry geometry()
{
    return WorkspaceMemoryGeometry{
        .device = DeviceId::cuda(0),
        .device_compute_units = 82,
        .batch_size = 1,
        .resident_graph_rows = 512,
        .max_context_rows = 4096,
        .local_d_ff = 512,
        .first_layer = 0,
        .last_layer = 1,
        .total_shards = 1,
        .runtime_device_policy_available = true,
    };
}

/**
 * @brief Add native wide projections and explicitly typed alpha/beta controls.
 * @param value Profile receiving the layer-local tensor metadata.
 * @param layer Layer index encoded in every tensor name and ownership record.
 * @param control_format Original control source format admitted by the policy.
 */
void addFusedBundle(ModelMemoryProfile& value, int layer,
                    const std::string& control_format)
{
    const auto add_matrix = [&](std::string suffix,
                                std::size_t output_columns,
                                const std::string& source_format)
    {
        TensorSizeInfo tensor;
        tensor.name = "blk." + std::to_string(layer) + suffix;
        tensor.quant_type = source_format;
        tensor.elements = output_columns * std::size_t{2048};
        tensor.K = 2048;
        tensor.layer_index = layer;
        value.tensors.push_back(std::move(tensor));
    };
    add_matrix(".attn_qkv.weight", 8192, "Q8_0");
    add_matrix(".attn_gate.weight", 4096, "Q8_0");
    add_matrix(".ssm_alpha.weight", 32, control_format);
    add_matrix(".ssm_beta.weight", 32, control_format);
}

} // namespace

/**
 * @test Serial layers share one named CUDA fused-projection scratch arena.
 *
 * The runtime workspace manager merges stable names and materializes the widest
 * extent.  Admission must do the same.  Directly appending each layer's fused
 * descriptors inflated a 48-layer production estimate by several GiB and
 * unnecessarily displaced experts from the continuation tier.
 */
TEST(Test__CUDAWorkspaceMemoryEstimator,
     FusedProjectionWorkspaceCanonicalizesAcrossSerialLayers)
{
    ASSERT_NE(getCUDABackend(), nullptr);
    for (const auto policy : {GDNProjectionArithmetic::Native,
                              GDNProjectionArithmetic::FP16MoEAlphaBeta})
    {
        SCOPED_TRACE(gdnProjectionArithmeticName(policy));
        const test::ScopedGDNProjectionArithmetic arithmetic(policy);
        // The original all-quantized fixture remains a native-policy witness.
        // The production MoE default requires original floating controls and
        // adds its half-operand bank to the same shared workspace authority.
        const std::string control_format =
            policy == GDNProjectionArithmetic::Native ? "Q8_0" : "F32";
        auto value = profile();
        addFusedBundle(value, 0, control_format);
        const std::size_t one_layer =
            WorkspaceMemoryEstimator::estimate(value, geometry());

        addFusedBundle(value, 1, control_format);
        const std::size_t two_layers =
            WorkspaceMemoryEstimator::estimate(value, geometry());

        EXPECT_GT(one_layer, 0u);
        EXPECT_EQ(two_layers, one_layer)
            << "Serial CUDA layers must merge their stable fused workspace names "
               "instead of multiplying physical admission bytes.";
    }
}

/** @test The real CUDA launch policy admits every compact expert projection codebook and row capacity. */
TEST(Test__CUDAWorkspaceMemoryEstimator, ContinuationIncludesCompactQuantizedProjectionWorkspace)
{
    ASSERT_NE(getCUDABackend(), nullptr);
    auto value = profile();
    value.expert_count = 256;
    value.expert_used_count = 8;
    value.expert_feed_forward_length = 512;
    value.tensors = {
        {"blk.0.ffn_gate_exps.weight", 0, "", size_t(512 * 2048) * 256, 2048, 0},
        {"blk.0.ffn_up_exps.weight", 0, "", size_t(512 * 2048) * 256, 2048, 0},
        {"blk.0.ffn_down_exps.weight", 0, "", size_t(2048 * 512) * 256, 512, 0},
    };
    for (int raw = 0; raw <= static_cast<int>(TensorType::MXFP4); ++raw)
    {
        const auto type = static_cast<TensorType>(raw);
        if (!isNativeQuantisedFormat(type) && !isInt8VnniFormat(type))
            continue;
        const auto format = tensorTypeName(type);
        for (auto &tensor : value.tensors)
            tensor.quant_type = format;
        const auto *native = native_quantised_formats::forQuantType(format);
        ASSERT_NE(native, nullptr);
        // Physical decoder from the descriptor overload; arithmetic policy from
        // the source-codebook overload (MXFP4 25/4, IQ4_XS 24/4).
        const cuda::quantized_gemm_workspace::NativeCodebooks codebooks{
            canonicalDeviceVnniCodebookId(*native), canonicalDeviceVnniCodebookId(native->codebook_id)};
        for (const int rows : {1, 16, 128, 768, 4096})
        {
            auto invocation = geometry();
            invocation.resident_graph_rows = rows;
            invocation.apportioned_routed_experts = true;
            const auto direct_bytes = WorkspaceMemoryEstimator::estimate(value, invocation);
            invocation.compact_routed_expert_token_rows = rows;
            const auto combined_bytes = WorkspaceMemoryEstimator::estimate(value, invocation);

            const auto hardware =
                cuda::NativeQuantisedWorkspaceHardware::checked(0, 82);
            const auto mergeFiltered = [](WorkspaceRequirements& dst, WorkspaceRequirements src,
                                          WorkspaceExecutionRegime dropped) {
                std::erase_if(src.buffers, [dropped](const WorkspaceDescriptor& desc) {
                    return desc.regime == dropped;
                });
                dst.merge(src);
            };
            const auto gemmBytes = [&](int prefill_proj_rows, int decode_proj_rows) -> size_t {
                WorkspaceRequirements prefill;
                WorkspaceRequirements decode;
                for (auto [n, k] : std::array<std::pair<int, int>, 2>{{{512, 2048}, {2048, 512}}}) {
                    mergeFiltered(prefill,
                        cuda::quantized_gemm_workspace::projectionRequirements(
                            prefill_proj_rows, n, k, hardware, codebooks),
                        WorkspaceExecutionRegime::CompactDecodeOnly);
                    mergeFiltered(decode,
                        cuda::quantized_gemm_workspace::projectionRequirements(
                            decode_proj_rows, n, k, hardware, codebooks),
                        WorkspaceExecutionRegime::PrefillOnly);
                }
                WorkspaceRequirements fused;
                cuda::quantized_gemm_workspace::appendFusedProjectionRequirements(
                    fused, /*compact_decode_rows=*/1, std::vector<int>(16, 512), 2048);
                mergeFiltered(decode, std::move(fused), WorkspaceExecutionRegime::PrefillOnly);
                return std::max(prefill.total_bytes_with_alignment(), decode.total_bytes_with_alignment());
            };
            auto direct_moe = MoEWorkspaceBuffers::cudaMoE(rows, 2048, 512, 256, 8);
            auto combined_moe = direct_moe;
            combined_moe.merge(MoEWorkspaceBuffers::cudaMoE(rows * 8, 2048, 512, 256, 1));
            const size_t expected_delta =
                (combined_moe.total_bytes_with_alignment() - direct_moe.total_bytes_with_alignment()) +
                (gemmBytes(rows * 8, rows * 8) - gemmBytes(rows, /*compact_decode_rows=*/1));
            EXPECT_EQ(combined_bytes - direct_bytes, expected_delta)
                << format << " rows=" << rows;
        }
    }
}
